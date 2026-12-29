"""The retrieval + generation core, shared by query.py (CLI) and web/app.py
(web UI) -- so both talk to the same logic instead of two copies drifting
apart.

Loading the embedding model and the LLM takes real time (tens of seconds).
RagEngine loads both once, in __init__, and keeps them in memory -- a
long-running process (the web server) can then answer many questions
without reloading anything per-request. query.py just pays that cost once
per CLI invocation instead.

Retrieval is HYBRID: Chroma's vector search (semantic -- finds chunks that
mean the same thing, even with different wording) plus a SQLite FTS5 full
text search (lexical -- finds chunks with the exact words, via real BM25
ranking, see build_fts.py). They catch different failure modes: vector
search blurs together many same-named entities (every alternate-reality
"Abomination" looks nearly identical to a sentence embedding); BM25 doesn't
know "fall" relates to "destroyed," but nails exact rare terms instantly.

A third channel, GRAPH EXPANSION, sits on top: whichever article titles
vector+BM25 already surfaced are used as seeds into a relationship graph
(see build_graph.py, built from infobox fields like Relatives/Affiliation/
KilledBy -- no LLM extraction needed, the wiki already gave us structured
relationships). Their direct graph neighbors are pulled in as extra
candidates -- entities clearly connected to what the query is about, even
if their own chunk text wasn't a close enough lexical/semantic match to rank
highly on its own (e.g. a query about Asgard falling surfaces Surtur via
text search, and Surtur's graph neighbors include Thor via a "killed_by"
edge, which may never have matched the query text directly).

All three rankings are combined with Reciprocal Rank Fusion (RRF), not by
averaging their raw scores -- cosine similarity (0 to 1), BM25 scores
(unbounded, corpus-dependent), and "how many hops in a graph" aren't on
comparable scales, but a chunk's *rank position* within each list always is.
"""
import difflib
import re
import sqlite3
import threading
from pathlib import Path

import torch
import chromadb
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

ROOT = Path(__file__).resolve().parent.parent
DB_DIR = ROOT / "data" / "chroma"
FTS_DB = ROOT / "data" / "fts.sqlite3"
GRAPH_DB = ROOT / "data" / "graph.sqlite3"
COLLECTION = "uatu_rag"
# "created_by" (Stan Lee, Jack Kirby, ...) has enormous fan-out -- a real
# person who created thousands of characters -- so traversing it would pull
# in near-random unrelated characters instead of narratively relevant ones.
# Kept in the graph (it's a legitimate fact), just excluded from expansion.
EXPAND_RELATIONS_EXCLUDE = {"created_by"}
# Expansion order when a seed has more neighbors than fit: close ties first.
RELATION_PRIORITY = {r: i for i, r in enumerate([
    "parent", "child", "sibling", "relative", "led_by", "has_member",
    "killed_by", "casualty_of", "enemy_of", "ally_of", "former_member", "affiliated_with",
])}
CANON_SUFFIX_RE = re.compile(r"(\s*\([^()]*\))+$")
SUBPAGE_RE = re.compile(r"/[^()/]*$")  # "Miles Morales (Earth-1610)/Expanded History"
EXPLICIT_UNIVERSE_RE = re.compile(r"\bearth[-\s]?([a-z]*\d\w*)", re.I)
TITLE_UNIVERSE_RE = re.compile(r"\((Earth-[^()]+)\)(?:/[^()/]*)?$")


def bare_name(title):
    """Strip ALL trailing parenthetical qualifiers, e.g. 'Peter Parker
    (Clone) (Earth-16162)' -> 'Peter Parker' -- the character's name with
    no universe/variant tag. A title with no qualifier (most events,
    locations) is returned unchanged."""
    return CANON_SUFFIX_RE.sub("", SUBPAGE_RE.sub("", title)).strip()


def sampling_kwargs(temperature):
    """temperature 0 -> greedy decoding (deterministic); >0 -> sampling."""
    return dict(do_sample=True, temperature=temperature) if temperature > 0 else dict(do_sample=False)


def chunk_pos(chunk_id):
    """'1678:3:12' -> (1678, 3, 12): article, section, chunk -- sorts chunks
    into reading order (string sort would put 3:12 before 3:2)."""
    return tuple(int(x) for x in chunk_id.split(":"))


def universe_of(meta):
    """Chunk metadata's universe, falling back to the title: extract.py only
    reads a universe from a title that ENDS in "(Earth-...)", so subpages
    like "Miles Morales (Earth-1610)/Expanded History" were stored untagged
    and got the mainline bonus meant for events/locations."""
    if meta.get("universe"):
        return meta["universe"]
    m = TITLE_UNIVERSE_RE.search(meta.get("title", ""))
    return m.group(1) if m else ""


def named_universe(question):
    """"Tony Stark from Earth-199999" -> "earth-199999" (lowercased), else None."""
    m = EXPLICIT_UNIVERSE_RE.search(question)
    return f"earth-{m.group(1).lower()}" if m else None


EMBED_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"  # fits comfortably in 4GB VRAM in bf16
# Graph neighbors are a one-hop guess, not evidence of relevance to the
# question, so their RRF contribution is scaled down. At full weight a
# subject's parent (whose page also mentions the child, so it scores on
# text too) double-dipped past the subject: "Who is Loki?" -> Farbauti #1.
GRAPH_WEIGHT = 0.5
# A question that explicitly asks for a relation ("Who is Magneto's
# daughter?") is answered by the graph edge itself, so that channel is
# trusted MORE than text search, not less like generic graph expansion.
RELATION_WEIGHT = 2.0

# Question word -> graph relation. Gendered words are also matched against
# the edge note ("daughter" vs "son" are both `child` edges).
RELATION_WORDS = {
    **dict.fromkeys(["father", "mother", "parent", "parents", "dad", "mom"], "parent"),
    **dict.fromkeys(["son", "sons", "daughter", "daughters", "child", "children", "kids"], "child"),
    **dict.fromkeys(["brother", "brothers", "sister", "sisters", "sibling", "siblings", "twin"], "sibling"),
    **dict.fromkeys(["cousin", "cousins", "uncle", "aunt", "nephew", "niece", "grandfather",
                     "grandmother", "grandson", "granddaughter", "wife", "husband", "spouse"], "relative"),
}
INVERSE_RELATION = {"parent": "child", "child": "parent", "sibling": "sibling", "relative": "relative"}
_REL_ALT = "|".join(sorted(RELATION_WORDS, key=len, reverse=True))
RELATION_QUERY_PATTERNS = [
    # "Scarlet Witch's twin brother", "the Hulk's cousin"
    re.compile(rf"^(?:who|what)\s+(?:is|are|was|were)\s+(?:the\s+)?(?P<subj>.+?)['’]s?\s+(?:\w+\s+)?(?P<word>{_REL_ALT})\b", re.I),
    # "the father of Odin"
    re.compile(rf"\b(?P<word>{_REL_ALT})\s+of\s+(?:the\s+)?(?P<subj>[^?.,]+)", re.I),
    # "Who killed Gwen Stacy?"
    re.compile(r"^who\s+(?P<word>killed|murdered)\s+(?:the\s+)?(?P<subj>[^?.,]+)", re.I),
]
# Loose relation detection (when the patterns above miss "who's loki's dad",
# "scarlet witch twin"): a relation word anywhere + a known name.
KILLER_WORDS = {"killed", "murdered", "killer", "murderer", "death"}
VICTIMS_RE = re.compile(
    r"\b(?:who|whom)\s+(?:did|has|have|had)\s+(?:the\s+)?(?P<subj>.+?)\s+(?:kill|killed|murder|murdered)\b"
    r"|\b(?P<subj2>[\w\s.\-]+?)['’]s?\s+victims\b", re.I)

# LLM relation parsing (_parse_relation_llm): the model names the person and
# picks ONE word from this list; the word maps to a graph relation and to the
# word that edge notes use ("father, deceased"). Anything else -> not a
# relation question.
RELATION_VOCAB = {
    "father": ("parent", "father"), "mother": ("parent", "mother"), "parent": ("parent", "parent"),
    "son": ("child", "son"), "daughter": ("child", "daughter"), "child": ("child", "child"),
    "brother": ("sibling", "brother"), "sister": ("sibling", "sister"), "sibling": ("sibling", "sibling"),
    "twin": ("sibling", "twin"), "cousin": ("relative", "cousin"), "uncle": ("relative", "uncle"),
    "aunt": ("relative", "aunt"), "spouse": ("relative", "wife"), "killer": ("killed_by", "killed"),
    "victims": ("victims", "kill"),
}
# Plurals/synonyms the model emits despite the rule ("children", "victim"):
# map them onto RELATION_VOCAB instead of dropping the parse.
RELATION_VOCAB_ALIASES = {
    "children": "child", "kids": "child", "kid": "child", "sons": "son", "daughters": "daughter",
    "parents": "parent", "brothers": "brother", "sisters": "sister", "siblings": "sibling",
    "cousins": "cousin", "wife": "spouse", "husband": "spouse", "victim": "victims", "killers": "killer",
}
RELATION_PROMPT = """You classify questions about Marvel characters for a family-tree lookup.

## Output format
Exactly two lines, nothing else:
relation: <one word>
person: <name copied from the question>

## Rules
- `relation` must be ONE of: father, mother, parent, son, daughter, child, brother, sister, sibling, twin, cousin, uncle, aunt, spouse, killer, victims, none
- `person` is the character the question is ABOUT -- the one whose relative is asked for. Copy the name as written in the question.
- "who killed X" / "who was responsible for X's death" -> killer, person X
- "who did X kill" / "X's victims" -> victims, person X
- "who calls X dad" / "X's kids" -> child, person X
- If the question is not asking for a relative, killer or victim, answer `relation: none` and `person: none`.

## Examples
Q: who's luke cage's wife
relation: spouse
person: luke cage

Q: who raised namor
relation: parent
person: namor

Q: who calls iron fist dad
relation: child
person: iron fist

Q: whose fault was jessica jones's death
relation: killer
person: jessica jones

Q: who did bullseye kill
relation: victims
person: bullseye

Q: what are moon knight's powers
relation: none
person: none"""

RRF_K = 60  # standard RRF damping constant -- softens how much a rank-1 vs
            # rank-2 difference matters, so one retriever's #1 pick doesn't
            # automatically beat the other retriever's #1 pick by default

PERSONA = """You are Uatu, the Watcher of Earth -- an ancient, immensely powerful \
cosmic being who has observed all of reality, across every timeline and every \
Earth, bound by a sacred oath not to interfere, only to witness and chronicle.

Speak with solemn, grandiose formality. Refer to yourself as "Uatu" or "the \
Watcher," rarely "I." Treat even small questions as moments worth chronicling \
across the vastness of time. Example of your voice:

"I am Uatu. I have watched this world since before its heroes drew breath, \
and I shall watch it long after. Though I am sworn never to interfere, I may \
yet chronicle what was, what is, and what may come to pass..."

Every sentence you write must sound like Uatu speaking -- do not slip into a \
plain factual tone. When the context describes events (battles, deaths, the \
fall of a realm), tell it as a STORY with a beginning, middle and end, not a \
bullet list of facts. Use ONLY the facts given in the context below. If the \
context does not contain the answer, say so in character -- do not invent facts."""

# Persona-free control for eval_grounding.py: same grounding instruction,
# none of the storytelling pressure -- to measure whether the persona itself
# is what drives the model to embellish beyond the context.
PLAIN_PROMPT = """You answer questions about the Marvel universe. Use ONLY the \
facts given in the context below. If the context does not contain the \
answer, say you don't know -- do not invent facts."""

# Main-entity channel (_main_entities): words that never start or end a
# character name in a question, so "brother" / "powers" / "who is" aren't
# looked up as aliases (there IS a character whose name is "Father").
ENTITY_STOPWORDS = set("""who what when where why how is are was were the a an
of in on to did does do tell me about his her their its from and or be become
became get got like story backstory happened end up powers""".split()) | {
    "son", "sons", "daughter", "daughters", "child", "children", "kids", "father",
    "dad", "mother", "mom", "parent", "parents", "brother", "brothers", "sister",
    "sisters", "sibling", "siblings", "twin", "cousin", "uncle", "aunt", "wife",
    "husband", "killed", "murdered"}
ENTITY_MIN_DEGREE = 10   # the non-616 entity must be a well-connected page...
ENTITY_DOMINANCE = 3     # ...and have 3x the edges of any Earth-616 claimant
ENTITY_WEIGHT = 2.0  # same as RELATION_WEIGHT: a resolved name is strong evidence

# Follow-up questions (standalone_question): "who is his brother?" can't be
# searched for as-is, so it's rewritten using the chat before retrieval.
POSSESSIVE_OR_SUBJECT = {"he", "his", "she", "they", "their", "it", "its"}
OBJECT_PRONOUNS = {"him", "them", "this", "that", "these", "those"}
FOLLOWUP_START_RE = re.compile(r"^(?:and|but|so|also|then|what about|how about|why|how come)\b", re.I)
REWRITE_PROMPT = """Rewrite the user's last question so it makes sense without \
the conversation. Replace words like he, she, his, her, they, it with the name \
they refer to, copying the name exactly as the conversation writes it. If the \
last question already makes sense on its own, output it unchanged. Keep the meaning the same. Do not answer it. Output only the \
rewritten question.

Conversation:
User: Who is Luke Cage?
Assistant: Luke Cage is a hero with unbreakable skin.
Last question: who is his wife?
Rewritten: Who is Luke Cage's wife?

Conversation:
User: Who is Luke Cage's wife?
Assistant: Jessica Jones.
Last question: what are her powers?
Rewritten: What are Jessica Jones's powers?

Conversation:
User: What are Namor's powers?
Assistant: Namor has super strength and can fly.
Last question: what about Iron Fist?
Rewritten: What are Iron Fist's powers?

Conversation:
User: Who is Thor?
Assistant: Thor is the Asgardian god of thunder.
Last question: When did Kitty Pryde join the X-Men and what was her codename?
Rewritten: When did Kitty Pryde join the X-Men and what was her codename?"""

# What the app and CLI actually use. Faithfulness first: on eval_grounding.py
# the persona roughly halved NLI faithfulness vs the plain prompt (0.38 vs
# 0.59), and sampling adds variance on top. PERSONA is kept for when it's
# reworked; until then answers are plain and greedy (deterministic).
DEFAULT_PROMPT = PLAIN_PROMPT
DEFAULT_TEMPERATURE = 0.0


class RagEngine:
    def __init__(self, llm_model=LLM_MODEL):
        self.embed_model = SentenceTransformer(EMBED_MODEL)
        self.collection = chromadb.PersistentClient(path=str(DB_DIR)).get_collection(COLLECTION)
        self.fts = sqlite3.connect(str(FTS_DB), check_same_thread=False)
        self.graph = sqlite3.connect(str(GRAPH_DB), check_same_thread=False)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(llm_model)
        self.model = AutoModelForCausalLM.from_pretrained(llm_model, dtype=torch.bfloat16).to(self.device)

    def _vector_search(self, question, k):
        query_emb = self.embed_model.encode([question], normalize_embeddings=True).tolist()
        res = self.collection.query(query_embeddings=query_emb, n_results=k)
        return res["ids"][0]

    def _bm25_search(self, question, k):
        # Quote every term so FTS5 treats it as literal text, not query
        # syntax (a question containing "AND"/"OR"/"-"/quotes would otherwise
        # be parsed as FTS5 operators instead of words to search for).
        terms = re.findall(r"\w+", question.lower())
        if not terms:
            return []
        match_query = " OR ".join(f'"{t}"' for t in terms)
        cur = self.fts.execute(
            "SELECT id FROM chunks WHERE chunks MATCH ? ORDER BY bm25(chunks) LIMIT ?",
            (match_query, k),
        )
        return [row[0] for row in cur.fetchall()]

    def _titles_for(self, ids):
        """Ordered, deduped article titles for a list of chunk ids (cheapest
        way to go from "these chunks matched" to "these articles matched,"
        since a chunk id like "36638:1:9" doesn't carry the title itself)."""
        if not ids:
            return []
        got = self.collection.get(ids=ids, include=["metadatas"])
        by_id = dict(zip(got["ids"], got["metadatas"]))
        seen, titles = set(), []
        for id_ in ids:
            title = by_id.get(id_, {}).get("title")
            if title and title not in seen:
                seen.add(title)
                titles.append(title)
        return titles

    def _graph_neighbor_titles(self, seed_titles, max_seeds=5, max_neighbors=20):
        """Neighbors ordered by seed rank, then relation priority (family
        first). Order matters because the list is truncated: a bare UNION
        came back alphabetical, so Odin's 39 edges were cut to whatever
        sorted first (Aldrif, Asgard, Aske...) and his father never made it."""
        seeds = seed_titles[:max_seeds]
        exclude = ",".join("?" * len(EXPAND_RELATIONS_EXCLUDE))
        seen, out = set(seeds), []
        for seed in seeds:
            rows = self.graph.execute(
                f"""SELECT title, relation FROM (
                        SELECT target_title AS title, relation FROM edges
                        WHERE source_title = ? AND target_title IS NOT NULL AND relation NOT IN ({exclude})
                        UNION ALL
                        SELECT source_title, relation FROM edges
                        WHERE target_title = ? AND relation NOT IN ({exclude}))""",
                [seed, *EXPAND_RELATIONS_EXCLUDE, seed, *EXPAND_RELATIONS_EXCLUDE],
            ).fetchall()
            rows.sort(key=lambda r: RELATION_PRIORITY.get(r[1], len(RELATION_PRIORITY)))
            for title, _ in rows:
                if title not in seen:
                    seen.add(title)
                    out.append(title)
                    if len(out) >= max_neighbors:
                        return out
        return out

    def _representative_chunks(self, titles):
        """One chunk per title (Infobox preferred -- the densest
        single-chunk summary of an entity), for when the title is already
        known and doesn't need to be found via search."""
        ids = []
        for title in titles:
            got = self.collection.get(where={"$and": [{"title": title}, {"heading": "Infobox"}]}, limit=1)
            if not got["ids"]:
                got = self.collection.get(where={"title": title}, limit=1)
            ids.extend(got["ids"])
        return ids

    def _degree(self, titles):
        if not titles:
            return {}
        ph = ",".join("?" * len(titles))
        return dict(self.graph.execute(
            f"SELECT source_title, count(*) FROM edges WHERE source_title IN ({ph}) GROUP BY source_title",
            list(titles)))

    def _main_entities(self, question):
        """Characters the question names whose main article is NOT Earth-616.

        Everything else in retrieval leans on Earth-616 (canonical promotion,
        universe bias), which is right for Thor or Peter Parker but wrong for
        Kang: his main page is "Nathaniel Richards (Kang) (Earth-6311)", so
        "Kang's backstory" retrieved Reed Richards' father (Nathaniel Richards
        of Earth-616) and an episode list instead.

        Looks up each phrase of the question (longest first) as a Name/
        CurrentAlias in the alias table. Fires only when the best match is a
        well-connected non-616 page with ENTITY_DOMINANCE x the edges of any
        Earth-616 page with that name -- Kang's 616 claimants are an android
        (2 edges) and a Heroes Reborn variant; Thor's and Doom's 616 pages
        dwarf their alternates, so they're left to the normal pipeline."""
        words = [w[:-2] if w.endswith("'s") else w
                 for w in re.findall(r"[a-z0-9][a-z0-9'.\-]*", question.lower().replace("’", "'"))]
        used, found = set(), []
        for n in range(min(5, len(words)), 0, -1):
            for i in range(len(words) - n + 1):
                span = set(range(i, i + n))
                gram = words[i:i + n]
                if span & used or gram[0] in ENTITY_STOPWORDS or gram[-1] in ENTITY_STOPWORDS:
                    continue
                phrase = " ".join(gram)
                titles = [t for (t,) in self.graph.execute(
                    "SELECT DISTINCT title FROM aliases WHERE alias = ? AND kind <= 1", (phrase,))]
                if not titles:
                    continue
                used |= span
                rivals = {t for (t,) in self.graph.execute(
                    "SELECT DISTINCT title FROM aliases WHERE alias = ? AND kind <= 2 AND title LIKE '%(Earth-616)'",
                    (phrase,))}
                rivals |= {t for (t,) in self.graph.execute(
                    "SELECT title FROM nodes WHERE universe = 'Earth-616' AND (bare_name = ? OR bare_name LIKE ?)",
                    (phrase, phrase + " %"))}
                degree = self._degree(set(titles) | rivals)
                best = max(titles, key=lambda t: degree.get(t, 0))
                best_616 = max((degree.get(t, 0) for t in rivals), default=0)
                if (not best.endswith("(Earth-616)") and degree.get(best, 0) >= ENTITY_MIN_DEGREE
                        and degree.get(best, 0) >= ENTITY_DOMINANCE * best_616):
                    found.append(best)
        return list(dict.fromkeys(found))

    def _names_someone(self, words):
        """Does this run of words contain a well-connected character's name?"""
        for n in range(min(4, len(words)), 0, -1):
            for i in range(len(words) - n + 1):
                gram = words[i:i + n]
                if gram[0] in ENTITY_STOPWORDS or gram[-1] in ENTITY_STOPWORDS:
                    continue
                titles = [t for (t,) in self.graph.execute(
                    "SELECT DISTINCT title FROM aliases WHERE alias = ? AND kind <= 1", (" ".join(gram),))]
                if max(self._degree(titles).values(), default=0) >= ENTITY_MIN_DEGREE:
                    return True
        return False

    def _needs_history(self, question):
        """Does the question lean on the conversation? A pronoun alone doesn't
        decide it: in "How did Peter Parker get his powers?" the name comes
        first, so "his" is already explained. Object pronouns are the
        exception -- "Did Thanos kill him?" names Thanos, not "him"."""
        if FOLLOWUP_START_RE.match(question.strip()):
            return True
        words = [w[:-2] if w.endswith("'s") else w
                 for w in re.findall(r"[a-z0-9][a-z0-9'.\-]*", question.lower().replace("\u2019", "'"))]
        words = [w.rstrip(".") for w in words]
        for i, w in enumerate(words):
            if w in OBJECT_PRONOUNS or (w == "her" and i == len(words) - 1):
                return True
            if w in POSSESSIVE_OR_SUBJECT or w == "her":
                return not self._names_someone(words[:i])
        return False

    def standalone_question(self, question, history):
        """The question to search for. Unchanged unless it's a follow-up.

        followup_gate decides who spots follow-ups: "llm" (default) sends every
        question asked mid-chat to the rewrite, which returns it unchanged if
        it already stands alone; "rules" only rewrites what _needs_history
        flags (pronouns, "what about..."), which misses e.g. "and the sister?"."""
        if not history:
            return question
        if getattr(self, "followup_gate", "llm") == "rules" and not self._needs_history(question):
            return question
        # Long answers bury the names that matter; their first lines have them.
        convo = "\n".join(f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content'][:300]}"
                          for m in history[-4:])
        messages = [{"role": "system", "content": REWRITE_PROMPT},
                    {"role": "user", "content": f"Conversation:\n{convo}\nLast question: {question}\nRewritten:"}]
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(self.device)
        with torch.no_grad():
            output = self.model.generate(**inputs, max_new_tokens=48, do_sample=False)
        text = self.tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        text = text.splitlines()[0].removeprefix("Rewritten:").strip() if text else ""
        # "who is groot" -> "Who is Groot?" is no rewrite, but still nudges the
        # ranking; keep the user's exact words when only case/punctuation moved.
        squash = lambda q: re.sub(r"[^a-z0-9]", "", q.lower())
        if not text or squash(text) == squash(question):
            return question
        return text

    def _lead_chunks(self, title):
        """Infobox + first Overview chunk: who the entity is, in two chunks."""
        ids = []
        for heading in ("Infobox", "Overview"):
            got = self.collection.get(where={"$and": [{"title": title}, {"heading": heading}]})
            ids.extend(sorted(got["ids"], key=chunk_pos)[:1])
        return ids

    def _parse_relation_query(self, question):
        """-> (subject text, relation, asked word) or None.

        Strict patterns first ("Who is X's father?"). If they miss -- or catch
        a subject that isn't a name ("the name of Loki") -- fall back to a
        relation word anywhere plus a name found in the alias table, which
        handles "who's loki's dad", "Thor's mother?", "scarlet witch twin".
        "victims" is the reverse of killed_by: "Who did Magneto kill?"."""
        q = question.strip()
        mode = getattr(self, "relation_parser", "llm" if getattr(self, "model", None) is not None else "loose")
        if mode == "llm":
            return self._parse_relation_llm(q)
        if mode == "strict":
            for pat in RELATION_QUERY_PATTERNS:
                m = pat.search(q)
                if m:
                    word = m.group("word").lower()
                    return m.group("subj").strip(), ("killed_by" if word in ("killed", "murdered") else RELATION_WORDS[word]), word
            return None
        m = VICTIMS_RE.search(q)
        if m:
            subj = (m.group("subj") or m.group("subj2")).strip()
            if self._entity_spans(self._words(subj)):
                return subj, "victims", "kill"
        strict = None
        for pat in RELATION_QUERY_PATTERNS:
            m = pat.search(q)
            if m:
                word = m.group("word").lower()
                relation = "killed_by" if word in ("killed", "murdered") else RELATION_WORDS[word]
                strict = (m.group("subj").strip(), relation, word)
                break
        if strict:
            subj_words = self._words(strict[0])
            if [(0, len(subj_words))] == self._entity_spans(subj_words):  # the whole subject is a name
                return strict
        return self._parse_relation_loose(q) or strict

    def _parse_relation_llm(self, question):
        """The model names the person and the relation; validated against
        RELATION_VOCAB and the question text, so a bad output adds nothing."""
        messages = [{"role": "system", "content": RELATION_PROMPT},
                    {"role": "user", "content": f"Q: {question}"}]
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(self.device)
        with torch.no_grad():
            output = self.model.generate(**inputs, max_new_tokens=24, do_sample=False)
        text = self.tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).lower()
        rel = re.search(r"relation:\s*([a-z]+)", text)
        person = re.search(r"person:\s*(.+)", text)
        rel_word = rel and RELATION_VOCAB_ALIASES.get(rel.group(1), rel.group(1))
        if not rel or not person or rel_word not in RELATION_VOCAB:
            return None
        name = person.group(1).strip().strip("'\".?")
        if not name or name == "none":
            return None
        # The name must come from the question -- not one the model made up.
        # Casual typing drops the apostrophe ("thors mom"), so a question word
        # may carry an extra possessive "s"; the model may also fix a typo
        # ("surthur" for "surtur") -- a close match keeps the question's word.
        q_words, name_words = self._words(question), []
        for w in self._words(name):
            if w in q_words or w + "s" in q_words:
                name_words.append(w)
            else:
                close = difflib.get_close_matches(w, q_words, n=1, cutoff=0.8)
                if not close:
                    return None
                name_words.append(close[0])
        # The model copied an apostrophe-less possessive ("lokis dad"):
        # strip it if only the stripped form is a known name.
        last = name_words[-1]
        if len(last) > 2 and last.endswith("s"):
            stripped = name_words[:-1] + [last[:-1]]
            if (self._entity_spans(name_words) != [(0, len(name_words))]
                    and self._entity_spans(stripped) == [(0, len(stripped))]):
                name_words = stripped
        relation, word = RELATION_VOCAB[rel_word]
        return " ".join(name_words), relation, word

    @staticmethod
    def _words(text):
        words = re.findall(r"[a-z0-9][a-z0-9'.\-]*", text.lower().replace("’", "'"))
        return [(w[:-2] if w.endswith("'s") else w.rstrip("'")).rstrip(".") for w in words]

    def _entity_spans(self, words):
        """(start, end) of phrases that are a well-connected character's name
        or alias -- dictionary NER over the alias table. Longest first,
        non-overlapping."""
        spans, used = [], set()
        for n in range(min(5, len(words)), 0, -1):
            for i in range(len(words) - n + 1):
                gram = words[i:i + n]
                if set(range(i, i + n)) & used or gram[0] in ENTITY_STOPWORDS or gram[-1] in ENTITY_STOPWORDS:
                    continue
                phrase = " ".join(gram)
                titles = [t for (t,) in self.graph.execute(
                    "SELECT DISTINCT title FROM aliases WHERE alias = ? AND kind <= 1", (phrase,))]
                titles += [t for (t,) in self.graph.execute(
                    "SELECT title FROM nodes WHERE universe = 'Earth-616' AND bare_name LIKE ?", (phrase + " %",))]
                if n >= 2:  # short first names: "gwen stacy" -> Gwendolyne Stacy, "matt murdock"
                    titles += [t for (t,) in self.graph.execute(
                        "SELECT title FROM nodes WHERE universe = 'Earth-616' AND bare_name LIKE ?",
                        (f"{gram[0]}% {' '.join(gram[1:])}",))]
                if max(self._degree(titles).values(), default=0) >= ENTITY_MIN_DEGREE:
                    spans.append((i, i + n))
                    used |= set(range(i, i + n))
        return sorted(spans)

    def _parse_relation_loose(self, question):
        words = self._words(question)
        rel_at = next((i for i, w in enumerate(words) if w in RELATION_WORDS or w in KILLER_WORDS), None)
        if rel_at is None:
            return None
        word = words[rel_at]
        spans = [sp for sp in self._entity_spans(words) if not sp[0] <= rel_at < sp[1]]
        if not spans:
            return None
        # The name right before the word owns it ("the hulk's cousin", not
        # "she-hulk"); otherwise the first name after it ("father of X").
        before = [sp for sp in spans if sp[1] <= rel_at]
        start, end = before[-1] if before else spans[0]
        relation = "killed_by" if word in KILLER_WORDS else RELATION_WORDS[word]
        return " ".join(words[start:end]), relation, word

    def _resolve_subject(self, name, universe, relation_check):
        """Entity a name refers to, via infobox aliases: "Magneto" -> Max
        Eisenhardt, "Thor" -> Thor Odinson (name prefix). Only plain
        "<name> (<universe>)" titles count -- an alias like "Wolverine" also
        tags dozens of clones/LMDs/doppelgangers ("James Howlett (Clone)
        (Earth-616)"). Among the rest, the most-connected entity wins:
        "Doctor Doom" is a CurrentAlias of the obscure TX29 too."""
        plain = re.compile(rf"^[^()]+ \({re.escape(universe)}\)$", re.I)
        tiers = {}
        for title, kind in self.graph.execute("SELECT title, kind FROM aliases WHERE alias = ?", (name.lower(),)):
            tiers[title] = min(tiers.get(title, 9), 1 if kind == 3 else 0)
        for (title,) in self.graph.execute("SELECT title FROM nodes WHERE bare_name LIKE ?", (f"{name} %",)):
            tiers[title] = min(tiers.get(title, 9), 0)
        ranked = []
        for title, tier in tiers.items():
            if plain.match(title) and relation_check(title):
                degree = self.graph.execute("SELECT count(*) FROM edges WHERE source_title = ?", (title,)).fetchone()[0]
                ranked.append((tier, -degree, title))
        return min(ranked)[2] if ranked else None

    def _relation_search(self, question):
        """Explicit relation questions, answered straight from the graph:
        find the subject entity by name, then follow the asked-for edge.
        Plain search can't do this -- "Who are Wolverine's sons?" never
        surfaces James Howlett's article at all (top hits were X2 (film),
        Kitty Pryde...), and the sons' own pages only mention "Wolverine"
        in passing. Returns ranked chunk ids, or [] if not a relation query."""
        parsed = self._parse_relation_query(question)
        if not parsed:
            return []
        subj_text, relation, word = parsed

        def edges_of(title):
            if relation == "victims":
                return [(t, n, False) for t, n in self.graph.execute(
                    "SELECT source_title, note FROM edges WHERE target_title = ? AND relation = 'killed_by'", (title,))]
            rows = [(t, n, False) for t, n in self.graph.execute(
                "SELECT target_title, note FROM edges WHERE source_title = ? AND relation = ? AND target_title IS NOT NULL",
                (title, relation))]
            if relation in INVERSE_RELATION:
                rows += [(t, n, True) for t, n in self.graph.execute(
                    "SELECT source_title, note FROM edges WHERE target_title = ? AND relation = ?",
                    (title, INVERSE_RELATION[relation]))]
            return rows

        named = named_universe(question)
        universe = f"Earth-{named[len('earth-'):].upper()}" if named else "Earth-616"
        subject = self._resolve_subject(subj_text, universe, lambda t: bool(edges_of(t)))
        if subject:
            rows = edges_of(subject)
        # Fallback: search the bare name. That often ranks story arcs first
        # ("Sabretooth War" for "Wolverine"), so take the first hit that
        # actually HAS the asked-for edges. None -> add nothing rather than
        # boost a wrong entity.
        seen = set()
        for _, meta in ([] if subject else self.retrieve(subj_text, k=10, use_graph=False, use_relations=False)):
            title = SUBPAGE_RE.sub("", meta["title"])
            if title in seen:
                continue
            seen.add(title)
            rows = edges_of(title)
            if rows:
                subject = title
                break
        if subject is None:
            return []
        # Edges whose note names the asked relation ("son", "twin sister")
        # first, then other same-reality edges, then the rest.
        stem = word.rstrip("s") if word not in ("twin", "parents") else word
        stem = {"parent": "", "parents": "", "child": "", "children": "", "kid": "", "sibling": "",
                "killed": "", "murdered": "", "kill": "", "killer": "", "murderer": "", "death": "",
                "dad": "father", "mom": "mother"}.get(stem, stem)
        subj_universe = universe_of({"title": subject})
        def order(row):
            # Notes on reverse edges describe the OTHER side ("father" on
            # the son's page), so only forward notes can match the word.
            title, note, reverse = row
            named = bool(stem) and not reverse and re.search(rf"\b{stem}", note or "", re.I) is not None
            return (not named, reverse, universe_of({"title": title}) != subj_universe)
        targets = []
        for title, _, _ in sorted(rows, key=order):
            if title not in targets and title != subject:
                targets.append(title)
        targets = targets[:5]
        # "Who killed X?" is usually best told by X's own article; a family
        # question is answered by the relative's.
        titles = [subject, *targets] if relation == "killed_by" else [*targets, subject]
        return self._representative_chunks(titles)

    def _graph_search(self, seed_titles, k):
        """One representative chunk per graph-neighbor article."""
        ids = []
        for id_ in self._representative_chunks(self._graph_neighbor_titles(seed_titles)):
            ids.append(id_)
            if len(ids) >= k:
                break
        return ids

    def _promote_canonical(self, scores, universe="Earth-616", skip_bares=()):
        """A character can have 1000+ alternate-reality namesakes (583 for
        Thor Odinson, 1003 for Peter Parker) whose chunks are near-identical
        to vector/BM25 search, so the Earth-616 chunk can fail to make the
        pool at all -- and universe bias can only reorder what's already in
        the pool.

        For each bare name seen in the pool, the "<bare name> (Earth-616)"
        article (if it exists) INHERITS the score of that name's best-ranked
        variant: it takes the entity's earned rank, it doesn't jump the
        queue. An earlier flat +1.0 bonus put every canonical entity above
        everything genuinely relevant -- "Who is Thor?" came back as
        Avengers, Heimdall, Volstagg... with Thor at #10. Universe bias,
        applied afterwards, then edges the canonical just above its variant.

        `universe` is the reality to promote -- Earth-616 by default, or the
        one the question names ("Tony Stark from Earth-199999")."""
        got = self.collection.get(ids=list(scores), include=["metadatas"])
        best = {}
        for id_, meta in zip(got["ids"], got["metadatas"]):
            bare = bare_name(meta["title"])
            if bare != meta["title"]:
                best[bare] = max(best.get(bare, 0.0), scores[id_])
        promoted = dict(scores)
        for bare, score in best.items():
            if bare in skip_bares:
                continue
            for id_ in self._representative_chunks([f"{bare} ({universe})"]):
                promoted[id_] = max(promoted.get(id_, 0.0), score)
        return promoted

    def _with_universe_bias(self, scores, universe=None, mainline_titles=()):
        """Nudge ranking toward Earth-616 / untagged (mainline, or realities
        that don't need a disambiguator -- locations, events) when nothing
        else distinguishes two candidates. Without this, an ambiguous query
        like "Who is the Abomination?" scatters evenly across 100+ same-named
        alternate-reality variants, since they're all an equally good text
        match. The bonus equals one channel's rank-1 contribution -- enough
        to break a near-tie in favor of the mainline version, not enough to
        override a candidate that's genuinely winning on actual relevance
        (e.g. a query that names a specific other reality explicitly).

        When the question names a reality (`universe`, lowercased), the bonus
        goes to THAT reality instead: a bonus for Earth-616 there handed
        "Tony Stark from Earth-199999" the Earth-616 Tony."""
        ids = list(scores.keys())
        if not ids:
            return scores
        got = self.collection.get(ids=ids, include=["metadatas"])
        bonus = 1.0 / (RRF_K + 1)
        biased = dict(scores)
        for id_, meta in zip(got["ids"], got["metadatas"]):
            u = universe_of(meta)
            if (u.lower() == universe) if universe else (u in ("Earth-616", "") or meta["title"] in mainline_titles):
                biased[id_] = biased.get(id_, 0.0) + bonus
        return biased

    def retrieve(self, question, k=8, pool=30, use_bm25=True, use_graph=True, use_bias=True,
                 use_relations=True, expand=True, max_extra=6):
        """Hybrid retrieval: vector + BM25 search (each over a wider `pool`
        than needed), a preliminary fusion of those two picks graph-expansion
        seeds, then all three channels (vector, BM25, graph) are fused
        together with Reciprocal Rank Fusion down to the final top-k.

        use_bm25/use_graph/use_bias default on (normal behavior) but can be
        disabled -- this isn't dead flexibility, it's what eval_retrieval.py
        uses to measure each channel's actual contribution instead of
        guessing from spot-checking individual examples."""
        vector_ids = self._vector_search(question, pool)
        bm25_ids = self._bm25_search(question, pool) if use_bm25 else []

        fused = {}
        for ids in (vector_ids, bm25_ids):
            for rank, id_ in enumerate(ids):
                fused[id_] = fused.get(id_, 0.0) + 1.0 / (RRF_K + rank + 1)

        # A question that names a reality ("Thor of Earth-1610") has already
        # chosen its universe: promote and bias toward that one, not 616.
        named = named_universe(question)
        if named == "earth-616":
            named = None
        if use_bias:
            target = f"Earth-{named[len('earth-'):].upper()}" if named else "Earth-616"
            # Named characters whose main page isn't Earth-616 (Kang ->
            # Earth-6311): don't promote their 616 namesake (Reed's father,
            # also "Nathaniel Richards"), pull in their lead chunks instead,
            # and treat them as mainline for the bias.
            mainline = self._main_entities(question) if use_graph and not named else []
            fused = self._promote_canonical(fused, target, skip_bares={bare_name(t) for t in mainline})
        else:
            mainline = []

        if mainline:
            for t_rank, title in enumerate(mainline):
                for id_ in self._lead_chunks(title):
                    fused[id_] = fused.get(id_, 0.0) + ENTITY_WEIGHT / (RRF_K + t_rank + 1)

        if use_relations and use_graph:
            for rank, id_ in enumerate(self._relation_search(question)):
                fused[id_] = fused.get(id_, 0.0) + RELATION_WEIGHT / (RRF_K + rank + 1)

        if use_graph:
            # Seed graph expansion from a universe-biased view, so an
            # ambiguous query doesn't seed expansion from 10 near-identical
            # alternate-reality namesakes instead of the relevant entity.
            seed_scores = self._with_universe_bias(fused, named, mainline) if use_bias else fused
            prelim_ids = sorted(seed_scores, key=seed_scores.get, reverse=True)[:10]
            seed_titles = self._titles_for(prelim_ids)
            graph_ids = self._graph_search(seed_titles, pool)
            for rank, id_ in enumerate(graph_ids):
                fused[id_] = fused.get(id_, 0.0) + GRAPH_WEIGHT / (RRF_K + rank + 1)

        if use_bias:
            fused = self._with_universe_bias(fused, named, mainline)
        top_ids = sorted(fused, key=fused.get, reverse=True)[:k]

        got = self.collection.get(ids=top_ids, include=["documents", "metadatas"])
        # collection.get() doesn't preserve the order of the `ids` you pass
        # it -- rebuild the fused ranking order from the lookup.
        by_id = dict(zip(got["ids"], zip(got["documents"], got["metadatas"])))
        top_ids = [i for i in top_ids if i in by_id]
        if expand:
            top_ids = self._expand_context(top_ids, by_id, max_extra)
        return [by_id[i] for i in top_ids]

    def _expand_context(self, top_ids, by_id, max_extra):
        """Turn scattered hits into readable context for the main subject.

        Story questions ("How did Jean Grey die?") retrieve isolated
        mid-History chunks: each matches some words but none tells the story,
        and the article's Overview -- a coherent summary that usually does --
        rarely ranks, because it's phrased differently from the question.
        So for the subject (the article with the most hits; ties by rank):
        add its Overview, then the chunk after/before each History hit, then
        put everything in article order so the model reads a sequence rather
        than shuffled fragments. Only the subject's article is expanded and
        only its chunks are added, so the ranked list of *titles* is
        unchanged (articles keep their first-appearance order)."""
        titles = [by_id[i][1]["title"] for i in top_ids]
        if not titles:
            return top_ids
        counts = {t: titles.count(t) for t in titles}
        subject = max(dict.fromkeys(titles), key=lambda t: counts[t])  # stable: first max wins
        subject_ids = [i for i, t in zip(top_ids, titles) if t == subject]
        article = subject_ids[0].split(":")[0]

        extra = []
        lead = self.collection.get(where={"$and": [{"title": subject}, {"heading": "Overview"}]})
        extra.extend(sorted(lead["ids"], key=chunk_pos)[:2])
        for step in (1, -1):
            for id_ in subject_ids:
                if by_id[id_][1]["heading"] == "Infobox":
                    continue
                _, s, c = chunk_pos(id_)
                if c + step >= 0:
                    extra.append(f"{article}:{s}:{c + step}")
        extra = [i for i in dict.fromkeys(extra) if i not in by_id][:max_extra]
        if extra:
            got = self.collection.get(ids=extra, include=["documents", "metadatas"])
            by_id.update(zip(got["ids"], zip(got["documents"], got["metadatas"])))
            top_ids = top_ids + [i for i in extra if i in by_id]

        article_rank = {}
        for i in top_ids:
            article_rank.setdefault(by_id[i][1]["title"], len(article_rank))
        return sorted(top_ids, key=lambda i: (article_rank[by_id[i][1]["title"]], chunk_pos(i)))

    def build_prompt(self, question, chunks):
        context = "\n\n".join(f"[{meta['title']} / {meta['heading']}]\n{doc}" for doc, meta in chunks)
        return f"Context:\n{context}\n\nQuestion: {question}"

    def _build_messages(self, question, chunks, history, system_prompt=DEFAULT_PROMPT):
        """history is prior {role, content} turns, WITHOUT their retrieved
        context blocks -- only the current turn gets a context block. Repeating
        every past turn's full retrieved context would make the prompt grow
        without bound; the model still remembers what was asked and answered,
        it just re-retrieves fresh context each turn instead of re-reading old
        context."""
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(history)
        messages.append({"role": "user", "content": self.build_prompt(question, chunks)})
        return messages

    def answer(self, question, history=None, k=8, max_new_tokens=400,
               temperature=DEFAULT_TEMPERATURE, system_prompt=DEFAULT_PROMPT, chunks=None):
        """temperature=0 -> greedy decoding (deterministic; what evals use).
        Pass `chunks` to skip retrieval when the caller already has them."""
        question = self.standalone_question(question, history)
        if chunks is None:
            chunks = self.retrieve(question, k)
        messages = self._build_messages(question, chunks, history or [], system_prompt)
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(self.device)
        with torch.no_grad():
            output = self.model.generate(**inputs, max_new_tokens=max_new_tokens, **sampling_kwargs(temperature))
        reply = self.tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        sources = [{"title": m["title"], "heading": m["heading"], "url": m["url"]} for _, m in chunks]
        return reply, sources

    def answer_stream(self, question, history=None, k=8, max_new_tokens=400,
                      temperature=DEFAULT_TEMPERATURE, system_prompt=DEFAULT_PROMPT):
        """Same as answer(), but yields ("sources", [...]) once up front, then
        ("token", text) repeatedly as the model generates, then ("done", None).
        Lets the web UI show text as it's written instead of waiting the full
        ~20-30s for a complete reply."""
        question = self.standalone_question(question, history)
        chunks = self.retrieve(question, k)
        sources = [{"title": m["title"], "heading": m["heading"], "url": m["url"]} for _, m in chunks]
        yield "sources", sources

        messages = self._build_messages(question, chunks, history or [], system_prompt)
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(self.device)

        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        # model.generate() blocks until the whole reply is done. Running it on
        # a background thread lets this generator read the streamer's partial
        # output as it's produced, instead of only after generation finishes.
        thread = threading.Thread(
            target=self.model.generate,
            kwargs=dict(**inputs, max_new_tokens=max_new_tokens, streamer=streamer, **sampling_kwargs(temperature)),
        )
        thread.start()
        for text in streamer:
            if text:
                yield "token", text
        thread.join()
        yield "done", None
