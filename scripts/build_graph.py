"""Build a relationship graph from infobox fields already parsed by extract.py
-- no LLM calls. This is the cheap alternative to full GraphRAG: that approach
runs an LLM over every chunk to extract entities/relationships from prose;
we don't need to, because the Marvel wiki's own infobox already hands us
structured relationships for free (Relatives, Affiliation, KilledBy, ...).
Runs in seconds over the whole corpus, not hours.

Two tables:
  nodes(title, bare_name, universe, type, url)
  edges(source_title, relation, target_name, target_title, note)

target_title is a best-effort RESOLVED match (infobox values are free text
like "Thunderbolts", not "Thunderbolts (Earth-616)" -- we match on the bare
name and prefer a candidate in the SAME universe as the source article, since
a character's relatives/affiliations are almost always in their own reality).
It's NULL when nothing matched -- target_name (the raw text) is always kept
either way, so no information is silently dropped even when resolution fails.

    .venv/bin/python scripts/build_graph.py
"""
import json
import re
import sqlite3
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IN = ROOT / "data" / "articles.jsonl"
DUMP = ROOT / "enmarveldatabase_pages_current.xml"
OUT = ROOT / "data" / "graph.sqlite3"

# Same junk-type filter as chunk.py -- graph nodes should correspond to
# articles that are actually retrievable, no point graphing comic-issue or
# bookkeeping pages that were never embedded.
JUNK_TYPES = {"comic", "volume", "creator", "handbook"}

# infobox key (lowercased) -> relation name. Picked from an actual frequency
# scan of the corpus's infobox fields, keeping the ones that name another
# entity rather than describe an attribute.
RELATION_FIELDS = {
    "relatives": "relative",
    "parents": "parent",
    "siblings": "sibling",
    "children": "child",
    "affiliation": "affiliated_with",
    "currentmembers": "has_member",
    "formermembers": "former_member",
    "leaders": "led_by",
    "enemies": "enemy_of",
    "allies": "ally_of",
    "killedby": "killed_by",
    "casualtyof": "casualty_of",
    "creators": "created_by",
}

TRAILING_PAREN_RE = re.compile(r"^(.*?)\s*\(([^()]*)\)\s*$")
# Infobox fields naming the entity itself, best first -> aliases.kind. Used to
# resolve "Magneto" -> Max Eisenhardt (Earth-616) for relation questions.
ALIAS_FIELDS = {"name": 1, "currentalias": 1, "codenames": 2, "aliases": 3}
LABEL_ONLY_RE = re.compile(r"^[A-Za-z /]+:$")  # e.g. "Formerly:" with no name attached
# "| Parents = ..." up to the next top-level param line or the template's end.
PARAM_RE = re.compile(r"^\|\s*([A-Za-z]+)\s*=(.*?)(?=^\s*\||^\}\})", re.M | re.S)
WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]*))?\]\]")


def load_link_targets(wanted_titles):
    """{source_title: {(field, display_text.lower()): link_target}} from the
    raw dump. extract.py flattens [[Bor Burison (Earth-616)|Bor]] to just
    "Bor", throwing away the exact article the wiki editor linked to; name
    matching on "Bor" then picks whatever article happens to be called that
    (Bor (Earth-14412) -- wrong reality). The link target is ground truth, so
    recover it here instead of guessing."""
    links = {}
    for _, el in ET.iterparse(DUMP):
        if not el.tag.endswith("}page"):
            continue
        title = el.find("{*}title").text
        if title in wanted_titles:
            text = el.find(".//{*}text").text or ""
            page = {}
            for m in PARAM_RE.finditer(text[:200_000]):
                field = m.group(1).lower()
                if field not in RELATION_FIELDS:
                    continue
                for target, display in WIKILINK_RE.findall(m.group(2)):
                    target = target.strip().replace("_", " ")
                    display = re.sub(r"'{2,}", "", display or target).strip()
                    page[(field, display.lower())] = target
            if page:
                links[title] = page
        el.clear()
    return links


def bare_name(title):
    """Strip a trailing "(Earth-616)" / "(Realm)" / "(City)" / etc. tag."""
    m = TRAILING_PAREN_RE.match(title)
    return m.group(1).strip() if m else title


def parse_segment(segment):
    """"Nadia Dornova Blonsky (wife, deceased)" -> ("Nadia Dornova Blonsky", "wife, deceased")
    "Thunderbolts" -> ("Thunderbolts", None)"""
    m = TRAILING_PAREN_RE.match(segment)
    return (m.group(1).strip(), m.group(2).strip()) if m else (segment.strip(), None)


def main():
    OUT.unlink(missing_ok=True)
    con = sqlite3.connect(OUT)
    con.execute("CREATE TABLE nodes (title TEXT PRIMARY KEY, bare_name TEXT, universe TEXT, type TEXT, url TEXT)")
    con.execute("CREATE TABLE aliases (alias TEXT, title TEXT, kind INTEGER)")
    con.execute("""CREATE TABLE edges (
        id INTEGER PRIMARY KEY, source_title TEXT, relation TEXT,
        target_name TEXT, target_title TEXT, note TEXT)""")

    print("pass 1/2: loading nodes + building name index...")
    articles = []  # keep infoboxes in memory for pass 2, avoid re-reading 417MB twice
    name_index = {}  # bare_name.lower() -> [(title, universe), ...]
    with IN.open() as f:
        for line in f:
            d = json.loads(line)
            if d["type"] in JUNK_TYPES:
                continue
            articles.append(d)
            bn = bare_name(d["title"])
            name_index.setdefault(bn.lower(), []).append((d["title"], d["universe"]))

    con.executemany(
        "INSERT INTO nodes VALUES (?, ?, ?, ?, ?)",
        ((d["title"], bare_name(d["title"]), d["universe"], d["type"], d["url"]) for d in articles),
    )
    print(f"  {len(articles)} nodes")

    print("loading exact link targets from the raw dump...")
    titles = {d["title"] for d in articles}
    link_targets = load_link_targets(titles)
    print(f"  link targets for {len(link_targets)} articles")

    def resolve(name, source_universe, source_title=None, field=None):
        linked = link_targets.get(source_title, {}).get((field, name.lower()))
        if linked in titles:
            return linked
        candidates = name_index.get(name.lower())
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0][0]
        # Prefer: same universe as the source > Earth-616 > untagged > first match.
        for title, universe in candidates:
            if universe == source_universe:
                return title
        for title, universe in candidates:
            if universe == "Earth-616":
                return title
        for title, universe in candidates:
            if universe is None:
                return title
        return candidates[0][0]

    print("pass 2/2: extracting edges from infobox fields...")
    edges = []
    for d in articles:
        for line in d["infobox"].split("\n"):
            if ":" not in line:
                continue
            key, _, value = line.partition(":")
            field = key.strip().lower()
            relation = RELATION_FIELDS.get(field)
            if not relation or not value.strip():
                continue
            for segment in value.split(";"):
                segment = segment.strip()
                if not segment or LABEL_ONLY_RE.match(segment):
                    continue
                name, note = parse_segment(segment)
                if not name:
                    continue
                target_title = resolve(name, d["universe"], d["title"], field)
                edges.append((d["title"], relation, name, target_title, note))

    print("aliases...")
    aliases = set()
    for d in articles:
        aliases.add((bare_name(d["title"]).lower(), d["title"], 0))
        for line in d["infobox"].split("\n"):
            key, _, value = line.partition(":")
            kind = ALIAS_FIELDS.get(key.strip().lower())
            if kind is None:
                continue
            for seg in value.split(";"):
                name, _ = parse_segment(seg)
                name = name.strip(" .,\"'")
                if 1 < len(name) <= 60 and name.lower() not in ("inapplicable", "unknown", "unrevealed"):
                    aliases.add((name.lower(), d["title"], kind))
    con.executemany("INSERT INTO aliases VALUES (?, ?, ?)", aliases)
    con.execute("CREATE INDEX idx_aliases ON aliases(alias)")
    print(f"  {len(aliases)} aliases")

    con.executemany(
        "INSERT INTO edges (source_title, relation, target_name, target_title, note) VALUES (?, ?, ?, ?, ?)",
        edges,
    )
    con.execute("CREATE INDEX idx_edges_source ON edges(source_title)")
    con.execute("CREATE INDEX idx_edges_target ON edges(target_title)")
    con.commit()
    con.close()

    resolved = sum(1 for e in edges if e[3] is not None)
    print(f"done: {len(edges)} edges ({resolved} resolved, {len(edges) - resolved} unresolved) -> {OUT}")


if __name__ == "__main__":
    main()
