"""Faithfulness eval via NLI entailment scoring, NOT an LLM judge.

Ragas's Faithfulness metric (eval_generation.py) asks an LLM "does this
answer stick to the context?" -- subjective, non-reproducible (same input
can score differently run to run), and the whole reason that script exists
is to produce a number you can actually trust and compare across changes.

This script computes faithfulness a different way: a small, purpose-built
NLI (Natural Language Inference) classifier, not a generative LLM. Given a
premise (one retrieved chunk) and a hypothesis (one sentence of the
generated answer), it outputs P(entailment) -- a real probability from a
classifier head, not an LLM's opinion. Same input always gives the same
output. This is the same idea behind published factual-consistency metrics
like SummaC/AlignScore/FactCC.

For each answer sentence, we take the MAX entailment probability across all
retrieved chunks (not the concatenation of all of them) -- a claim counts as
grounded if ANY single retrieved chunk supports it, which is the actually
correct definition for RAG (the model read 8 separate chunks, not one fused
document), and avoids truncating a DeBERTa model's ~512 token input limit by
concatenating everything together.

Also reports a cheap zero-model sanity check alongside it: entity-overlap --
what fraction of proper-noun-looking spans in the answer appear verbatim
anywhere in the retrieved context. Crude, but catches blatant invented names
(a fabricated relative, title, or place) that a sentence-level NLI score
might rate "neutral" rather than "contradiction."

Decodes greedily by default (temperature 0): sampled answers differ run to
run, so a score change could be dice rather than the change being tested.
Runs every question under two system prompts -- the Uatu persona and a plain
one -- on the SAME retrieved chunks, to isolate the persona's effect.

    .venv/bin/python scripts/eval_grounding.py [--limit N] [--prompts persona plain]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import torch
from sentence_transformers import CrossEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rag import PERSONA, PLAIN_PROMPT, RagEngine

ROOT = Path(__file__).resolve().parent.parent
EVAL_SET = ROOT / "eval" / "queries.json"
NLI_MODEL = "cross-encoder/nli-deberta-v3-base"
PROMPTS = {"persona": PERSONA, "plain": PLAIN_PROMPT}
ENTAILMENT_IDX = 1  # this model's id2label: {0: contradiction, 1: entailment, 2: neutral}

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
PROPER_NOUN_RE = re.compile(r"\b[A-Z][a-zA-Z'-]+(?:\s+[A-Z][a-zA-Z'-]+)*\b")
# Sentence-starter capitals that aren't real named entities -- without this,
# "The Watcher observed..." counts "The" as an invented proper noun and
# drags the entity-overlap score down for no real reason.
STOPWORDS = {"I", "The", "A", "An", "He", "She", "It", "They", "Uatu", "Watcher"}


def split_sentences(text):
    return [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if len(s.strip()) > 15]


def entity_overlap(answer, context_text):
    spans = {m.group() for m in PROPER_NOUN_RE.finditer(answer)} - STOPWORDS
    if not spans:
        return None  # nothing to check -- don't count as perfect OR failing
    found = sum(1 for s in spans if s in context_text)
    return found / len(spans)


def score_answer(nli, question, reply, chunks, embed_model):
    """-> dict of faithfulness / entity_overlap / relevancy, plus per-sentence detail."""
    context_text = "\n".join(chunks)
    sentences = split_sentences(reply)
    faithfulness, detail = None, []
    if sentences and chunks:
        pairs = [(chunk, sent) for sent in sentences for chunk in chunks]
        logits = nli.predict(pairs, convert_to_numpy=True)
        probs = torch.softmax(torch.tensor(logits), dim=1)[:, ENTAILMENT_IDX]
        per_sentence_max = probs.view(len(sentences), len(chunks)).max(dim=1).values
        faithfulness = per_sentence_max.mean().item()
        detail = [(round(sc, 3), sent) for sent, sc in zip(sentences, per_sentence_max.tolist())]
    # Relevancy is a DIFFERENT axis from faithfulness -- "is this answer
    # on-topic for the question," not "is it supported by context." Cosine
    # similarity can't tell support from contradiction, but on-topic-ness is
    # exactly what it's good at.
    q_emb, a_emb = embed_model.encode([question, reply], normalize_embeddings=True)
    return {
        "faithfulness": faithfulness,
        "entity_overlap": entity_overlap(reply, context_text),
        "relevancy": float(q_emb @ a_emb),
        "sentences": detail,
    }


def mean(xs):
    xs = [x for x in xs if x is not None]
    return (sum(xs) / len(xs), len(xs)) if xs else (float("nan"), 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-set", type=Path, nargs="+",
                    default=[ROOT / "eval" / "queries.json", ROOT / "eval" / "queries_holdout.json"])
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions (0 = all)")
    ap.add_argument("--prompts", nargs="+", choices=list(PROMPTS), default=list(PROMPTS),
                    help="system prompts to compare (persona = Uatu, plain = no storytelling)")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0 = greedy, deterministic (default); the web app samples at 0.7")
    ap.add_argument("--out", type=Path, default=ROOT / "eval" / "grounding_results.jsonl")
    args = ap.parse_args()

    eval_set = []
    for path in args.eval_set:
        for item in json.loads(path.read_text()):
            eval_set.append({**item, "category": item.get("category", path.stem)})
    if args.limit:
        eval_set = eval_set[: args.limit]

    print("loading RagEngine (embedding model + LLM)...")
    engine = RagEngine()
    print(f"loading NLI judge ({NLI_MODEL})...")
    # CPU, not "cuda" (the default when available) -- Qwen already fills
    # nearly all of a 4GB card in bf16, leaving no room for a second model.
    # This one is tiny and classification-only (one forward pass per pair,
    # no autoregressive generation), so CPU is plenty fast for it.
    nli = CrossEncoder(NLI_MODEL, device="cpu")

    rows = []
    with args.out.open("w") as out:
        for i, item in enumerate(eval_set, 1):
            question = item["question"]
            # Retrieve ONCE and give every prompt the same chunks, so any
            # score difference is the prompt's doing, not retrieval's.
            retrieved = engine.retrieve(question, k=8)
            chunks = [doc for doc, _ in retrieved]
            print(f"\n[{i}/{len(eval_set)}] Q: {question}")
            for name in args.prompts:
                reply, _ = engine.answer(question, max_new_tokens=300, temperature=args.temperature,
                                         system_prompt=PROMPTS[name], chunks=retrieved)
                scores = score_answer(nli, question, reply, chunks, engine.embed_model)
                row = {"question": question, "category": item["category"], "prompt": name,
                       "reply": reply, "sources": [m["title"] for _, m in retrieved], **scores}
                rows.append(row)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                weak = sum(1 for sc, _ in scores["sentences"] if sc <= 0.5)
                f = scores["faithfulness"]
                print(f"  {name:8} faith={f if f is None else round(f, 3)} "
                      f"weak_sentences={weak}/{len(scores['sentences'])} "
                      f"overlap={scores['entity_overlap']} relevancy={scores['relevancy']:.3f}")

    print(f"\nper-answer detail -> {args.out}")
    print("\n--- aggregate (mean, n) ---")
    print(f"{'prompt':<10}{'group':<22}{'faithfulness':<16}{'entity overlap':<16}{'relevancy':<12}")
    for name in args.prompts:
        groups = ["ALL"] + sorted({r["category"] for r in rows})
        for g in groups:
            sel = [r for r in rows if r["prompt"] == name and (g == "ALL" or r["category"] == g)]
            cells = []
            for key in ("faithfulness", "entity_overlap", "relevancy"):
                m, n = mean([r[key] for r in sel])
                cells.append(f"{m:.3f} (n={n})")
            print(f"{name:<10}{g:<22}" + "".join(f"{c:<16}" for c in cells))


if __name__ == "__main__":
    main()
