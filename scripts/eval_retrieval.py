"""Measure retrieval quality against a small hand-labeled eval set, instead
of spot-checking individual example queries by eye (which is all we'd done
until now -- useful for catching obvious breakage, useless for telling
whether a change actually helps *on average*).

Metrics (see eval/queries.json for the ground truth -- each question has one
or more acceptable "expected_titles"; a query counts as a hit if ANY of them
appears):

  Recall@K   fraction of queries where an expected title appears somewhere
             in the top K results. The headline "did we find it at all" metric.
  MRR        mean reciprocal rank -- 1/rank of the FIRST expected title found
             (0 if not found within the pool), averaged over all queries.
             Rewards finding the right answer EARLY, not just somewhere in
             the list -- a hit at rank 1 scores 1.0, at rank 10 scores 0.1.

Also runs each question under four configurations (ablation) via retrieve()'s
use_bm25/use_graph/use_bias flags, so we can see what each retrieval channel
is actually contributing, instead of guessing from one-off examples:
  vector-only / +BM25 / +BM25+graph / +BM25+graph+bias (= full pipeline)

    .venv/bin/python scripts/eval_retrieval.py [--eval-set eval/queries_holdout.json]

queries.json is the set the retrieval fixes were tuned against;
queries_holdout.json was written afterwards (labels taken from the graph /
article titles, not from retrieval output) to check those gains generalize.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rag import RagEngine, SUBPAGE_RE, DB_DIR, FTS_DB, GRAPH_DB, EMBED_MODEL, COLLECTION
import chromadb
import sqlite3
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
EVAL_SET = ROOT / "eval" / "queries.json"
K_VALUES = (1, 3, 5, 10)
POOL = 10  # retrieve this many final results per query (metrics computed by slicing)

CONFIGS = {
    "vector-only":        dict(use_bm25=False, use_graph=False, use_bias=False),
    "+BM25":              dict(use_bm25=True,  use_graph=False, use_bias=False),
    "+BM25+graph":        dict(use_bm25=True,  use_graph=True,  use_bias=False),
    "+BM25+graph+bias (full)": dict(use_bm25=True, use_graph=True, use_bias=True),
}


def build_retrieval_only_engine():
    """Skip loading the LLM entirely -- eval only exercises retrieve(),
    and the LLM takes most of RagEngine's startup time."""
    e = RagEngine.__new__(RagEngine)
    e.embed_model = SentenceTransformer(EMBED_MODEL)
    e.collection = chromadb.PersistentClient(path=str(DB_DIR)).get_collection(COLLECTION)
    e.fts = sqlite3.connect(str(FTS_DB))
    e.graph = sqlite3.connect(str(GRAPH_DB))
    return e


def titles_in_rank_order(chunks):
    """retrieve() returns chunks, not articles -- multiple chunks of the same
    article can appear. Dedup by title, keeping first-seen (best-rank) order,
    since that's what "is article X findable, and how early" actually means."""
    seen, titles = set(), []
    for _, meta in chunks:
        # "X (Earth-1610)/Expanded History" is the overflow of article X.
        t = SUBPAGE_RE.sub("", meta["title"])
        if t not in seen:
            seen.add(t)
            titles.append(t)
    return titles


def first_hit_rank(titles, expected):
    for rank, t in enumerate(titles, start=1):
        if t in expected:
            return rank
    return None


def metrics_row(name, ranks):
    n = len(ranks)
    recalls = [sum(1 for r in ranks if r is not None and r <= k) / n for k in K_VALUES]
    mrr = sum((1.0 / r) if r else 0.0 for r in ranks) / n
    return f"{name:<28}" + "".join(f"{r:<8.2f}" for r in recalls) + f"{mrr:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-set", type=Path, default=EVAL_SET)
    args = ap.parse_args()
    engine = build_retrieval_only_engine()
    eval_set = json.loads(args.eval_set.read_text())

    results = {name: [] for name in CONFIGS}  # name -> [rank_or_None, ...]
    print(f"Running {len(eval_set)} queries x {len(CONFIGS)} configs...\n")

    for item in eval_set:
        question, expected = item["question"], set(item["expected_titles"])
        for name, kwargs in CONFIGS.items():
            chunks = engine.retrieve(question, k=POOL, **kwargs)
            titles = titles_in_rank_order(chunks)
            rank = first_hit_rank(titles, expected)
            results[name].append(rank)

    # Per-query detail for the full pipeline, so a regression is traceable
    # back to a specific question, not just a dip in an aggregate number.
    print("--- full pipeline, per-query ---")
    for item, rank in zip(eval_set, results["+BM25+graph+bias (full)"]):
        status = f"rank {rank}" if rank else "MISS"
        print(f"  [{status:>8}] {item['question']}")
    print()

    print("--- aggregate metrics ---")
    header = f"{'config':<28}" + "".join(f"R@{k:<6}" for k in K_VALUES) + "MRR"
    print(header)
    for name, ranks in results.items():
        print(metrics_row(name, ranks))

    categories = sorted({item.get("category") for item in eval_set} - {None})
    if categories:
        print("\n--- full pipeline, by category ---")
        print(header)
        full = results["+BM25+graph+bias (full)"]
        for cat in categories:
            ranks = [r for item, r in zip(eval_set, full) if item.get("category") == cat]
            print(metrics_row(f"{cat} (n={len(ranks)})", ranks))


if __name__ == "__main__":
    main()
