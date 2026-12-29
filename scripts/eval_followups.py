"""Do follow-up questions find the right article once rewritten with the chat?

Each case in eval/followups.json is a short scripted conversation plus a
follow-up. Retrieval runs twice: on the raw follow-up (what happens without
the rewrite) and on RagEngine.standalone_question(). "standalone" cases
already make sense alone and must come through unchanged. Needs the LLM.

    .venv/bin/python scripts/eval_followups.py [--split dev|held]
"""
import argparse
import json
import time

from eval_retrieval import first_hit_rank, titles_in_rank_order
from rag import ROOT, RagEngine


def summary(name, ranks):
    n = len(ranks)
    top = lambda k: sum(1 for r in ranks if r and r <= k)
    mrr = sum(1 / r for r in ranks if r) / n
    print(f"  {name:<10} first {top(1)}/{n}   top3 {top(3)}/{n}   found {top(99)}/{n}   MRR {mrr:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "held"])
    args = ap.parse_args()
    cases = json.loads((ROOT / "eval" / "followups.json").read_text())
    engine = RagEngine()

    for split in [args.split] if args.split else ["dev", "held"]:
        print(f"\n== {split}", flush=True)
        raw_ranks, new_ranks = [], []
        for c in (c for c in cases if c["split"] == split):
            history = [m for q, a in c["history"] for m in
                       ({"role": "user", "content": q}, {"role": "assistant", "content": a})]
            t = time.time()
            rewritten = engine.standalone_question(c["question"], history)
            took = time.time() - t
            rank = lambda q: first_hit_rank(titles_in_rank_order(engine.retrieve(q)), set(c["expected_titles"]))
            raw = rank(c["question"])
            new = rank(rewritten) if rewritten != c["question"] else raw
            raw_ranks.append(raw)
            new_ranks.append(new)
            flag = "  <-- should be unchanged" if c["kind"] == "standalone" and rewritten != c["question"] else ""
            print(f"  {str(raw):>4} -> {str(new):<4} [{c['kind']}] {c['question']!r} => {rewritten!r} ({took:.1f}s){flag}", flush=True)
        summary("raw", raw_ranks)
        summary("rewritten", new_ranks)


if __name__ == "__main__":
    main()
