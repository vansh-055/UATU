"""RAGAS evaluation of generated answers, judged by Gemini.

Two steps, so the judge can be rerun without regenerating answers:

  1. --generate  (local GPU) answer every question in the eval sets with the
     app's real settings and save each answer WITH the exact chunks the model
     saw, to eval/ragas_inputs.jsonl.
  2. (default)   score the saved answers with RAGAS, Gemini as the judge.
     Results are appended per question to eval/ragas_results.jsonl, so a run
     cut short by rate limits resumes where it stopped.

Metrics (all reference-free -- the eval sets label correct articles, not
reference answers):
  faithfulness      share of the answer's claims supported by the context
  answer_relevancy  does the answer address the question (the judge writes
                    questions the answer would fit; compared with the real
                    one using the local embedding model)
  context_precision (--context-precision) are the chunks that helped ranked
                    near the top. One judge call PER CHUNK, so it's off by
                    default.

Sends questions, answers and wiki text to the Gemini API. Needs
GEMINI_API_KEY in .env.

    .venv/bin/python scripts/eval_ragas.py --generate
    .venv/bin/python scripts/eval_ragas.py [--limit N] [--model gemini-3.8-flash]
"""
import argparse
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)
# scripts/chunk.py shadows the standard library's `chunk` module, which the
# Gemini client needs (via `wave`). Load the real one before scripts/ is on
# the path; Python puts a script's own folder first automatically.
_SCRIPTS = Path(__file__).resolve().parent
sys.path = [p for p in sys.path if Path(p or ".").resolve() != _SCRIPTS]
import wave  # noqa: E402,F401
sys.path.insert(0, str(_SCRIPTS))

ROOT = Path(__file__).resolve().parent.parent
EVAL_SETS = [ROOT / "eval" / "queries.json", ROOT / "eval" / "queries_holdout.json"]
INPUTS = ROOT / "eval" / "ragas_inputs.jsonl"
RESULTS = ROOT / "eval" / "ragas_results.jsonl"


def generate():
    from rag import RagEngine

    engine = RagEngine()
    items = [{**q, "category": q.get("category", p.stem)} for p in EVAL_SETS for q in json.loads(p.read_text())]
    with INPUTS.open("w") as out:
        for i, item in enumerate(items, 1):
            chunks = engine.retrieve(item["question"])
            reply, sources = engine.answer(item["question"], chunks=chunks)
            out.write(json.dumps({
                "question": item["question"], "category": item["category"], "response": reply,
                "contexts": [doc for doc, _ in chunks],
                "sources": [f"{s['title']} / {s['heading']}" for s in sources],
            }, ensure_ascii=False) + "\n")
            out.flush()
            print(f"[{i}/{len(items)}] {item['question']}", flush=True)
    print(f"wrote {INPUTS}")


def build_metrics(model, context_precision):
    from dotenv import load_dotenv
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_google_genai import ChatGoogleGenerativeAI
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithoutReference, ResponseRelevancy

    load_dotenv(ROOT / ".env")
    if not os.environ.get("GEMINI_API_KEY"):
        sys.exit("GEMINI_API_KEY missing from .env")
    chat = ChatGoogleGenerativeAI(
        model=model, google_api_key=os.environ["GEMINI_API_KEY"], temperature=0, max_retries=6,
        transport="rest",  # gRPC was slower here and spews shutdown errors
    )
    # bypass_n: answer relevancy wants 3 samples per call; Gemini 3.x only
    # returns one, so make 3 separate calls instead.
    llm = LangchainLLMWrapper(chat, bypass_n=True)
    # Same local model the app retrieves with: free, and no extra API calls.
    embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2", model_kwargs={"device": "cpu"}))
    metrics = [Faithfulness(llm=llm), ResponseRelevancy(llm=llm, embeddings=embeddings)]
    if context_precision:
        metrics.append(LLMContextPrecisionWithoutReference(llm=llm))
    return metrics


def judge(args):
    from ragas import EvaluationDataset, evaluate
    from ragas.run_config import RunConfig

    if not INPUTS.exists():
        sys.exit(f"{INPUTS} missing -- run with --generate first")
    rows = [json.loads(l) for l in INPUTS.open()]
    done = {json.loads(l)["question"] for l in RESULTS.open()} if RESULTS.exists() else set()
    todo = [r for r in rows if r["question"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(done)} already scored, scoring {len(todo)} with {args.model}", flush=True)

    metrics = build_metrics(args.model, args.context_precision)
    config = RunConfig(max_workers=2, timeout=180, max_retries=6, max_wait=90)
    with RESULTS.open("a") as out:
        for i, r in enumerate(todo, 1):
            t = time.time()
            data = EvaluationDataset.from_list([{
                "user_input": r["question"], "response": r["response"], "retrieved_contexts": r["contexts"]}])
            scores = evaluate(data, metrics=metrics, run_config=config, show_progress=False).to_pandas().iloc[0]
            row = {"question": r["question"], "category": r["category"], "model": args.model}
            for m in ("faithfulness", "answer_relevancy", "llm_context_precision_without_reference"):
                if m in scores and not (isinstance(scores[m], float) and math.isnan(scores[m])):
                    row[m] = float(scores[m])
            if len(row) == 3:  # every metric failed (RAGAS hides the error): leave it for a rerun
                print(f"[{i}/{len(todo)}] FAILED, not saved: {r['question']}", flush=True)
                continue
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            shown = {k: round(v, 2) for k, v in row.items() if isinstance(v, float)}
            print(f"[{i}/{len(todo)}] {time.time() - t:4.0f}s {shown} {r['question']}", flush=True)
    report()


def report():
    rows = [json.loads(l) for l in RESULTS.open()]
    metrics = [m for m in ("faithfulness", "answer_relevancy", "llm_context_precision_without_reference")
               if any(m in r for r in rows)]
    print(f"\n{'group':<22}{'n':>4}" + "".join(f"{m[:22]:>24}" for m in metrics))
    for g in ["ALL"] + sorted({r["category"] for r in rows}):
        sel = [r for r in rows if g == "ALL" or r["category"] == g]
        cells = []
        for m in metrics:
            vals = [r[m] for r in sel if m in r]
            cells.append(f"{sum(vals) / len(vals):.2f} (n={len(vals)})" if vals else "-")
        print(f"{g:<22}{len(sel):>4}" + "".join(f"{c:>24}" for c in cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true", help="answer the eval questions locally (GPU)")
    ap.add_argument("--report", action="store_true", help="only print the table from saved results")
    ap.add_argument("--limit", type=int, default=0, help="score at most N more questions")
    # gemini-2.5-flash is retired for new keys; gemini-3.5-flash took 40-60s a call.
    ap.add_argument("--model", default="gemini-3.8-flash")
    ap.add_argument("--context-precision", action="store_true", help="also score chunk ranking (1 call per chunk)")
    args = ap.parse_args()
    if args.generate:
        generate()
    elif args.report:
        report()
    else:
        judge(args)


if __name__ == "__main__":
    main()
