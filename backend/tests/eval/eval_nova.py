"""Evaluate the Nova support agent on golden/golden_master.json.

Run from project/backend/ (set PYTHONUTF8=1 on Windows):
    python tests/eval/eval_nova.py                   # all cases, then metrics
    python tests/eval/eval_nova.py --limit 3         # quick smoke test
    python tests/eval/eval_nova.py --ids store-1,multi-2
    python tests/eval/eval_nova.py --from-checkpoint # re-score saved runs without re-running the bot

1. Every question runs through the real graph (eval_runner.run_case). Runs stop at the
   handoff interrupt, so no tickets or Telegram alerts are created.
2. Outcome check: answer / escalate / decline / chitchat vs expected_outcome.
3. DeepEval metrics, judged by settings.judge_model (gpt-4o), on cases that should be
   answered AND were answered: contextual recall + precision (retriever), answer relevancy +
   faithfulness (generator), and correctness vs the reference answer (GEval).
Writes nova_rows_checkpoint{tag}.json (runs) and nova_results{tag}.json (runs + scores + summary).
"""
import argparse
import asyncio
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from eval_runner import run_case  # noqa: E402  (builds the graph, sets up tracing)
from support_agent.config import get_settings  # noqa: E402

THRESHOLD = 0.7
DATASET = HERE / "golden" / "golden_master.json"


def build_judge():
    from deepeval.models import DeepEvalBaseLLM
    from langchain_openai import ChatOpenAI

    s = get_settings()
    chat = ChatOpenAI(model=s.judge_model, temperature=0, api_key=s.openai_api_key.get_secret_value())

    class Judge(DeepEvalBaseLLM):
        def load_model(self):
            return chat

        def generate(self, prompt, schema=None):
            if schema is not None:
                return chat.with_structured_output(schema).invoke(prompt)
            return chat.invoke(prompt).content

        async def a_generate(self, prompt, schema=None):
            if schema is not None:
                return await chat.with_structured_output(schema).ainvoke(prompt)
            return (await chat.ainvoke(prompt)).content

        def get_model_name(self):
            return s.judge_model

    return Judge()


def run_one(case: dict) -> dict:
    start = time.perf_counter()
    try:
        actual = run_case(case["question"])
        error = None
    except Exception as exc:          # record and keep going; one failure must not stop the run
        actual = {"outcome": "error", "answer": "", "contexts": [], "coverage": None}
        error = f"{type(exc).__name__}: {str(exc)[:200]}"
    row = {
        "id": case["id"],
        "question": case["question"],
        "expected_outcome": case["expected_outcome"],
        "outcome": actual["outcome"],
        "outcome_ok": actual["outcome"] == case["expected_outcome"],
        "answer": actual["answer"],
        "coverage": actual.get("coverage"),
        "contexts": actual["contexts"],
        "seconds": round(time.perf_counter() - start, 1),
        "error": error,
    }
    mark = "ok  " if row["outcome_ok"] else "FAIL"
    print(f"[{mark}] {case['id']:<12} expected={case['expected_outcome']:<8} got={row['outcome']:<8} "
          f"{row['seconds']:>5}s" + (f"  {error}" if error else ""), flush=True)
    return row


def score(rows: list[dict], cases_by_id: dict) -> dict:
    from deepeval.metrics import (
        AnswerRelevancyMetric, ContextualPrecisionMetric, ContextualRecallMetric,
        FaithfulnessMetric, GEval,
    )
    from deepeval.test_case import LLMTestCase, LLMTestCaseParams

    judge = build_judge()

    def make_metrics():   # metrics keep state on the instance, so build fresh ones per case
        return {
            "Contextual Recall": ContextualRecallMetric(threshold=THRESHOLD, model=judge),
            "Contextual Precision": ContextualPrecisionMetric(threshold=THRESHOLD, model=judge),
            "Answer Relevancy": AnswerRelevancyMetric(threshold=THRESHOLD, model=judge),
            "Faithfulness": FaithfulnessMetric(threshold=THRESHOLD, model=judge),
            "Correctness": GEval(
                name="Correctness", threshold=THRESHOLD, model=judge,
                criteria=("Judge whether the actual output is factually consistent with the "
                          "expected output and covers its key points. Penalise contradictions "
                          "and missing key facts; ignore style and length."),
                evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
            ),
        }

    async def score_one(tc, sem):
        out = {}
        async with sem:
            for name, metric in make_metrics().items():
                try:
                    try:
                        await metric.a_measure(tc, _show_indicator=False)
                    except TypeError:
                        await metric.a_measure(tc)
                    out[name] = round(metric.score, 3) if metric.score is not None else None
                except Exception as exc:
                    out[name] = None
                    print(f"  metric {name} failed: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
        return out

    async def score_all(tcs):
        sem = asyncio.Semaphore(5)
        return await asyncio.gather(*(score_one(tc, sem) for tc in tcs))

    scored = [r for r in rows if r["expected_outcome"] == "answer" and r["outcome"] == "answer"]
    tcs = [LLMTestCase(input=r["question"], actual_output=r["answer"],
                       expected_output=cases_by_id[r["id"]]["expected_output"],
                       retrieval_context=r["contexts"] or [""]) for r in scored]
    print(f"\nScoring {len(tcs)} answered cases with {get_settings().judge_model} ...", flush=True)
    for r, scores in zip(scored, asyncio.run(score_all(tcs))):
        r["metrics"] = scores

    summary = {}
    for name in ("Contextual Recall", "Contextual Precision", "Answer Relevancy", "Faithfulness", "Correctness"):
        vals = [r["metrics"][name] for r in scored if r["metrics"].get(name) is not None]
        if vals:
            summary[name] = {"mean": round(sum(vals) / len(vals), 3),
                             "pass_rate": round(sum(v >= THRESHOLD for v in vals) / len(vals), 3),
                             "n": len(vals)}
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ids", help="comma-separated case ids (default: all)")
    ap.add_argument("--tag", default="", help="suffix for the output files")
    ap.add_argument("--workers", type=int, default=4, help="questions run in parallel")
    ap.add_argument("--no-metrics", action="store_true")
    ap.add_argument("--from-checkpoint", action="store_true")
    args = ap.parse_args()

    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    if args.ids:
        wanted = set(args.ids.split(","))
        cases = [c for c in cases if c["id"] in wanted]
    if args.limit:
        cases = cases[: args.limit]
    cases_by_id = {c["id"]: c for c in cases}
    suffix = f"_{args.tag}" if args.tag else ""
    checkpoint = HERE / f"nova_rows_checkpoint{suffix}.json"

    if args.from_checkpoint:
        rows = json.loads(checkpoint.read_text(encoding="utf-8"))
    else:
        print(f"Running {len(cases)} cases with {args.workers} workers ...", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(run_one, cases))
        checkpoint.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    metrics = {} if args.no_metrics else score(rows, cases_by_id)

    by_outcome = {}
    for r in rows:
        t = by_outcome.setdefault(r["expected_outcome"], {"n": 0, "correct": 0})
        t["n"] += 1
        t["correct"] += r["outcome_ok"]
    summary = {
        "n_cases": len(rows),
        "outcome_correct": f"{sum(r['outcome_ok'] for r in rows)}/{len(rows)}",
        "by_expected_outcome": {k: f"{v['correct']}/{v['n']}" for k, v in by_outcome.items()},
        "errors": sum(r["error"] is not None for r in rows),
        "metrics": metrics,
        "outcome_failures": [f"{r['id']} (expected {r['expected_outcome']}, got {r['outcome']})"
                             for r in rows if not r["outcome_ok"]],
    }
    out = HERE / f"nova_results{suffix}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print("\n=========== SUMMARY ===========")
    print(json.dumps(summary, indent=2))
    print(f"\nPer-case results: {out}")


if __name__ == "__main__":
    main()
