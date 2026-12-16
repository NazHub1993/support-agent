"""RAG-only eval on the Chesterton book collection.

Reuses the real workflow nodes + routing but starts at rewrite_query (skips the
Nova-specific intent classifier). The graph stops at the collect_phone interrupt,
so no tickets or Telegram messages are ever created.

Usage (from support-agent/):
    python tests/eval/book/eval_book.py [--limit N] [--no-metrics]
"""
import argparse
import json
import os
import re
import sys
import uuid
from pathlib import Path

def _opt(name: str, default: str) -> str:  # read before support_agent.config is imported
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


CHUNKER = _opt("--chunker", "recursive")  # which ingested collection to evaluate
TAG = _opt("--tag", "")                   # suffix for the output files
os.environ["PINECONE_NAMESPACE"] = f"history_book_chesterton_{CHUNKER}"

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from langgraph.checkpoint.memory import MemorySaver  # noqa: E402
from langgraph.graph import END, START, StateGraph  # noqa: E402

from support_agent.config import get_settings  # noqa: E402
from support_agent.workflow.nodes import (  # noqa: E402
    collect_phone, generation_node, grader, retriever, rewrite_query,
)
from support_agent.workflow.routing import route_after_generate, route_after_grading  # noqa: E402
from support_agent.workflow.state import AgentState  # noqa: E402

HERE = Path(__file__).parent
DATASET = HERE / "book_golden.json"
THRESHOLD = 0.7


def build_book_graph():
    g = StateGraph(AgentState)
    g.add_node("rewrite_query", rewrite_query)
    g.add_node("retriever", retriever)
    g.add_node("grader", grader)
    g.add_node("generate", generation_node)
    g.add_node("collect_phone", collect_phone)  # interrupts; never reaches escalate
    g.add_edge(START, "rewrite_query")
    g.add_edge("rewrite_query", "retriever")
    g.add_edge("retriever", "grader")
    g.add_conditional_edges(
        "grader", route_after_grading,
        {"generate": "generate", "rewrite_query": "rewrite_query", "collect_phone": "collect_phone"})
    g.add_conditional_edges(
        "generate", route_after_generate,
        {"end": END, "rewrite_query": "rewrite_query", "collect_phone": "collect_phone"})
    g.add_edge("collect_phone", END)
    return g.compile(checkpointer=MemorySaver())


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def quote_hit(quote: str, chunks: list[dict]) -> bool:
    q = norm(quote)
    qwords = q.split()
    for c in chunks:
        t = norm(c["text"])
        if q in t:
            return True
        if qwords:  # tolerate OCR / chunk-boundary splits
            tw = set(t.split())
            if sum(w in tw for w in qwords) / len(qwords) >= 0.85:
                return True
    return False


def evidence_of(case: dict) -> list[str]:
    if "evidence_quote" in case:
        return [case["evidence_quote"]]
    return [e["quote"] for e in case.get("evidence_quotes", [])]


def run_case(app, question: str) -> dict:
    cfg = {"configurable": {"thread_id": f"book-eval-{uuid.uuid4()}"}, "tags": ["book-eval"]}
    result = app.invoke({"question": question, "chat_history": [], "retry_count": 0}, cfg)
    outcome = "escalate" if "__interrupt__" in result else "answer"
    return {
        "outcome": outcome,
        "answer": result.get("answer", ""),
        "coverage": result.get("coverage"),
        "retries": result.get("retry_count", 0),
        "retrieved": [c["text"] for c in result.get("retrieved_chunks") or []],
        "relevant": [c["text"] for c in result.get("relevant_chunks") or []],
    }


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no-metrics", action="store_true")
    ap.add_argument("--chunker", default="recursive", help="recursive | semantic collection")
    ap.add_argument("--tag", default="", help="suffix for output files")
    ap.add_argument("--ids", help="comma-separated case ids to run (default: all)")
    ap.add_argument("--from-checkpoint", action="store_true",
                    help="skip the case runs and score the saved book_rows_checkpoint.json")
    args = ap.parse_args()

    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    if args.ids:
        wanted = set(args.ids.split(","))
        cases = [c for c in cases if c["id"] in wanted]
    if args.limit:
        cases = cases[: args.limit]
    app = build_book_graph()

    suffix = f"_{TAG}" if TAG else ""
    ckpt = HERE / f"book_rows_checkpoint{suffix}.json"
    rows = json.loads(ckpt.read_text(encoding="utf-8")) if args.from_checkpoint else []
    for c in ([] if args.from_checkpoint else cases):
        r = run_case(app, c["question"])
        ev = evidence_of(c)
        row = {
            "id": c["id"], "type": c["type"], "question": c["question"],
            "expected_outcome": c["expected_outcome"], **r,
            "outcome_ok": r["outcome"] == c["expected_outcome"],
        }
        if ev:
            row["evidence_hits_retrieved"] = sum(quote_hit(q, [{"text": t} for t in r["retrieved"]]) for q in ev)
            row["evidence_hits_relevant"] = sum(quote_hit(q, [{"text": t} for t in r["relevant"]]) for q in ev)
            row["evidence_total"] = len(ev)
        rows.append(row)
        print(f"[{c['id']:7}] {c['type']:15} exp={c['expected_outcome']:8} got={r['outcome']:8} "
              f"cov={r['coverage']} retries={r['retries']} "
              f"hit(ret/graded)={row.get('evidence_hits_retrieved')}/{row.get('evidence_hits_relevant')} of {row.get('evidence_total')}",
              flush=True)

    # checkpoint: case runs are the slow part, never lose them to a scoring crash
    ckpt.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- DeepEval metrics on cases that should be answered AND were answered ----
    metric_scores = {}
    if not args.no_metrics:
        import asyncio
        from deepeval.metrics import (
            AnswerRelevancyMetric, ContextualPrecisionMetric, ContextualRecallMetric,
            FaithfulnessMetric, GEval,
        )
        from deepeval.test_case import LLMTestCase, LLMTestCaseParams

        judge = build_judge()

        def make_metrics():  # metrics keep state on the instance, so build fresh ones per case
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
                for name, m in make_metrics().items():
                    try:
                        try:
                            await m.a_measure(tc, _show_indicator=False)
                        except TypeError:
                            await m.a_measure(tc)
                        out[name] = round(m.score, 3) if m.score is not None else None
                    except Exception as e:  # keep going; record the failure
                        out[name] = None
                        print(f"  metric {name} failed: {type(e).__name__}: {str(e)[:120]}", flush=True)
            return out

        async def score_all(tcs):
            sem = asyncio.Semaphore(5)
            return await asyncio.gather(*(score_one(tc, sem) for tc in tcs))

        by_id = {c["id"]: c for c in cases}
        scored = [r for r in rows if r["expected_outcome"] == "answer" and r["outcome"] == "answer"]
        tcs = [LLMTestCase(input=r["question"], actual_output=r["answer"],
                           expected_output=by_id[r["id"]]["reference_answer"],
                           retrieval_context=r["relevant"] or [""]) for r in scored]
        if tcs:
            for r, scores in zip(scored, asyncio.run(score_all(tcs))):
                r["metrics"] = scores
            for name in {n for r in scored for n in r["metrics"]}:
                vals = [r["metrics"][name] for r in scored if r["metrics"].get(name) is not None]
                metric_scores[name] = {"mean": round(sum(vals) / len(vals), 3),
                                       "pass_rate": round(sum(v >= THRESHOLD for v in vals) / len(vals), 3),
                                       "n": len(vals)}

    # ---- summary ----
    ans = [r for r in rows if r["expected_outcome"] == "answer"]
    una = [r for r in rows if r["expected_outcome"] != "answer"]
    ev_rows = [r for r in rows if r.get("evidence_total")]
    summary = {
        "n_cases": len(rows),
        "answerable_answered": f"{sum(r['outcome'] == 'answer' for r in ans)}/{len(ans)}",
        "unanswerable_escalated": f"{sum(r['outcome'] == 'escalate' for r in una)}/{len(una)}",
        "retrieval_evidence_hit_rate": round(
            sum(r['evidence_hits_retrieved'] for r in ev_rows) / max(1, sum(r['evidence_total'] for r in ev_rows)), 3),
        "post_grader_evidence_hit_rate": round(
            sum(r['evidence_hits_relevant'] for r in ev_rows) / max(1, sum(r['evidence_total'] for r in ev_rows)), 3),
        "metrics": metric_scores,
    }
    by_type = {}
    for r in rows:
        t = by_type.setdefault(r["type"], {"n": 0, "outcome_ok": 0})
        t["n"] += 1
        t["outcome_ok"] += r["outcome_ok"]
    summary["by_type_outcome"] = by_type

    out = HERE / f"book_results{suffix}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=========== SUMMARY ===========")
    print(json.dumps(summary, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
