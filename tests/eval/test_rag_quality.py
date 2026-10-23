
import json
from pathlib import Path

from deepeval import evaluate
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)
from deepeval.test_case import LLMTestCase

from eval_runner import run_case


DATASET_PATH = Path(__file__).parent / "golden" / "golden_master.json"

# Use your existing judge model configuration if you have one.
THRESHOLD = 0.7


def main():
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        golden_cases = json.load(f)

    metrics = [
        ContextualRecallMetric(threshold=THRESHOLD),
        ContextualPrecisionMetric(threshold=THRESHOLD),
        
        AnswerRelevancyMetric(threshold=THRESHOLD),
        FaithfulnessMetric(threshold=THRESHOLD),
    ]

    test_cases = []
    metric_cases = []

    passed = 0
    failed = 0

    for golden in golden_cases:
        case_id = golden["id"]
        question = golden["question"]
        expected_outcome = golden["expected_outcome"]

        actual = run_case(question)

        actual_outcome = actual["outcome"]
        outcome_ok = actual_outcome == expected_outcome

        print(f"\n[{case_id}] {question}")
        print(f"Expected outcome: {expected_outcome}")
        print(f"Actual outcome:   {actual_outcome}")

        if not outcome_ok:
            print("Outcome check: FAIL")
            failed += 1
        else:
            print("Outcome check: PASS")
            passed += 1

        # Escalation and other non-answer cases don't need
        # answer-quality metrics.
        if expected_outcome != "answer":
            continue

        expected_output = golden.get("expected_output")
        if not expected_output:
            print("WARNING: Missing expected_output; skipping metrics.")
            continue

        test_case = LLMTestCase(
            input=question,
            actual_output=actual["answer"],
            expected_output=expected_output,
            retrieval_context=actual["contexts"],
        )

        test_cases.append(test_case)
        metric_cases.append((case_id, test_case))

    if test_cases:
        print("\nRunning DeepEval metrics...")
        evaluate(test_cases, metrics)

        # Run again individually only if you need to print
        # a custom per-case score table. The aggregate results
        # are already reported by evaluate().

    print("\n========== OUTCOME SUMMARY ==========")
    print(f"Total golden cases: {len(golden_cases)}")
    print(f"Outcome passed:    {passed}")
    print(f"Outcome failed:    {failed}")
    print(f"Answer cases scored: {len(test_cases)}")


if __name__ == "__main__":
    main()
