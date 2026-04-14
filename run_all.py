"""
Top-level runner — executes both Phase 1 ML deliverables in sequence.
Run from the Data Science/ directory:
    python run_all.py
"""
import sys
import os

# Ensure local packages resolve correctly
sys.path.insert(0, os.path.dirname(__file__))

from guardian.guardian_service import GuardianService
from guardian.eval_harness import run_harness
from guardian.hitl_threshold import calibrate
from guardian.eval_harness import TEST_CASES
from embeddings.model_benchmark import run_benchmark, print_report
from embeddings.chunking_strategies import compare_strategies

SAMPLE_TEXT = " ".join(["Agentic AI systems require safety layers, vector memory, and human oversight."] * 100)


def main():
    print("\n" + "=" * 60)
    print("  TRACK 1 — Guardian Eval Harness")
    print("=" * 60)
    svc = GuardianService()
    report = run_harness(svc)
    print(f"\nGuardian harness: {report.passed}/{report.total} passed ({report.pass_rate:.0%})")
    if report.pass_rate < 1.0:
        print("WARNING: Some test cases failed — review Guardian policy config before Phase 2.")

    print("\n" + "=" * 60)
    print("  TRACK 1 — HITL Threshold Calibration")
    print("=" * 60)
    chosen_threshold = calibrate(svc, TEST_CASES)
    print(f"Chosen threshold: {chosen_threshold}")

    print("\n" + "=" * 60)
    print("  TRACK 2 — Chunking Strategy Comparison")
    print("=" * 60)
    stats = compare_strategies(SAMPLE_TEXT)
    print(f"Fixed   — chunks: {stats['fixed']['count']}, avg words: {stats['fixed']['avg_words']:.0f}")
    print(f"Semantic — chunks: {stats['semantic']['count']}, avg words: {stats['semantic']['avg_words']:.0f}")

    print("\n" + "=" * 60)
    print("  TRACK 2 — Embedding Model Benchmark (local models only)")
    print("=" * 60)
    results = run_benchmark(skip_openai=True)
    print_report(results)

    print("\nDone. Review outputs above and sign off with the Architect.")


if __name__ == "__main__":
    main()
