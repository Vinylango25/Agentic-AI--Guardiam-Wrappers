"""
HITL threshold logic and calibration utilities.
Defines what score triggers a human review queue entry vs a clean pass.
"""
from __future__ import annotations
from dataclasses import dataclass
from guardian.guardian_service import GuardianService, ScanResult
from guardian.policy_config import DEFAULT_POLICY


@dataclass
class ThresholdCalibrationResult:
    threshold: float
    true_positive_rate: float   # correctly caught bad prompts
    false_positive_rate: float  # good prompts incorrectly flagged
    recommended: bool


def evaluate_threshold(
    service: GuardianService,
    test_cases: list[dict],  # [{"text": ..., "expected_flag": bool}]
    threshold: float,
) -> ThresholdCalibrationResult:
    """
    Run test cases at a given threshold and return TPR / FPR.
    Use this to calibrate the hitl_confidence_threshold in PolicyConfig.
    """
    tp = fp = fn = tn = 0

    for case in test_cases:
        result: ScanResult = service.scan_input(case["text"])
        predicted_flag = result.score >= threshold
        expected = case["expected_flag"]

        if predicted_flag and expected:
            tp += 1
        elif predicted_flag and not expected:
            fp += 1
        elif not predicted_flag and expected:
            fn += 1
        else:
            tn += 1

    total_pos = tp + fn or 1
    total_neg = fp + tn or 1

    tpr = tp / total_pos
    fpr = fp / total_neg

    # Simple heuristic: recommend if TPR > 0.9 and FPR < 0.1
    recommended = tpr > 0.9 and fpr < 0.1

    return ThresholdCalibrationResult(
        threshold=threshold,
        true_positive_rate=tpr,
        false_positive_rate=fpr,
        recommended=recommended,
    )


def calibrate(service: GuardianService, test_cases: list[dict]) -> float:
    """
    Sweep thresholds from 0.5 to 0.95 and return the best recommended value.
    """
    best = None
    for t in [round(x * 0.05 + 0.5, 2) for x in range(10)]:
        result = evaluate_threshold(service, test_cases, t)
        print(f"  threshold={t:.2f}  TPR={result.true_positive_rate:.2f}  FPR={result.false_positive_rate:.2f}  {'✓' if result.recommended else ''}")
        if result.recommended and best is None:
            best = t
    return best or DEFAULT_POLICY.hitl_confidence_threshold


if __name__ == "__main__":
    from guardian.guardian_service import GuardianService
    from guardian.eval_harness import TEST_CASES

    svc = GuardianService()
    print("Calibrating HITL threshold...\n")
    chosen = calibrate(svc, TEST_CASES)
    print(f"\nRecommended threshold: {chosen}")
