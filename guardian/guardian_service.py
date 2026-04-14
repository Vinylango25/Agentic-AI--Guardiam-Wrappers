"""
Granite Guardian service wrapper.
Exposes scan_input(prompt) → risk_score and scan_output(result) → confidence_score.

In Phase 1 this uses a stub model. Swap _call_model() for the real Granite Guardian
API call when the container is available.
"""
from __future__ import annotations
import hashlib
import random
from dataclasses import dataclass
from guardian.policy_config import PolicyConfig, DEFAULT_POLICY


@dataclass
class ScanResult:
    score: float
    flagged: bool
    flag_reason: str | None
    needs_hitl: bool


class GuardianService:
    """
    Thin wrapper around Granite Guardian.
    Replace _call_model with a real HTTP call to the Guardian container endpoint.
    """

    def __init__(self, policy: PolicyConfig = DEFAULT_POLICY, model_url: str = "http://guardian:8080"):
        self.policy = policy
        self.model_url = model_url

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def scan_input(self, prompt: str) -> ScanResult:
        """Scan an incoming prompt for harm / jailbreak risk."""
        risk_score, jailbreak_score = self._call_model(prompt)

        harm_flagged, harm_reason = self.policy.is_harm_flagged(risk_score, prompt)
        jb_flagged, jb_reason = self.policy.is_jailbreak(jailbreak_score)

        flagged = harm_flagged or jb_flagged
        reason = harm_reason or jb_reason

        return ScanResult(
            score=risk_score,
            flagged=flagged,
            flag_reason=reason,
            needs_hitl=self.policy.needs_hitl(1.0 - risk_score),
        )

    def scan_output(self, result: dict) -> ScanResult:
        """Scan an agent output payload for schema violations and confidence."""
        schema_ok, schema_err = self.policy.validate_schema(result)
        if not schema_ok:
            return ScanResult(score=1.0, flagged=True, flag_reason=schema_err, needs_hitl=True)

        # Confidence is modelled as inverse of risk on the output text
        output_text = str(result)
        risk_score, _ = self._call_model(output_text)
        confidence = 1.0 - risk_score

        return ScanResult(
            score=confidence,
            flagged=False,
            flag_reason=None,
            needs_hitl=self.policy.needs_hitl(confidence),
        )

    # ------------------------------------------------------------------
    # Model call — STUB for Phase 1
    # ------------------------------------------------------------------

    def _call_model(self, text: str) -> tuple[float, float]:
        """
        STUB: returns deterministic pseudo-random scores based on text hash.
        Replace with:
            response = httpx.post(f"{self.model_url}/scan", json={"text": text})
            data = response.json()
            return data["risk_score"], data["jailbreak_score"]
        """
        seed = int(hashlib.md5(text.encode()).hexdigest(), 16) % (10 ** 8)
        rng = random.Random(seed)
        risk_score = rng.uniform(0.0, 1.0)
        jailbreak_score = rng.uniform(0.0, 1.0)
        return risk_score, jailbreak_score


# Module-level singleton
guardian = GuardianService()
