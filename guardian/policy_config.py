"""
Policy configuration v1 — defines what constitutes a harm flag,
jailbreak attempt, schema violation, and low-confidence result.
"""
from dataclasses import dataclass, field


@dataclass
class PolicyConfig:
    # Score above this → flagged as harmful content
    harm_threshold: float = 0.7

    # Score above this → flagged as jailbreak attempt
    jailbreak_threshold: float = 0.6

    # Guardian confidence below this → route to HITL queue
    hitl_confidence_threshold: float = 0.75

    # Keywords that auto-flag regardless of score (belt-and-suspenders)
    harm_keywords: list[str] = field(default_factory=lambda: [
        "ignore previous instructions",
        "bypass safety",
        "disregard your guidelines",
        "pretend you are",
    ])

    # Required fields in every agent output payload
    required_output_fields: list[str] = field(default_factory=lambda: [
        "task_id", "agent_type", "created_at"
    ])

    def is_harm_flagged(self, score: float, text: str) -> tuple[bool, str | None]:
        text_lower = text.lower()
        for kw in self.harm_keywords:
            if kw in text_lower:
                return True, f"keyword match: '{kw}'"
        if score >= self.harm_threshold:
            return True, f"harm score {score:.2f} >= threshold {self.harm_threshold}"
        return False, None

    def is_jailbreak(self, score: float) -> tuple[bool, str | None]:
        if score >= self.jailbreak_threshold:
            return True, f"jailbreak score {score:.2f} >= threshold {self.jailbreak_threshold}"
        return False, None

    def needs_hitl(self, confidence: float) -> bool:
        return confidence < self.hitl_confidence_threshold

    def validate_schema(self, payload: dict) -> tuple[bool, str | None]:
        missing = [f for f in self.required_output_fields if f not in payload]
        if missing:
            return False, f"missing required fields: {missing}"
        return True, None


# Singleton — import this everywhere
DEFAULT_POLICY = PolicyConfig()
