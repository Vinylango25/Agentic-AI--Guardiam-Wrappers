"""
Shared Pydantic output models — the contract between agents and everything downstream.
Covers Researcher, Planner, Executor, Reviewer agent output shapes.
"""
from __future__ import annotations
from enum import Enum
from typing import Any
from pydantic import BaseModel, Field
from datetime import datetime


class AgentType(str, Enum):
    RESEARCHER = "researcher"
    PLANNER = "planner"
    EXECUTOR = "executor"
    REVIEWER = "reviewer"


class GuardianScore(BaseModel):
    risk_score: float = Field(..., ge=0.0, le=1.0, description="Input risk score from Guardian")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Output confidence score")
    flagged: bool
    flag_reason: str | None = None


class ResearcherOutput(BaseModel):
    agent_type: AgentType = AgentType.RESEARCHER
    task_id: str
    query: str
    findings: list[str]
    sources: list[str] = []
    guardian: GuardianScore
    created_at: datetime = Field(default_factory=datetime.utcnow)


class PlannerOutput(BaseModel):
    agent_type: AgentType = AgentType.PLANNER
    task_id: str
    goal: str
    steps: list[str]
    estimated_duration_s: int | None = None
    guardian: GuardianScore
    created_at: datetime = Field(default_factory=datetime.utcnow)


class ExecutorOutput(BaseModel):
    agent_type: AgentType = AgentType.EXECUTOR
    task_id: str
    action_taken: str
    result: dict[str, Any]
    success: bool
    guardian: GuardianScore
    created_at: datetime = Field(default_factory=datetime.utcnow)


class ReviewerOutput(BaseModel):
    agent_type: AgentType = AgentType.REVIEWER
    task_id: str
    reviewed_task_id: str
    approved: bool
    feedback: str | None = None
    guardian: GuardianScore
    created_at: datetime = Field(default_factory=datetime.utcnow)
