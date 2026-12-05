"""Stable data contracts for research tasks and reproducible outputs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from typing import Any, Dict, List, Optional, Tuple
import uuid


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


@dataclass
class ResearchTask:
    objective: str
    domain: str = "general"
    constraints: Tuple[str, ...] = ()
    evidence_scope: str = "local"
    compute_budget: str = "small"
    risk_level: str = "low"
    task_id: str = field(default_factory=lambda: new_id("task"))
    created_at: str = field(default_factory=utc_now)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["constraints"] = list(self.constraints)
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ResearchTask":
        values = dict(data)
        values["constraints"] = tuple(values.get("constraints", ()))
        return cls(**values)


@dataclass
class Evidence:
    source: str
    excerpt: str
    score: float = 0.0
    evidence_id: str = field(default_factory=lambda: new_id("evidence"))
    locator: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Hypothesis:
    statement: str
    rationale: str
    confidence: float = 0.0
    tests: List[str] = field(default_factory=list)
    hypothesis_id: str = field(default_factory=lambda: new_id("hyp"))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Computation:
    name: str
    expression: str
    output: Any
    status: str
    tool: str
    duration_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    computation_id: str = field(default_factory=lambda: new_id("calc"))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Uncertainty:
    statement: str
    level: str = "medium"
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Artifact:
    kind: str
    name: str
    content: str = ""
    path: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    artifact_id: str = field(default_factory=lambda: new_id("artifact"))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ResearchReport:
    task: ResearchTask
    answer: str
    evidence: List[Evidence] = field(default_factory=list)
    hypotheses: List[Hypothesis] = field(default_factory=list)
    computations: List[Computation] = field(default_factory=list)
    uncertainty: List[Uncertainty] = field(default_factory=list)
    unresolved_questions: List[str] = field(default_factory=list)
    reproducibility_artifacts: List[Artifact] = field(default_factory=list)
    review_status: str = "pending"
    verification: Dict[str, Any] = field(default_factory=dict)
    plan: List[Dict[str, Any]] = field(default_factory=list)
    graph_id: Optional[str] = None
    run_id: str = field(default_factory=lambda: new_id("run"))
    created_at: str = field(default_factory=utc_now)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task": self.task.to_dict(),
            "answer": self.answer,
            "evidence": [item.to_dict() for item in self.evidence],
            "hypotheses": [item.to_dict() for item in self.hypotheses],
            "computations": [item.to_dict() for item in self.computations],
            "uncertainty": [item.to_dict() for item in self.uncertainty],
            "unresolved_questions": list(self.unresolved_questions),
            "reproducibility_artifacts": [
                item.to_dict() for item in self.reproducibility_artifacts
            ],
            "review_status": self.review_status,
            "verification": self.verification,
            "plan": list(self.plan),
            "graph_id": self.graph_id,
            "run_id": self.run_id,
            "created_at": self.created_at,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=True, sort_keys=True)
