"""Research graph planning."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List

from .contracts import ResearchTask


@dataclass
class PlanStep:
    step_id: str
    action: str
    description: str
    status: str = "pending"

    def to_dict(self) -> Dict[str, str]:
        return asdict(self)


def build_plan(task: ResearchTask, branching: int = 1) -> List[PlanStep]:
    domain = task.domain.lower()
    branching = max(1, min(int(branching), 4))
    steps = [
        PlanStep("define", "define_problem", "Extract the objective, constraints, and success criteria."),
        PlanStep("retrieve", "retrieve_evidence", "Find local evidence and preserve source locations."),
        PlanStep(
            "hypothesize",
            "generate_hypotheses",
            f"Generate testable {domain} hypotheses across {branching} bounded plan branch(es).",
        ),
        PlanStep("compute", "run_computation", "Run only permitted, reproducible computations."),
        PlanStep("verify", "verify", "Check evidence, computation status, and uncertainty."),
    ]
    if task.risk_level.lower() not in {"low", "minimal"}:
        steps.append(
            PlanStep(
                "review",
                "human_review",
                "Require qualified human approval before high-impact conclusions or actions.",
            )
        )
    steps.append(PlanStep("report", "write_report", "Produce an auditable research report and artifacts."))
    return steps
