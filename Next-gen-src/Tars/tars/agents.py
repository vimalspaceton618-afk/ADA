"""Role-based research reasoning around a replaceable model adapter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from .contracts import Evidence, Hypothesis, ResearchTask
from .models import ModelAdapter, ModelResponse


@dataclass
class AgentReview:
    role: str
    findings: List[str]
    severity: str = "info"

    def to_dict(self) -> Dict[str, Any]:
        return {"role": self.role, "findings": self.findings, "severity": self.severity}


class RoleBasedResearchCoordinator:
    """Proposal, criticism, and synthesis without hiding the evidence trail."""

    name = "tars-role-coordinator"

    def __init__(self, proposer: ModelAdapter, critic_passes: int = 1) -> None:
        self.proposer = proposer
        self.critic_passes = max(1, min(int(critic_passes), 3))

    def generate(
        self,
        task: ResearchTask,
        evidence: List[Evidence],
        plan: List[Dict[str, Any]],
    ) -> ModelResponse:
        proposal = self.proposer.generate(task, evidence, plan)
        reviews = [
            self._critic_review(task, evidence, proposal.hypotheses, pass_index=index)
            for index in range(self.critic_passes)
        ]
        review = AgentReview(
            role="critic",
            findings=list(dict.fromkeys(
                finding for item in reviews for finding in item.findings
            )),
            severity="warning" if any(item.severity == "warning" for item in reviews) else "info",
        )
        synthesis = self._synthesize(proposal.answer, review)
        metadata = {
            **proposal.metadata,
            "coordinator": self.name,
            "agent_roles": ["proposer", "critic", "synthesizer"],
            "critic_passes": self.critic_passes,
            "critic_review": review.to_dict(),
        }
        unresolved = list(proposal.unresolved_questions)
        unresolved.extend(review.findings)
        return ModelResponse(
            answer=synthesis,
            hypotheses=proposal.hypotheses,
            unresolved_questions=list(dict.fromkeys(unresolved)),
            model_name=f"{self.name}/{proposal.model_name}",
            metadata=metadata,
        )

    @staticmethod
    def _critic_review(
        task: ResearchTask,
        evidence: List[Evidence],
        hypotheses: List[Hypothesis],
        pass_index: int = 0,
    ) -> AgentReview:
        findings = []
        if not evidence:
            findings.append("No source-backed evidence is available for this run.")
        if not hypotheses:
            findings.append("No testable hypothesis was generated.")
        if task.risk_level.lower() not in {"low", "minimal"}:
            findings.append("Human review is mandatory because the task risk is elevated.")
        if not findings:
            findings.append(
                "Evidence and hypotheses are present; independent validation is still required."
                if pass_index == 0
                else f"Critic pass {pass_index + 1} repeated the validation gate; no new contradiction was found."
            )
        return AgentReview(role="critic", findings=findings, severity="warning" if not evidence else "info")

    @staticmethod
    def _synthesize(answer: str, review: AgentReview) -> str:
        findings = " ".join(review.findings)
        return f"{answer} Critic gate: {findings}"
