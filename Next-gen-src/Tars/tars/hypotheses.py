"""Auditable hypothesis generation, ranking, and evolution protocol."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import re
from typing import Any, Dict, Iterable, List, Sequence

from .tools import Tool, ToolResult


@dataclass
class HypothesisScore:
    statement: str
    score: float
    fit_score: float
    generalization_score: float
    simplicity_score: float
    novelty_score: float
    evidence_support: float
    uncertainty: str
    recommended_tests: List[str] = field(default_factory=list)
    parents: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class HypothesisEvolutionProtocol:
    """Rank candidate explanations without silently turning them into facts."""

    version = "hep-0.1"

    def rank(
        self,
        candidates: Sequence[Dict[str, Any]],
        evidence_text: str = "",
        prior_statements: Iterable[str] = (),
        limit: int = 10,
    ) -> List[HypothesisScore]:
        if len(candidates) > 1000:
            raise ValueError("at most 1000 hypotheses can be ranked in one tournament")
        prior = list(prior_statements)
        evidence_tokens = _tokens(evidence_text)
        ranked = []
        for candidate in candidates:
            statement = str(candidate.get("statement", candidate.get("expression", ""))).strip()
            if not statement:
                continue
            rmse = _finite_float(candidate.get("rmse"), default=float("inf"))
            holdout = _finite_float(candidate.get("holdout_rmse"), default=None)
            metadata = candidate.get("metadata", {})
            if holdout is None and isinstance(metadata, dict):
                holdout = _finite_float(metadata.get("holdout_rmse"), default=None)
            complexity = max(1.0, _finite_float(candidate.get("complexity"), default=3.0))
            fit_score = _error_score(rmse)
            generalization_score = _error_score(holdout) if holdout is not None else 0.25
            simplicity_score = 1.0 / (1.0 + 0.25 * complexity)
            novelty_score = _novelty(statement, prior)
            support = _support(statement, evidence_tokens)
            score = (
                0.35 * fit_score
                + 0.30 * generalization_score
                + 0.15 * simplicity_score
                + 0.10 * novelty_score
                + 0.10 * support
            )
            uncertainty = "low" if holdout is not None and generalization_score >= 0.5 else "high"
            tests = [
                "Re-run on held-out observations with a trusted baseline.",
                "Check dimensional, boundary, and conservation constraints where applicable.",
                "Attempt a counterexample search before calling the hypothesis supported.",
            ]
            if support < 0.2:
                tests.append("Retrieve source-backed evidence because textual support is weak.")
            ranked.append(
                HypothesisScore(
                    statement=statement,
                    score=round(score, 8),
                    fit_score=round(fit_score, 8),
                    generalization_score=round(generalization_score, 8),
                    simplicity_score=round(simplicity_score, 8),
                    novelty_score=round(novelty_score, 8),
                    evidence_support=round(support, 8),
                    uncertainty=uncertainty,
                    recommended_tests=tests,
                    parents=[str(item) for item in candidate.get("parents", [])],
                )
            )
        ranked.sort(key=lambda item: (-item.score, item.uncertainty, item.statement))
        return ranked[: max(1, min(int(limit), 100))]


class HypothesisEvolutionTool(Tool):
    name = "hypothesis_evolution"

    def __init__(self, protocol: HypothesisEvolutionProtocol | None = None) -> None:
        self.protocol = protocol or HypothesisEvolutionProtocol()

    def run(self, arguments: Dict[str, Any]) -> ToolResult:
        try:
            candidates = arguments.get("candidates", [])
            if not isinstance(candidates, list):
                raise ValueError("candidates must be a list")
            ranked = self.protocol.rank(
                candidates,
                evidence_text=str(arguments.get("evidence_text", "")),
                prior_statements=arguments.get("prior_statements", []),
                limit=arguments.get("limit", 10),
            )
            return ToolResult(
                tool=self.name,
                status="ok",
                output={
                    "protocol": self.protocol.version,
                    "ranked_hypotheses": [item.to_dict() for item in ranked],
                    "human_validation_required": True,
                },
                metadata={"ranking": "fit_generalization_simplicity_novelty_evidence"},
            )
        except Exception as exc:
            return ToolResult(
                tool=self.name,
                status="error",
                error=f"{type(exc).__name__}: {exc}",
            )


def _tokens(text: str) -> set[str]:
    return {item for item in re.findall(r"[a-zA-Z0-9_]+", text.lower()) if len(item) > 1}


def _finite_float(value: Any, default: Any) -> Any:
    try:
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _error_score(error: Any) -> float:
    if error is None:
        return 0.0
    return 1.0 / (1.0 + max(0.0, float(error)))


def _novelty(statement: str, prior: Sequence[str]) -> float:
    current = _tokens(statement)
    if not current or not prior:
        return 1.0
    similarities = []
    for item in prior:
        other = _tokens(item)
        union = current.union(other)
        similarities.append(len(current.intersection(other)) / max(1, len(union)))
    return 1.0 - max(similarities)


def _support(statement: str, evidence_tokens: set[str]) -> float:
    if not evidence_tokens:
        return 0.0
    statement_tokens = _tokens(statement)
    return len(statement_tokens.intersection(evidence_tokens)) / max(1, len(statement_tokens))

