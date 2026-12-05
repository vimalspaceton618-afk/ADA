"""Uncertainty-aware next-experiment selection for research workflows."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Dict, Iterable, List, Sequence

from .tools import Tool, ToolResult


@dataclass
class AcquisitionResult:
    candidate_id: str
    acquisition_score: float
    expected_value: float
    uncertainty: float
    novelty: float
    diversity: float
    cost: float
    risk: float
    reason: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ActiveLearningSelector:
    """Greedy batch acquisition with explicit exploration/exploitation tradeoffs."""

    def __init__(self, default_weights: Dict[str, float] | None = None) -> None:
        self.default_weights = dict(default_weights or {})

    def select(
        self,
        candidates: Sequence[Dict[str, Any]],
        budget: int = 3,
        budget_cost: float | None = None,
        weights: Dict[str, float] | None = None,
    ) -> List[AcquisitionResult]:
        if len(candidates) > 10000:
            raise ValueError("at most 10000 candidates are allowed")
        budget = max(1, min(int(budget), 100))
        if budget_cost is not None and float(budget_cost) < 0:
            raise ValueError("budget_cost must be non-negative")
        selected: List[AcquisitionResult] = []
        selected_features: List[List[float]] = []
        spent = 0.0
        remaining = []
        for index, candidate in enumerate(candidates):
            if not isinstance(candidate, dict):
                raise ValueError("each candidate must be an object")
            if candidate.get("validated", False):
                continue
            candidate_id = str(candidate.get("id", candidate.get("name", f"candidate_{index}")))
            feature_values = _features(candidate.get("features", []))
            remaining.append((candidate_id, candidate, feature_values))
        while remaining and len(selected) < budget:
            best = None
            for candidate_id, candidate, features in remaining:
                cost = _score(candidate.get("cost", 1.0))
                if budget_cost is not None and spent + cost > float(budget_cost) + 1e-12:
                    continue
                diversity = _diversity(features, selected_features)
                components = self._components(
                    candidate,
                    diversity,
                    self.default_weights if weights is None else weights,
                )
                result = AcquisitionResult(
                    candidate_id=candidate_id,
                    acquisition_score=round(components["acquisition"], 8),
                    expected_value=round(components["expected_value"], 8),
                    uncertainty=round(components["uncertainty"], 8),
                    novelty=round(components["novelty"], 8),
                    diversity=round(diversity, 8),
                    cost=round(cost, 8),
                    risk=round(components["risk"], 8),
                    reason=_reason(components),
                    metadata={"features": features},
                )
                if best is None or (result.acquisition_score, result.candidate_id) > (
                    best[0].acquisition_score,
                    best[0].candidate_id,
                ):
                    best = (result, candidate, features)
            if best is None:
                break
            result, _, features = best
            selected.append(result)
            selected_features.append(features)
            spent += result.cost
            remaining = [item for item in remaining if item[0] != result.candidate_id]
        return selected

    @staticmethod
    def _components(
        candidate: Dict[str, Any], diversity: float, custom_weights: Dict[str, float]
    ) -> Dict[str, float]:
        expected_value = _normalized(candidate.get("predicted_value", candidate.get("value", 0.0)))
        uncertainty = _normalized(candidate.get("uncertainty", 0.0))
        novelty = _normalized(candidate.get("novelty", 0.0))
        risk = _normalized(candidate.get("risk", 0.0))
        cost = _score(candidate.get("cost", 1.0))
        weights = {
            "expected_value": 0.35,
            "uncertainty": 0.30,
            "novelty": 0.15,
            "diversity": 0.15,
            "cost": 0.03,
            "risk": 0.07,
        }
        for key, value in custom_weights.items():
            if key in weights:
                weights[key] = max(0.0, _score(value))
        acquisition = (
            weights["expected_value"] * expected_value
            + weights["uncertainty"] * uncertainty
            + weights["novelty"] * novelty
            + weights["diversity"] * diversity
            - weights["cost"] * min(1.0, cost)
            - weights["risk"] * risk
        )
        return {
            "acquisition": acquisition,
            "expected_value": expected_value,
            "uncertainty": uncertainty,
            "novelty": novelty,
            "diversity": diversity,
            "risk": risk,
            "cost": cost,
        }


class ActiveLearningTool(Tool):
    name = "active_learning"

    def __init__(self, selector: ActiveLearningSelector | None = None) -> None:
        self.selector = selector or ActiveLearningSelector()

    def run(self, arguments: Dict[str, Any]) -> ToolResult:
        try:
            selected = self.selector.select(
                arguments.get("candidates", []),
                budget=arguments.get("budget", 3),
                budget_cost=arguments.get("budget_cost"),
                weights=arguments.get("weights"),
            )
            return ToolResult(
                tool=self.name,
                status="ok",
                output={
                    "selected": [item.to_dict() for item in selected],
                    "selection_count": len(selected),
                    "human_validation_required": True,
                    "hypothesis_only": True,
                },
                metadata={"method": "greedy_batch_acquisition", "validated_candidates_skipped": True},
            )
        except Exception as exc:
            return ToolResult(tool=self.name, status="error", error=f"{type(exc).__name__}: {exc}")


def _score(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return 0.0
    return result if math.isfinite(result) else 0.0


def _normalized(value: Any) -> float:
    return max(0.0, min(1.0, _score(value)))


def _features(value: Any) -> List[float]:
    if not isinstance(value, (list, tuple)):
        return []
    return [_normalized(item) for item in value[:64]]


def _diversity(features: List[float], selected: Iterable[List[float]]) -> float:
    previous = list(selected)
    if not features or not previous:
        return 1.0
    distances = []
    for other in previous:
        width = max(len(features), len(other))
        left = features + [0.0] * (width - len(features))
        right = other + [0.0] * (width - len(other))
        distance = math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right))) / math.sqrt(width)
        distances.append(min(1.0, distance))
    return min(distances)


def _reason(components: Dict[str, float]) -> str:
    if components["uncertainty"] >= 0.7:
        return "high uncertainty makes this candidate informative"
    if components["expected_value"] >= 0.7:
        return "predicted value is high enough to justify validation"
    if components["diversity"] >= 0.7:
        return "candidate explores a diverse region of the search space"
    return "balanced acquisition score under the configured budget"
