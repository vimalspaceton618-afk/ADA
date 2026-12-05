"""Auditable contracts for the simulation-only embodied TARS stack."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


Vector2 = Tuple[float, float]


@dataclass(frozen=True)
class PhysicsProfile:
    """Hidden environment dynamics used for reproducible simulation episodes."""

    mass: float = 1.0
    friction: float = 0.12
    external_force: Vector2 = (0.0, 0.0)
    sensor_noise: float = 0.0
    max_speed: float = 2.5

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EmbodiedObservation:
    """Serializable observation summary; image data stays in the trajectory artifact."""

    state: Tuple[float, ...]
    episode_id: str
    step: int
    observation_mode: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ActionDecision:
    """Full action audit record emitted before every simulated environment step."""

    proposed_action: Vector2
    approved_action: Vector2
    planner_mode: str
    predicted_value: float
    uncertainty: float
    shielded: bool
    shield_reason: str
    model_id: str = "tars-embodied-untrained"
    checkpoint_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EpisodeRecord:
    """A compact, reproducible trajectory record for learning and evaluation."""

    episode_id: str
    seed: int
    split: str
    physics: PhysicsProfile
    observations: List[List[float]] = field(default_factory=list)
    next_observations: List[List[float]] = field(default_factory=list)
    images: List[Any] = field(default_factory=list)
    next_images: List[Any] = field(default_factory=list)
    actions: List[List[float]] = field(default_factory=list)
    approved_actions: List[List[float]] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    terminated: List[bool] = field(default_factory=list)
    truncated: List[bool] = field(default_factory=list)
    decisions: List[ActionDecision] = field(default_factory=list)
    outcome: str = "incomplete"

    @property
    def steps(self) -> int:
        return len(self.actions)

    @property
    def total_reward(self) -> float:
        return float(sum(self.rewards))

    def to_manifest(self) -> Dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "seed": self.seed,
            "split": self.split,
            "physics": self.physics.to_dict(),
            "steps": self.steps,
            "total_reward": self.total_reward,
            "outcome": self.outcome,
            "decisions": [decision.to_dict() for decision in self.decisions],
        }


@dataclass(frozen=True)
class EmbodiedEvaluationReport:
    """Machine-readable benchmark result with reproducibility metadata."""

    agent_name: str
    split: str
    episodes: int
    success_rate: float
    collision_rate: float
    boundary_rate: float
    mean_return: float
    mean_steps: float
    shield_intervention_rate: float
    metrics: Dict[str, float]
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
