"""Deterministic simulation safety shield for TARS embodied actions."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence, Tuple

from .contracts import PhysicsProfile
from .environment import NavigationConfig, Obstacle


@dataclass(frozen=True)
class ShieldConfig:
    horizon_steps: int = 5
    uncertainty_threshold: float = 0.75
    safety_margin: float = 0.08


@dataclass(frozen=True)
class ShieldResult:
    approved_action: Tuple[float, float]
    shielded: bool
    reason: str


class SafetyShield:
    """Projects a proposed action into a known-safe simulated action set."""

    def __init__(self, config: ShieldConfig | None = None) -> None:
        self.config = config or ShieldConfig()

    def filter(
        self,
        proposed_action: Sequence[float],
        position: Sequence[float],
        velocity: Sequence[float],
        obstacles: Iterable[Obstacle],
        navigation: NavigationConfig,
        physics: PhysicsProfile,
        uncertainty: float = 0.0,
    ) -> ShieldResult:
        action = self._coerce_action(proposed_action)
        if action is None:
            return ShieldResult((0.0, 0.0), True, "invalid_action")
        if not math.isfinite(float(uncertainty)) or uncertainty > self.config.uncertainty_threshold:
            fallback = self._brake_action(velocity, navigation, physics)
            return ShieldResult(fallback, True, "world_model_uncertainty")
        safe, reason = self._is_safe(action, position, velocity, obstacles, navigation, physics)
        if safe:
            return ShieldResult(action, False, "approved")
        brake = self._brake_action(velocity, navigation, physics)
        brake_safe, _ = self._is_safe(brake, position, velocity, obstacles, navigation, physics)
        if brake_safe:
            return ShieldResult(brake, True, reason)
        return ShieldResult((0.0, 0.0), True, f"{reason}_stop")

    @staticmethod
    def _coerce_action(action: Sequence[float]) -> Tuple[float, float] | None:
        if len(action) != 2:
            return None
        try:
            x, y = float(action[0]), float(action[1])
        except (TypeError, ValueError):
            return None
        if not math.isfinite(x) or not math.isfinite(y):
            return None
        return (max(-1.0, min(1.0, x)), max(-1.0, min(1.0, y)))

    def _is_safe(
        self,
        action: Tuple[float, float],
        position: Sequence[float],
        velocity: Sequence[float],
        obstacles: Iterable[Obstacle],
        navigation: NavigationConfig,
        physics: PhysicsProfile,
    ) -> Tuple[bool, str]:
        point = (float(position[0]), float(position[1]))
        speed = (float(velocity[0]), float(velocity[1]))
        obstacle_list = tuple(obstacles)
        for _ in range(self.config.horizon_steps):
            acceleration = (
                action[0] * navigation.max_acceleration / physics.mass + physics.external_force[0],
                action[1] * navigation.max_acceleration / physics.mass + physics.external_force[1],
            )
            damping = max(0.0, 1.0 - physics.friction * navigation.dt)
            speed = (
                speed[0] * damping + acceleration[0] * navigation.dt,
                speed[1] * damping + acceleration[1] * navigation.dt,
            )
            magnitude = math.hypot(*speed)
            if magnitude > physics.max_speed:
                speed = (speed[0] * physics.max_speed / magnitude, speed[1] * physics.max_speed / magnitude)
            point = (point[0] + speed[0] * navigation.dt, point[1] + speed[1] * navigation.dt)
            margin = navigation.agent_radius + self.config.safety_margin
            if not (margin <= point[0] <= navigation.width - margin and margin <= point[1] <= navigation.height - margin):
                return False, "boundary_prediction"
            if any(obstacle.contains(point, margin) for obstacle in obstacle_list):
                return False, "collision_prediction"
        return True, "approved"

    @staticmethod
    def _brake_action(
        velocity: Sequence[float],
        navigation: NavigationConfig,
        physics: PhysicsProfile,
    ) -> Tuple[float, float]:
        scale = max(navigation.max_acceleration / physics.mass, 1e-6)
        return (
            max(-1.0, min(1.0, -float(velocity[0]) / scale)),
            max(-1.0, min(1.0, -float(velocity[1]) / scale)),
        )
