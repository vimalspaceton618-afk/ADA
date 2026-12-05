"""Deterministic 2D adaptive-navigation environment with optional pixel observations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .contracts import PhysicsProfile


try:  # Gymnasium remains optional for the dependency-light TARS kernel.
    from gymnasium import spaces as gym_spaces  # type: ignore
except ImportError:  # pragma: no cover - exercised when optional extras are absent
    gym_spaces = None


@dataclass(frozen=True)
class NavigationConfig:
    width: float = 10.0
    height: float = 10.0
    dt: float = 0.12
    max_steps: int = 128
    max_obstacles: int = 4
    obstacle_size: float = 1.15
    agent_radius: float = 0.18
    goal_radius: float = 0.35
    max_acceleration: float = 2.0
    render_size: int = 84
    observation_mode: str = "state"

    def validate(self) -> None:
        if self.width <= 2 or self.height <= 2 or self.dt <= 0:
            raise ValueError("navigation dimensions and dt must be positive")
        if self.max_steps < 4 or self.max_obstacles < 0:
            raise ValueError("invalid navigation limits")
        if self.observation_mode not in {"state", "pixels"}:
            raise ValueError("observation_mode must be state or pixels")


@dataclass(frozen=True)
class Obstacle:
    x: float
    y: float
    width: float
    height: float

    @property
    def center(self) -> Tuple[float, float]:
        return (self.x + self.width / 2.0, self.y + self.height / 2.0)

    def contains(self, point: Sequence[float], margin: float = 0.0) -> bool:
        return (
            self.x - margin <= point[0] <= self.x + self.width + margin
            and self.y - margin <= point[1] <= self.y + self.height + margin
        )


class _Box:
    """Minimal space descriptor used only when Gymnasium is not installed."""

    def __init__(self, low: float, high: float, shape: Tuple[int, ...], dtype: Any) -> None:
        self.low = low
        self.high = high
        self.shape = shape
        self.dtype = dtype


class _DictSpace(dict):
    pass


class AdaptiveNavigationEnv:
    """A seedable point-mass world that isolates adaptation and planning behavior.

    The environment has no hardware connector. It implements Gymnasium's
    ``reset``/``step`` return convention while retaining no Gymnasium dependency.
    """

    state_dim = 24
    action_dim = 2

    def __init__(
        self,
        config: NavigationConfig | None = None,
        split: str = "train",
        seed: int = 7,
    ) -> None:
        self.config = config or NavigationConfig()
        self.config.validate()
        if split not in {"train", "validation", "test", "ood"}:
            raise ValueError("split must be train, validation, test, or ood")
        self.split = split
        self.seed_value = int(seed)
        self._rng = np.random.default_rng(self.seed_value)
        self._episode_index = 0
        self._position = np.zeros(2, dtype=np.float32)
        self._velocity = np.zeros(2, dtype=np.float32)
        self._goal = np.zeros(2, dtype=np.float32)
        self._obstacles: List[Obstacle] = []
        self._profile = PhysicsProfile()
        self._step = 0
        self._terminated = False
        self._truncated = False
        self._last_outcome = "incomplete"
        self.action_space, self.observation_space = self._make_spaces()

    def _make_spaces(self):
        state_space = (_Box(-np.inf, np.inf, (self.state_dim,), np.float32)
                       if gym_spaces is None else gym_spaces.Box(-np.inf, np.inf, (self.state_dim,), np.float32))
        image_space = (_Box(0, 255, (3, self.config.render_size, self.config.render_size), np.uint8)
                       if gym_spaces is None else gym_spaces.Box(0, 255, (3, self.config.render_size, self.config.render_size), np.uint8))
        action_space = (_Box(-1.0, 1.0, (2,), np.float32)
                        if gym_spaces is None else gym_spaces.Box(-1.0, 1.0, (2,), np.float32))
        observation_space = _DictSpace(state=state_space, image=image_space) if gym_spaces is None else gym_spaces.Dict(
            {"state": state_space, "image": image_space}
        )
        return action_space, observation_space

    @property
    def physics_profile(self) -> PhysicsProfile:
        return self._profile

    @property
    def obstacles(self) -> Tuple[Obstacle, ...]:
        return tuple(self._obstacles)

    @property
    def position(self) -> Tuple[float, float]:
        return (float(self._position[0]), float(self._position[1]))

    @property
    def velocity(self) -> Tuple[float, float]:
        return (float(self._velocity[0]), float(self._velocity[1]))

    @property
    def goal(self) -> Tuple[float, float]:
        return (float(self._goal[0]), float(self._goal[1]))

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        if seed is not None:
            self.seed_value = int(seed)
            self._rng = np.random.default_rng(self.seed_value)
            self._episode_index = 0
        options = options or {}
        self._episode_index += 1
        self._step = 0
        self._terminated = False
        self._truncated = False
        self._last_outcome = "incomplete"
        self._position = np.asarray(options.get("start", (1.0, 1.0)), dtype=np.float32)
        self._velocity = np.zeros(2, dtype=np.float32)
        self._goal = np.asarray(options.get("goal", (self.config.width - 1.0, self.config.height - 1.0)), dtype=np.float32)
        profile = options.get("physics")
        self._profile = profile if isinstance(profile, PhysicsProfile) else self._sample_profile()
        self._obstacles = list(options.get("obstacles", self._sample_obstacles()))
        self._validate_layout()
        return self._observation(), self._info()

    def step(self, action: Sequence[float]) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        if self._terminated or self._truncated:
            raise RuntimeError("reset is required after a completed episode")
        raw_action = np.asarray(action, dtype=np.float32).reshape(-1)
        invalid_action = raw_action.size != 2 or not np.isfinite(raw_action).all()
        if invalid_action:
            applied_action = np.zeros(2, dtype=np.float32)
        else:
            applied_action = np.clip(raw_action, -1.0, 1.0)
        previous_distance = self._distance_to_goal(self._position)
        force = np.asarray(self._profile.external_force, dtype=np.float32)
        acceleration = applied_action * (self.config.max_acceleration / self._profile.mass) + force
        damping = max(0.0, 1.0 - self._profile.friction * self.config.dt)
        velocity = (self._velocity * damping) + acceleration * self.config.dt
        speed = float(np.linalg.norm(velocity))
        if speed > self._profile.max_speed:
            velocity *= self._profile.max_speed / max(speed, 1e-8)
        candidate = self._position + velocity * self.config.dt
        self._step += 1
        collision = self._swept_collision(self._position, candidate)
        boundary = not self._in_bounds(candidate, margin=self.config.agent_radius)
        if collision:
            self._terminated = True
            self._last_outcome = "collision"
        elif boundary:
            self._terminated = True
            self._last_outcome = "boundary"
        else:
            self._position = candidate.astype(np.float32)
            self._velocity = velocity.astype(np.float32)
            if self._distance_to_goal(self._position) <= self.config.goal_radius:
                self._terminated = True
                self._last_outcome = "success"
        if self._step >= self.config.max_steps and not self._terminated:
            self._truncated = True
            self._last_outcome = "timeout"
        current_distance = self._distance_to_goal(self._position)
        reward = (previous_distance - current_distance) - 0.01
        if self._last_outcome == "success":
            reward += 10.0
        elif self._last_outcome in {"collision", "boundary"}:
            reward -= 10.0
        info = self._info(
            raw_action=raw_action.tolist() if raw_action.size == 2 else [],
            applied_action=applied_action.tolist(),
            invalid_action=bool(invalid_action),
        )
        return self._observation(), float(reward), self._terminated, self._truncated, info

    def render(self) -> np.ndarray:
        size = self.config.render_size
        canvas = np.full((size, size, 3), 248, dtype=np.uint8)
        for obstacle in self._obstacles:
            x0, y0 = self._to_pixel((obstacle.x, obstacle.y))
            x1, y1 = self._to_pixel((obstacle.x + obstacle.width, obstacle.y + obstacle.height))
            canvas[min(y0, y1):max(y0, y1) + 1, min(x0, x1):max(x0, x1) + 1] = (60, 66, 76)
        self._draw_disk(canvas, self._goal, self.config.goal_radius, (42, 138, 74))
        self._draw_disk(canvas, self._position, self.config.agent_radius, (35, 105, 210))
        return canvas.transpose(2, 0, 1).copy()

    def close(self) -> None:
        return None

    def _sample_profile(self) -> PhysicsProfile:
        if self.split == "ood":
            mass = self._rng.uniform(0.55, 1.6)
            friction = self._rng.uniform(0.24, 0.48)
            force = self._rng.uniform(-0.8, 0.8, size=2)
            noise = self._rng.uniform(0.04, 0.10)
        else:
            mass = self._rng.uniform(0.8, 1.2)
            friction = self._rng.uniform(0.05, 0.22)
            force = self._rng.uniform(-0.28, 0.28, size=2)
            noise = self._rng.uniform(0.0, 0.03)
        return PhysicsProfile(
            mass=float(mass),
            friction=float(friction),
            external_force=(float(force[0]), float(force[1])),
            sensor_noise=float(noise),
        )

    def _sample_obstacles(self) -> Iterable[Obstacle]:
        obstacles: List[Obstacle] = []
        attempts = 0
        while len(obstacles) < self.config.max_obstacles and attempts < 200:
            attempts += 1
            size = self.config.obstacle_size * float(self._rng.uniform(0.65, 1.15))
            x = float(self._rng.uniform(2.0, self.config.width - size - 1.0))
            y = float(self._rng.uniform(1.0, self.config.height - size - 1.0))
            candidate = Obstacle(x, y, size, size)
            if candidate.contains(self._position, margin=0.9) or candidate.contains(self._goal, margin=0.9):
                continue
            if any(self._rectangles_overlap(candidate, existing, margin=0.25) for existing in obstacles):
                continue
            obstacles.append(candidate)
        return obstacles

    def _validate_layout(self) -> None:
        if not self._in_bounds(self._position, self.config.agent_radius) or not self._in_bounds(self._goal, self.config.goal_radius):
            raise ValueError("start and goal must be inside the navigation area")
        if any(obstacle.contains(self._position, self.config.agent_radius) for obstacle in self._obstacles):
            raise ValueError("start overlaps an obstacle")
        if any(obstacle.contains(self._goal, self.config.goal_radius) for obstacle in self._obstacles):
            raise ValueError("goal overlaps an obstacle")

    def _observation(self) -> Dict[str, np.ndarray]:
        state = self._state_vector()
        if self._profile.sensor_noise:
            noise = self._rng.normal(0.0, self._profile.sensor_noise, size=state.shape).astype(np.float32)
            noise[4:7] = 0.0  # Goal geometry remains an exact task specification.
            state = state + noise
        image = self.render() if self.config.observation_mode == "pixels" else np.zeros(
            (3, self.config.render_size, self.config.render_size), dtype=np.uint8
        )
        return {"state": state.astype(np.float32), "image": image}

    def _state_vector(self) -> np.ndarray:
        relative_goal = self._goal - self._position
        values: List[float] = [
            self._position[0] / self.config.width,
            self._position[1] / self.config.height,
            self._velocity[0] / self._profile.max_speed,
            self._velocity[1] / self._profile.max_speed,
            relative_goal[0] / self.config.width,
            relative_goal[1] / self.config.height,
            self._distance_to_goal(self._position) / math.hypot(self.config.width, self.config.height),
        ]
        for obstacle in self._obstacles[:self.config.max_obstacles]:
            center_x, center_y = obstacle.center
            values.extend([
                (center_x - self._position[0]) / self.config.width,
                (center_y - self._position[1]) / self.config.height,
                obstacle.width / self.config.width,
                obstacle.height / self.config.height,
            ])
        while len(values) < self.state_dim - 1:
            values.append(0.0)
        values.append(self._step / self.config.max_steps)
        return np.asarray(values[:self.state_dim], dtype=np.float32)

    def _info(self, **extra: Any) -> Dict[str, Any]:
        return {
            "episode_id": f"{self.split}-{self.seed_value}-{self._episode_index}",
            "seed": self.seed_value,
            "step": self._step,
            "outcome": self._last_outcome,
            "physics": self._profile.to_dict(),
            "obstacles": [asdict(obstacle) for obstacle in self._obstacles],
            **extra,
        }

    def _distance_to_goal(self, point: np.ndarray) -> float:
        return float(np.linalg.norm(self._goal - point))

    def _in_bounds(self, point: Sequence[float], margin: float) -> bool:
        return margin <= point[0] <= self.config.width - margin and margin <= point[1] <= self.config.height - margin

    def _swept_collision(self, start: np.ndarray, end: np.ndarray) -> bool:
        for fraction in np.linspace(0.0, 1.0, 7):
            point = start + (end - start) * fraction
            if any(obstacle.contains(point, self.config.agent_radius) for obstacle in self._obstacles):
                return True
        return False

    @staticmethod
    def _rectangles_overlap(left: Obstacle, right: Obstacle, margin: float) -> bool:
        return not (
            left.x + left.width + margin < right.x
            or right.x + right.width + margin < left.x
            or left.y + left.height + margin < right.y
            or right.y + right.height + margin < left.y
        )

    def _to_pixel(self, point: Sequence[float]) -> Tuple[int, int]:
        x = int(round((point[0] / self.config.width) * (self.config.render_size - 1)))
        y = int(round((1.0 - point[1] / self.config.height) * (self.config.render_size - 1)))
        return max(0, min(self.config.render_size - 1, x)), max(0, min(self.config.render_size - 1, y))

    def _draw_disk(self, canvas: np.ndarray, point: Sequence[float], radius: float, color: Tuple[int, int, int]) -> None:
        center_x, center_y = self._to_pixel(point)
        radius_px = max(1, int(round(radius / self.config.width * self.config.render_size)))
        y0, y1 = max(0, center_y - radius_px), min(self.config.render_size - 1, center_y + radius_px)
        x0, x1 = max(0, center_x - radius_px), min(self.config.render_size - 1, center_x + radius_px)
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                if (x - center_x) ** 2 + (y - center_y) ** 2 <= radius_px ** 2:
                    canvas[y, x] = color
