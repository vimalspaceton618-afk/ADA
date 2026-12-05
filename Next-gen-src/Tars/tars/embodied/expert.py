"""Deterministic demonstration policy for adaptive navigation."""

from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple


def expert_action(observation: Dict[str, Sequence[float]]) -> Tuple[float, float]:
    """Potential-field controller used only to generate transparent demonstrations."""

    state = observation["state"]
    goal_x, goal_y = float(state[4]), float(state[5])
    velocity_x, velocity_y = float(state[2]), float(state[3])
    action_x = 2.4 * goal_x - 0.75 * velocity_x
    action_y = 2.4 * goal_y - 0.75 * velocity_y
    for index in range(7, 23, 4):
        obstacle_x, obstacle_y, width, height = (float(value) for value in state[index:index + 4])
        if width == 0.0 and height == 0.0:
            continue
        distance_squared = obstacle_x * obstacle_x + obstacle_y * obstacle_y
        if distance_squared < 0.04:
            distance_squared = 0.04
        if distance_squared < 0.30:
            repulsion = 0.075 / distance_squared
            action_x -= obstacle_x * repulsion
            action_y -= obstacle_y * repulsion
    magnitude = math.hypot(action_x, action_y)
    if magnitude > 1.0:
        action_x /= magnitude
        action_y /= magnitude
    return (max(-1.0, min(1.0, action_x)), max(-1.0, min(1.0, action_y)))
