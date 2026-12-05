"""Reproducible trajectory collection and storage for embodied TARS experiments."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from typing import Any, Callable, Dict, Iterable, List, Sequence, Tuple

import numpy as np

from .contracts import ActionDecision, EpisodeRecord
from .environment import AdaptiveNavigationEnv, NavigationConfig
from .expert import expert_action
from .shield import SafetyShield


Policy = Callable[[Dict[str, np.ndarray]], Tuple[float, float]]


def rollout_episode(
    env: AdaptiveNavigationEnv,
    policy: Policy = expert_action,
    shield: SafetyShield | None = None,
    seed: int = 7,
) -> EpisodeRecord:
    """Run one auditable simulated episode without any external side effects."""

    shield = shield or SafetyShield()
    observation, info = env.reset(seed=seed)
    record = EpisodeRecord(
        episode_id=str(info["episode_id"]),
        seed=seed,
        split=env.split,
        physics=env.physics_profile,
    )
    while True:
        proposed = policy(observation)
        result = shield.filter(
            proposed,
            env.position,
            env.velocity,
            env.obstacles,
            env.config,
            env.physics_profile,
        )
        decision = ActionDecision(
            proposed_action=(float(proposed[0]), float(proposed[1])),
            approved_action=result.approved_action,
            planner_mode="expert" if policy is expert_action else "policy",
            predicted_value=0.0,
            uncertainty=0.0,
            shielded=result.shielded,
            shield_reason=result.reason,
            model_id="tars-deterministic-expert" if policy is expert_action else "external-policy",
        )
        next_observation, reward, terminated, truncated, step_info = env.step(result.approved_action)
        record.observations.append(observation["state"].astype(np.float32).tolist())
        record.next_observations.append(next_observation["state"].astype(np.float32).tolist())
        if env.config.observation_mode == "pixels":
            record.images.append(observation["image"].copy())
            record.next_images.append(next_observation["image"].copy())
        record.actions.append([float(proposed[0]), float(proposed[1])])
        record.approved_actions.append([float(result.approved_action[0]), float(result.approved_action[1])])
        record.rewards.append(float(reward))
        record.terminated.append(bool(terminated))
        record.truncated.append(bool(truncated))
        record.decisions.append(decision)
        observation = next_observation
        if terminated or truncated:
            record.outcome = str(step_info["outcome"])
            return record


def collect_expert_episodes(
    episodes: int,
    split: str = "train",
    seed: int = 7,
    navigation: NavigationConfig | None = None,
) -> List[EpisodeRecord]:
    if episodes < 1:
        raise ValueError("episodes must be positive")
    records = []
    for offset in range(episodes):
        env = AdaptiveNavigationEnv(navigation, split=split, seed=seed + offset)
        try:
            records.append(rollout_episode(env, seed=seed + offset))
        finally:
            env.close()
    return records


def split_episodes(
    records: Sequence[EpisodeRecord],
    validation_fraction: float = 0.1,
    test_fraction: float = 0.1,
    seed: int = 7,
) -> Dict[str, List[EpisodeRecord]]:
    if not records:
        raise ValueError("at least one episode is required")
    if validation_fraction < 0 or test_fraction < 0 or validation_fraction + test_fraction >= 0.8:
        raise ValueError("invalid validation/test fractions")
    order = list(range(len(records)))
    np.random.default_rng(seed).shuffle(order)
    validation_count = max(1, int(round(len(records) * validation_fraction))) if len(records) >= 3 else 0
    test_count = max(1, int(round(len(records) * test_fraction))) if len(records) >= 4 else 0
    validation_indices = set(order[:validation_count])
    test_indices = set(order[validation_count:validation_count + test_count])
    return {
        "train": [record for index, record in enumerate(records) if index not in validation_indices | test_indices],
        "validation": [record for index, record in enumerate(records) if index in validation_indices],
        "test": [record for index, record in enumerate(records) if index in test_indices],
    }


def transition_arrays(records: Iterable[EpisodeRecord]) -> Dict[str, np.ndarray]:
    record_list = list(records)
    if not record_list:
        raise ValueError("at least one trajectory record is required")
    states = [state for record in record_list for state in record.observations]
    next_states = [state for record in record_list for state in record.next_observations]
    actions = [action for record in record_list for action in record.approved_actions]
    rewards = [reward for record in record_list for reward in record.rewards]
    dones = [float(terminated or truncated) for record in record_list for terminated, truncated in zip(record.terminated, record.truncated)]
    if not states:
        raise ValueError("trajectory records contain no transitions")
    payload: Dict[str, np.ndarray] = {
        "states": np.asarray(states, dtype=np.float32),
        "next_states": np.asarray(next_states, dtype=np.float32),
        "actions": np.asarray(actions, dtype=np.float32),
        "rewards": np.asarray(rewards, dtype=np.float32).reshape(-1, 1),
        "dones": np.asarray(dones, dtype=np.float32).reshape(-1, 1),
    }
    if all(record.images for record in record_list):
        payload["images"] = np.asarray([image for record in record_list for image in record.images], dtype=np.uint8)
        payload["next_images"] = np.asarray([image for record in record_list for image in record.next_images], dtype=np.uint8)
    return payload


def save_dataset(records: Sequence[EpisodeRecord], directory: str | Path) -> Dict[str, str]:
    """Persist tensor-friendly transitions plus a human-readable episode manifest."""

    target = Path(directory)
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError:
        target = Path(tempfile.mkdtemp(prefix="tars_embodied_dataset_"))
    arrays = transition_arrays(records)
    transitions_path = target / "transitions.npz"
    manifest_path = target / "manifest.json"
    np.savez_compressed(transitions_path, **arrays)
    manifest_path.write_text(
        json.dumps([record.to_manifest() for record in records], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {"transitions": str(transitions_path), "manifest": str(manifest_path)}


def load_dataset(directory: str | Path) -> Dict[str, np.ndarray]:
    path = Path(directory) / "transitions.npz"
    with np.load(path, allow_pickle=False) as loaded:
        return {name: loaded[name] for name in loaded.files}
