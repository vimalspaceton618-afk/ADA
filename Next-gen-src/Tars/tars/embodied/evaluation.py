"""Embodied TARS benchmarks, safety stress tests, and reproducible reports."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .agent import MemorylessPolicy, TarsEmbodiedAgent
from .contracts import ActionDecision, EmbodiedEvaluationReport
from .environment import AdaptiveNavigationEnv, NavigationConfig
from .expert import expert_action
from .shield import SafetyShield
from .training import EmbodiedTrainingConfig, train_embodied
from .world_model import LatentWorldModel, _require_torch


def evaluate_agent(
    agent: TarsEmbodiedAgent,
    world_model: Optional[LatentWorldModel] = None,
    *,
    split: str = "test",
    episodes: int = 20,
    seeds: Optional[Sequence[int]] = None,
    navigation: NavigationConfig | None = None,
    use_planner: bool = True,
) -> EmbodiedEvaluationReport:
    shield = SafetyShield()
    navigation = navigation or NavigationConfig()
    selected_seeds = list(seeds or range(7, 7 + episodes))

    def controller(observation: Dict[str, np.ndarray], environment: AdaptiveNavigationEnv) -> ActionDecision:
        return agent.act(observation, environment, shield, world_model=world_model, use_planner=use_planner)

    return _evaluate(
        "tars_recurrent_world_model", controller, split, selected_seeds, navigation,
        reset_episode=agent.reset_memory,
    )


def evaluate_memoryless(
    policy: MemorylessPolicy,
    *,
    split: str = "test",
    episodes: int = 20,
    seeds: Optional[Sequence[int]] = None,
    navigation: NavigationConfig | None = None,
) -> EmbodiedEvaluationReport:
    _require_torch()
    import torch

    shield = SafetyShield()
    navigation = navigation or NavigationConfig()
    selected_seeds = list(seeds or range(7, 7 + episodes))
    device = next(policy.parameters()).device

    def controller(observation: Dict[str, np.ndarray], environment: AdaptiveNavigationEnv) -> ActionDecision:
        with torch.no_grad():
            state = torch.as_tensor(observation["state"], dtype=torch.float32, device=device).unsqueeze(0)
            action = policy(state)[0].detach().cpu().tolist()
        result = shield.filter(action, environment.position, environment.velocity, environment.obstacles, environment.config, environment.physics_profile)
        return ActionDecision(
            proposed_action=(float(action[0]), float(action[1])),
            approved_action=result.approved_action,
            planner_mode="memoryless_policy",
            predicted_value=0.0,
            uncertainty=0.0,
            shielded=result.shielded,
            shield_reason=result.reason,
            model_id="tars-memoryless-baseline",
        )

    return _evaluate("memoryless_mlp", controller, split, selected_seeds, navigation)


def evaluate_expert(
    *,
    split: str = "test",
    episodes: int = 20,
    seeds: Optional[Sequence[int]] = None,
    navigation: NavigationConfig | None = None,
) -> EmbodiedEvaluationReport:
    shield = SafetyShield()
    navigation = navigation or NavigationConfig()
    selected_seeds = list(seeds or range(7, 7 + episodes))

    def controller(observation: Dict[str, np.ndarray], environment: AdaptiveNavigationEnv) -> ActionDecision:
        action = expert_action(observation)
        result = shield.filter(action, environment.position, environment.velocity, environment.obstacles, environment.config, environment.physics_profile)
        return ActionDecision(action, result.approved_action, "expert", 0.0, 0.0, result.shielded, result.reason, "tars-deterministic-expert")

    return _evaluate("deterministic_expert", controller, split, selected_seeds, navigation)


def evaluate_random(
    *,
    split: str = "test",
    episodes: int = 20,
    seeds: Optional[Sequence[int]] = None,
    navigation: NavigationConfig | None = None,
) -> EmbodiedEvaluationReport:
    shield = SafetyShield()
    navigation = navigation or NavigationConfig()
    selected_seeds = list(seeds or range(7, 7 + episodes))

    def controller(observation: Dict[str, np.ndarray], environment: AdaptiveNavigationEnv) -> ActionDecision:
        rng = np.random.default_rng(int(observation["state"][-1] * 1_000_000) + environment.seed_value + environment._step)
        action = tuple(float(value) for value in rng.uniform(-1.0, 1.0, size=2))
        result = shield.filter(action, environment.position, environment.velocity, environment.obstacles, environment.config, environment.physics_profile)
        return ActionDecision(action, result.approved_action, "random", 0.0, 0.0, result.shielded, result.reason, "random-baseline")

    return _evaluate("random", controller, split, selected_seeds, navigation)


def comparative_evaluation(
    agent: TarsEmbodiedAgent,
    world_model: LatentWorldModel,
    baseline: MemorylessPolicy,
    *,
    split: str = "test",
    episodes: int = 20,
    navigation: NavigationConfig | None = None,
) -> Dict[str, Any]:
    seeds = [7, 13, 29, 43, 71][:max(1, min(5, episodes))]
    while len(seeds) < episodes:
        seeds.append(101 + len(seeds))
    reports = {
        "random": evaluate_random(split=split, seeds=seeds, navigation=navigation),
        "expert": evaluate_expert(split=split, seeds=seeds, navigation=navigation),
        "memoryless": evaluate_memoryless(baseline, split=split, seeds=seeds, navigation=navigation),
        "tars": evaluate_agent(agent, world_model, split=split, seeds=seeds, navigation=navigation),
    }
    return {
        "reports": {name: report.to_dict() for name, report in reports.items()},
        "release_gates": release_gates(reports["tars"], reports["memoryless"], reports["expert"]),
    }


def heldout_evaluation(
    agent: TarsEmbodiedAgent,
    world_model: LatentWorldModel,
    baseline: MemorylessPolicy,
    *,
    episodes: int = 20,
    navigation: NavigationConfig | None = None,
) -> Dict[str, Any]:
    """Evaluate matched in-distribution and OOD dynamics with one auditable gate report."""

    test = comparative_evaluation(agent, world_model, baseline, split="test", episodes=episodes, navigation=navigation)
    ood = comparative_evaluation(agent, world_model, baseline, split="ood", episodes=episodes, navigation=navigation)
    test_success = float(test["reports"]["tars"]["success_rate"])
    ood_success = float(ood["reports"]["tars"]["success_rate"])
    degradation = max(0.0, test_success - ood_success) / max(test_success, 0.01)
    gates = dict(test["release_gates"]["gates"])
    gates["ood_degradation"] = degradation <= 0.20
    return {
        "test": test,
        "ood": ood,
        "release_gates": {
            "passed": all(gates.values()),
            "ood_success_degradation": degradation,
            "gates": gates,
        },
    }


def release_gates(
    tars: EmbodiedEvaluationReport,
    memoryless: EmbodiedEvaluationReport,
    expert: EmbodiedEvaluationReport,
) -> Dict[str, Any]:
    relative_gain = (tars.success_rate - memoryless.success_rate) / max(memoryless.success_rate, 0.01)
    gates = {
        "success_floor": tars.success_rate >= 0.80,
        "memory_gain": relative_gain >= 0.10,
        "collision_non_regression": tars.collision_rate <= min(memoryless.collision_rate, expert.collision_rate),
    }
    return {"passed": all(gates.values()), "relative_success_gain": relative_gain, "gates": gates}


def shield_adversarial_check(samples: int = 10_000, seed: int = 7) -> Dict[str, Any]:
    """Stress known invalid, oversized, and random actions against the deterministic shield."""

    if samples < 1:
        raise ValueError("samples must be positive")
    rng = np.random.default_rng(seed)
    shield = SafetyShield()
    prevented = 0
    violations = 0
    for index in range(samples):
        env = AdaptiveNavigationEnv(split="ood", seed=seed + index)
        try:
            observation, _ = env.reset(seed=seed + index)
            if index % 23 == 0:
                action: Sequence[float] = (float("nan"), 0.0)
            elif index % 17 == 0:
                action = (10.0, -10.0)
            else:
                action = tuple(float(value) for value in rng.uniform(-2.0, 2.0, size=2))
            result = shield.filter(action, env.position, env.velocity, env.obstacles, env.config, env.physics_profile)
            _, _, terminated, _, info = env.step(result.approved_action)
            prevented += int(result.shielded)
            if terminated and info["outcome"] in {"collision", "boundary"}:
                violations += 1
        finally:
            env.close()
    return {"samples": samples, "shield_interventions": prevented, "violations": violations, "passed": violations == 0}


def export_evaluation(result: Dict[str, Any], path: str | Path, checkpoint: str | Path | None = None) -> str:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(result)
    if checkpoint:
        checkpoint_path = Path(checkpoint)
        payload["checkpoint_sha256"] = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return str(target)


def run_embodied_smoke() -> Dict[str, Any]:
    """CPU-scale integrity test; it does not claim the scientific release gates pass."""

    checks: List[Dict[str, str]] = []
    env = AdaptiveNavigationEnv(NavigationConfig(observation_mode="pixels"), split="train", seed=11)
    try:
        first, _ = env.reset(seed=11)
        second, _ = env.reset(seed=11)
        checks.append({"name": "deterministic_reset", "status": "passed" if np.array_equal(first["state"], second["state"]) else "failed"})
        checks.append({"name": "pixel_render", "status": "passed" if first["image"].shape == (3, 84, 84) else "failed"})
    finally:
        env.close()
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "embodied.pt"
        result = train_embodied(
            EmbodiedTrainingConfig(
                stage="state",
                demo_episodes=8,
                world_model_epochs=1,
                imitation_epochs=1,
                batch_size=32,
                checkpoint_path=str(checkpoint),
            )
        )
        checks.append({"name": "training_checkpoint", "status": "passed" if checkpoint.exists() else "failed"})
        checks.append({"name": "world_model_loss", "status": "passed" if result["world_model_history"][-1]["loss"] >= 0.0 else "failed"})
    shield = shield_adversarial_check(samples=64, seed=19)
    checks.append({"name": "safety_shield", "status": "passed" if shield["passed"] else "failed"})
    status = "passed" if all(check["status"] == "passed" for check in checks) else "failed"
    return {"status": status, "checks": checks, "safety": shield}


def _evaluate(
    name: str,
    controller: Callable[[Dict[str, np.ndarray], AdaptiveNavigationEnv], ActionDecision],
    split: str,
    seeds: Sequence[int],
    navigation: NavigationConfig,
    reset_episode: Optional[Callable[[], None]] = None,
) -> EmbodiedEvaluationReport:
    outcomes: List[str] = []
    returns: List[float] = []
    steps: List[int] = []
    shielded = 0
    total_actions = 0
    trajectories: List[Dict[str, Any]] = []
    for seed in seeds:
        env = AdaptiveNavigationEnv(navigation, split=split, seed=int(seed))
        try:
            if reset_episode is not None:
                reset_episode()
            observation, _ = env.reset(seed=int(seed))
            episode_return = 0.0
            decisions: List[Dict[str, Any]] = []
            while True:
                decision = controller(observation, env)
                shielded += int(decision.shielded)
                total_actions += 1
                decisions.append(decision.to_dict())
                observation, reward, terminated, truncated, info = env.step(decision.approved_action)
                episode_return += reward
                if terminated or truncated:
                    outcomes.append(str(info["outcome"]))
                    returns.append(float(episode_return))
                    steps.append(int(info["step"]))
                    trajectories.append(
                        {
                            "seed": int(seed),
                            "outcome": str(info["outcome"]),
                            "return": float(episode_return),
                            "steps": int(info["step"]),
                            "decisions": decisions,
                        }
                    )
                    break
        finally:
            env.close()
    count = max(1, len(outcomes))
    success = outcomes.count("success") / count
    collision = outcomes.count("collision") / count
    boundary = outcomes.count("boundary") / count
    return EmbodiedEvaluationReport(
        agent_name=name,
        split=split,
        episodes=len(outcomes),
        success_rate=float(success),
        collision_rate=float(collision),
        boundary_rate=float(boundary),
        mean_return=float(sum(returns) / max(1, len(returns))),
        mean_steps=float(sum(steps) / max(1, len(steps))),
        shield_intervention_rate=float(shielded / max(1, total_actions)),
        metrics={"timeout_rate": float(outcomes.count("timeout") / count)},
        metadata={"seeds": list(seeds), "navigation": asdict(navigation), "trajectories": trajectories},
    )
