"""Behavior cloning, world-model training, planner distillation, and optional PPO."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import tempfile
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from .agent import AgentConfig, GRUPolicy, MemorylessPolicy, TarsEmbodiedAgent
from .dataset import collect_expert_episodes, save_dataset, split_episodes, transition_arrays
from .environment import AdaptiveNavigationEnv, NavigationConfig
from .shield import SafetyShield
from .world_model import LatentWorldModel, WorldModelConfig, _require_torch


@dataclass(frozen=True)
class EmbodiedTrainingConfig:
    stage: str = "state"
    seed: int = 7
    device: str = "auto"
    demo_episodes: int = 64
    validation_fraction: float = 0.1
    test_fraction: float = 0.1
    world_model_epochs: int = 4
    imitation_epochs: int = 4
    planner_distillation_episodes: int = 0
    ppo_steps: int = 0
    batch_size: int = 64
    learning_rate: float = 3e-4
    checkpoint_path: Optional[str] = None
    resume_from: Optional[str] = None
    dataset_dir: Optional[str] = None

    def validate(self) -> None:
        if self.stage not in {"state", "pixels"}:
            raise ValueError("stage must be state or pixels")
        if self.demo_episodes < 4 or self.batch_size < 1:
            raise ValueError("demo_episodes must be at least 4 and batch_size must be positive")
        if self.world_model_epochs < 1 or self.imitation_epochs < 1:
            raise ValueError("world_model_epochs and imitation_epochs must be positive")
        if self.planner_distillation_episodes < 0 or self.ppo_steps < 0 or self.learning_rate <= 0:
            raise ValueError("training settings must be non-negative with a positive learning rate")


def train_embodied(config: EmbodiedTrainingConfig | None = None) -> Dict[str, Any]:
    """Train the TARS embodied research prototype from deterministic demonstrations."""

    _require_torch()
    import torch

    settings = config or EmbodiedTrainingConfig()
    settings.validate()
    torch.manual_seed(settings.seed)
    np.random.seed(settings.seed)
    device = _resolve_device(settings.device, torch)
    navigation = NavigationConfig(observation_mode=settings.stage)
    records = collect_expert_episodes(
        settings.demo_episodes,
        split="train",
        seed=settings.seed,
        navigation=navigation,
    )
    splits = split_episodes(
        records,
        validation_fraction=settings.validation_fraction,
        test_fraction=settings.test_fraction,
        seed=settings.seed,
    )
    train_records = splits["train"] or records
    train_arrays = transition_arrays(train_records)
    dataset_paths = save_dataset(records, settings.dataset_dir) if settings.dataset_dir else {}
    use_pixels = settings.stage == "pixels"
    world_config = WorldModelConfig(state_dim=AdaptiveNavigationEnv.state_dim, use_pixels=use_pixels)
    agent_config = AgentConfig(state_dim=AdaptiveNavigationEnv.state_dim, use_pixels=use_pixels)
    world_model = LatentWorldModel(world_config).to(device)
    agent = TarsEmbodiedAgent(agent_config).to(device)
    baseline = MemorylessPolicy(agent_config).to(device)
    gru_baseline = GRUPolicy(agent_config).to(device)
    if settings.resume_from:
        _restore_models(settings.resume_from, agent, world_model, baseline, gru_baseline, device, torch)
    tensors = _to_tensors(train_arrays, device, torch)
    world_history = _train_world_model(world_model, tensors, settings, torch)
    imitation_history = _train_policy(agent, baseline, gru_baseline, tensors, settings, torch)
    distillation = _distill_planner(agent, world_model, navigation, settings, device, torch)
    ppo = _run_shielded_ppo(navigation, settings, device)
    checkpoint_path = _save_checkpoint(
        settings.checkpoint_path,
        agent,
        world_model,
        baseline,
        gru_baseline,
        settings,
        navigation,
        world_history,
        imitation_history,
        distillation,
        torch,
    )
    if checkpoint_path:
        agent.checkpoint_id = checkpoint_path
    return {
        "agent": agent,
        "world_model": world_model,
        "baseline": baseline,
        "gru_baseline": gru_baseline,
        "config": asdict(settings),
        "navigation": asdict(navigation),
        "device": device,
        "dataset_paths": dataset_paths,
        "splits": {name: len(items) for name, items in splits.items()},
        "transition_count": int(train_arrays["states"].shape[0]),
        "world_model_history": world_history,
        "imitation_history": imitation_history,
        "planner_distillation": distillation,
        "ppo": ppo,
        "checkpoint_path": checkpoint_path,
    }


def load_embodied_checkpoint(path: str | Path, device: str = "cpu") -> Dict[str, Any]:
    _require_torch()
    import torch

    payload = torch.load(path, map_location=device)
    if payload.get("format") != "tars-embodied-v0":
        raise ValueError("checkpoint is not a TARS embodied v0 checkpoint")
    agent = TarsEmbodiedAgent(AgentConfig(**payload["agent_config"]))
    world_model = LatentWorldModel(WorldModelConfig(**payload["world_model_config"]))
    baseline = MemorylessPolicy(AgentConfig(**payload["agent_config"]))
    gru_baseline = GRUPolicy(AgentConfig(**payload["agent_config"]))
    agent.load_state_dict(payload["agent"])
    world_model.load_state_dict(payload["world_model"])
    baseline.load_state_dict(payload["baseline"])
    if payload.get("gru"):
        gru_baseline.load_state_dict(payload["gru"])
    agent.to(device).eval()
    world_model.to(device).eval()
    baseline.to(device).eval()
    gru_baseline.to(device).eval()
    agent.checkpoint_id = str(path)
    return {
        "agent": agent,
        "world_model": world_model,
        "baseline": baseline,
        "gru_baseline": gru_baseline,
        "training_config": payload["training_config"],
        "navigation_config": payload["navigation_config"],
    }


def _resolve_device(requested: str, torch: Any) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested not in {"cpu", "cuda"}:
        raise ValueError("device must be auto, cpu, or cuda")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no CUDA device is available")
    return requested


def _to_tensors(arrays: Dict[str, np.ndarray], device: str, torch: Any) -> Dict[str, Any]:
    tensors = {
        "states": torch.as_tensor(arrays["states"], dtype=torch.float32, device=device),
        "next_states": torch.as_tensor(arrays["next_states"], dtype=torch.float32, device=device),
        "actions": torch.as_tensor(arrays["actions"], dtype=torch.float32, device=device),
        "rewards": torch.as_tensor(arrays["rewards"], dtype=torch.float32, device=device),
        "dones": torch.as_tensor(arrays["dones"], dtype=torch.float32, device=device),
    }
    if "images" in arrays:
        tensors["images"] = torch.as_tensor(arrays["images"], dtype=torch.uint8, device=device)
        tensors["next_images"] = torch.as_tensor(arrays["next_images"], dtype=torch.uint8, device=device)
    return tensors


def _batch_indices(total: int, batch_size: int, generator: Any, torch: Any) -> Iterable[Any]:
    order = torch.randperm(total, generator=generator)
    for start in range(0, total, batch_size):
        yield order[start:start + batch_size]


def _train_world_model(
    world_model: LatentWorldModel,
    tensors: Dict[str, Any],
    settings: EmbodiedTrainingConfig,
    torch: Any,
) -> List[Dict[str, float]]:
    optimizer = torch.optim.AdamW(world_model.parameters(), lr=settings.learning_rate)
    history: List[Dict[str, float]] = []
    generator = torch.Generator(device="cpu")
    generator.manual_seed(settings.seed)
    total = int(tensors["states"].shape[0])
    world_model.train()
    for epoch in range(settings.world_model_epochs):
        values = []
        for indices in _batch_indices(total, settings.batch_size, generator, torch):
            index_device = indices.to(tensors["states"].device)
            batch = {name: value.index_select(0, index_device) for name, value in tensors.items()}
            losses = world_model.loss(batch)
            optimizer.zero_grad(set_to_none=True)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(world_model.parameters(), 1.0)
            optimizer.step()
            values.append(float(losses["loss"].detach().cpu()))
        history.append({"epoch": float(epoch + 1), "loss": float(sum(values) / max(1, len(values)))})
    world_model.eval()
    return history


def _train_policy(
    agent: TarsEmbodiedAgent,
    baseline: MemorylessPolicy,
    gru_baseline: GRUPolicy,
    tensors: Dict[str, Any],
    settings: EmbodiedTrainingConfig,
    torch: Any,
) -> List[Dict[str, float]]:
    optimizer = torch.optim.AdamW(agent.parameters(), lr=settings.learning_rate)
    baseline_optimizer = torch.optim.AdamW(baseline.parameters(), lr=settings.learning_rate)
    gru_optimizer = torch.optim.AdamW(gru_baseline.parameters(), lr=settings.learning_rate)
    history: List[Dict[str, float]] = []
    generator = torch.Generator(device="cpu")
    generator.manual_seed(settings.seed + 1)
    total = int(tensors["states"].shape[0])
    agent.train()
    baseline.train()
    gru_baseline.train()
    for epoch in range(settings.imitation_epochs):
        losses = []
        baseline_losses = []
        gru_losses = []
        for indices in _batch_indices(total, settings.batch_size, generator, torch):
            index_device = indices.to(tensors["states"].device)
            states = tensors["states"].index_select(0, index_device)
            actions = tensors["actions"].index_select(0, index_device)
            images = tensors.get("images")
            image_batch = images.index_select(0, index_device) if images is not None else None
            prediction = agent(states, image_batch)["actions"][:, 0]
            loss = torch.nn.functional.mse_loss(prediction, actions)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
            optimizer.step()
            baseline_prediction = baseline(states)
            baseline_loss = torch.nn.functional.mse_loss(baseline_prediction, actions)
            baseline_optimizer.zero_grad(set_to_none=True)
            baseline_loss.backward()
            baseline_optimizer.step()
            gru_prediction = gru_baseline(states)["actions"][:, 0]
            gru_loss = torch.nn.functional.mse_loss(gru_prediction, actions)
            gru_optimizer.zero_grad(set_to_none=True)
            gru_loss.backward()
            gru_optimizer.step()
            losses.append(float(loss.detach().cpu()))
            baseline_losses.append(float(baseline_loss.detach().cpu()))
            gru_losses.append(float(gru_loss.detach().cpu()))
        history.append(
            {
                "epoch": float(epoch + 1),
                "loss": float(sum(losses) / max(1, len(losses))),
                "memoryless_loss": float(sum(baseline_losses) / max(1, len(baseline_losses))),
                "gru_loss": float(sum(gru_losses) / max(1, len(gru_losses))),
            }
        )
    agent.eval()
    baseline.eval()
    gru_baseline.eval()
    return history


def _distill_planner(
    agent: TarsEmbodiedAgent,
    world_model: LatentWorldModel,
    navigation: NavigationConfig,
    settings: EmbodiedTrainingConfig,
    device: str,
    torch: Any,
) -> Dict[str, Any]:
    if settings.planner_distillation_episodes == 0:
        return {"status": "disabled", "episodes": 0}
    states: List[np.ndarray] = []
    actions: List[Tuple[float, float]] = []
    shield = SafetyShield()
    agent.eval()
    world_model.eval()
    for offset in range(settings.planner_distillation_episodes):
        env = AdaptiveNavigationEnv(navigation, split="train", seed=settings.seed + 10000 + offset)
        try:
            observation, _ = env.reset(seed=settings.seed + 10000 + offset)
            agent.reset_memory()
            while True:
                decision = agent.act(observation, env, shield, world_model=world_model, use_planner=True)
                states.append(observation["state"].copy())
                actions.append(decision.approved_action)
                observation, _, terminated, truncated, _ = env.step(decision.approved_action)
                if terminated or truncated:
                    break
        finally:
            env.close()
    if not states:
        return {"status": "no_samples", "episodes": settings.planner_distillation_episodes}
    input_states = torch.as_tensor(np.asarray(states), dtype=torch.float32, device=device)
    target_actions = torch.as_tensor(np.asarray(actions), dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(agent.parameters(), lr=settings.learning_rate * 0.5)
    agent.train()
    output = agent(input_states)["actions"][:, 0]
    loss = torch.nn.functional.mse_loss(output, target_actions)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    agent.eval()
    return {"status": "completed", "episodes": settings.planner_distillation_episodes, "samples": len(states), "loss": float(loss.detach().cpu())}


def _run_shielded_ppo(navigation: NavigationConfig, settings: EmbodiedTrainingConfig, device: str) -> Dict[str, Any]:
    if settings.ppo_steps == 0:
        return {"status": "disabled", "steps": 0}
    try:
        import gymnasium as gym  # type: ignore
        from stable_baselines3 import PPO  # type: ignore
    except ImportError:
        return {
            "status": "unavailable_optional_dependency",
            "steps": settings.ppo_steps,
            "install": "python -m pip install -e .[embodied]",
        }

    class ShieldedNavigationEnv(gym.Env):
        metadata = {"render_modes": []}

        def __init__(self) -> None:
            self.inner = AdaptiveNavigationEnv(navigation, split="train", seed=settings.seed + 30000)
            self.shield = SafetyShield()
            self.action_space = self.inner.action_space
            self.observation_space = self.inner.observation_space

        def reset(self, *, seed: int | None = None, options: Dict[str, Any] | None = None):
            return self.inner.reset(seed=seed, options=options)

        def step(self, action):
            result = self.shield.filter(
                action,
                self.inner.position,
                self.inner.velocity,
                self.inner.obstacles,
                self.inner.config,
                self.inner.physics_profile,
            )
            observation, reward, terminated, truncated, info = self.inner.step(result.approved_action)
            info["shielded"] = result.shielded
            info["shield_reason"] = result.reason
            return observation, reward, terminated, truncated, info

        def close(self) -> None:
            self.inner.close()

    environment = ShieldedNavigationEnv()
    try:
        model = PPO(
            "MultiInputPolicy",
            environment,
            n_steps=min(256, max(32, settings.ppo_steps)),
            batch_size=min(64, max(16, settings.ppo_steps)),
            device=device,
            seed=settings.seed,
            verbose=0,
        )
        model.learn(total_timesteps=settings.ppo_steps)
        return {"status": "completed", "steps": settings.ppo_steps}
    finally:
        environment.close()


def _save_checkpoint(
    path: Optional[str],
    agent: TarsEmbodiedAgent,
    world_model: LatentWorldModel,
    baseline: MemorylessPolicy,
    gru_baseline: GRUPolicy,
    settings: EmbodiedTrainingConfig,
    navigation: NavigationConfig,
    world_history: List[Dict[str, float]],
    imitation_history: List[Dict[str, float]],
    distillation: Dict[str, Any],
    torch: Any,
) -> Optional[str]:
    if not path:
        return None
    target = Path(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        target = Path(tempfile.mkdtemp(prefix="tars_embodied_checkpoint_")) / target.name
    torch.save(
        {
            "format": "tars-embodied-v0",
            "agent_config": asdict(agent.config),
            "world_model_config": asdict(world_model.config),
            "navigation_config": asdict(navigation),
            "training_config": asdict(settings),
            "agent": agent.state_dict(),
            "world_model": world_model.state_dict(),
            "baseline": baseline.state_dict(),
            "gru": gru_baseline.state_dict(),
            "world_model_history": world_history,
            "imitation_history": imitation_history,
            "planner_distillation": distillation,
        },
        target,
    )
    return str(target)


def _restore_models(
    path: str,
    agent: TarsEmbodiedAgent,
    world_model: LatentWorldModel,
    baseline: MemorylessPolicy,
    gru_baseline: GRUPolicy,
    device: str,
    torch: Any,
) -> None:
    payload = torch.load(path, map_location=device)
    if payload.get("format") != "tars-embodied-v0":
        raise ValueError("resume checkpoint is not a TARS embodied v0 checkpoint")
    if payload.get("agent_config") != asdict(agent.config) or payload.get("world_model_config") != asdict(world_model.config):
        raise ValueError("resume checkpoint architecture does not match the requested training configuration")
    agent.load_state_dict(payload["agent"])
    world_model.load_state_dict(payload["world_model"])
    baseline.load_state_dict(payload["baseline"])
    if payload.get("gru"):
        gru_baseline.load_state_dict(payload["gru"])
    agent.checkpoint_id = str(path)
