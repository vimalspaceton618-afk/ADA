"""Recurrent embodied policy and bounded world-model planner for TARS."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from .contracts import ActionDecision
from .environment import AdaptiveNavigationEnv
from .shield import SafetyShield
from .world_model import LatentWorldModel, SelectiveStateMemory, WorldModelConfig, _require_torch


try:
    import torch
    from torch import Tensor, nn
except ImportError:  # pragma: no cover - optional dependency boundary
    torch = None
    Tensor = Any
    nn = None


@dataclass(frozen=True)
class AgentConfig:
    state_dim: int = 24
    action_dim: int = 2
    hidden_dim: int = 128
    use_pixels: bool = False
    planner_candidates: int = 64
    planner_horizon: int = 16
    planner_elites: int = 8
    planner_iterations: int = 3


if nn is not None:

    class _ImageEncoder(nn.Module):
        def __init__(self, hidden_dim: int) -> None:
            super().__init__()
            self.layers = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2),
                nn.SiLU(),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                nn.SiLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(32, hidden_dim),
            )

        def forward(self, images: Tensor) -> Tensor:
            return self.layers(images.float() / 255.0)


    class MemorylessPolicy(nn.Module):
        """Behavior-cloning baseline used to test whether recurrent memory helps."""

        def __init__(self, config: AgentConfig | None = None) -> None:
            super().__init__()
            self.config = config or AgentConfig()
            self.network = nn.Sequential(
                nn.Linear(self.config.state_dim, self.config.hidden_dim),
                nn.SiLU(),
                nn.Linear(self.config.hidden_dim, self.config.hidden_dim),
                nn.SiLU(),
                nn.Linear(self.config.hidden_dim, self.config.action_dim),
                nn.Tanh(),
            )

        def forward(self, states: Tensor) -> Tensor:
            return self.network(states)


    class GRUPolicy(nn.Module):
        """Recurrent ablation baseline for the selective-memory TARS policy."""

        def __init__(self, config: AgentConfig | None = None) -> None:
            super().__init__()
            self.config = config or AgentConfig()
            self.encoder = nn.Sequential(
                nn.Linear(self.config.state_dim, self.config.hidden_dim),
                nn.SiLU(),
            )
            self.gru = nn.GRU(self.config.hidden_dim, self.config.hidden_dim, batch_first=True)
            self.actor = nn.Sequential(nn.Linear(self.config.hidden_dim, self.config.action_dim), nn.Tanh())
            self._hidden: Optional[Tensor] = None

        def forward(self, states: Tensor, hidden: Optional[Tensor] = None) -> Dict[str, Tensor]:
            sequence = states.unsqueeze(1) if states.ndim == 2 else states
            encoded = self.encoder(sequence)
            output, next_hidden = self.gru(encoded, hidden)
            return {"actions": self.actor(output), "hidden": next_hidden}

        def reset_memory(self) -> None:
            self._hidden = None


    class TarsEmbodiedAgent(nn.Module):
        """Policy with selective memory, value estimates, and bounded imagined planning."""

        def __init__(self, config: AgentConfig | None = None) -> None:
            super().__init__()
            self.config = config or AgentConfig()
            self.state_encoder = nn.Sequential(
                nn.Linear(self.config.state_dim, self.config.hidden_dim),
                nn.SiLU(),
                nn.Linear(self.config.hidden_dim, self.config.hidden_dim),
            )
            self.image_encoder: nn.Module | None = _ImageEncoder(self.config.hidden_dim) if self.config.use_pixels else None
            self.memory = SelectiveStateMemory(self.config.hidden_dim, self.config.hidden_dim)
            self.actor = nn.Sequential(
                nn.Linear(self.config.hidden_dim, self.config.hidden_dim),
                nn.SiLU(),
                nn.Linear(self.config.hidden_dim, self.config.action_dim),
                nn.Tanh(),
            )
            self.value_head = nn.Sequential(
                nn.Linear(self.config.hidden_dim, self.config.hidden_dim),
                nn.SiLU(),
                nn.Linear(self.config.hidden_dim, 1),
            )
            self._hidden: Optional[Tensor] = None
            self.model_id = "tars-embodied-selective-memory-v0"
            self.checkpoint_id: Optional[str] = None

        def forward(
            self,
            states: Tensor,
            images: Optional[Tensor] = None,
            hidden: Optional[Tensor] = None,
        ) -> Dict[str, Tensor]:
            sequence = states.unsqueeze(1) if states.ndim == 2 else states
            shape = sequence.shape
            encoded = self.state_encoder(sequence.reshape(-1, shape[-1])).reshape(
                shape[0], shape[1], self.config.hidden_dim
            )
            if self.image_encoder is not None and images is not None:
                image_sequence = images.unsqueeze(1) if images.ndim == 4 else images
                image_features = self.image_encoder(
                    image_sequence.reshape(-1, *image_sequence.shape[-3:])
                ).reshape(shape[0], shape[1], self.config.hidden_dim)
                encoded = encoded + image_features
            memory, next_hidden = self.memory(encoded, hidden)
            return {
                "actions": self.actor(memory),
                "values": self.value_head(memory).squeeze(-1),
                "hidden": next_hidden,
            }

        def reset_memory(self) -> None:
            self._hidden = None

        @torch.no_grad()
        def act(
            self,
            observation: Dict[str, np.ndarray],
            environment: AdaptiveNavigationEnv,
            shield: SafetyShield,
            world_model: Optional[LatentWorldModel] = None,
            use_planner: bool = True,
        ) -> ActionDecision:
            device = next(self.parameters()).device
            state = torch.as_tensor(observation["state"], dtype=torch.float32, device=device).view(1, 1, -1)
            image = None
            if self.image_encoder is not None:
                image = torch.as_tensor(observation["image"], dtype=torch.uint8, device=device).view(1, 1, *observation["image"].shape)
            output = self.forward(state, image, self._hidden)
            self._hidden = output["hidden"]
            policy_action = output["actions"][0, -1].detach().cpu().tolist()
            predicted_value = float(output["values"][0, -1].detach().cpu())
            proposed = (float(policy_action[0]), float(policy_action[1]))
            uncertainty = 0.0
            planner_mode = "recurrent_policy"
            if world_model is not None:
                model_state = state[:, -1]
                prediction = world_model.predict(model_state, torch.as_tensor(proposed, device=device).view(1, -1))
                uncertainty = float(prediction["uncertainty"][0, -1, 0].detach().cpu())
                if use_planner:
                    planned, planned_value, planned_uncertainty = self.plan(model_state, world_model)
                    proposed = planned
                    predicted_value = planned_value
                    uncertainty = planned_uncertainty
                    planner_mode = "world_model_cem"
            result = shield.filter(
                proposed,
                environment.position,
                environment.velocity,
                environment.obstacles,
                environment.config,
                environment.physics_profile,
                uncertainty,
            )
            return ActionDecision(
                proposed_action=proposed,
                approved_action=result.approved_action,
                planner_mode=planner_mode,
                predicted_value=predicted_value,
                uncertainty=uncertainty,
                shielded=result.shielded,
                shield_reason=result.reason,
                model_id=self.model_id,
                checkpoint_id=self.checkpoint_id,
            )

        @torch.no_grad()
        def plan(self, state: Tensor, world_model: LatentWorldModel) -> Tuple[Tuple[float, float], float, float]:
            """Run a bounded cross-entropy-method search inside the learned world model."""

            device = state.device
            latent = world_model.encode(state)
            if latent.ndim == 3:
                latent = latent[:, -1]
            mean = torch.zeros(self.config.planner_horizon, self.config.action_dim, device=device)
            deviation = torch.full_like(mean, 0.7)
            best_value = float("-inf")
            best_uncertainty = 0.0
            for _ in range(self.config.planner_iterations):
                actions = torch.tanh(
                    mean.unsqueeze(0)
                    + deviation.unsqueeze(0)
                    * torch.randn(
                        self.config.planner_candidates,
                        self.config.planner_horizon,
                        self.config.action_dim,
                        device=device,
                    )
                )
                returns, uncertainty = world_model.imagine(
                    latent.expand(self.config.planner_candidates, -1), actions
                )
                scores = returns - uncertainty
                elite_indices = torch.topk(scores, self.config.planner_elites).indices
                elites = actions.index_select(0, elite_indices)
                mean = elites.mean(dim=0)
                deviation = elites.std(dim=0, unbiased=False).clamp_min(0.05)
                best_index = int(scores.argmax().item())
                best_value = float(returns[best_index].detach().cpu())
                best_uncertainty = float(uncertainty[best_index].detach().cpu())
            selected = mean[0].detach().cpu().tolist()
            return (float(selected[0]), float(selected[1])), best_value, best_uncertainty

        def metadata(self) -> Dict[str, Any]:
            return {"model_id": self.model_id, "checkpoint_id": self.checkpoint_id, "config": asdict(self.config)}


else:  # pragma: no cover - optional dependency boundary

    class MemorylessPolicy:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()

    class GRUPolicy:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()

    class TarsEmbodiedAgent:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()
