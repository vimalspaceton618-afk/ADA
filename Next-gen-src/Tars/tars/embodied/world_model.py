"""Small latent world model and selective recurrent memory for TARS embodiment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple


try:
    import torch
    from torch import Tensor, nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - optional dependency boundary
    torch = None
    Tensor = Any
    nn = None
    F = None


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for tars.embodied.world_model")


@dataclass(frozen=True)
class WorldModelConfig:
    state_dim: int = 24
    action_dim: int = 2
    hidden_dim: int = 128
    latent_dim: int = 64
    use_pixels: bool = False


if nn is not None:

    class SelectiveStateMemory(nn.Module):
        """Input-conditioned recurrent state update, benchmarkable against a GRU."""

        def __init__(self, input_dim: int, hidden_dim: int) -> None:
            super().__init__()
            self.input_projection = nn.Linear(input_dim, hidden_dim)
            self.candidate = nn.Linear(hidden_dim * 2, hidden_dim)
            self.gate = nn.Linear(hidden_dim * 2, hidden_dim)
            self.hidden_dim = hidden_dim

        def forward(self, inputs: Tensor, hidden: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
            if inputs.ndim != 3:
                raise ValueError("inputs must have shape [batch, sequence, features]")
            batch, sequence, _ = inputs.shape
            state = hidden if hidden is not None else inputs.new_zeros((batch, self.hidden_dim))
            outputs = []
            for index in range(sequence):
                projected = torch.tanh(self.input_projection(inputs[:, index]))
                joined = torch.cat([projected, state], dim=-1)
                gate = torch.sigmoid(self.gate(joined))
                candidate = torch.tanh(self.candidate(joined))
                state = gate * state + (1.0 - gate) * candidate
                outputs.append(state)
            return torch.stack(outputs, dim=1), state


    class LatentWorldModel(nn.Module):
        """Predicts compact state transitions, reward, termination, and uncertainty."""

        def __init__(self, config: WorldModelConfig | None = None) -> None:
            super().__init__()
            self.config = config or WorldModelConfig()
            self.state_encoder = nn.Sequential(
                nn.Linear(self.config.state_dim, self.config.hidden_dim),
                nn.SiLU(),
                nn.Linear(self.config.hidden_dim, self.config.latent_dim),
            )
            self.image_encoder: nn.Module | None = None
            if self.config.use_pixels:
                self.image_encoder = nn.Sequential(
                    nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2),
                    nn.SiLU(),
                    nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                    nn.SiLU(),
                    nn.AdaptiveAvgPool2d(1),
                    nn.Flatten(),
                    nn.Linear(32, self.config.latent_dim),
                )
            self.memory = SelectiveStateMemory(self.config.latent_dim, self.config.hidden_dim)
            self.context_to_latent = nn.Linear(self.config.hidden_dim, self.config.latent_dim)
            transition_dim = self.config.latent_dim + self.config.action_dim
            self.transition = nn.Sequential(
                nn.Linear(transition_dim, self.config.hidden_dim),
                nn.SiLU(),
                nn.Linear(self.config.hidden_dim, self.config.latent_dim),
            )
            self.reward_head = nn.Sequential(
                nn.Linear(transition_dim, self.config.hidden_dim),
                nn.SiLU(),
                nn.Linear(self.config.hidden_dim, 1),
            )
            self.done_head = nn.Linear(transition_dim, 1)
            self.uncertainty_head = nn.Sequential(
                nn.Linear(transition_dim, self.config.hidden_dim),
                nn.SiLU(),
                nn.Linear(self.config.hidden_dim, 1),
            )

        def encode(self, states: Tensor, images: Optional[Tensor] = None) -> Tensor:
            original_shape = states.shape[:-1]
            flat_states = states.reshape(-1, states.shape[-1])
            latent = self.state_encoder(flat_states)
            if self.image_encoder is not None and images is not None:
                flat_images = images.reshape(-1, *images.shape[-3:]).float() / 255.0
                latent = latent + self.image_encoder(flat_images)
            return latent.reshape(*original_shape, self.config.latent_dim)

        def predict(
            self,
            states: Tensor,
            actions: Tensor,
            images: Optional[Tensor] = None,
            hidden: Optional[Tensor] = None,
        ) -> Dict[str, Tensor]:
            state_sequence = states.unsqueeze(1) if states.ndim == 2 else states
            action_sequence = actions.unsqueeze(1) if actions.ndim == 2 else actions
            latent = self.encode(state_sequence, images)
            context, hidden = self.memory(latent, hidden)
            current = self.context_to_latent(context)
            joined = torch.cat([current, action_sequence], dim=-1)
            delta = self.transition(joined)
            return {
                "next_latent": current + delta,
                "reward": self.reward_head(joined),
                "done_logits": self.done_head(joined),
                "uncertainty": F.softplus(self.uncertainty_head(joined)),
                "hidden": hidden,
            }

        def loss(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
            prediction = self.predict(batch["states"], batch["actions"], batch.get("images"))
            target_latent = self.encode(batch["next_states"], batch.get("next_images")).detach()
            if target_latent.ndim == 2:
                target_latent = target_latent.unsqueeze(1)
            target_reward = batch["rewards"].unsqueeze(1) if batch["rewards"].ndim == 2 else batch["rewards"]
            target_done = batch["dones"].unsqueeze(1) if batch["dones"].ndim == 2 else batch["dones"]
            transition_loss = F.mse_loss(prediction["next_latent"], target_latent)
            reward_loss = F.mse_loss(prediction["reward"], target_reward)
            done_loss = F.binary_cross_entropy_with_logits(prediction["done_logits"], target_done)
            uncertainty_target = (prediction["next_latent"].detach() - target_latent).pow(2).mean(dim=-1, keepdim=True)
            uncertainty_loss = F.mse_loss(prediction["uncertainty"], uncertainty_target)
            total = transition_loss + reward_loss + done_loss + 0.1 * uncertainty_loss
            return {
                "loss": total,
                "transition_loss": transition_loss,
                "reward_loss": reward_loss,
                "done_loss": done_loss,
                "uncertainty_loss": uncertainty_loss,
            }

        def imagine(self, latent: Tensor, actions: Tensor, discount: float = 0.98) -> Tuple[Tensor, Tensor]:
            """Evaluate candidate action sequences without touching the environment."""

            if actions.ndim != 3:
                raise ValueError("actions must have shape [candidates, horizon, action_dim]")
            current = latent
            returns = latent.new_zeros((actions.shape[0],))
            uncertainty = latent.new_zeros((actions.shape[0],))
            alive = latent.new_ones((actions.shape[0],))
            for index in range(actions.shape[1]):
                joined = torch.cat([current, actions[:, index]], dim=-1)
                current = current + self.transition(joined)
                reward = self.reward_head(joined).squeeze(-1)
                done = torch.sigmoid(self.done_head(joined).squeeze(-1))
                uncertainty = uncertainty + F.softplus(self.uncertainty_head(joined).squeeze(-1))
                returns = returns + (discount ** index) * alive * reward
                alive = alive * (1.0 - done)
            return returns, uncertainty


else:  # pragma: no cover - optional dependency boundary

    class SelectiveStateMemory:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()

    class LatentWorldModel:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()
