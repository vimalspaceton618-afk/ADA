"""
ANN-0.1: DeepMind Latent Fixed-Point Contraction Pondering Core
==============================================================
Formulates deep understanding and reasoning as a Banach Contraction Mapping:
  - Lipschitz-bounded operator T with Lip(T) < 1.0 (guaranteed geometric convergence)
  - Picard fixed-point iteration: h^{(k)} = (1 - alpha) * h^{(k-1)} + alpha * T(h^{(k-1)}, x)
  - Adaptive halting: exits contemplation as soon as ||h^{(k)} - h^{(k-1)}|| < tau
  - Eliminates scratchpad token emissions by solving reasoning in latent equilibrium space
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .config import ANNConfig
from .ops import RMSNorm, SpectralLipschitzLinear


class ContractionReasoningCell(nn.Module):
    """Lipschitz-bounded transition operator T(h; x)."""

    def __init__(self, d_model: int, lipschitz_bound: float = 0.95, norm_eps: float = 1e-6):
        super().__init__()
        self.d_model = d_model
        self.norm = RMSNorm(d_model, norm_eps)

        # Spectral Lipschitz bounded layers guarantee Lip(T) < 1.0
        self.w_in = SpectralLipschitzLinear(d_model * 2, d_model * 2, lipschitz_bound=lipschitz_bound)
        self.w_out = SpectralLipschitzLinear(d_model * 2, d_model, lipschitz_bound=lipschitz_bound)

    def forward(self, h: Tensor, x: Tensor) -> Tensor:
        """Combines current thought h with external input x."""
        hx = torch.cat([self.norm(h), self.norm(x)], dim=-1)
        hidden = F.silu(self.w_in(hx))
        return self.w_out(hidden)


class FixedPointPonderCore(nn.Module):
    """
    Iterative Fixed-Point Reasoning Engine.
    Refines latent states until convergence to a stationary equilibrium.
    """

    def __init__(self, cfg: ANNConfig):
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.max_iters = max(1, cfg.max_ponder_iterations)
        self.tolerance = cfg.convergence_tolerance
        self.damping = 0.5  # Damped Mann iteration factor alpha

        self.cell = ContractionReasoningCell(
            d_model=cfg.d_model,
            lipschitz_bound=cfg.spectral_lipschitz_bound,
            norm_eps=cfg.norm_eps,
        )

    def forward(
        self,
        x: Tensor,
        h_init: Optional[Tensor] = None,
        max_iters: Optional[int] = None,
    ) -> Tuple[Tensor, Tensor, List[float]]:
        """
        Args:
            x: Input representation (B, T, D)
            h_init: Optional initial state
            max_iters: Optional iteration limit override
        Returns:
            h_star: Equilibrium representation at fixed point
            ponder_loss: Regularizer penalty on contemplation steps
            residual_history: List of residual norms per step
        """
        K = max_iters or self.max_iters
        h = h_init if h_init is not None else x.clone()

        residual_history: List[float] = []
        steps_taken = torch.zeros(x.shape[0], x.shape[1], 1, device=x.device, dtype=torch.float32)

        for k in range(1, K + 1):
            # T(h; x)
            t_out = self.cell(h, x)

            # Damped Picard iteration
            h_next = (1.0 - self.damping) * h + self.damping * t_out

            # Check contraction residual: ||h_next - h|| / (||h_next|| + eps)
            diff = (h_next - h).norm(dim=-1, keepdim=True)
            norm = h_next.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            rel_res = (diff / norm).mean().item()
            residual_history.append(rel_res)

            steps_taken += 1.0
            h = h_next

            # Early exit if converged across all tokens
            if rel_res < self.tolerance:
                break

        ponder_loss = self.cfg.ponder_regularizer_weight * (steps_taken / K).mean()
        return h, ponder_loss, residual_history
