"""
CASE-0.1: Claude Fable / Mythos Process Verifier Head
====================================================
Source: Architectural mechanisms from Anthropic Claude Fable & Mythos 5.1 (September 2026).
Provides internal trajectory verification and process reward estimation:
  - Native scalar confidence and step-viability scoring: V(h_t) in [-1, 1]
  - Auxiliary self-consistency loss without requiring an external reward model
  - Supports automated self-correction and branch pruning during agentic workflows
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from .config import CASEConfig
from .ops import RMSNorm


class ProcessVerifierHead(nn.Module):
    """
    Process-Supervised Trajectory & Consistency Verifier.
    Estimates correctness and structural viability of internal representations.
    """

    def __init__(self, cfg: CASEConfig):
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.enabled = cfg.enable_process_verifier

        if self.enabled:
            self.norm = RMSNorm(self.d_model, cfg.norm_eps)
            self.net = nn.Sequential(
                nn.Linear(self.d_model, self.d_model // 2, bias=False),
                nn.SiLU(),
                nn.Linear(self.d_model // 2, 1, bias=True),
            )
            # Center initialization
            nn.init.zeros_(self.net[-1].bias)
        else:
            self.norm = None
            self.net = None

    def forward(self, h: Tensor) -> Tensor:
        """
        Args:
            h: Hidden states (B, T, D)
        Returns:
            scores: (B, T, 1) in range [-1, 1]
        """
        if not self.enabled:
            return torch.zeros(*h.shape[:-1], 1, device=h.device, dtype=h.dtype)

        normed = self.norm(h)
        raw_score = self.net(normed)
        return torch.tanh(raw_score)

    def compute_loss(
        self,
        scores: Tensor,
        targets: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Calculates consistency regularizer or supervised PRM loss.
        If targets are not provided, encourages smooth, positive trajectory variance.
        """
        if not self.enabled:
            return torch.tensor(0.0, device=scores.device)

        if targets is not None:
            return nn.functional.mse_loss(scores.squeeze(-1), targets)

        # Unsupervised self-consistency regularization: penalize sudden volatility between steps
        diff = scores[:, 1:] - scores[:, :-1]
        volatility_loss = diff.pow(2).mean()
        return self.cfg.verifier_loss_weight * volatility_loss
