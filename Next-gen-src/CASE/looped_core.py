"""
CASE-0.1: GPT-6 Astra Looped Latent Reasoning Core
=================================================
Source: Leaked and published mechanisms from OpenAI GPT-6 Astra (September 2026).
Implements internal multi-cycle test-time latent reasoning without emitting intermediate tokens:
  - Adaptive Computation Time (ACT / PonderNet) dynamic halting
  - Ponder cost regularizer penalizing unnecessary internal thinking cycles
  - Recurrent latent refinement over complex problem states
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .config import CASEConfig
from .ops import RMSNorm, SwiGLU


class LoopedReasoningBlock(nn.Module):
    """Single transition block inside the looped thinking core."""

    def __init__(self, cfg: CASEConfig):
        super().__init__()
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.transition = SwiGLU(cfg.d_model, cfg.d_model * 2, dropout=cfg.dropout)

    def forward(self, h: Tensor) -> Tensor:
        return h + self.transition(self.norm(h))


class LoopedCore(nn.Module):
    """
    GPT-6 Astra Style Looped Latent Transformer Core.
    Dynamically ponders across multiple recurrent cycles.
    """

    def __init__(self, cfg: CASEConfig):
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.max_loops = max(1, cfg.max_latent_loops)
        self.enabled = cfg.enable_looped_core and self.max_loops > 1

        if self.enabled:
            self.ponder_proj = nn.Linear(self.d_model, 1, bias=True)
            self.reasoning_block = LoopedReasoningBlock(cfg)
            # Initialize ponder bias so initial halting probability starts high (~0.8)
            nn.init.constant_(self.ponder_proj.bias, 1.5)
        else:
            self.ponder_proj = None
            self.reasoning_block = None

    def forward(
        self,
        h: Tensor,
        num_loops: Optional[int] = None,
    ) -> Tuple[Tensor, Tensor]:
        """
        Args:
            h: Latent representation (B, T, D)
            num_loops: Optional explicit loop override
        Returns:
            pondered_h: (B, T, D)
            ponder_loss: Scalar ponder cost penalty
        """
        if not self.enabled or (num_loops is not None and num_loops <= 1):
            return h, torch.tensor(0.0, device=h.device, dtype=h.dtype)

        K = num_loops or self.max_loops
        B, T, D = h.shape

        h_current = h
        accumulated_h = torch.zeros_like(h)
        halting_p = torch.zeros(B, T, 1, device=h.device, dtype=torch.float32)
        remainders = torch.ones(B, T, 1, device=h.device, dtype=torch.float32)
        ponder_steps = torch.zeros(B, T, 1, device=h.device, dtype=torch.float32)

        for k in range(1, K + 1):
            p_k = torch.sigmoid(self.ponder_proj(h_current)).float()  # (B, T, 1)

            if k == K:
                # Final step absorbs all remaining probability
                w_k = remainders
            else:
                w_k = p_k * remainders
                remainders = remainders * (1.0 - p_k)

            accumulated_h = accumulated_h + w_k.to(h.dtype) * h_current
            ponder_steps = ponder_steps + k * w_k

            if k < K:
                h_current = self.reasoning_block(h_current)

        ponder_loss = self.cfg.ponder_cost_weight * ponder_steps.mean()
        return accumulated_h, ponder_loss
