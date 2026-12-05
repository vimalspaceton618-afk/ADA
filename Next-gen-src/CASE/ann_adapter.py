"""
CASE-0.1 <-> ANN Integration Adapter
====================================
Bridges ANN's self-healing primitives (Bi-Level Adaptive Synapses, Homeostatic Scaling,
and Fixed-Point Contraction Pondering) into CASE-0.1 foundation models.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ANN import ANNConfig, BiLevelAdaptiveSynapse, FixedPointPonderCore
from .config import CASEConfig
from .ops import RMSNorm


class ANNSelfHealingFFN(nn.Module):
    """
    Self-Healing SwiGLU Feed-Forward Network for CASE-0.1.
    Replaces static linear layers with Bi-Level Adaptive Synapses.
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        ann_cfg = ANNConfig(d_model=d_model, target_variance=1.0)
        self.w_gate = BiLevelAdaptiveSynapse(d_model, d_ff, bias=False, cfg=ann_cfg)
        self.w_up = BiLevelAdaptiveSynapse(d_model, d_ff, bias=False, cfg=ann_cfg)
        self.w_down = BiLevelAdaptiveSynapse(d_ff, d_model, bias=False, cfg=ann_cfg)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        gate = F.silu(self.w_gate(x))
        up = self.w_up(x)
        return self.w_down(self.dropout(gate * up))


class ANNReasoningSuperBlock(nn.Module):
    """
    Combines CASE-0.1 Attention with ANN DeepMind Latent Fixed-Point Pondering.
    """

    def __init__(self, case_cfg: CASEConfig):
        super().__init__()
        self.norm = RMSNorm(case_cfg.d_model, case_cfg.norm_eps)
        ann_cfg = ANNConfig(
            d_model=case_cfg.d_model,
            spectral_lipschitz_bound=0.95,
            max_ponder_iterations=4,
            convergence_tolerance=1e-3,
        )
        self.ponder_core = FixedPointPonderCore(ann_cfg)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        h_norm = self.norm(x)
        h_star, ponder_loss, _ = self.ponder_core(h_norm)
        return x + h_star, ponder_loss
