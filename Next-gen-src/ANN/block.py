"""
ANN-0.1: Unified Adaptive Neural Block
======================================
Combines:
  - Bi-Level Adaptive Synapse feedforward processing with homeostatic scaling
  - DeepMind Latent Fixed-Point Contraction Pondering
  - Pre-Norm residual architecture with FP32 normalization
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from .config import ANNConfig
from .ops import RMSNorm
from .reasoning import FixedPointPonderCore
from .synapse import BiLevelAdaptiveSynapse


class ANNBlock(nn.Module):
    """
    Self-Healing Adaptive Neural Block.
    """

    def __init__(self, cfg: ANNConfig):
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model

        # Normalization
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)

        # Bi-Level Adaptive Synapses (FFN)
        self.w1 = BiLevelAdaptiveSynapse(cfg.d_model, cfg.d_model * 2, bias=False, cfg=cfg)
        self.act = nn.SiLU()
        self.w2 = BiLevelAdaptiveSynapse(cfg.d_model * 2, cfg.d_model, bias=False, cfg=cfg)

        # DeepMind Fixed-Point Contraction Pondering Core
        if cfg.enable_fixed_point_reasoning:
            self.ponder_core = FixedPointPonderCore(cfg)
        else:
            self.ponder_core = None

        self.dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else nn.Identity()

    def forward(
        self,
        x: Tensor,
        max_ponder_iters: Optional[int] = None,
    ) -> Tuple[Tensor, Tensor, List[float]]:
        """
        Args:
            x: (B, T, D)
        Returns:
            out: (B, T, D)
            ponder_loss: Regularizer penalty on contemplation
            residuals: Contraction convergence residuals
        """
        # 1. Adaptive Synapse FFN Pass
        h = self.norm1(x)
        h_ffn = self.w2(self.act(self.w1(h)))
        x = x + self.dropout(h_ffn)

        # 2. DeepMind Latent Fixed-Point Reasoning Pass
        ponder_loss = torch.tensor(0.0, device=x.device, dtype=x.dtype)
        residuals: List[float] = []

        if self.ponder_core is not None:
            h_norm = self.norm2(x)
            h_pondered, ponder_loss, residuals = self.ponder_core(h_norm, max_iters=max_ponder_iters)
            x = x + self.dropout(h_pondered)

        return x, ponder_loss, residuals
