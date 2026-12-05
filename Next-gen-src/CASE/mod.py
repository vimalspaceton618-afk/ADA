"""
CASE-0.1: Mixture of Depths (MoD) Routing Engine
================================================
Source: Raposo et al. (Google DeepMind, arXiv:2404.02258)
Dynamically selects a fraction of tokens (e.g., 50% capacity) to route through
the wrapped block, while bypassing the rest through the residual identity stream.
Features:
  - Sigmoid-weighted residual connection preserving gradient continuity
  - Handles multi-output and state-cache returning submodules
  - Seamless single-step inference compatibility
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor


class MixtureOfDepths(nn.Module):
    """
    Mixture-of-Depths (MoD) dynamic token routing wrapper.
    """

    def __init__(
        self,
        block: nn.Module,
        d_model: int,
        capacity: float = 0.5,
    ):
        super().__init__()
        self.block = block
        self.d_model = d_model
        self.capacity = min(max(capacity, 0.05), 1.0)
        self.router = nn.Linear(d_model, 1, bias=False)

    def forward(
        self,
        x: Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> Tuple[Tensor, Any]:
        """
        Args:
            x: Input sequence (B, T, D)
            args/kwargs: Forwarded to wrapped block
        Returns:
            out: (B, T, D) with bypassed and processed tokens
            aux: Any auxiliary outputs from wrapped block
        """
        B, T, D = x.shape

        # If sequence is 1 token (autoregressive decoding), bypass routing and process directly
        if T <= 1 or self.capacity >= 1.0:
            block_out = self.block(x, *args, **kwargs)
            if isinstance(block_out, tuple):
                return block_out[0], block_out[1]
            return block_out, None

        k = max(1, int(T * self.capacity))

        # Compute routing scores
        scores = self.router(x).squeeze(-1)  # (B, T)
        _, top_idx = torch.topk(scores, k, dim=-1, sorted=False)
        weights = torch.sigmoid(scores.gather(1, top_idx))  # (B, k)

        # Sort indices to preserve temporal ordering during block computation
        top_idx_sorted, perm = top_idx.sort(dim=-1)
        weights_sorted = weights.gather(1, perm)

        # Gather selected tokens
        idx_exp = top_idx_sorted.unsqueeze(-1).expand(B, k, D)
        x_selected = x.gather(1, idx_exp)  # (B, k, D)

        # Execute block on selected tokens
        block_out = self.block(x_selected, *args, **kwargs)
        aux = None
        if isinstance(block_out, tuple):
            block_out, aux = block_out

        # Weighted residual combination
        x_processed = x_selected + (weights_sorted.unsqueeze(-1) * block_out)

        # Scatter back to full sequence
        out = x.clone()
        out.scatter_(1, idx_exp, x_processed)

        return out, aux
