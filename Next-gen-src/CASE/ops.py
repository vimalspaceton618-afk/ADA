"""
CASE-0.1: Mathematical & Numerical Operators
============================================
Production primitives with FP32 precision safeguards:
  - RMSNorm (bias-free, FP32 accumulator)
  - DecoupledRoPE (Rotary Position Embeddings for MLA decoupled keys/queries)
  - LogitSoftCap (Tanh logit stabilization)
  - SwiGLU FFN projection
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with FP32 internal precision."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        input_dtype = x.dtype
        x_fp32 = x.float()
        variance = x_fp32.pow(2).mean(-1, keepdim=True)
        normed = x_fp32 * torch.rsqrt(variance + self.eps)
        return (normed * self.weight.float()).to(input_dtype)


class DecoupledRoPE(nn.Module):
    """
    Decoupled Rotary Position Embedding for Multi-Head Latent Attention (MLA).
    Applied strictly to the decoupled position subspace (qk_rope_head_dim).
    """

    def __init__(
        self,
        dim: int,
        max_seq_len: int = 8192,
        theta: float = 500_000.0,
    ):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.theta = theta

        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # Precompute initial cache
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int):
        t = torch.arange(seq_len, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)  # (seq_len, dim // 2)
        cos = freqs.cos()
        sin = freqs.sin()
        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)

    def forward(
        self,
        x: Tensor,
        position_ids: Optional[Tensor] = None,
        offset: int = 0,
    ) -> Tensor:
        """
        Args:
            x: (B, T, H, d_R) or (B, T, d_R)
            position_ids: Optional (B, T)
            offset: Incremental offset for inference decoding
        """
        T = x.shape[1]
        if offset + T > self.cos_cached.shape[0]:
            self._build_cache(max(offset + T, self.max_seq_len * 2))

        if position_ids is not None:
            cos = self.cos_cached[position_ids].to(x.dtype)  # (B, T, d_R//2)
            sin = self.sin_cached[position_ids].to(x.dtype)
            if x.ndim == 4:
                cos = cos.unsqueeze(2)  # (B, T, 1, d_R//2)
                sin = sin.unsqueeze(2)
        else:
            cos = self.cos_cached[offset : offset + T].to(x.dtype)  # (T, d_R//2)
            sin = self.sin_cached[offset : offset + T].to(x.dtype)
            if x.ndim == 4:
                # (1, T, 1, d_R//2)
                cos = cos.unsqueeze(0).unsqueeze(2)
                sin = sin.unsqueeze(0).unsqueeze(2)
            elif x.ndim == 3:
                # (1, T, d_R//2)
                cos = cos.unsqueeze(0)
                sin = sin.unsqueeze(0)

        # Rotate half
        half = self.dim // 2
        x1, x2 = x[..., :half], x[..., half:]
        # (-x2, x1) rotation
        rotated = torch.cat([-x2, x1], dim=-1)
        cos_full = torch.cat([cos, cos], dim=-1)
        sin_full = torch.cat([sin, sin], dim=-1)

        return (x * cos_full) + (rotated * sin_full)


class LogitSoftCap(nn.Module):
    """Tanh logit soft-capping to eliminate logit explosion."""

    def __init__(self, cap: float = 30.0):
        super().__init__()
        self.cap = cap

    def forward(self, logits: Tensor) -> Tensor:
        if self.cap is None or self.cap <= 0.0:
            return logits
        return self.cap * torch.tanh(logits / self.cap)


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.0,
        bias: bool = False,
    ):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=bias)
        self.w_up = nn.Linear(d_model, d_ff, bias=bias)
        self.w_down = nn.Linear(d_ff, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        gate = F.silu(self.w_gate(x))
        up = self.w_up(x)
        return self.w_down(self.dropout(gate * up))
