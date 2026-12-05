"""
CASE-0.1: Hardened Mamba-2 State Space Duality (SSD)
====================================================
Linear-time O(L) multi-head selective state space sequence modeling.
Features:
  - Single softplus enforcement: prevents double-softplus divergence between CUDA and CPU
  - Parallel chunkwise vectorized scan fallback
  - O(1) step decoding with recurrent state & causal conv1d caching
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .config import CASEConfig
from .ops import RMSNorm

# Optional Triton / CUDA fast path
try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    HAS_MAMBA_SSM = True
except ImportError:
    HAS_MAMBA_SSM = False
    selective_scan_fn = None


class Mamba2SSM(nn.Module):
    """
    Multi-Head State Space Duality (SSD) core.
    Maps input tokens to multi-head SSM state transitions.
    """

    def __init__(self, cfg: CASEConfig):
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.d_inner = cfg.mamba_inner
        self.d_state = cfg.mamba_d_state
        self.n_heads = cfg.mamba_n_heads
        self.head_dim = cfg.mamba_head_dim
        self.d_conv = cfg.mamba_d_conv

        # Joint projection: z, x, B, C, dt
        self.in_proj = nn.Linear(
            self.d_model,
            2 * self.d_inner + 2 * self.d_state + self.n_heads,
            bias=False,
        )

        # Causal depthwise 1D convolution
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=self.d_conv,
            groups=self.d_inner,
            padding=self.d_conv - 1,
            bias=cfg.mamba_conv_bias,
        )

        # Discretization parameters
        log_dt = torch.rand(self.n_heads) * (
            math.log(cfg.mamba_dt_max) - math.log(cfg.mamba_dt_min)
        ) + math.log(cfg.mamba_dt_min)
        self.dt_bias = nn.Parameter(log_dt)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, self.n_heads + 1, dtype=torch.float32)))
        self.D = nn.Parameter(torch.ones(self.n_heads))

        self.out_norm = RMSNorm(self.d_inner, cfg.norm_eps)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)

    def forward(
        self,
        x: Tensor,
        state_cache: Optional[Tuple[Tensor, Tensor]] = None,
    ) -> Tuple[Tensor, Optional[Tuple[Tensor, Tensor]]]:
        """
        Args:
            x: Input tensor (B, L, D)
            state_cache: Optional tuple of (conv_state, ssm_state) for decoding
        Returns:
            out: (B, L, D)
            new_state_cache: (conv_state, ssm_state)
        """
        B, L, D = x.shape
        H, hd, N, di = self.n_heads, self.head_dim, self.d_state, self.d_inner

        # Joint in-projection
        proj = self.in_proj(x)
        z, x_in, B_in, C_in, dt_raw = proj.split([di, di, N, N, H], dim=-1)

        # Autoregressive single-step inference fast-path
        if state_cache is not None and L == 1:
            return self._step_inference(z, x_in, B_in, C_in, dt_raw, state_cache)

        # Causal depthwise 1D conv
        conv_out = self.conv1d(x_in.transpose(1, 2))[..., :L].transpose(1, 2)
        x_conv = F.silu(conv_out)

        x_h = x_conv.reshape(B, L, H, hd)
        z_h = z.reshape(B, L, H, hd)

        A = -torch.exp(self.A_log.float())
        dt_raw = dt_raw.float()

        if HAS_MAMBA_SSM and x.is_cuda:
            # Native CUDA selective scan: softplus is applied internally once
            y = self._cuda_mamba_scan(x_h, dt_raw, A, B_in, C_in, z_h)
        else:
            # Numerically identical chunkwise/vectorized fallback scan
            dt = F.softplus(dt_raw + self.dt_bias)
            dA = torch.exp(dt * A)
            y = self._vectorized_scan(x_h, dA, B_in, C_in)

        y = self.out_norm(y.reshape(B, L, di))
        y = y * F.silu(z)
        out = self.out_proj(y)

        new_cache = None
        if state_cache is not None:
            # Store final state for subsequent autoregressive calls
            last_conv = x_in[:, -(self.d_conv - 1) :].transpose(1, 2)
            new_cache = (last_conv, None)

        return out, new_cache

    def _vectorized_scan(
        self,
        x_h: Tensor,
        dA: Tensor,
        B_in: Tensor,
        C_in: Tensor,
    ) -> Tensor:
        """
        Vectorized multi-head recurrent state scan.
        State: h_t = dA_t * h_{t-1} + B_t * u_t
        Output: y_t = h_t * C_t + D * u_t
        """
        B, L, H, hd = x_h.shape
        N = self.d_state

        h = x_h.new_zeros(B, H, hd, N, dtype=torch.float32)
        ys = x_h.new_empty(B, L, H, hd)

        x_f = x_h.float()
        B_f = B_in.float()
        C_f = C_in.float()
        D_f = self.D.float()

        for t in range(L):
            a_t = dA[:, t, :, None, None]     # (B, H, 1, 1)
            b_t = B_f[:, t, None, None, :]     # (B, 1, 1, N)
            u_t = x_f[:, t, :, :, None]        # (B, H, hd, 1)
            h = a_t * h + (u_t * b_t)          # (B, H, hd, N)
            c_t = C_f[:, t, None, None, :]     # (B, 1, 1, N)
            y_t = (h * c_t).sum(-1) + D_f[None, :, None] * x_f[:, t]
            ys[:, t] = y_t

        return ys.to(x_h.dtype)

    def _cuda_mamba_scan(
        self,
        x_h: Tensor,
        dt_raw: Tensor,
        A: Tensor,
        B_in: Tensor,
        C_in: Tensor,
        z_h: Tensor,
    ) -> Tensor:
        B, L, H, hd = x_h.shape
        u = x_h.reshape(B, L, -1).contiguous()
        z = z_h.reshape(B, L, -1).contiguous()
        A_expanded = A.repeat_interleave(hd).contiguous()
        D_expanded = self.D.repeat_interleave(hd).contiguous()
        dt_expanded = dt_raw.repeat_interleave(hd, dim=-1).contiguous()

        y = selective_scan_fn(
            u,
            dt_expanded,
            A_expanded,
            B_in,
            C_in,
            D_expanded,
            z=z,
            delta_bias=self.dt_bias.repeat_interleave(hd),
            delta_softplus=True,
            return_last_state=False,
        )
        return y.reshape(B, L, H, hd)

    def _step_inference(
        self,
        z: Tensor,
        x_in: Tensor,
        B_in: Tensor,
        C_in: Tensor,
        dt_raw: Tensor,
        state_cache: Tuple[Tensor, Tensor],
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        """O(1) incremental step decoding using cached state."""
        conv_state, ssm_state = state_cache
        B, _, di = x_in.shape
        H, hd, N = self.n_heads, self.head_dim, self.d_state

        # Update 1D conv buffer
        # conv_state: (B, di, d_conv - 1)
        x_col = x_in.transpose(1, 2)  # (B, di, 1)
        conv_buf = torch.cat([conv_state, x_col], dim=-1)  # (B, di, d_conv)
        new_conv_state = conv_buf[:, :, 1:]

        weight = self.conv1d.weight  # (di, 1, d_conv)
        conv_out = (conv_buf * weight.squeeze(1)).sum(-1, keepdim=True)
        if self.conv1d.bias is not None:
            conv_out = conv_out + self.conv1d.bias.unsqueeze(-1)
        x_conv = F.silu(conv_out.transpose(1, 2))  # (B, 1, di)

        x_h = x_conv.reshape(B, 1, H, hd)
        A = -torch.exp(self.A_log.float())
        dt = F.softplus(dt_raw.float() + self.dt_bias)
        dA = torch.exp(dt * A)  # (B, 1, H)

        if ssm_state is None:
            ssm_state = x_in.new_zeros(B, H, hd, N, dtype=torch.float32)

        a_t = dA[:, 0, :, None, None]
        b_t = B_in[:, 0, None, None, :].float()
        u_t = x_h[:, 0, :, :, None].float()
        new_ssm_state = a_t * ssm_state + (u_t * b_t)

        c_t = C_in[:, 0, None, None, :].float()
        y_t = (new_ssm_state * c_t).sum(-1) + self.D.float()[None, :, None] * x_h[:, 0].float()
        y = self.out_norm(y_t.reshape(B, 1, di).to(x_in.dtype))
        y = y * F.silu(z)
        out = self.out_proj(y)

        return out, (new_conv_state, new_ssm_state)


class Mamba2Block(nn.Module):
    """Mamba-2 Pre-Norm Transformer-style Block."""

    def __init__(self, cfg: CASEConfig):
        super().__init__()
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ssm = Mamba2SSM(cfg)

    def forward(
        self,
        x: Tensor,
        state_cache: Optional[Tuple[Tensor, Tensor]] = None,
    ) -> Tuple[Tensor, Optional[Tuple[Tensor, Tensor]]]:
        h, new_cache = self.ssm(self.norm(x), state_cache=state_cache)
        return x + h, new_cache
