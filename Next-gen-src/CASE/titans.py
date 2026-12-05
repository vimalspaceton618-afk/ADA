"""
CASE-0.1: Google Titans Test-Time Neural Long-Term Memory (LMM)
===============================================================
Source: Behrouz, Zhong, & Mirrokni (Google Research, arXiv:2501.00663)
Implements test-time learning via associative gradient descent:
  - Surprise-driven memory updates: grad_M = 2 * (M_{t-1} @ k_t - v_t) * k_t^T
  - Data-dependent forgetting gates (alpha_t) and surprise learning rates (eta_t)
  - MAG (Memory as Gate), MAC (Memory as Context), and MAL (Memory as Layer) modes
  - O(1) state caching for step-by-step autoregressive generation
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


class TitansMemory(nn.Module):
    """
    Test-Time Neural Long-Term Memory Module.
    Maintains an evolving associative weight matrix M_t via online gradient descent.
    """

    def __init__(self, cfg: CASEConfig):
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.d_mem = cfg.titans_d_mem
        self.mode = cfg.titans_mode.lower()

        # Associative projections
        self.w_k = nn.Linear(self.d_model, self.d_mem, bias=False)
        self.w_v = nn.Linear(self.d_model, self.d_mem, bias=False)
        self.w_q = nn.Linear(self.d_model, self.d_mem, bias=False)

        self.k_norm = RMSNorm(self.d_mem, cfg.norm_eps)
        self.q_norm = RMSNorm(self.d_mem, cfg.norm_eps)

        # Adaptive forgetting gate (alpha) and surprise learning rate (eta)
        self.w_alpha = nn.Linear(self.d_model, 1, bias=True)
        self.w_eta = nn.Linear(self.d_model, 1, bias=True)

        # Initialize gate biases for stability
        nn.init.constant_(self.w_alpha.bias, math.log(cfg.titans_decay_init / (1 - cfg.titans_decay_init + 1e-6)))
        nn.init.constant_(self.w_eta.bias, math.log(cfg.titans_lr_init / (1 - cfg.titans_lr_init + 1e-6)))

        # Output projection
        self.out_proj = nn.Linear(self.d_mem, self.d_model, bias=False)

        # MAG fusion gate
        if self.mode == "mag":
            self.gate_proj = nn.Linear(self.d_model + self.d_model, self.d_model, bias=True)

    def forward(
        self,
        x: Tensor,
        memory_state: Optional[Tensor] = None,
        attn_out: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """
        Args:
            x: Input sequence (B, T, D)
            memory_state: Optional prior memory matrix (B, d_mem, d_mem)
            attn_out: Optional attention output (B, T, D) for MAG gating
        Returns:
            fused_out: (B, T, D)
            new_memory_state: (B, d_mem, d_mem)
        """
        B, T, D = x.shape
        dm = self.d_mem

        # Project key, value, query
        k = F.normalize(self.k_norm(self.w_k(x)), dim=-1)  # (B, T, dm) unit keys
        v = self.w_v(x)                                    # (B, T, dm)
        q = self.q_norm(self.w_q(x))                       # (B, T, dm)

        alpha = torch.sigmoid(self.w_alpha(x))             # (B, T, 1) forgetting rate
        eta = torch.sigmoid(self.w_eta(x))                 # (B, T, 1) surprise rate

        if memory_state is None:
            M = x.new_zeros(B, dm, dm, dtype=torch.float32)
        else:
            M = memory_state.float()

        # Sequential test-time associative gradient descent
        y_mem_list = []
        k_f, v_f, q_f = k.float(), v.float(), q.float()

        for t in range(T):
            k_t = k_f[:, t, :, None]   # (B, dm, 1)
            v_t = v_f[:, t, :, None]   # (B, dm, 1)
            q_t = q_f[:, t, :, None]   # (B, dm, 1)
            a_t = alpha[:, t, :, None] # (B, 1, 1)
            e_t = eta[:, t, :, None]   # (B, 1, 1)

            # Associative prediction & surprise error: e = v_t - M_{t-1} @ k_t
            pred = torch.bmm(M, k_t)   # (B, dm, 1)
            err = v_t - pred           # (B, dm, 1)

            # Online gradient update: M_t = (1 - alpha_t) * M_{t-1} + 2 * eta_t * (err @ k_t^T)
            grad_update = torch.bmm(err, k_t.transpose(1, 2))  # (B, dm, dm)
            M = (1.0 - a_t) * M + 2.0 * e_t * grad_update

            # Retrieve memory for query
            retrieval = torch.bmm(M, q_t).squeeze(-1)  # (B, dm)
            y_mem_list.append(retrieval)

        y_mem = torch.stack(y_mem_list, dim=1).to(x.dtype)  # (B, T, dm)
        y_proj = self.out_proj(y_mem)                       # (B, T, D)

        if self.mode == "mag" and attn_out is not None:
            # Memory as Gate: blend attention and memory
            gate_input = torch.cat([attn_out, y_proj], dim=-1)
            gate = torch.sigmoid(self.gate_proj(gate_input))
            fused = gate * attn_out + (1.0 - gate) * y_proj
            return fused, M.to(x.dtype)

        # Fallback to direct output
        return y_proj, M.to(x.dtype)

    def step_inference(
        self,
        x_t: Tensor,
        memory_state: Tensor,
        attn_out_t: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """O(dm^2) constant-time inference step."""
        B, _, D = x_t.shape
        dm = self.d_mem

        k = F.normalize(self.k_norm(self.w_k(x_t)), dim=-1)[:, 0, :, None].float() # (B, dm, 1)
        v = self.w_v(x_t)[:, 0, :, None].float()                                    # (B, dm, 1)
        q = self.q_norm(self.w_q(x_t))[:, 0, :, None].float()                      # (B, dm, 1)

        alpha = torch.sigmoid(self.w_alpha(x_t))[:, 0, :, None].float()            # (B, 1, 1)
        eta = torch.sigmoid(self.w_eta(x_t))[:, 0, :, None].float()                # (B, 1, 1)

        M = memory_state.float()
        pred = torch.bmm(M, k)
        err = v - pred
        grad_update = torch.bmm(err, k.transpose(1, 2))
        new_M = (1.0 - alpha) * M + 2.0 * eta * grad_update

        retrieval = torch.bmm(new_M, q).squeeze(-1)  # (B, dm)
        y_proj = self.out_proj(retrieval.to(x_t.dtype)).unsqueeze(1)  # (B, 1, D)

        if self.mode == "mag" and attn_out_t is not None:
            gate_input = torch.cat([attn_out_t, y_proj], dim=-1)
            gate = torch.sigmoid(self.gate_proj(gate_input))
            fused = gate * attn_out_t + (1.0 - gate) * y_proj
            return fused, new_M.to(x_t.dtype)

        return y_proj, new_M.to(x_t.dtype)
