"""
CASE-0.1: DeepSeek-V3 Fine-Grained Mixture of Experts (MoE)
===========================================================
Source: DeepSeek-V3 Architecture Technical Report (DeepSeek-AI 2024/2025)
Features:
  - Shared experts: N_shared always-active dense experts serving as semantic anchors
  - Fine-grained routed experts: 64 to 256 experts with top-k selection
  - Zero-auxiliary-loss load balancing via online dynamic router bias correction
  - Router z-loss stabilization
  - Vectorized scatter-gather expert dispatch
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .config import CASEConfig
from .ops import RMSNorm, SwiGLU


class Expert(nn.Module):
    """Single Fine-Grained SwiGLU Expert."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.ffn(x)


class SharedExpert(nn.Module):
    """Always-active shared expert bank."""

    def __init__(self, d_model: int, d_ff: int, n_shared: int = 2, dropout: float = 0.0):
        super().__init__()
        shared_dim = d_ff * n_shared
        self.ffn = SwiGLU(d_model, shared_dim, dropout=dropout, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.ffn(x)


class DeepSeekMoE(nn.Module):
    """
    DeepSeek-V3 Fine-Grained MoE with zero auxiliary loss load balancing.
    """

    def __init__(self, cfg: CASEConfig):
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.n_experts = cfg.n_experts
        self.n_active = cfg.n_active_experts
        self.bias_lr = cfg.moe_bias_lr
        self.jitter_noise = cfg.moe_router_jitter_noise
        self.z_loss_coeff = cfg.z_loss_coeff

        self.router = nn.Linear(self.d_model, self.n_experts, bias=False)

        # Fine-grained routed experts
        self.experts = nn.ModuleList([
            Expert(self.d_model, cfg.moe_d_ff, cfg.dropout)
            for _ in range(self.n_experts)
        ])

        # Always-active shared experts
        self.shared_experts = SharedExpert(
            self.d_model, cfg.moe_d_ff, cfg.n_shared_experts, cfg.dropout
        )

        # Buffers for dynamic bias and load tracking (not trained by optimizer)
        self.register_buffer("expert_bias", torch.zeros(self.n_experts))
        self.register_buffer("expert_load", torch.zeros(self.n_experts))

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Args:
            x: Input tensor (B, T, D)
        Returns:
            out: (B, T, D)
            z_loss: Router logit z-loss
            load_entropy: Entropy of routing distribution
        """
        B, T, D = x.shape
        n_tokens = B * T
        x_flat = x.reshape(n_tokens, D)

        # Compute raw routing logits
        raw_logits = self.router(x_flat)  # (n_tokens, n_experts)

        # Router z-loss
        z_loss = torch.tensor(0.0, device=x.device, dtype=x.dtype)
        if self.training and self.z_loss_coeff > 0:
            z_loss = self.z_loss_coeff * raw_logits.logsumexp(dim=-1).pow(2).mean()

        # Exploration jitter
        routing_logits = raw_logits
        if self.training and self.jitter_noise > 0:
            routing_logits = routing_logits + torch.randn_like(routing_logits) * self.jitter_noise

        # Top-K selection with dynamic bias
        biased_logits = routing_logits + self.expert_bias
        _, topk_indices = torch.topk(biased_logits, self.n_active, dim=-1)  # (n_tokens, K)

        # Softmax weights calculated over UNBIASED raw logits (DeepSeek-V3 standard)
        topk_raw_logits = raw_logits.gather(1, topk_indices)
        topk_weights = F.softmax(topk_raw_logits.float(), dim=-1).to(x.dtype)

        # Shared experts computation
        shared_out = self.shared_experts(x_flat)

        # Routed experts computation
        routed_out = self._dispatch_experts(x_flat, topk_indices, topk_weights)

        # Total output
        total_out = (shared_out + routed_out).reshape(B, T, D)

        # Update running bias in training mode
        if self.training:
            self._update_online_bias(topk_indices, n_tokens)

        # Calculate routing entropy for monitoring
        load = self.expert_load.float()
        p = load / (load.sum() + 1e-9)
        load_entropy = -(p * (p + 1e-9).log()).sum()

        return total_out, z_loss, load_entropy

    def _dispatch_experts(
        self,
        x_flat: Tensor,
        topk_indices: Tensor,
        topk_weights: Tensor,
    ) -> Tensor:
        """Vectorized execution across assigned experts."""
        n_tokens, D = x_flat.shape
        E = self.n_experts
        out = torch.zeros_like(x_flat)

        # Flat indices
        token_indices = torch.arange(n_tokens, device=x_flat.device).unsqueeze(1).expand(-1, self.n_active).reshape(-1)
        flat_expert_indices = topk_indices.reshape(-1)
        flat_weights = topk_weights.reshape(-1, 1)

        # Sort tokens by expert to enable batched execution per expert
        sorted_expert_ids, sort_idx = flat_expert_indices.sort()
        sorted_token_ids = token_indices[sort_idx]
        sorted_weights = flat_weights[sort_idx]

        # Count tokens per expert
        expert_counts = torch.bincount(sorted_expert_ids, minlength=E).tolist()

        start = 0
        for e_id, count in enumerate(expert_counts):
            if count == 0:
                continue
            end = start + count
            e_tok_ids = sorted_token_ids[start:end]
            e_weights = sorted_weights[start:end]

            tokens = x_flat[e_tok_ids]
            e_out = self.experts[e_id](tokens) * e_weights
            out.index_add_(0, e_tok_ids, e_out)
            start = end

        return out

    def _update_online_bias(self, topk_indices: Tensor, n_tokens: int):
        """Aux-loss-free running bias momentum update."""
        with torch.no_grad():
            counts = torch.zeros(self.n_experts, device=topk_indices.device, dtype=torch.float32)
            counts.scatter_add_(0, topk_indices.flatten(), torch.ones_like(topk_indices.flatten(), dtype=torch.float32))
            load_frac = counts / (n_tokens * self.n_active)

            target_load = 1.0 / self.n_experts
            # Positive adjustment if underloaded, negative if overloaded
            self.expert_bias.add_(self.bias_lr * (target_load - load_frac))
            self.expert_load.copy_(load_frac)
