"""
CASE-0.1: DeepSeek-V3 Multi-Head Latent Attention (MLA)
======================================================
Low-rank KV compression with Decoupled Rotary Position Embedding.
Features:
  - Low-rank down-projection: c_t^{KV} = W_{DKV} h_t (85-90% KV cache compression)
  - Decoupled RoPE: k_t^R = RoPE(W_{KR} h_t), q_t^R = RoPE(W_{QR} c_t^Q)
  - QK-Norm stabilization before softmax
  - Ultra-compact KV cache storing only c_t^{KV} and k_t^R
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .config import CASEConfig
from .ops import DecoupledRoPE, RMSNorm


class MultiHeadLatentAttention(nn.Module):
    """DeepSeek-V3 Style Multi-Head Latent Attention."""

    def __init__(self, cfg: CASEConfig):
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.kv_lora_rank = cfg.kv_lora_rank
        self.q_lora_rank = cfg.q_lora_rank
        self.qk_nope_head_dim = cfg.qk_nope_head_dim
        self.qk_rope_head_dim = cfg.qk_rope_head_dim
        self.v_head_dim = cfg.v_head_dim

        self.q_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.scale = 1.0 / math.sqrt(self.q_head_dim)

        # ── Query Projections ──
        self.w_dq = nn.Linear(self.d_model, self.q_lora_rank, bias=False)
        self.q_norm = RMSNorm(self.q_lora_rank, cfg.norm_eps)
        self.w_uq = nn.Linear(self.q_lora_rank, self.n_heads * self.qk_nope_head_dim, bias=False)
        self.w_qr = nn.Linear(self.q_lora_rank, self.n_heads * self.qk_rope_head_dim, bias=False)

        # ── Key-Value Latent Projections ──
        self.w_dkv = nn.Linear(self.d_model, self.kv_lora_rank, bias=False)
        self.kv_norm = RMSNorm(self.kv_lora_rank, cfg.norm_eps)
        self.w_uk = nn.Linear(self.kv_lora_rank, self.n_heads * self.qk_nope_head_dim, bias=False)
        self.w_uv = nn.Linear(self.kv_lora_rank, self.n_heads * self.v_head_dim, bias=False)
        self.w_kr = nn.Linear(self.d_model, self.qk_rope_head_dim, bias=False)

        # ── Positional Embedding & Normalization ──
        self.rope = DecoupledRoPE(self.qk_rope_head_dim, cfg.max_seq_len, cfg.rope_theta)
        if cfg.use_qk_norm:
            self.qk_norm = RMSNorm(self.q_head_dim, cfg.norm_eps)
        else:
            self.qk_norm = nn.Identity()

        # ── Output Projection ──
        self.w_out = nn.Linear(self.n_heads * self.v_head_dim, self.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else nn.Identity()

    def forward(
        self,
        x: Tensor,
        position_ids: Optional[Tensor] = None,
        kv_cache: Optional[Tuple[Tensor, Tensor]] = None,
        mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Optional[Tuple[Tensor, Tensor]]]:
        """
        Args:
            x: Input tensor (B, T, D)
            position_ids: Optional token positions (B, T)
            kv_cache: Optional (c_kv_past, k_rope_past)
            mask: Optional attention mask
        Returns:
            out: (B, T, D)
            new_kv_cache: (c_kv_all, k_rope_all)
        """
        B, T, D = x.shape
        H = self.n_heads
        d_nope = self.qk_nope_head_dim
        d_rope = self.qk_rope_head_dim
        d_v = self.v_head_dim

        # 1. Query path
        c_q = self.q_norm(self.w_dq(x))                      # (B, T, q_lora_rank)
        q_nope = self.w_uq(c_q).reshape(B, T, H, d_nope)      # (B, T, H, d_nope)
        q_rope = self.w_qr(c_q).reshape(B, T, H, d_rope)      # (B, T, H, d_rope)

        offset = kv_cache[0].shape[1] if kv_cache is not None else 0
        q_rope = self.rope(q_rope, position_ids=position_ids, offset=offset)
        q = torch.cat([q_nope, q_rope], dim=-1)               # (B, T, H, q_head_dim)
        q = self.qk_norm(q).transpose(1, 2)                   # (B, H, T, q_head_dim)

        # 2. Key-Value path
        c_kv = self.kv_norm(self.w_dkv(x))                   # (B, T, kv_lora_rank)
        k_rope = self.w_kr(x)                                 # (B, T, d_rope)
        k_rope = self.rope(k_rope, position_ids=position_ids, offset=offset)  # (B, T, d_rope)

        if kv_cache is not None:
            c_kv_past, k_rope_past = kv_cache
            c_kv = torch.cat([c_kv_past, c_kv], dim=1)
            k_rope = torch.cat([k_rope_past, k_rope], dim=1)

        new_kv_cache = (c_kv, k_rope)
        T_full = c_kv.shape[1]

        # 3. Reconstruct Key & Value from cached compressed latents
        k_nope = self.w_uk(c_kv).reshape(B, T_full, H, d_nope)
        k_rope_expanded = k_rope.unsqueeze(2).expand(B, T_full, H, d_rope)
        k = torch.cat([k_nope, k_rope_expanded], dim=-1)      # (B, T_full, H, q_head_dim)
        k = self.qk_norm(k).transpose(1, 2)                   # (B, H, T_full, q_head_dim)

        v = self.w_uv(c_kv).reshape(B, T_full, H, d_v).transpose(1, 2)  # (B, H, T_full, d_v)

        # 4. Scaled Dot-Product Attention
        if hasattr(F, "scaled_dot_product_attention") and mask is None and T == T_full:
            # Native fast causal attention
            out = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, scale=self.scale
            )
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            if T == T_full:
                causal_mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
                scores = scores.masked_fill(~causal_mask[None, None], float("-inf"))
            elif mask is not None:
                scores = scores + mask

            attn_weights = F.softmax(scores.float(), dim=-1).to(x.dtype)
            attn_weights = self.dropout(attn_weights)
            out = torch.matmul(attn_weights, v)

        # (B, H, T, d_v) -> (B, T, H * d_v)
        out = out.transpose(1, 2).reshape(B, T, H * d_v)
        return self.w_out(out), new_kv_cache
