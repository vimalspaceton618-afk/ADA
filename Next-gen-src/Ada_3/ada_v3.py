"""
ADA v3.0 — Adaptive Depth Architecture
========================================
Hybrid Mamba-2 SSD / GQA Transformer / Fine-Grained MoE language model.
Single self-contained file. No circular imports. No stubs.

Block pattern (N layers): [Mamba2(MoD), Mamba2(MoD), Mamba2(MoD), GQA+MoE] × (N // 4)

Techniques from 2023–2025 research:
  [1]  RMSNorm                       bias-free norm  (LLaMA/Mistral)
  [2]  Mamba-2 SSD                   multi-head selective SSM, linear complexity
                                      Dao & Gu 2024  arXiv:2405.21060
  [3]  Mixture of Depths (MoD)       50% token routing on every Mamba layer
                                      Raposo et al. 2024  arXiv:2404.02258
  [4]  Grouped Query Attention (GQA) 4:1 query:kv head ratio
                                      Ainslie et al. 2023  arXiv:2305.13245
  [5]  RoPE (θ=500k)                 long-context rotary position embeddings
                                      Su et al. 2021 / LLaMA-3
  [6]  SwiGLU FFN                    gated MLP in attention blocks
                                      Shazeer 2020  arXiv:2002.05202
  [7]  Fine-Grained MoE              64 experts, top-6 routing
                                      DeepSeek-V3  arXiv:2412.19437
  [8]  Bias-Corrected Load Balance   no auxiliary loss; online bias updates
                                      DeepSeek-V3 §2.3
  [9]  Multi-Token Prediction (MTP)  4 auxiliary heads predict t+2…t+5
                                      Gloeckle et al. 2024  arXiv:2404.19737
  [10] Weight tying                  lm_head.weight ← embed.weight
  [11] Decoupled weight decay        bias / norm / embed excluded from L2

Production parameter budget (d_model=2048, n_layers=32):
  Mamba layers (×24)  ≈  620 M  total
  MoE-Attn  (×8)     ≈  4.5 B  total  /  ≈ 500 M active per token
  Embed + misc        ≈  103 M
  ─────────────────────────────────────────────────────────────
  Total               ≈  5.2 B params
  Active per token    ≈  1.2 B  (MoD halves Mamba compute on average)

Note on the Mamba-2 scan
  This file uses a sequential Python loop over L — correct, readable,
  slow for L > 512.  For production training replace SelectiveSSM.forward
  with the Triton fused kernel from the official package:
    pip install mamba-ssm causal-conv1d
  OR wrap the model in torch.compile() for a 3–5× loop speedup on GPU.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ADAConfig:
    # ── vocabulary ────────────────────────────────────────────────────────────
    vocab_size: int       = 50_272        # GPT-NeoX / cl100k tokenizer

    # ── core dimensions ───────────────────────────────────────────────────────
    d_model: int          = 2_048
    n_heads: int          = 16
    n_kv_heads: int       = 4             # GQA: 4 query heads share 1 KV head
    n_layers: int         = 32

    # ── Mamba-2 SSM ───────────────────────────────────────────────────────────
    mamba_d_state: int    = 128           # N: state dimension per SSM head
    mamba_d_conv: int     = 4             # causal depthwise conv kernel width
    mamba_expand: int     = 2             # d_inner = expand × d_model
    mamba_n_heads: int    = 64            # H: SSM parallelism heads (d_inner / H = hd)
    mamba_dt_min: float   = 0.001
    mamba_dt_max: float   = 0.1

    # ── dense SwiGLU FFN (used inside GQA blocks) ─────────────────────────────
    d_ff: int             = 5_504         # ⌊(8/3) × d_model⌋  same param budget as 4×FFN

    # ── Fine-Grained MoE ──────────────────────────────────────────────────────
    n_experts: int        = 64
    n_active: int         = 6             # top-k experts routed per token
    moe_d_ff: int         = 1_408         # per-expert SwiGLU intermediate dim
    bias_lr: float        = 1e-3          # load-balance bias update rate

    # ── Mixture of Depths ─────────────────────────────────────────────────────
    mod_capacity: float   = 0.5           # fraction of tokens through each Mamba layer

    # ── Multi-Token Prediction ────────────────────────────────────────────────
    n_mtp: int            = 4             # predict tokens at t+2, t+3, t+4, t+5

    # ── misc ──────────────────────────────────────────────────────────────────
    max_seq_len: int      = 4_096
    dropout: float        = 0.0
    rope_theta: float     = 500_000.0    # LLaMA-3 long-context θ
    norm_eps: float       = 1e-6

    # ── derived (read-only) ───────────────────────────────────────────────────
    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
        return self.d_model // self.n_heads

    @property
    def mamba_inner(self) -> int:
        return self.mamba_expand * self.d_model

    @property
    def mamba_head_dim(self) -> int:
        di = self.mamba_inner
        assert di % self.mamba_n_heads == 0, (
            f"mamba_n_heads={self.mamba_n_heads} must divide mamba_inner={di}"
        )
        return di // self.mamba_n_heads

    @property
    def block_pattern(self) -> List[str]:
        """3× Mamba(MoD) + 1× MoE-Attn, cycled over n_layers."""
        base = ["mamba", "mamba", "mamba", "moe_attn"]
        return (base * (self.n_layers // 4 + 1))[: self.n_layers]


# ══════════════════════════════════════════════════════════════════════════════
#  1. RMSNORM
# ══════════════════════════════════════════════════════════════════════════════

class RMSNorm(nn.Module):
    """Root-mean-square layer normalisation. No additive bias."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps    = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fp32 = x.float()
        norm = fp32.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (fp32 * norm).to(x.dtype) * self.weight


# ══════════════════════════════════════════════════════════════════════════════
#  2. ROPE
# ══════════════════════════════════════════════════════════════════════════════

def build_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float = 10_000.0,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Precompute RoPE cos/sin tables.
    Returns (cos, sin) each of shape (seq_len, head_dim // 2), float32.
    """
    half     = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=device).float() / half))
    t        = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs    = torch.outer(t, inv_freq)           # (seq_len, half)
    return freqs.cos(), freqs.sin()


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Apply rotary position embeddings.

    x            : (B, n_heads, T, head_dim)
    cos, sin     : (max_seq_len, head_dim // 2) — precomputed cache
    position_ids : (B, T) or None — enables non-contiguous positions (MoD, KV-cache)
    """
    T    = x.shape[2]
    half = x.shape[-1] // 2

    if position_ids is not None:
        c = cos[position_ids].unsqueeze(1)     # (B, 1, T, half)
        s = sin[position_ids].unsqueeze(1)
    else:
        c = cos[:T].unsqueeze(0).unsqueeze(0)  # (1, 1, T, half)
        s = sin[:T].unsqueeze(0).unsqueeze(0)

    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


# ══════════════════════════════════════════════════════════════════════════════
#  3. SWIGLU FFN
# ══════════════════════════════════════════════════════════════════════════════

class SwiGLU(nn.Module):
    """
    Gated MLP: out = W_down( SiLU(W_gate(x)) ⊙ W_up(x) ).
    Three weight matrices; set d_ff = (2/3) × 4 × d_model to keep the same
    parameter count as a standard 2-matrix FFN with d_ff = 4 × d_model.
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up   = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff,    d_model, bias=False)
        self.drop   = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(self.drop(F.silu(self.w_gate(x)) * self.w_up(x)))


# ══════════════════════════════════════════════════════════════════════════════
#  4. GROUPED QUERY ATTENTION + ROPE
# ══════════════════════════════════════════════════════════════════════════════

class GQAAttention(nn.Module):
    """
    Grouped Query Attention with pre-cached RoPE and causal mask.

    n_kv_heads < n_heads: each KV head is shared by (n_heads // n_kv_heads) Q heads.
    RoPE cache is a persistent non-parameter buffer — correct device placement
    via .to() and torch.compile-safe (no dynamic recompute in forward).
    """

    def __init__(self, cfg: ADAConfig):
        super().__init__()
        self.n_heads  = cfg.n_heads
        self.n_kv     = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep    = cfg.n_heads // cfg.n_kv_heads   # broadcast factor
        self.scale    = cfg.head_dim ** -0.5

        D, H, Hkv, hd = cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.wq  = nn.Linear(D, H   * hd, bias=False)
        self.wk  = nn.Linear(D, Hkv * hd, bias=False)
        self.wv  = nn.Linear(D, Hkv * hd, bias=False)
        self.wo  = nn.Linear(H * hd, D,   bias=False)
        self.drop = nn.Dropout(cfg.dropout)

        cos, sin = build_rope_cache(cfg.max_seq_len, cfg.head_dim, cfg.rope_theta)
        # persistent=False: not saved in state_dict; recomputed from config on load
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        hd = self.head_dim

        q = self.wq(x).reshape(B, T, self.n_heads, hd).transpose(1, 2)  # (B,H,T,hd)
        k = self.wk(x).reshape(B, T, self.n_kv,   hd).transpose(1, 2)  # (B,Hkv,T,hd)
        v = self.wv(x).reshape(B, T, self.n_kv,   hd).transpose(1, 2)

        q = apply_rope(q, self.rope_cos, self.rope_sin, position_ids)
        k = apply_rope(k, self.rope_cos, self.rope_sin, position_ids)

        if self.n_rep > 1:                                               # GQA broadcast
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale      # (B,H,T,T)
        causal = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
        scores = scores.masked_fill(~causal[None, None], float("-inf"))

        # Softmax in float32 for numerical stability; cast back to x.dtype
        attn = F.softmax(scores.float(), dim=-1).to(x.dtype)
        attn = self.drop(attn)

        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, T, -1)  # (B,T,D)
        return self.wo(out)


# ══════════════════════════════════════════════════════════════════════════════
#  5. MAMBA-2 SSD (STRUCTURED STATE SPACE DUALITY)
# ══════════════════════════════════════════════════════════════════════════════
#
# Reference: Dao & Gu 2024, arXiv:2405.21060
# ──────────────────────────────────────────────────────────────────────────────
# Key differences from Mamba-1:
#   ① A is a scalar per SSM head (not a full D×N diagonal matrix).
#      Stored as A_log so A = -exp(A_log) < 0 (decay stability guaranteed).
#   ② dt is per-head (H values) rather than per-channel (D values).
#      Initialised from log-uniform(dt_min, dt_max); passed through softplus.
#   ③ B and C projections are shared across heads (analogous to GQA for SSMs).
#   ④ Output is normalised (RMSNorm) before the SiLU gate — Mamba-2 stability.
#
# Fused input projection layout:  [z | x_in | B | C | dt]
#                                  di  di     N   N   H
#
# Recurrence (per head h, timestep t):
#   Āₜ[h] = exp( dtₜ[h] · A[h] )                      scalar ∈ (0,1)
#   B̄ₜ[h] = dtₜ[h] · Bₜ                              shape (1, N)
#   hₜ[h] = Āₜ[h] · hₜ₋₁[h]  +  B̄ₜ[h] ⊗ xₜ[h]     shape (hd, N)
#   yₜ[h] = ( Cₜ · hₜ[h] ).sum(N)  +  D[h] · xₜ[h]  shape (hd,)
#
# The output gate uses the z branch: out = RMSNorm(y) ⊙ SiLU(z).
#
# Scan implementation: sequential Python loop — correct, readable, O(L) steps.
# For production (L > 512): use the Triton scan in mamba_ssm or torch.compile.
# ──────────────────────────────────────────────────────────────────────────────

class Mamba2SSM(nn.Module):
    def __init__(self, cfg: ADAConfig):
        super().__init__()
        di = cfg.mamba_inner        # expand × d_model
        N  = cfg.mamba_d_state
        H  = cfg.mamba_n_heads
        hd = cfg.mamba_head_dim     # di // H

        self.n_heads  = H
        self.head_dim = hd
        self.d_state  = N
        self.d_inner  = di

        # Single fused projection: z(di) + x(di) + B(N) + C(N) + dt(H)
        self.in_proj = nn.Linear(cfg.d_model, 2 * di + 2 * N + H, bias=False)

        # Causal depthwise conv on the x branch.
        # padding = d_conv - 1 on both sides; we trim the right side to length L.
        self.conv1d = nn.Conv1d(
            di, di,
            kernel_size=cfg.mamba_d_conv,
            groups=di,
            padding=cfg.mamba_d_conv - 1,
            bias=True,
        )

        # dt bias: initialised from log-uniform(dt_min, dt_max).
        # Stored as log(dt_init); softplus in forward ≈ dt_init for small values.
        log_dt = (
            torch.rand(H) * (math.log(cfg.mamba_dt_max) - math.log(cfg.mamba_dt_min))
            + math.log(cfg.mamba_dt_min)
        )
        self.dt_bias = nn.Parameter(log_dt)

        # A_log: A[h] = -exp(A_log[h]) < 0. Init: log(1 … H) → A ≈ -1 … -H.
        self.A_log = nn.Parameter(
            torch.log(torch.arange(1, H + 1, dtype=torch.float32))
        )

        # D: per-head skip-connection scalar.
        self.D = nn.Parameter(torch.ones(H))

        # Post-scan normalisation + gating (Mamba-2 training stability).
        self.out_norm = RMSNorm(di, cfg.norm_eps)
        self.out_proj = nn.Linear(di, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        H, hd, N, di = self.n_heads, self.head_dim, self.d_state, self.d_inner

        # ── fused input projection ───────────────────────────────────────────
        proj = self.in_proj(x)                                   # (B, L, 2di+2N+H)
        z, x_in, B_in, C_in, dt = proj.split([di, di, N, N, H], dim=-1)
        # z    : (B, L, di)  — output gate
        # x_in : (B, L, di)  — main SSM input
        # B_in : (B, L, N)   — input projection, shared across heads
        # C_in : (B, L, N)   — output projection, shared across heads
        # dt   : (B, L, H)   — per-head time-step logits

        # ── causal depthwise conv ────────────────────────────────────────────
        # Input to conv: (B, di, L). Padding adds d_conv-1 on each side.
        # Trimming to [:, :, :L] keeps only the causal (left-padded) outputs.
        x_in = F.silu(
            self.conv1d(x_in.transpose(1, 2))[..., :L]          # (B, di, L)
        ).transpose(1, 2)                                         # (B, L, di)

        # ── reshape to per-head tensors ──────────────────────────────────────
        x_h = x_in.reshape(B, L, H, hd)                         # (B, L, H, hd)

        # ── discretize A and B ───────────────────────────────────────────────
        A    = -torch.exp(self.A_log.float())                    # (H,) negative
        dt   = F.softplus(dt.float() + self.dt_bias)            # (B, L, H) positive
        Abar = torch.exp(dt * A)                                 # (B, L, H) ∈ (0,1)
        # B̄ₜ[h] = dtₜ[h] · Bₜ  →  broadcast to (B, L, H, N)
        Bbar = dt.unsqueeze(-1) * B_in.float().unsqueeze(2)     # (B, L, H, N)

        # ── selective scan (sequential; see module docstring for production) ──
        h   = x.new_zeros(B, H, hd, N, dtype=torch.float32)
        ys  = x.new_empty(B, L, H, hd)

        for t in range(L):
            # a_t: (B, H, 1, 1) — scalar decay per head, broadcast to state
            a_t = Abar[:, t, :, None, None]
            # b_t: (B, H, 1, N) — input projection, broadcast over hd
            b_t = Bbar[:, t, :, None, :]
            # u_t: (B, H, hd, 1) — per-head input, broadcast over N
            u_t = x_h[:, t, :, :, None].float()

            h = a_t * h + b_t * u_t                              # (B, H, hd, N)

            # y = (C · h).sum(N) + D · x_skip
            c_t    = C_in[:, t, None, None, :].float()           # (B, 1, 1, N)
            y_skip = self.D[None, :, None] * x_h[:, t].float()  # (B, H, hd)
            ys[:, t] = ((h * c_t).sum(-1) + y_skip).to(x.dtype)

        # ── gate + project ───────────────────────────────────────────────────
        y = self.out_norm(ys.reshape(B, L, di))
        y = y * F.silu(z)
        return self.out_proj(y)


class Mamba2Block(nn.Module):
    """
    Pre-norm Mamba-2 block. Does NOT add its own residual connection.
    The residual is applied by the MoD wrapper as:
        x_out[sel] = x[sel] + router_weight[sel] · Mamba2Block(x[sel])
    This is the correct MoD formulation (Raposo et al. §3).
    """

    def __init__(self, cfg: ADAConfig):
        super().__init__()
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ssm  = Mamba2SSM(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ssm(self.norm(x))   # contribution only; residual in MoD


# ══════════════════════════════════════════════════════════════════════════════
#  6. FINE-GRAINED MOE WITH BIAS-CORRECTED LOAD BALANCING
# ══════════════════════════════════════════════════════════════════════════════
#
# DeepSeek-V3 §2.3: Auxiliary-Loss-Free Load Balancing
# ──────────────────────────────────────────────────────
# Standard MoE adds an auxiliary loss to encourage balanced expert usage.
# DeepSeek-V3 removes it entirely and instead maintains a per-expert bias:
#
#   routing decision  = top_k( logits + bias )    ← bias shifts which experts win
#   output weights    = softmax( logits[selected] ) ← bias NOT in weight computation
#
# After each forward pass (training only):
#   load_fraction[i] = tokens routed to expert i / (n_tokens × n_active)
#   bias[i] += bias_lr × (1/n_experts − load_fraction[i])
#
# Overloaded expert → bias decreases → less likely to be selected next step.
# Underloaded expert → bias increases → more likely to be selected.
#
# Result: zero auxiliary loss terms; load balancing has no effect on the
# loss landscape. expert_bias is a buffer (not a Parameter) — excluded from
# the optimizer automatically.
#
# Dispatch: dense compute (all experts run, outputs masked by combine weights).
# For production at scale: replace with all_to_all scatter-gather across devices.
# ──────────────────────────────────────────────────────────────────────────────

class Expert(nn.Module):
    """Single SwiGLU expert. No dropout — experts see sparse, token-subset inputs."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up   = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff,    d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class FineGrainedMoE(nn.Module):
    def __init__(self, cfg: ADAConfig):
        super().__init__()
        self.n_experts = cfg.n_experts
        self.n_active  = cfg.n_active
        self.bias_lr   = cfg.bias_lr

        self.router  = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)
        self.experts = nn.ModuleList([
            Expert(cfg.d_model, cfg.moe_d_ff) for _ in range(cfg.n_experts)
        ])
        # Not a Parameter → excluded from optimizer; updated manually below.
        self.register_buffer("expert_bias", torch.zeros(cfg.n_experts))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        out  : (B, T, d_model)
        load : (n_experts,) fraction of tokens routed to each expert
        """
        B, T, D = x.shape
        n_tok   = B * T
        x_flat  = x.reshape(n_tok, D)

        logits = self.router(x_flat)                             # (n_tok, E)
        biased = logits + self.expert_bias                       # routing signal only

        _, topk_idx = torch.topk(biased, self.n_active, dim=-1) # (n_tok, k)

        # Weights from unbiased logits — gradient flows here, not through bias
        weights = F.softmax(
            logits.gather(1, topk_idx).float(), dim=-1
        ).to(x.dtype)                                            # (n_tok, k)

        # Dense dispatch: (n_tok, E, D) — all experts run
        expert_outs = torch.stack(
            [exp(x_flat) for exp in self.experts], dim=1
        )                                                         # (n_tok, E, D)

        # Build combine weight matrix: (n_tok, E), sparse over k active experts
        combine = torch.zeros(n_tok, self.n_experts, device=x.device, dtype=x.dtype)
        combine.scatter_(1, topk_idx, weights)

        out = torch.einsum("te,ted->td", combine, expert_outs)   # (n_tok, D)

        # Online bias update — no gradients, no loss term, training only
        load = torch.zeros(self.n_experts, device=x.device, dtype=torch.float32)
        if self.training:
            with torch.no_grad():
                load.scatter_add_(
                    0,
                    topk_idx.flatten(),
                    torch.ones(n_tok * self.n_active, device=x.device),
                )
                load_frac = load / max(1, n_tok * self.n_active)
                self.expert_bias.add_(
                    self.bias_lr * (1.0 / self.n_experts - load_frac)
                )
                load = load_frac
        else:
            # Eval: use combine weights as a proxy for load
            load = combine.detach().sum(0)

        return out.reshape(B, T, D), load


# ══════════════════════════════════════════════════════════════════════════════
#  7. MOE-ATTENTION BLOCK
# ══════════════════════════════════════════════════════════════════════════════

class MoEAttnBlock(nn.Module):
    """
    Full transformer block: pre-norm GQA + residual, then pre-norm MoE FFN + residual.
    Residual connections live inside this block (unlike Mamba2Block, which delegates to MoD).
    """

    def __init__(self, cfg: ADAConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn      = GQAAttention(cfg)
        self.ffn_norm  = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.moe       = FineGrainedMoE(cfg)

    def forward(
        self,
        x: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = x + self.attn(self.attn_norm(x), position_ids)
        moe_out, load = self.moe(self.ffn_norm(x))
        x = x + moe_out
        return x, load


# ══════════════════════════════════════════════════════════════════════════════
#  8. MIXTURE OF DEPTHS
# ══════════════════════════════════════════════════════════════════════════════
#
# Reference: Raposo et al. 2024, arXiv:2404.02258
# ──────────────────────────────────────────────────────────────────────────────
# A learned scalar router selects the top-(capacity × T) tokens to process.
# Unselected tokens skip the block entirely (identity residual — x passes through).
#
# Correct MoD residual formulation (Raposo §3):
#   selected:    x_out = x + router_weight · block(x)
#   unselected:  x_out = x
#
# This is why Mamba2Block does NOT include its own residual — MoD owns it.
#
# CRITICAL: Selected tokens are sorted by their original position index
# before being passed to Mamba2Block. The causal depthwise conv and SSM scan
# must process tokens left-to-right to preserve the causal dependency structure.
#
# Applied to Mamba layers only. NOT applied to MoEAttnBlock (attention needs
# original position indices for RoPE; MoD would require passing position_ids
# of the selected subset, which adds complexity for marginal gain at that layer).
# ──────────────────────────────────────────────────────────────────────────────

class MoD(nn.Module):
    def __init__(self, block: nn.Module, d_model: int, capacity: float):
        super().__init__()
        self.block    = block
        self.capacity = capacity
        self.router   = nn.Linear(d_model, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        k = max(1, int(T * self.capacity))

        scores = self.router(x).squeeze(-1)                      # (B, T)

        # Top-k by router score (unsorted — we sort by position next)
        _, top_idx = torch.topk(scores, k, dim=-1, sorted=False) # (B, k)

        # Router weight: sigmoid of the score at each selected position
        weights = torch.sigmoid(scores.gather(1, top_idx))       # (B, k)

        # Sort by position index — mandatory for causal SSM correctness
        top_idx_sorted, perm = top_idx.sort(dim=-1)              # (B, k)
        weights_sorted       = weights.gather(1, perm)            # (B, k)

        # Gather the selected token representations
        idx_exp = top_idx_sorted.unsqueeze(-1).expand(B, k, D)
        x_sel   = x.gather(1, idx_exp)                           # (B, k, D)

        # Block processes selected tokens (returns contribution, not full residual)
        block_out = self.block(x_sel)                             # (B, k, D)

        # Weighted residual: selected positions get x + weight · block(x)
        x_proc = x_sel + weights_sorted.unsqueeze(-1) * block_out

        # Scatter back; unselected positions retain their original x values
        out = x.clone()
        out.scatter_(1, idx_exp, x_proc)
        return out


# ══════════════════════════════════════════════════════════════════════════════
#  9. FULL ADA MODEL
# ══════════════════════════════════════════════════════════════════════════════

class ADA(nn.Module):
    """
    Adaptive Depth Architecture v3.0

    Layer topology (32-layer production config, block_pattern property):
      0, 1, 2  →  MoD( Mamba2Block )   token-selective linear SSM
      3        →  MoEAttnBlock          global GQA + fine-grained MoE FFN
      4, 5, 6  →  MoD( Mamba2Block )
      7        →  MoEAttnBlock
      … × 8 cycles (layers 0–31)

    Loss function:
      L_total = L_CE(t+1) + 0.3 × mean_i( L_CE(t+i+2) )
      No auxiliary MoE loss — bias update handles load balancing.
    """

    def __init__(self, cfg: ADAConfig):
        super().__init__()
        self.cfg = cfg

        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop  = nn.Dropout(cfg.dropout)

        self.layers: nn.ModuleList = nn.ModuleList()
        for bt in cfg.block_pattern:
            if bt == "mamba":
                self.layers.append(
                    MoD(Mamba2Block(cfg), cfg.d_model, cfg.mod_capacity)
                )
            elif bt == "moe_attn":
                self.layers.append(MoEAttnBlock(cfg))
            else:
                raise ValueError(f"Unknown block type: {bt!r}")

        self.norm    = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Weight tying: share embedding and output projection weights.
        # Saves vocab_size × d_model parameters; standard for LMs.
        self.lm_head.weight = self.embed.weight

        # Multi-Token Prediction heads: head i predicts token at t + i + 2.
        # Head 0 → t+2, head 1 → t+3, …, head n_mtp-1 → t+n_mtp+1.
        self.mtp_heads = nn.ModuleList([
            nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            for _ in range(cfg.n_mtp)
        ])

        self._init_weights()

    def _init_weights(self):
        std = 0.02
        nn.init.trunc_normal_(self.embed.weight, std=std)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv1d):
                nn.init.trunc_normal_(module.weight, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        """
        Parameters
        ----------
        input_ids   : (B, T)  token IDs
        position_ids: (B, T)  or None — defaults to 0…T-1

        Returns
        -------
        logits       : (B, T, vocab_size)           next-token prediction
        mtp_logits   : list of (B, T, vocab_size)   one per MTP head
        expert_loads : list of (n_experts,)          one per MoE layer
        """
        B, T = input_ids.shape
        if position_ids is None:
            position_ids = (
                torch.arange(T, device=input_ids.device)
                .unsqueeze(0)
                .expand(B, -1)
            )

        x = self.drop(self.embed(input_ids))              # (B, T, d_model)

        expert_loads: List[torch.Tensor] = []
        for layer in self.layers:
            if isinstance(layer, MoEAttnBlock):
                x, load = layer(x, position_ids)
                expert_loads.append(load)
            else:                                          # MoD(Mamba2Block)
                x = layer(x)

        x = self.norm(x)

        logits     = self.lm_head(x)                      # (B, T, V)
        mtp_logits = [head(x) for head in self.mtp_heads]

        return logits, mtp_logits, expert_loads

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Unified training loss.

        L = L_main + 0.3 × mean( L_mtp )

        L_main: cross-entropy predicting t+1 from t  (standard LM loss)
        L_mtp:  mean cross-entropy over MTP heads
                head i predicts token at t+i+2 from hidden at t
        MoE:    no auxiliary loss — bias update handles load balancing
        """
        B, T = input_ids.shape
        V    = self.cfg.vocab_size

        logits, mtp_logits, expert_loads = self.forward(input_ids, position_ids)

        # Main: logits[:, :-1] → predict input_ids[:, 1:]
        main_loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, V),
            input_ids[:, 1:].reshape(-1),
        )

        # MTP: head i uses logits[:, :T-offset] to predict input_ids[:, offset:]
        mtp_loss = torch.tensor(0.0, device=input_ids.device)
        n_valid  = 0
        for i, head_logits in enumerate(mtp_logits):
            offset = i + 2
            if T - offset <= 0:
                continue
            mtp_loss = mtp_loss + F.cross_entropy(
                head_logits[:, : T - offset].reshape(-1, V),
                input_ids[:, offset:].reshape(-1),
            )
            n_valid += 1
        if n_valid > 0:
            mtp_loss = mtp_loss / n_valid

        total = main_loss + 0.3 * mtp_loss

        # Expert balance entropy (monitoring metric, not optimised)
        load_ent = 0.0
        if expert_loads:
            for ld in expert_loads:
                p = ld.float() / (ld.sum() + 1e-9)
                load_ent += -(p * (p + 1e-9).log()).sum().item()
            load_ent /= len(expert_loads)

        return total, {
            "loss":         total.item(),
            "loss_main":    main_loss.item(),
            "loss_mtp":     mtp_loss.item(),
            "load_entropy": load_ent,
        }


# ══════════════════════════════════════════════════════════════════════════════
#  10. PARAMETER COUNT
# ══════════════════════════════════════════════════════════════════════════════

def count_parameters(model: ADA) -> Dict[str, int]:
    """
    Returns total, active-per-token, and per-category counts.

    Active-per-token accounts for:
      MoD     — on average mod_capacity fraction of tokens process each Mamba layer
      MoE     — only n_active / n_experts fraction of expert params fire per token
    """
    total = sum(p.numel() for p in model.parameters())

    moe_expert_params = sum(
        p.numel()
        for name, p in model.named_parameters()
        if "moe.experts" in name
    )
    non_expert_params = total - moe_expert_params

    # Mamba params inside MoD wrappers
    mamba_params = sum(
        p.numel()
        for layer in model.layers
        if isinstance(layer, MoD)
        for p in layer.parameters()
    )

    cfg = model.cfg
    active_mamba  = int(mamba_params * cfg.mod_capacity)
    active_expert = int(moe_expert_params * cfg.n_active / cfg.n_experts)
    active_other  = non_expert_params - mamba_params
    active_total  = active_other + active_mamba + active_expert

    return {
        "total":             total,
        "active_per_token":  active_total,
        "embed_and_misc":    sum(
            p.numel() for n, p in model.named_parameters()
            if "embed" in n or "norm" in n or "lm_head" in n or "mtp" in n
        ),
        "mamba_total":       mamba_params,
        "attn_total":        sum(
            p.numel() for layer in model.layers
            if isinstance(layer, MoEAttnBlock)
            for p in layer.attn.parameters()
        ),
        "moe_expert_total":  moe_expert_params,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  11. TRAINING UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def build_optimizer(
    model: ADA,
    lr: float                      = 3e-4,
    weight_decay: float            = 0.1,
    betas: Tuple[float, float]     = (0.9, 0.95),
    eps: float                     = 1e-8,
) -> torch.optim.AdamW:
    """
    AdamW with decoupled weight decay.

    Excluded from weight decay (standard practice):
      - bias terms
      - RMSNorm weights
      - embedding weights

    expert_bias is a buffer (not a Parameter) — already outside the optimizer.
    """
    decay, no_decay = set(), set()
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(k in name for k in (".bias", "norm.weight", "embed.weight")):
            no_decay.add(name)
        else:
            decay.add(name)

    pd = {n: p for n, p in model.named_parameters() if p.requires_grad}
    return torch.optim.AdamW(
        [
            {"params": [pd[n] for n in sorted(decay)],    "weight_decay": weight_decay},
            {"params": [pd[n] for n in sorted(no_decay)], "weight_decay": 0.0},
        ],
        lr=lr, betas=betas, eps=eps,
    )


def cosine_lr_with_warmup(
    step: int,
    warmup_steps: int,
    total_steps: int,
    max_lr: float,
    min_lr: float,
) -> float:
    """Cosine decay with linear warmup. Returns the LR for the given step."""
    if step < warmup_steps:
        return max_lr * step / max(1, warmup_steps)
    if step >= total_steps:
        return min_lr
    t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * t))


def train_step(
    model: ADA,
    optimizer: torch.optim.AdamW,
    batch: torch.Tensor,            # (B, T) integer token IDs
    step: int,
    grad_clip: float    = 1.0,
    warmup_steps: int   = 2_000,
    total_steps: int    = 100_000,
    max_lr: float       = 3e-4,
    min_lr: float       = 3e-5,
) -> Dict[str, float]:
    model.train()

    lr = cosine_lr_with_warmup(step, warmup_steps, total_steps, max_lr, min_lr)
    for g in optimizer.param_groups:
        g["lr"] = lr

    loss, metrics = model.compute_loss(batch)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()

    metrics["grad_norm"] = grad_norm.item()
    metrics["lr"]        = lr
    return metrics


# ══════════════════════════════════════════════════════════════════════════════
#  12. INFERENCE — AUTOREGRESSIVE GENERATION
# ══════════════════════════════════════════════════════════════════════════════

@torch.inference_mode()
def generate(
    model: ADA,
    prompt_ids: torch.Tensor,       # (1, T_prompt) integer token IDs
    max_new_tokens: int = 256,
    temperature: float  = 0.8,
    top_k: int          = 50,       # 0 = disabled
    top_p: float        = 0.9,      # 1.0 = disabled
) -> torch.Tensor:
    """
    Autoregressive token generation without KV-cache.

    Production note: add a KV-cache for attention layers and a persistent SSM
    state buffer for Mamba layers to avoid O(L²) recompute per generated token.
    Without a cache, generation cost is O(L² × n_attn_layers + L × n_mamba_layers).
    """
    model.eval()
    ids = prompt_ids.clone()

    for _ in range(max_new_tokens):
        ids_cond = ids[:, -model.cfg.max_seq_len:]
        logits, _, _ = model(ids_cond)
        next_l = logits[:, -1, :].float()             # (1, V)

        # Temperature scaling
        if temperature != 1.0:
            next_l = next_l / max(temperature, 1e-5)

        # Top-k filtering: zero out everything below the k-th value
        if top_k > 0:
            k = min(top_k, next_l.shape[-1])
            thresh = torch.topk(next_l, k).values[:, -1:]
            next_l = next_l.masked_fill(next_l < thresh, float("-inf"))

        # Top-p (nucleus) filtering
        if 0.0 < top_p < 1.0:
            sorted_l, sorted_i = torch.sort(next_l, descending=True)
            cum_p    = torch.cumsum(F.softmax(sorted_l, dim=-1), dim=-1)
            # Remove tokens where cumulative prob (before this token) > top_p
            remove   = cum_p - F.softmax(sorted_l, dim=-1) > top_p
            sorted_l = sorted_l.masked_fill(remove, float("-inf"))
            next_l.scatter_(1, sorted_i, sorted_l)

        probs   = F.softmax(next_l, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)   # (1, 1)
        ids     = torch.cat([ids, next_id], dim=-1)

    return ids


# ══════════════════════════════════════════════════════════════════════════════
#  13. SMOKE TEST
# ══════════════════════════════════════════════════════════════════════════════

def smoke_test():
    """
    Verifies forward pass, loss computation, backward pass, optimizer step,
    and generation with a tiny config that runs on CPU in seconds.

    Expected output example:
      Device           : cpu
      Total params     : 2,123,456
      Active per token : 987,654
      Block pattern    : ['mamba', 'mamba', 'mamba', 'moe_attn']
      step 0: {'loss': 6.21, 'loss_main': 6.18, ...}
      ...
      Generation output shape: torch.Size([1, 20])
      Smoke test passed.
    """
    cfg = ADAConfig(
        vocab_size    = 512,
        d_model       = 64,
        n_heads       = 4,
        n_kv_heads    = 2,
        n_layers      = 4,
        mamba_d_state = 8,
        mamba_d_conv  = 4,
        mamba_expand  = 2,
        mamba_n_heads = 8,           # d_inner = 128; head_dim = 16
        d_ff          = 128,
        n_experts     = 4,
        n_active      = 2,
        moe_d_ff      = 64,
        max_seq_len   = 32,
        n_mtp         = 2,
        dropout       = 0.0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = ADA(cfg).to(device)
    counts = count_parameters(model)

    print(f"Device           : {device}")
    print(f"Total params     : {counts['total']:,}")
    print(f"Active per token : {counts['active_per_token']:,}")
    print(f"Block pattern    : {cfg.block_pattern}")
    print()

    batch = torch.randint(0, cfg.vocab_size, (2, 32), device=device)
    opt   = build_optimizer(model, lr=1e-3)

    for step in range(5):
        metrics = train_step(
            model, opt, batch, step,
            warmup_steps=2, total_steps=10, max_lr=1e-3, min_lr=1e-4,
        )
        print(f"  step {step}: { {k: round(v, 4) for k, v in metrics.items()} }")

    print()
    out = generate(model, batch[:1, :8], max_new_tokens=12, top_k=10, top_p=0.9)
    print(f"Generation output shape : {out.shape}")
    print("Smoke test passed.")


if __name__ == "__main__":
    smoke_test()
