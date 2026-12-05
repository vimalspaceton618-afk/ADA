"""
ADA v4.5 — Adaptive Depth Architecture
========================================
Hybrid Mamba-2 SSD / Dynamic-Sparse GQA / Continuous Memory / Fine-Grained MoE

Block pattern (N layers):
  [Mamba2(MoD), Mamba2(MoD), ContinuousMemory, AgentAttn] × (N // 4)

What each prior version contributed and where it broke
───────────────────────────────────────────────────────
  v1.2 (JAX/Flax)
    ✔  Dynamic sparse head gating concept
    ✔  ContinuousMemory with cosine retrieval
    ✔  HyperFFN weight generation idea
    ✘  RotaryEmbedding stored tensors in setup() — invalid Flax API
    ✘  Python for-loop inside jax.vmap — XLA incompatible
    ✘  DynamicSparseAttention used per-sample Python loops over B

  v3.0 (PyTorch — last clean build)
    ✔  Mamba-2 SSD with correct multi-head scan
    ✔  GQA + RoPE with correct paired rotation
    ✔  Fine-Grained MoE, bias-based load balancing (DeepSeek-V3)
    ✔  Mixture of Depths with correct weighted residual
    ✔  Multi-Token Prediction (DeepSeek-V3 / Gloeckle 2024)
    ✔  Full training loop, cosine LR, decoupled weight decay
    ✘  No external memory
    ✘  No dynamic head selection

  v4.0 (PyTorch)
    ✔  ContinuousMemory block (correct implementation)
    ✔  DynamicSparseGQA concept (head gating on top of GQA)
    ✔  Introduced "memory" as a dedicated block type
    ✘  HyperMoEFFN: einsum 'btd,bdd->btd' extracts diagonal of W, not matmul
         correct form is 'btd,bde->bte'
    ✘  MTP dropped entirely
    ✘  No MoD on Mamba blocks
    ✘  No decoupled weight decay in optimizer
    ✘  No inference (generate) function

V4.5 — merges everything correct, fixes everything broken
──────────────────────────────────────────────────────────
  [1]  RMSNorm                        bias-free norm
  [2]  Mamba-2 SSD                    multi-head selective SSM, O(L) complexity
                                       Dao & Gu 2024  arXiv:2405.21060
  [3]  Mixture of Depths (MoD)        50% token routing on Mamba layers
                                       Raposo et al. 2024  arXiv:2404.02258
  [4]  ContinuousMemory               learnable external KV bank, cosine retrieval
                                       (v4.0, cleaned + pre-norm added)
  [5]  Dynamic Sparse GQA             head-gated GQA: top-k heads weighted by
                                       learned scalar gate; gradient through gate vals
                                       (v1.2 idea + v4.0 structure, einsum fixed)
  [6]  RoPE θ=500k                    long-context rotary position embeddings
                                       Su et al. 2021 / LLaMA-3
  [7]  Fine-Grained MoE               64 experts, top-6, bias-based load balance
                                       DeepSeek-V3  arXiv:2412.19437
  [8]  Multi-Token Prediction         4 auxiliary heads predict t+2…t+5
                                       Gloeckle et al. 2024  arXiv:2404.19737
  [9]  Weight tying                   lm_head.weight ← embed.weight
  [10] Decoupled weight decay         bias/norm/embed excluded from L2

A note on "AGI"
───────────────
  No architecture specification is "AGI-matchable." AGI is an unsolved research
  problem requiring capabilities — robust generalization, grounded reasoning,
  continual learning — that no current language model architecture possesses,
  regardless of parameter count or block design.
  V4.5 is a research-grade 5B-class hybrid model. Train it at Chinchilla-optimal
  scale (~1T tokens for 1.2B active params), evaluate honestly against LLaMA-3
  and Mistral-class baselines, ablate every component. That is the real job.

Parameter budget (d_model=2048, n_layers=32):
  Mamba blocks  (×16, MoD)    ≈  310 M  total  /  155 M  active (50% MoD)
  Memory blocks (×8)          ≈   34 M  total
  AgentAttn     (×8)          ≈  4.5 B  total  /  500 M  active (top-6 MoE)
  Embed + misc                ≈  103 M
  ────────────────────────────────────────────────────────
  Total                       ≈  4.9 B params
  Active per token            ≈  790 M

References
──────────
  Mamba-2 / SSD           Dao & Gu 2024                arXiv:2405.21060
  Mixture of Depths       Raposo et al. 2024            arXiv:2404.02258
  DeepSeek-V3 (MoE+MTP)  DeepSeek-AI 2024             arXiv:2412.19437
  Jamba (hybrid pattern)  Lieber et al. 2024            arXiv:2403.19887
  GQA                     Ainslie et al. 2023           arXiv:2305.13245
  RoPE                    Su et al. 2021                arXiv:2104.09864
  SwiGLU                  Shazeer 2020                  arXiv:2002.05202
  MTP                     Gloeckle et al. 2024          arXiv:2404.19737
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
    vocab_size: int        = 50_272       # GPT-NeoX / cl100k

    # ── core dimensions ───────────────────────────────────────────────────────
    d_model: int           = 2_048
    n_heads: int           = 16
    n_kv_heads: int        = 4            # GQA: n_heads // n_kv_heads = 4:1
    n_layers: int          = 32

    # ── Mamba-2 SSM ───────────────────────────────────────────────────────────
    mamba_d_state: int     = 128          # N: state dimension per SSM head
    mamba_d_conv: int      = 4            # causal depthwise conv kernel
    mamba_expand: int      = 2            # d_inner = expand × d_model
    mamba_n_heads: int     = 64           # H: SSM heads; head_dim = d_inner / H
    mamba_dt_min: float    = 0.001
    mamba_dt_max: float    = 0.1

    # ── Continuous External Memory ────────────────────────────────────────────
    mem_size: int          = 2_048        # number of learnable memory slots
    d_mem: int             = 256          # memory key/value bottleneck dim
    mem_temp: float        = 10.0         # cosine similarity temperature

    # ── Dynamic Sparse GQA ────────────────────────────────────────────────────
    sparse_keep: float     = 0.75         # fraction of heads kept per forward pass

    # ── Fine-Grained MoE ─────────────────────────────────────────────────────
    n_experts: int         = 64
    n_active: int          = 6            # top-k per token
    moe_d_ff: int          = 1_408        # per-expert SwiGLU intermediate dim
    bias_lr: float         = 1e-3         # load-balance bias update rate

    # ── Mixture of Depths ─────────────────────────────────────────────────────
    mod_capacity: float    = 0.5          # fraction of tokens through each Mamba layer

    # ── Multi-Token Prediction ────────────────────────────────────────────────
    n_mtp: int             = 4            # heads predict t+2, t+3, t+4, t+5

    # ── misc ──────────────────────────────────────────────────────────────────
    max_seq_len: int       = 4_096
    dropout: float         = 0.0
    rope_theta: float      = 500_000.0   # LLaMA-3 long-context θ
    norm_eps: float        = 1e-6

    # ── derived ───────────────────────────────────────────────────────────────
    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0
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
        """
        4-block cycle: 2× Mamba(MoD), 1× ContinuousMemory, 1× AgentAttn.
        Gives each attention layer two upstream SSM layers + a memory refresh.
        """
        base = ["mamba", "mamba", "memory", "agent_attn"]
        return (base * (self.n_layers // 4 + 1))[: self.n_layers]


# ══════════════════════════════════════════════════════════════════════════════
#  1. RMSNORM
# ══════════════════════════════════════════════════════════════════════════════

class RMSNorm(nn.Module):
    """Root-mean-square normalisation. No additive bias."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps    = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fp32 = x.float()
        rms  = fp32.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (fp32 * rms).to(x.dtype) * self.weight


# ══════════════════════════════════════════════════════════════════════════════
#  2. ROPE
# ══════════════════════════════════════════════════════════════════════════════

def build_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float = 10_000.0,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns (cos, sin) each (seq_len, head_dim // 2), float32."""
    half     = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=device).float() / half))
    t        = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs    = torch.outer(t, inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    x            : (B, n_heads, T, head_dim)
    cos, sin     : (max_seq, head_dim // 2)
    position_ids : (B, T) — supports non-contiguous positions (KV-cache, MoD)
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
    """SwiGLU: out = W_down(SiLU(W_gate(x)) ⊙ W_up(x))."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up   = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff,    d_model, bias=False)
        self.drop   = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(self.drop(F.silu(self.w_gate(x)) * self.w_up(x)))


# ══════════════════════════════════════════════════════════════════════════════
#  4. CONTINUOUS EXTERNAL MEMORY
# ══════════════════════════════════════════════════════════════════════════════
#
# Introduced in v1.2 (JAX), ported correctly in v4.0, preserved here.
# ──────────────────────────────────────────────────────────────────────────────
# Maintains a learnable (mem_size × d_mem) key-value bank that persists
# across tokens as a fixed parameter — not updated per batch, learned via
# backprop like any other weight.
#
# Retrieval mechanism:
#   q = Q_proj(norm(x))                           (B, T, d_mem)
#   sim[b,t,m] = cosine(q[b,t], K[m])             (B, T, mem_size)
#   attn = softmax(sim × temp, dim=-1)
#   read = V_proj(attn @ V)                        (B, T, d_model)
#   out  = x + read                                residual
#
# The temperature (default 10.0) sharpens the cosine distribution.
# d_mem < d_model acts as a bottleneck that encourages compact slot encoding.
#
# Applied as a dedicated layer between the second Mamba block and the
# AgentAttn block. Every 4-layer cycle gets one memory refresh.
# ──────────────────────────────────────────────────────────────────────────────

class ContinuousMemory(nn.Module):
    def __init__(self, cfg: ADAConfig):
        super().__init__()
        self.temp = cfg.mem_temp

        # Learnable memory slots
        self.K = nn.Parameter(torch.randn(cfg.mem_size, cfg.d_mem) * 0.02)
        self.V = nn.Parameter(torch.randn(cfg.mem_size, cfg.d_mem) * 0.02)

        # Projections
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_mem, bias=False)
        self.v_proj = nn.Linear(cfg.d_mem,   cfg.d_model, bias=False)

        # Pre-norm: applied before retrieval; residual added after
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.norm(x)

        q   = self.q_proj(h)                                     # (B, T, d_mem)
        q_n = F.normalize(q,      p=2, dim=-1)                   # unit vectors
        k_n = F.normalize(self.K, p=2, dim=-1)                   # (mem_size, d_mem)

        sim  = torch.einsum("btd,md->btm", q_n, k_n)            # (B, T, mem_size)
        attn = F.softmax(sim * self.temp, dim=-1)

        read = self.v_proj(attn @ self.V)                        # (B, T, d_model)
        return residual + read


# ══════════════════════════════════════════════════════════════════════════════
#  5. DYNAMIC SPARSE GQA
# ══════════════════════════════════════════════════════════════════════════════
#
# Originated in v1.2 (JAX) and v4.0 (PyTorch). Fixed here.
# ──────────────────────────────────────────────────────────────────────────────
# Standard GQA augmented with a learned head-gating mechanism:
#
#   gate_scores = sigmoid( W_gate( mean_pool(x) ) )    (B, n_heads)
#   top-k: keep the k_keep heads with highest gate scores
#   head_mask[b,h] = gate_score[b,h]  if h in top-k,  else 0
#   out = (attn @ v) × head_mask[:, :, None, None]
#
# Gradient path:
#   - Routing indices (topk_idx) are not differentiable — same as MoE.
#   - Gate values at selected positions (topk_vals) ARE differentiable.
#   - scatter_ places topk_vals into head_mask → gradient flows through gate.
#
# v4.0 bug: `head_mask = head_mask.view(B, self.n_heads, 1, 1)` before
#   multiplication was correct, but the head gate used `nn.Sequential` with
#   `nn.Sigmoid()` as a class (not instance). Fixed to `nn.Linear + sigmoid`.
#
# v1.2 bug: `jax.vmap(create_mask)` inside __call__ traced Python functions
#   that XLA cannot constant-fold, causing recompilation. Replaced with
#   scatter_ which is XLA/torch.compile safe.
# ──────────────────────────────────────────────────────────────────────────────

class DynamicSparseGQA(nn.Module):
    def __init__(self, cfg: ADAConfig):
        super().__init__()
        self.n_heads   = cfg.n_heads
        self.n_kv      = cfg.n_kv_heads
        self.head_dim  = cfg.head_dim
        self.n_rep     = cfg.n_heads // cfg.n_kv_heads
        self.scale     = cfg.head_dim ** -0.5
        self.k_keep    = max(1, int(cfg.n_heads * cfg.sparse_keep))

        D, H, Hkv, hd = cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.wq  = nn.Linear(D, H   * hd, bias=False)
        self.wk  = nn.Linear(D, Hkv * hd, bias=False)
        self.wv  = nn.Linear(D, Hkv * hd, bias=False)
        self.wo  = nn.Linear(H * hd, D,   bias=False)
        self.drop = nn.Dropout(cfg.dropout)

        # Head gate: pools the sequence, outputs one scalar per query head.
        # Separate Linear + sigmoid (not nn.Sequential) to avoid module-level
        # sigmoid() being treated as a Module call with incorrect forward sig.
        self.head_gate_proj = nn.Linear(D, H, bias=False)

        cos, sin = build_rope_cache(cfg.max_seq_len, cfg.head_dim, cfg.rope_theta)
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
        k = self.wk(x).reshape(B, T, self.n_kv,   hd).transpose(1, 2)
        v = self.wv(x).reshape(B, T, self.n_kv,   hd).transpose(1, 2)

        q = apply_rope(q, self.rope_cos, self.rope_sin, position_ids)
        k = apply_rope(k, self.rope_cos, self.rope_sin, position_ids)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        # ── dynamic head gating ───────────────────────────────────────────────
        # Mean-pool the sequence to get a single context vector per sample.
        # Gate projects to (B, n_heads); sigmoid squashes to (0, 1).
        gate_scores  = torch.sigmoid(self.head_gate_proj(x.mean(dim=1)))  # (B, H)
        topk_vals, topk_idx = torch.topk(gate_scores, self.k_keep, dim=-1)

        # Build sparse mask: gate_val at selected heads, 0 elsewhere.
        # Gradient flows through topk_vals (not through topk_idx — same trick as MoE).
        head_mask = torch.zeros_like(gate_scores)                         # (B, H)
        head_mask.scatter_(1, topk_idx, topk_vals)
        head_mask = head_mask[:, :, None, None]                           # (B, H, 1, 1)

        # ── standard scaled dot-product attention ─────────────────────────────
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale       # (B,H,T,T)
        causal = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
        scores = scores.masked_fill(~causal[None, None], float("-inf"))

        attn = F.softmax(scores.float(), dim=-1).to(x.dtype)
        attn = self.drop(attn)

        # Apply head mask: zero out pruned heads; weight active heads by gate.
        out = (torch.matmul(attn, v) * head_mask)                        # (B,H,T,hd)
        out = out.transpose(1, 2).reshape(B, T, -1)
        return self.wo(out)


# ══════════════════════════════════════════════════════════════════════════════
#  6. FINE-GRAINED MOE WITH BIAS-CORRECTED LOAD BALANCING
# ══════════════════════════════════════════════════════════════════════════════
#
# Unchanged from v3.0. See that file's docstring for full derivation.
# DeepSeek-V3 §2.3: no auxiliary loss; online expert_bias update only.
# ──────────────────────────────────────────────────────────────────────────────

class Expert(nn.Module):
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
        # Buffer (not Parameter): excluded from optimizer; updated manually.
        self.register_buffer("expert_bias", torch.zeros(cfg.n_experts))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D  = x.shape
        n_tok    = B * T
        x_flat   = x.reshape(n_tok, D)

        logits   = self.router(x_flat)                           # (n_tok, E)
        biased   = logits + self.expert_bias                     # routing signal

        _, topk_idx = torch.topk(biased, self.n_active, dim=-1) # (n_tok, k)

        # Weights from unbiased logits — gradient flows here, not through bias
        weights  = F.softmax(logits.gather(1, topk_idx).float(), dim=-1).to(x.dtype)

        # Dense dispatch: all experts run; pruned by combine weights
        expert_outs = torch.stack(
            [exp(x_flat) for exp in self.experts], dim=1
        )                                                         # (n_tok, E, D)

        combine  = torch.zeros(n_tok, self.n_experts, device=x.device, dtype=x.dtype)
        combine.scatter_(1, topk_idx, weights)
        out      = torch.einsum("te,ted->td", combine, expert_outs)  # (n_tok, D)

        # Online bias update (training only; no loss term; no gradient)
        load     = torch.zeros(self.n_experts, device=x.device, dtype=torch.float32)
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
            load = combine.detach().sum(0)

        return out.reshape(B, T, D), load


# ══════════════════════════════════════════════════════════════════════════════
#  7. MAMBA-2 SSD
# ══════════════════════════════════════════════════════════════════════════════
#
# Unchanged from v3.0. Sequential scan — correct, readable, O(L).
# For production training replace with Triton kernel (mamba_ssm package)
# or wrap in torch.compile() for 3–5× speedup on GPU.
# ──────────────────────────────────────────────────────────────────────────────

class Mamba2SSM(nn.Module):
    def __init__(self, cfg: ADAConfig):
        super().__init__()
        di = cfg.mamba_inner
        N  = cfg.mamba_d_state
        H  = cfg.mamba_n_heads
        hd = cfg.mamba_head_dim

        self.n_heads  = H
        self.head_dim = hd
        self.d_state  = N
        self.d_inner  = di

        # Fused projection: z(di) | x(di) | B(N) | C(N) | dt(H)
        self.in_proj = nn.Linear(cfg.d_model, 2 * di + 2 * N + H, bias=False)

        # Causal depthwise conv — padding d_conv-1 both sides; trim right in forward
        self.conv1d  = nn.Conv1d(
            di, di,
            kernel_size=cfg.mamba_d_conv,
            groups=di,
            padding=cfg.mamba_d_conv - 1,
            bias=True,
        )

        log_dt = (
            torch.rand(H) * (math.log(cfg.mamba_dt_max) - math.log(cfg.mamba_dt_min))
            + math.log(cfg.mamba_dt_min)
        )
        self.dt_bias = nn.Parameter(log_dt)
        self.A_log   = nn.Parameter(
            torch.log(torch.arange(1, H + 1, dtype=torch.float32))
        )
        self.D       = nn.Parameter(torch.ones(H))

        self.out_norm = RMSNorm(di, cfg.norm_eps)
        self.out_proj = nn.Linear(di, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        H, hd, N, di = self.n_heads, self.head_dim, self.d_state, self.d_inner

        proj = self.in_proj(x)                                   # (B,L,2di+2N+H)
        z, x_in, B_in, C_in, dt = proj.split([di, di, N, N, H], dim=-1)

        x_in = F.silu(
            self.conv1d(x_in.transpose(1, 2))[..., :L]
        ).transpose(1, 2)                                         # (B,L,di)
        x_h  = x_in.reshape(B, L, H, hd)                        # (B,L,H,hd)

        A    = -torch.exp(self.A_log.float())                    # (H,)
        dt   = F.softplus(dt.float() + self.dt_bias)            # (B,L,H)
        Abar = torch.exp(dt * A)                                 # (B,L,H)
        Bbar = dt.unsqueeze(-1) * B_in.float().unsqueeze(2)     # (B,L,H,N)

        h  = x.new_zeros(B, H, hd, N, dtype=torch.float32)
        ys = x.new_empty(B, L, H, hd)

        for t in range(L):
            h        = Abar[:, t, :, None, None] * h + Bbar[:, t, :, None, :] * x_h[:, t, :, :, None].float()
            c_t      = C_in[:, t, None, None, :].float()
            y_skip   = self.D[None, :, None] * x_h[:, t].float()
            ys[:, t] = ((h * c_t).sum(-1) + y_skip).to(x.dtype)

        y = self.out_norm(ys.reshape(B, L, di))
        y = y * F.silu(z)
        return self.out_proj(y)


class Mamba2Block(nn.Module):
    """
    Pre-norm Mamba-2. No residual — MoD wrapper owns the weighted residual.
    Returns the SSM contribution only: SSM(norm(x)).
    """

    def __init__(self, cfg: ADAConfig):
        super().__init__()
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ssm  = Mamba2SSM(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ssm(self.norm(x))


# ══════════════════════════════════════════════════════════════════════════════
#  8. MIXTURE OF DEPTHS
# ══════════════════════════════════════════════════════════════════════════════
#
# Unchanged from v3.0. Correct MoD formulation (Raposo §3):
#   selected   : x_out = x + router_weight · block(x)
#   unselected : x_out = x
# Tokens sorted by position before processing — mandatory for causal SSM.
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
        _, top_idx = torch.topk(scores, k, dim=-1, sorted=False)
        weights    = torch.sigmoid(scores.gather(1, top_idx))    # (B, k)

        # Sort by position — causal SSM correctness requirement
        top_idx_sorted, perm = top_idx.sort(dim=-1)
        weights_sorted       = weights.gather(1, perm)

        idx_exp   = top_idx_sorted.unsqueeze(-1).expand(B, k, D)
        x_sel     = x.gather(1, idx_exp)                         # (B, k, D)
        block_out = self.block(x_sel)                            # (B, k, D)

        # MoD residual: selected positions get x + weight · block(x)
        x_proc = x_sel + weights_sorted.unsqueeze(-1) * block_out

        out = x.clone()
        out.scatter_(1, idx_exp, x_proc)
        return out


# ══════════════════════════════════════════════════════════════════════════════
#  9. COMPOSITE BLOCKS
# ══════════════════════════════════════════════════════════════════════════════

class AgentAttnBlock(nn.Module):
    """
    "Agent" attention block: Dynamic Sparse GQA + Fine-Grained MoE.

    The Dynamic Sparse GQA provides head-level sparsity (fewer active heads
    per token) while the MoE provides expert-level sparsity (fewer active
    experts per token). Both are differentiable through their gate/weight values.

    Residuals live inside this block. ContinuousMemory (upstream) handles
    cross-token persistent fact retrieval; this block handles in-context
    reasoning and conditional knowledge routing.
    """

    def __init__(self, cfg: ADAConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn      = DynamicSparseGQA(cfg)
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
#  10. FULL ADA V4.5 MODEL
# ══════════════════════════════════════════════════════════════════════════════

class ADA(nn.Module):
    """
    ADA v4.5 — Adaptive Depth Architecture

    32-layer topology (block_pattern property):
      Layer  0, 1  : MoD( Mamba2Block )    linear-complexity selective SSM
      Layer  2     : ContinuousMemory      external learnable KV retrieval
      Layer  3     : AgentAttnBlock        dynamic sparse GQA + fine-grained MoE
      … × 8 cycles

    Loss:
      L = L_CE(t+1) + 0.3 × mean_i( L_CE(t+i+2) )
      No auxiliary MoE loss. expert_bias absorbs load imbalance signal.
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
            elif bt == "memory":
                self.layers.append(ContinuousMemory(cfg))
            elif bt == "agent_attn":
                self.layers.append(AgentAttnBlock(cfg))
            else:
                raise ValueError(f"Unknown block type: {bt!r}")

        self.norm    = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight   # weight tying

        # MTP: head i predicts token at position t + i + 2
        self.mtp_heads = nn.ModuleList([
            nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            for _ in range(cfg.n_mtp)
        ])

        self._init_weights()

    def _init_weights(self):
        std = 0.02
        nn.init.trunc_normal_(self.embed.weight, std=std)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.trunc_normal_(m.weight, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, RMSNorm):
                nn.init.ones_(m.weight)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        """
        Parameters
        ----------
        input_ids   : (B, T)
        position_ids: (B, T) or None

        Returns
        -------
        logits       : (B, T, vocab_size)
        mtp_logits   : list of n_mtp tensors (B, T, vocab_size)
        expert_loads : list of (n_experts,) per AgentAttn layer
        """
        B, T = input_ids.shape
        if position_ids is None:
            position_ids = (
                torch.arange(T, device=input_ids.device)
                .unsqueeze(0).expand(B, -1)
            )

        x = self.drop(self.embed(input_ids))

        expert_loads: List[torch.Tensor] = []
        for layer in self.layers:
            if isinstance(layer, AgentAttnBlock):
                x, load = layer(x, position_ids)
                expert_loads.append(load)
            else:  # MoD(Mamba2Block) or ContinuousMemory
                x = layer(x)

        x      = self.norm(x)
        logits = self.lm_head(x)
        mtp_logits = [head(x) for head in self.mtp_heads]

        return logits, mtp_logits, expert_loads

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        L = L_main + 0.3 × mean(L_mtp)
        L_main: next-token CE (t → t+1)
        L_mtp : head i: hidden at t → token at t+i+2
        """
        B, T = input_ids.shape
        V    = self.cfg.vocab_size

        logits, mtp_logits, expert_loads = self.forward(input_ids, position_ids)

        main_loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, V),
            input_ids[:, 1:].reshape(-1),
        )

        mtp_loss = torch.tensor(0.0, device=input_ids.device)
        n_valid  = 0
        for i, hl in enumerate(mtp_logits):
            offset = i + 2
            if T - offset <= 0:
                continue
            mtp_loss = mtp_loss + F.cross_entropy(
                hl[:, : T - offset].reshape(-1, V),
                input_ids[:, offset:].reshape(-1),
            )
            n_valid += 1
        if n_valid:
            mtp_loss = mtp_loss / n_valid

        total = main_loss + 0.3 * mtp_loss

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
#  11. PARAMETER COUNT
# ══════════════════════════════════════════════════════════════════════════════

def count_parameters(model: ADA) -> Dict[str, int]:
    total              = sum(p.numel() for p in model.parameters())
    moe_expert_params  = sum(
        p.numel() for n, p in model.named_parameters() if "moe.experts" in n
    )
    mamba_params       = sum(
        p.numel() for l in model.layers
        if isinstance(l, MoD) for p in l.parameters()
    )
    memory_params      = sum(
        p.numel() for l in model.layers
        if isinstance(l, ContinuousMemory) for p in l.parameters()
    )
    cfg                = model.cfg
    active_mamba       = int(mamba_params * cfg.mod_capacity)
    active_expert      = int(moe_expert_params * cfg.n_active / cfg.n_experts)
    non_expert_non_mb  = total - moe_expert_params - mamba_params
    active_total       = non_expert_non_mb + active_mamba + active_expert

    return {
        "total":            total,
        "active_per_token": active_total,
        "mamba_total":      mamba_params,
        "memory_total":     memory_params,
        "moe_expert_total": moe_expert_params,
        "attn_total": sum(
            p.numel() for l in model.layers
            if isinstance(l, AgentAttnBlock)
            for p in l.attn.parameters()
        ),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  12. TRAINING UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def build_optimizer(
    model: ADA,
    lr: float                   = 3e-4,
    weight_decay: float         = 0.1,
    betas: Tuple[float, float]  = (0.9, 0.95),
    eps: float                  = 1e-8,
) -> torch.optim.AdamW:
    """
    AdamW with decoupled weight decay.
    Excluded: bias terms, RMSNorm weights, embedding weights.
    expert_bias is a buffer — already outside the optimizer.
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
    step: int, warmup: int, total: int, max_lr: float, min_lr: float
) -> float:
    if step < warmup:
        return max_lr * step / max(1, warmup)
    if step >= total:
        return min_lr
    t = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * t))


def train_step(
    model: ADA,
    optimizer: torch.optim.AdamW,
    batch: torch.Tensor,
    step: int,
    grad_clip: float   = 1.0,
    warmup_steps: int  = 2_000,
    total_steps: int   = 100_000,
    max_lr: float      = 3e-4,
    min_lr: float      = 3e-5,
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
#  13. INFERENCE
# ══════════════════════════════════════════════════════════════════════════════

@torch.inference_mode()
def generate(
    model: ADA,
    prompt_ids: torch.Tensor,    # (1, T_prompt)
    max_new_tokens: int = 256,
    temperature: float  = 0.8,
    top_k: int          = 50,
    top_p: float        = 0.9,
) -> torch.Tensor:
    """
    Autoregressive generation. No KV-cache — O(L²) per step.
    For production: add KV-cache (attention) + persistent SSM state (Mamba)
    + persistent memory retrieval cache to avoid full recompute.
    """
    model.eval()
    ids = prompt_ids.clone()

    for _ in range(max_new_tokens):
        ids_c       = ids[:, -model.cfg.max_seq_len:]
        logits, _, _ = model(ids_c)
        next_l      = logits[:, -1, :].float()

        if temperature != 1.0:
            next_l = next_l / max(temperature, 1e-5)

        if top_k > 0:
            thresh  = torch.topk(next_l, min(top_k, next_l.shape[-1])).values[:, -1:]
            next_l  = next_l.masked_fill(next_l < thresh, float("-inf"))

        if 0.0 < top_p < 1.0:
            sl, si  = torch.sort(next_l, descending=True)
            cum_p   = torch.cumsum(F.softmax(sl, dim=-1), dim=-1)
            remove  = cum_p - F.softmax(sl, dim=-1) > top_p
            sl      = sl.masked_fill(remove, float("-inf"))
            next_l.scatter_(1, si, sl)

        next_id = torch.multinomial(F.softmax(next_l, dim=-1), num_samples=1)
        ids     = torch.cat([ids, next_id], dim=-1)

    return ids


# ══════════════════════════════════════════════════════════════════════════════
#  14. SMOKE TEST
# ══════════════════════════════════════════════════════════════════════════════

def smoke_test():
    """
    Tiny config that runs on CPU in seconds.
    Verifies: init, forward, loss, backward, optimizer step, generation.
    """
    cfg = ADAConfig(
        vocab_size    = 512,
        d_model       = 64,
        n_heads       = 4,
        n_kv_heads    = 2,
        n_layers      = 4,                 # 1× full cycle
        mamba_d_state = 8,
        mamba_d_conv  = 4,
        mamba_expand  = 2,
        mamba_n_heads = 8,                 # d_inner=128, head_dim=16
        mem_size      = 32,
        d_mem         = 16,
        sparse_keep   = 0.75,
        n_experts     = 4,
        n_active      = 2,
        moe_d_ff      = 32,
        max_seq_len   = 32,
        n_mtp         = 2,
        dropout       = 0.0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = ADA(cfg).to(device)
    counts = count_parameters(model)

    print(f"ADA v4.5 Smoke Test")
    print(f"  Device            : {device}")
    print(f"  Block pattern     : {cfg.block_pattern}")
    print(f"  Total params      : {counts['total']:,}")
    print(f"  Active per token  : {counts['active_per_token']:,}")
    print(f"  Mamba params      : {counts['mamba_total']:,}")
    print(f"  Memory params     : {counts['memory_total']:,}")
    print(f"  MoE expert params : {counts['moe_expert_total']:,}")
    print()

    batch = torch.randint(0, cfg.vocab_size, (2, 32), device=device)
    opt   = build_optimizer(model, lr=1e-3)

    for step in range(5):
        m = train_step(model, opt, batch, step,
                       warmup_steps=2, total_steps=10, max_lr=1e-3, min_lr=1e-4)
        print(f"  step {step}: { {k: round(v, 4) for k, v in m.items()} }")

    print()
    out = generate(model, batch[:1, :8], max_new_tokens=10, top_k=8, top_p=0.9)
    print(f"  Generation output shape : {out.shape}")
    print("  Smoke test PASSED.")


if __name__ == "__main__":
    smoke_test()
