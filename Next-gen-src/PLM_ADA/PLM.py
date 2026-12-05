"""
ADA-PLM v1.0 — Adaptive Depth Architecture for Protein Language Modeling
=========================================================================
Hybrid Mamba-2 SSD / Geometric GQA / Continuous Memory / Fine-Grained MoE

Adapted from ADA v4.5 for multimodal protein sequence & structure learning.
Incorporates concepts from ESM-3 (geometric attention), SaProt (structure tokens),
and ProGen3 (residue-level MoE scaling).

Block pattern (N layers):
  [Mamba2(MoD), Mamba2(MoD), ContinuousMemory, AgentAttn(Geometric)] × (N // 4)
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
class ADAPLMConfig:
    # ── Biological Vocabulary ─────────────────────────────────────────────────
    # 20 standard AAs + special tokens (<pad>, <bos>, <eos>, <mask>, <unk>)
    vocab_size_aa: int      = 25  
    # Foldseek 3Di structural alphabet (typically ~400-4000, using 64 for demo)
    vocab_size_struct: int  = 64  

    # ── Core dimensions ───────────────────────────────────────────────────────
    d_model: int           = 1_280       # Scaled for ~1B param PLM
    n_heads: int           = 16
    n_kv_heads: int        = 4           # GQA: 4:1 ratio
    n_layers: int          = 32

    # ── Mamba-2 SSM ───────────────────────────────────────────────────────────
    mamba_d_state: int     = 128
    mamba_d_conv: int      = 4
    mamba_expand: int      = 2
    mamba_n_heads: int     = 64
    mamba_dt_min: float    = 0.001
    mamba_dt_max: float    = 0.1

    # ── Continuous External Memory ────────────────────────────────────────────
    # Used here to store "functional memory" (e.g., GO terms, domain motifs)
    mem_size: int          = 1_024
    d_mem: int             = 256
    mem_temp: float        = 10.0

    # ── Dynamic Sparse Geometric GQA ──────────────────────────────────────────
    sparse_keep: float     = 0.75
    # 3D coordinate distance bias projection
    dist_proj_dim: int     = 32           # Projects pairwise distances to head bias

    # ── Fine-Grained MoE ─────────────────────────────────────────────────────
    n_experts: int         = 32           # Scaled down from 64 for PLM efficiency
    n_active: int          = 4            # top-k per residue
    moe_d_ff: int          = 1_024
    bias_lr: float         = 1e-3

    # ── Mixture of Depths ─────────────────────────────────────────────────────
    mod_capacity: float    = 0.5

    # ── Multi-Token Prediction ────────────────────────────────────────────────
    n_mtp: int             = 4            # Predict t+2 ... t+5 amino acids

    # ── misc ──────────────────────────────────────────────────────────────────
    max_seq_len: int       = 2_048        # Proteins can be very long
    dropout: float         = 0.0
    rope_theta: float      = 500_000.0
    norm_eps: float        = 1e-6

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
        assert di % self.mamba_n_heads == 0
        return di // self.mamba_n_heads

    @property
    def block_pattern(self) -> List[str]:
        base = ["mamba", "mamba", "memory", "agent_attn"]
        return (base * (self.n_layers // 4 + 1))[: self.n_layers]


# ══════════════════════════════════════════════════════════════════════════════
#  1. RMSNORM & 2. ROPE (Unchanged)
# ══════════════════════════════════════════════════════════════════════════════

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fp32 = x.float()
        rms = fp32.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (fp32 * rms).to(x.dtype) * self.weight

def build_rope_cache(seq_len: int, head_dim: int, theta: float = 10_000.0, device=None) -> Tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=device).float() / half))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos(), freqs.sin()

def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, position_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
    T = x.shape[2]
    half = x.shape[-1] // 2
    if position_ids is not None:
        c = cos[position_ids].unsqueeze(1)
        s = sin[position_ids].unsqueeze(1)
    else:
        c = cos[:T].unsqueeze(0).unsqueeze(0)
        s = sin[:T].unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


# ══════════════════════════════════════════════════════════════════════════════
#  3. SWIGLU FFN (Unchanged)
# ══════════════════════════════════════════════════════════════════════════════

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(self.drop(F.silu(self.w_gate(x)) * self.w_up(x)))


# ══════════════════════════════════════════════════════════════════════════════
#  4. CONTINUOUS EXTERNAL MEMORY (Functional Memory)
# ══════════════════════════════════════════════════════════════════════════════

class ContinuousMemory(nn.Module):
    """Stores learnable functional motifs/domains for cross-token retrieval."""
    def __init__(self, cfg: ADAPLMConfig):
        super().__init__()
        self.temp = cfg.mem_temp
        self.K = nn.Parameter(torch.randn(cfg.mem_size, cfg.d_mem) * 0.02)
        self.V = nn.Parameter(torch.randn(cfg.mem_size, cfg.d_mem) * 0.02)
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_mem, bias=False)
        self.v_proj = nn.Linear(cfg.d_mem, cfg.d_model, bias=False)
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.norm(x)
        q = self.q_proj(h)
        q_n = F.normalize(q, p=2, dim=-1)
        k_n = F.normalize(self.K, p=2, dim=-1)
        sim = torch.einsum("btd,md->btm", q_n, k_n)
        attn = F.softmax(sim * self.temp, dim=-1)
        read = self.v_proj(attn @ self.V)
        return residual + read


# ══════════════════════════════════════════════════════════════════════════════
#  5. DYNAMIC SPARSE GEOMETRIC GQA (ESM-3 Style)
# ══════════════════════════════════════════════════════════════════════════════

class DynamicSparseGeometricGQA(nn.Module):
    """GQA with dynamic head gating AND 3D coordinate distance bias."""
    def __init__(self, cfg: ADAPLMConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.scale = cfg.head_dim ** -0.5
        self.k_keep = max(1, int(cfg.n_heads * cfg.sparse_keep))

        D, H, Hkv, hd = cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.wq = nn.Linear(D, H * hd, bias=False)
        self.wk = nn.Linear(D, Hkv * hd, bias=False)
        self.wv = nn.Linear(D, Hkv * hd, bias=False)
        self.wo = nn.Linear(H * hd, D, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

        # Head gate
        self.head_gate_proj = nn.Linear(D, H, bias=False)
        
        # 3D Distance Bias: projects pairwise distances to per-head bias
        self.dist_proj = nn.Sequential(
            nn.Linear(1, cfg.dist_proj_dim, bias=True),
            nn.GELU(),
            nn.Linear(cfg.dist_proj_dim, H, bias=True)
        )

        cos, sin = build_rope_cache(cfg.max_seq_len, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(
        self, 
        x: torch.Tensor, 
        position_ids: Optional[torch.Tensor] = None,
        coords: Optional[torch.Tensor] = None  # (B, T, 3) C-alpha atoms
    ) -> torch.Tensor:
        B, T, _ = x.shape
        hd = self.head_dim

        q = self.wq(x).reshape(B, T, self.n_heads, hd).transpose(1, 2)
        k = self.wk(x).reshape(B, T, self.n_kv, hd).transpose(1, 2)
        v = self.wv(x).reshape(B, T, self.n_kv, hd).transpose(1, 2)

        q = apply_rope(q, self.rope_cos, self.rope_sin, position_ids)
        k = apply_rope(k, self.rope_cos, self.rope_sin, position_ids)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        # Dynamic head gating
        gate_scores = torch.sigmoid(self.head_gate_proj(x.mean(dim=1)))
        topk_vals, topk_idx = torch.topk(gate_scores, self.k_keep, dim=-1)
        head_mask = torch.zeros_like(gate_scores)
        head_mask.scatter_(1, topk_idx, topk_vals)
        head_mask = head_mask[:, :, None, None]

        # Attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # Geometric Distance Bias (ESM-3 pattern)
        if coords is not None:
            # coords: (B, T, 3) -> dist: (B, T, T)
            dist = torch.cdist(coords, coords, p=2) 
            # Project to (B, 1, T, T, H) -> squeeze to (B, H, T, T)
            dist_bias = self.dist_proj(dist.unsqueeze(-1)).squeeze(-1)
            dist_bias = dist_bias.permute(0, 3, 1, 2) 
            scores = scores + dist_bias

        causal = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
        scores = scores.masked_fill(~causal[None, None], float("-inf"))

        attn = F.softmax(scores.float(), dim=-1).to(x.dtype)
        attn = self.drop(attn)

        out = (torch.matmul(attn, v) * head_mask)
        out = out.transpose(1, 2).reshape(B, T, -1)
        return self.wo(out)


# ══════════════════════════════════════════════════════════════════════════════
#  6. FINE-GRAINED MOE (Residue-level routing)
# ══════════════════════════════════════════════════════════════════════════════

class Expert(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

class FineGrainedMoE(nn.Module):
    def __init__(self, cfg: ADAPLMConfig):
        super().__init__()
        self.n_experts = cfg.n_experts
        self.n_active = cfg.n_active
        self.bias_lr = cfg.bias_lr
        self.router = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)
        self.experts = nn.ModuleList([Expert(cfg.d_model, cfg.moe_d_ff) for _ in range(cfg.n_experts)])
        self.register_buffer("expert_bias", torch.zeros(cfg.n_experts))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        n_tok = B * T
        x_flat = x.reshape(n_tok, D)

        logits = self.router(x_flat)
        biased = logits + self.expert_bias
        _, topk_idx = torch.topk(biased, self.n_active, dim=-1)
        weights = F.softmax(logits.gather(1, topk_idx).float(), dim=-1).to(x.dtype)

        expert_outs = torch.stack([exp(x_flat) for exp in self.experts], dim=1)
        combine = torch.zeros(n_tok, self.n_experts, device=x.device, dtype=x.dtype)
        combine.scatter_(1, topk_idx, weights)
        out = torch.einsum("te,ted->td", combine, expert_outs)

        load = torch.zeros(self.n_experts, device=x.device, dtype=torch.float32)
        if self.training:
            with torch.no_grad():
                load.scatter_add_(0, topk_idx.flatten(), torch.ones(n_tok * self.n_active, device=x.device))
                load_frac = load / max(1, n_tok * self.n_active)
                self.expert_bias.add_(self.bias_lr * (1.0 / self.n_experts - load_frac))
                load = load_frac
        else:
            load = combine.detach().sum(0)

        return out.reshape(B, T, D), load


# ══════════════════════════════════════════════════════════════════════════════
#  7. MAMBA-2 SSD (Unchanged core, excellent for long protein sequences)
# ══════════════════════════════════════════════════════════════════════════════

class Mamba2SSM(nn.Module):
    def __init__(self, cfg: ADAPLMConfig):
        super().__init__()
        di = cfg.mamba_inner
        N = cfg.mamba_d_state
        H = cfg.mamba_n_heads
        hd = cfg.mamba_head_dim

        self.n_heads = H
        self.head_dim = hd
        self.d_state = N
        self.d_inner = di

        self.in_proj = nn.Linear(cfg.d_model, 2 * di + 2 * N + H, bias=False)
        self.conv1d = nn.Conv1d(di, di, kernel_size=cfg.mamba_d_conv, groups=di, padding=cfg.mamba_d_conv - 1, bias=True)
        
        log_dt = torch.rand(H) * (math.log(cfg.mamba_dt_max) - math.log(cfg.mamba_dt_min)) + math.log(cfg.mamba_dt_min)
        self.dt_bias = nn.Parameter(log_dt)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, H + 1, dtype=torch.float32)))
        self.D = nn.Parameter(torch.ones(H))
        self.out_norm = RMSNorm(di, cfg.norm_eps)
        self.out_proj = nn.Linear(di, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        H, hd, N, di = self.n_heads, self.head_dim, self.d_state, self.d_inner

        proj = self.in_proj(x)
        z, x_in, B_in, C_in, dt = proj.split([di, di, N, N, H], dim=-1)

        x_in = F.silu(self.conv1d(x_in.transpose(1, 2))[..., :L]).transpose(1, 2)
        x_h = x_in.reshape(B, L, H, hd)

        A = -torch.exp(self.A_log.float())
        dt = F.softplus(dt.float() + self.dt_bias)
        Abar = torch.exp(dt * A)
        Bbar = dt.unsqueeze(-1) * B_in.float().unsqueeze(2)

        h = x.new_zeros(B, H, hd, N, dtype=torch.float32)
        ys = x.new_empty(B, L, H, hd)

        for t in range(L):
            h = Abar[:, t, :, None, None] * h + Bbar[:, t, :, None, :] * x_h[:, t, :, :, None].float()
            c_t = C_in[:, t, None, None, :].float()
            y_skip = self.D[None, :, None] * x_h[:, t].float()
            ys[:, t] = ((h * c_t).sum(-1) + y_skip).to(x.dtype)

        y = self.out_norm(ys.reshape(B, L, di))
        y = y * F.silu(z)
        return self.out_proj(y)

class Mamba2Block(nn.Module):
    def __init__(self, cfg: ADAPLMConfig):
        super().__init__()
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ssm = Mamba2SSM(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ssm(self.norm(x))


# ══════════════════════════════════════════════════════════════════════════════
#  8. MIXTURE OF DEPTHS & 9. COMPOSITE BLOCKS
# ══════════════════════════════════════════════════════════════════════════════

class MoD(nn.Module):
    def __init__(self, block: nn.Module, d_model: int, capacity: float):
        super().__init__()
        self.block = block
        self.capacity = capacity
        self.router = nn.Linear(d_model, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        k = max(1, int(T * self.capacity))
        scores = self.router(x).squeeze(-1)
        _, top_idx = torch.topk(scores, k, dim=-1, sorted=False)
        weights = torch.sigmoid(scores.gather(1, top_idx))
        
        top_idx_sorted, perm = top_idx.sort(dim=-1)
        weights_sorted = weights.gather(1, perm)
        
        idx_exp = top_idx_sorted.unsqueeze(-1).expand(B, k, D)
        x_sel = x.gather(1, idx_exp)
        block_out = self.block(x_sel)
        
        x_proc = x_sel + weights_sorted.unsqueeze(-1) * block_out
        out = x.clone()
        out.scatter_(1, idx_exp, x_proc)
        return out

class AgentAttnBlock(nn.Module):
    """Geometric Agent block: Dynamic Sparse Geometric GQA + Fine-Grained MoE."""
    def __init__(self, cfg: ADAPLMConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = DynamicSparseGeometricGQA(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.moe = FineGrainedMoE(cfg)

    def forward(self, x: torch.Tensor, position_ids: Optional[torch.Tensor] = None, coords: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        x = x + self.attn(self.attn_norm(x), position_ids, coords)
        moe_out, load = self.moe(self.ffn_norm(x))
        x = x + moe_out
        return x, load


# ══════════════════════════════════════════════════════════════════════════════
#  10. FULL ADA-PLM MODEL
# ══════════════════════════════════════════════════════════════════════════════

class ADA_PLM(nn.Module):
    """
    Multimodal Protein Language Model.
    Inputs: Amino Acid IDs + Structure IDs (optional) + 3D Coords (optional)
    Outputs: AA Logits + Structure Logits + MTP Logits
    """
    def __init__(self, cfg: ADAPLMConfig):
        super().__init__()
        self.cfg = cfg

        # Embeddings
        self.aa_embed = nn.Embedding(cfg.vocab_size_aa, cfg.d_model)
        self.struct_embed = nn.Embedding(cfg.vocab_size_struct, cfg.d_model, padding_idx=0)
        self.drop = nn.Dropout(cfg.dropout)

        self.layers = nn.ModuleList()
        for bt in cfg.block_pattern:
            if bt == "mamba":
                self.layers.append(MoD(Mamba2Block(cfg), cfg.d_model, cfg.mod_capacity))
            elif bt == "memory":
                self.layers.append(ContinuousMemory(cfg))
            elif bt == "agent_attn":
                self.layers.append(AgentAttnBlock(cfg))

        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        
        # Heads (Weight tying for AA head)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size_aa, bias=False)
        self.lm_head.weight = self.aa_embed.weight 
        
        # Structure prediction head (no weight tying)
        self.struct_head = nn.Linear(cfg.d_model, cfg.vocab_size_struct, bias=False)
        
        # MTP heads for sequence generation
        self.mtp_heads = nn.ModuleList([
            nn.Linear(cfg.d_model, cfg.vocab_size_aa, bias=False) for _ in range(cfg.n_mtp)
        ])

        self._init_weights()

    def _init_weights(self):
        std = 0.02
        nn.init.trunc_normal_(self.aa_embed.weight, std=std)
        nn.init.trunc_normal_(self.struct_embed.weight, std=std)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, RMSNorm):
                nn.init.ones_(m.weight)

    def forward(
        self, 
        aa_ids: torch.Tensor, 
        struct_ids: Optional[torch.Tensor] = None,
        coords: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        """
        aa_ids: (B, T) amino acid tokens
        struct_ids: (B, T) structure tokens (optional)
        coords: (B, T, 3) 3D coordinates (optional)
        """
        B, T = aa_ids.shape
        if position_ids is None:
            position_ids = torch.arange(T, device=aa_ids.device).unsqueeze(0).expand(B, -1)

        # Multimodal input fusion
        x = self.aa_embed(aa_ids)
        if struct_ids is not None:
            x = x + self.struct_embed(struct_ids)
        x = self.drop(x)

        expert_loads = []
        for layer in self.layers:
            if isinstance(layer, AgentAttnBlock):
                x, load = layer(x, position_ids, coords)
                expert_loads.append(load)
            else:
                x = layer(x)

        x = self.norm(x)
        
        # Multi-task heads
        aa_logits = self.lm_head(x)
        
        struct_logits = None
        if struct_ids is not None:
            struct_logits = self.struct_head(x)
            
        mtp_logits = [head(x) for head in self.mtp_heads]

        return aa_logits, struct_logits, mtp_logits, expert_loads

    def compute_loss(
        self, 
        aa_ids: torch.Tensor, 
        struct_ids: Optional[torch.Tensor] = None,
        coords: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        B, T = aa_ids.shape
        V_aa = self.cfg.vocab_size_aa
        V_st = self.cfg.vocab_size_struct

        aa_logits, struct_logits, mtp_logits, expert_loads = self.forward(aa_ids, struct_ids, coords)

        # Main Sequence Loss (Next AA prediction)
        main_loss = F.cross_entropy(aa_logits[:, :-1].reshape(-1, V_aa), aa_ids[:, 1:].reshape(-1))

        # Structure Loss (Next Structure token prediction)
        struct_loss = torch.tensor(0.0, device=aa_ids.device)
        if struct_logits is not None:
            struct_loss = F.cross_entropy(struct_logits[:, :-1].reshape(-1, V_st), struct_ids[:, 1:].reshape(-1))

        # Multi-Token Prediction Loss
        mtp_loss = torch.tensor(0.0, device=aa_ids.device)
        n_valid = 0
        for i, hl in enumerate(mtp_logits):
            offset = i + 2
            if T - offset <= 0:
                continue
            mtp_loss = mtp_loss + F.cross_entropy(hl[:, :T-offset].reshape(-1, V_aa), aa_ids[:, offset:].reshape(-1))
            n_valid += 1
        if n_valid: mtp_loss = mtp_loss / n_valid

        # Weighted total loss
        total = main_loss + 0.5 * struct_loss + 0.3 * mtp_loss

        return total, {
            "loss": total.item(),
            "loss_aa": main_loss.item(),
            "loss_struct": struct_loss.item(),
            "loss_mtp": mtp_loss.item(),
        }

# ══════════════════════════════════════════════════════════════════════════════
#  14. SMOKE TEST
# ══════════════════════════════════════════════════════════════════════════════

def smoke_test():
    cfg = ADAPLMConfig(
        vocab_size_aa=25,
        vocab_size_struct=64,
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        n_layers=4,
        mamba_d_state=8,
        mamba_n_heads=8,
        mem_size=32,
        d_mem=16,
        n_experts=4,
        n_active=2,
        moe_d_ff=64,
        max_seq_len=32,
        n_mtp=2,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ADA_PLM(cfg).to(device)

    print(f"ADA-PLM Smoke Test")
    print(f"  Device: {device}")
    print(f"  Block pattern: {cfg.block_pattern}")

    # Fake protein batch (B=2, T=32)
    aa_ids = torch.randint(0, cfg.vocab_size_aa, (2, 32), device=device)
    struct_ids = torch.randint(0, cfg.vocab_size_struct, (2, 32), device=device)
    coords = torch.randn(2, 32, 3, device=device)  # Random 3D coords

    opt = build_optimizer(model, lr=1e-3) if 'build_optimizer' in globals() else torch.optim.AdamW(model.parameters(), lr=1e-3)

    for step in range(3):
        model.train()
        loss, metrics = model.compute_loss(aa_ids, struct_ids, coords)
        opt.zero_grad()
        loss.backward()
        opt.step()
        print(f"  Step {step}: {metrics}")

    print("  Smoke test PASSED.")

if __name__ == "__main__":
    smoke_test()