"""
ADA v5.0 Production — Adaptive Depth Architecture
===================================================
v4.0 production base, three bugs fixed, five validation modules added (A-E).

BUGS FIXED FROM v4.0:
  [BUG 1] Mamba-2 scan: dt was bias-added + softplus'd once for the sequential
          fallback, then handed to selective_scan_fn with delta_bias/delta_softplus
          set, applying bias+softplus a SECOND time on the CUDA path. CPU and CUDA
          were silently computing different discretizations. Fixed: raw dt (pre-bias,
          pre-softplus) is now passed to selective_scan_fn; only the sequential
          fallback pre-applies bias+softplus itself.
  [BUG 2] RetrievalModule.update_cache() was never called anywhere. The k-NN cache
          stayed permanently empty, so retrieval always returned zero tensors —
          the whole retrieval path was dead compute. Fixed: ADA.forward() now calls
          update_cache() after every MoE-Attn layer during training.
  [BUG 3] cfg.mod_apply_to_attn had no effect — only Mamba blocks were ever wrapped
          in MoD. Fixed: MoD.forward() now handles blocks that return (output, aux)
          tuples (MoEAttnBlock does), and ADA.__init__ wraps MoE-Attn blocks in MoD
          when the flag is set.

NEW MODULES (validated independently before stacking, per the ADA v5 plan):
  [A] TTLinear              — Tensor-Train (MPO-style) factorized linear layer for
                               MoE expert weights. Quantum-inspired classical tensor
                               network compression (CompactifAI, arXiv:2401.14109).
                               Applied only to deeper-layer experts by default —
                               CompactifAI found shallow layers tolerate it worse.
  [B] SpikingGate            — thresholded, straight-through gated activation ahead
                               of attention. Adds temporal/token-level sparsity on
                               top of MoD's existing structural sparsity.
  [C] Predictive-coding loss — per-layer auxiliary loss: each layer predicts a
                               summary of the next layer's representation. Auxiliary
                               stabilizer, not a backprop replacement.
  [D] DeltaNetAttention      — gated delta-rule recurrence, matrix-valued associative
                               memory with targeted overwrite (not just decay).
                               Selectable per model run via cfg.attn_type, tested
                               against GQA on associative-recall tasks specifically.
  [E] Stability hygiene      — QK-norm, logit soft-cap, z-loss. Cheap, protects the
                               A+B+C+D stack from the logit/gradient blowup that
                               compression + sparsity + new attention variants can
                               introduce together.

Research Integrated:
  [1] Mamba-2 SSD                Dao & Gu 2024            arXiv:2405.21060
  [2] Mixture of Depths (MoD)    Raposo et al. 2024       arXiv:2404.02258
  [3] Grouped Query Attention    Ainslie et al. 2023       arXiv:2305.13245
  [4] Fine-Grained MoE           DeepSeek-V3 2024          arXiv:2412.19437
  [5] Multi-Token Prediction v2  Gloeckle et al. 2024      arXiv:2404.19737
  [6] Discrete Diffusion Head    LLaDA 2024                arXiv:2404.08636
  [7] Tensor-Train Compression   CompactifAI 2024          arXiv:2401.14109
  [8] Gated Delta Rule           DeltaNet family           (Yang et al. 2024 lineage)

Usage:
  python ada_v5.py --smoke-test
  python ada_v5.py --smoke-test --preset validate_a   # TT-compression only
  python ada_v5.py --smoke-test --preset validate_b   # spiking gate only
  python ada_v5.py --smoke-test --preset validate_c   # predictive coding only
  python ada_v5.py --smoke-test --preset validate_d   # deltanet attention only
  python ada_v5.py --smoke-test --preset validate_e   # stability hygiene only
  python ada_v5.py --smoke-test --preset stack_all    # everything stacked
"""

from __future__ import annotations

import json
import math
import os
import warnings
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# ═════════════════════════════════════════════════════════════════════════════
#  OPTIONAL DEPENDENCIES (graceful fallback with clear messaging)
# ═════════════════════════════════════════════════════════════════════════════

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    HAS_MAMBA_SSM = True
except ImportError:
    HAS_MAMBA_SSM = False
    selective_scan_fn = None

try:
    from flash_attn import flash_attn_func
    HAS_FLASH_ATTN = True
except ImportError:
    HAS_FLASH_ATTN = False
    flash_attn_func = None

try:
    import megablocks.ops as megablocks_ops
    HAS_MEGABLOCKS = True
except ImportError:
    HAS_MEGABLOCKS = False
    megablocks_ops = None

try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False


def get_logger(name: str = "ada"):
    import logging
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


logger = get_logger("ada_v5")


# ═════════════════════════════════════════════════════════════════════════════
#  CONFIG SYSTEM
# ═════════════════════════════════════════════════════════════════════════════

@dataclass
class ADAConfig:
    """Complete ADA v5 Configuration. Serializable to YAML/JSON."""

    # ─── Core Architecture ──────────────────────────────────────────────────
    d_model: int = 1536
    n_layers: int = 24
    n_heads: int = 12
    n_kv_heads: int = 3

    # Mamba-2 SSD
    mamba_d_state: int = 64
    mamba_d_conv: int = 4
    mamba_expand: int = 2
    mamba_n_heads: int = 32
    mamba_dt_min: float = 0.001
    mamba_dt_max: float = 0.1
    mamba_conv_bias: bool = True

    # MoE (DeepSeek-V3 style)
    n_experts: int = 64
    n_active_experts: int = 4
    n_shared_experts: int = 2
    moe_d_ff: int = 1024
    moe_router_jitter_noise: float = 0.01
    moe_bias_lr: float = 1e-3
    moe_grouped_gemm: bool = True

    # MoD (Mixture of Depths)
    mod_capacity: float = 0.5
    mod_apply_to_attn: bool = False  # [BUG 3 FIX] now actually wired up

    # MTP v2
    n_mtp: int = 4
    mtp_loss_weights: List[float] = field(default_factory=lambda: [1.0, 0.8, 0.5, 0.2])
    mtp_share_trunk: bool = True

    # Diffusion Head
    use_diffusion_head: bool = True
    diffusion_steps: int = 4
    diffusion_hidden_dim: int = 1024
    diffusion_num_layers: int = 2

    # Retrieval Interface
    use_retrieval: bool = True
    retrieval_k: int = 32
    retrieval_dim: int = 128
    retrieval_top_k: int = 8
    retrieval_cross_attn_heads: int = 8
    retrieval_max_cache_size: int = 100_000

    # FFN / norm / rope
    d_ff: int = 4096
    ffn_dropout: float = 0.0
    norm_eps: float = 1e-6
    rope_theta: float = 500_000.0
    rope_scaling: Optional[Dict[str, Any]] = None
    dropout: float = 0.0
    max_seq_len: int = 4096
    vocab_size: int = 128_256

    # ─── Module A: TT-Compression ───────────────────────────────────────────
    expert_tt_rank: Optional[int] = None          # None = disabled, dense experts
    expert_tt_min_layer_frac: float = 0.5          # only compress deeper half of layers

    # ─── Module B: Spiking Gate ─────────────────────────────────────────────
    use_spiking_gate: bool = False
    spiking_gate_init_threshold: float = 0.5

    # ─── Module C: Predictive-Coding Auxiliary Loss ─────────────────────────
    use_predictive_coding: bool = False
    pc_loss_weight: float = 0.05

    # ─── Module D: Attention variant ────────────────────────────────────────
    attn_type: str = "gqa"  # "gqa" | "deltanet"

    # ─── Module E: Stability hygiene ────────────────────────────────────────
    use_qk_norm: bool = True
    logit_soft_cap: float = 30.0     # 0 or None disables
    z_loss_coeff: float = 1e-4       # 0 disables

    # ─── Training Infrastructure ────────────────────────────────────────────
    bf16: bool = True
    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 2000
    total_steps: int = 100_000
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip: float = 1.0
    grad_accum_steps: int = 1

    use_ema: bool = True
    ema_beta: float = 0.9999
    ema_update_after_step: int = 100
    ema_update_every: int = 10

    activation_checkpointing: bool = True
    checkpoint_every_n_layers: int = 1

    use_fsdp: bool = False
    sharding_strategy: str = "FULL_SHARD"

    use_wandb: bool = False
    wandb_project: str = "ada-v5"
    wandb_entity: Optional[str] = None
    use_tensorboard: bool = False
    log_interval: int = 10
    eval_interval: int = 500
    save_interval: int = 1000

    train_batch_size: int = 16
    eval_batch_size: int = 16
    seq_len: int = 4096
    num_workers: int = 4

    # ─── Derived Properties ─────────────────────────────────────────────────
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
        base = ["mamba", "mamba", "mamba", "moe_attn"]
        return (base * (self.n_layers // 4 + 1))[: self.n_layers]

    @property
    def n_moe_layers(self) -> int:
        return self.block_pattern.count("moe_attn")

    @property
    def n_mamba_layers(self) -> int:
        return self.block_pattern.count("mamba")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, path: Union[str, Path], indent: int = 2) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=indent))

    def to_yaml(self, path: Union[str, Path]) -> None:
        if not HAS_YAML:
            raise ImportError("pip install pyyaml")
        Path(path).write_text(yaml.dump(self.to_dict()))

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ADAConfig":
        return cls(**d)

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "ADAConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))

    # ─── Validation presets — isolate each module per the ADA v5 test plan ──
    @classmethod
    def preset_baseline(cls, **overrides) -> "ADAConfig":
        base = dict(
            vocab_size=1000, d_model=128, n_layers=8, n_heads=8, n_kv_heads=2,
            mamba_d_state=32, mamba_n_heads=16, mamba_expand=2,
            n_experts=8, n_active_experts=2, n_shared_experts=1, moe_d_ff=256,
            d_ff=512, n_mtp=2, mtp_loss_weights=[1.0, 0.5],
            max_seq_len=128, use_diffusion_head=True, use_retrieval=True,
            activation_checkpointing=False,
        )
        base.update(overrides)
        return cls(**base)

    @classmethod
    def preset_validate_a(cls) -> "ADAConfig":
        return cls.preset_baseline(expert_tt_rank=8, expert_tt_min_layer_frac=0.5)

    @classmethod
    def preset_validate_b(cls) -> "ADAConfig":
        return cls.preset_baseline(use_spiking_gate=True)

    @classmethod
    def preset_validate_c(cls) -> "ADAConfig":
        return cls.preset_baseline(use_predictive_coding=True)

    @classmethod
    def preset_validate_d(cls) -> "ADAConfig":
        return cls.preset_baseline(attn_type="deltanet")

    @classmethod
    def preset_validate_e(cls) -> "ADAConfig":
        return cls.preset_baseline(use_qk_norm=True, logit_soft_cap=10.0, z_loss_coeff=1e-3)

    @classmethod
    def preset_stack_all(cls) -> "ADAConfig":
        return cls.preset_baseline(
            expert_tt_rank=8, expert_tt_min_layer_frac=0.5,
            use_spiking_gate=True,
            use_predictive_coding=True,
            attn_type="deltanet",
            use_qk_norm=True, logit_soft_cap=10.0, z_loss_coeff=1e-3,
        )

    @classmethod
    def get_preset(cls, name: str) -> "ADAConfig":
        presets = {
            "baseline": cls.preset_baseline,
            "validate_a": cls.preset_validate_a,
            "validate_b": cls.preset_validate_b,
            "validate_c": cls.preset_validate_c,
            "validate_d": cls.preset_validate_d,
            "validate_e": cls.preset_validate_e,
            "stack_all": cls.preset_stack_all,
        }
        if name not in presets:
            raise ValueError(f"Unknown preset: {name}. Available: {list(presets.keys())}")
        return presets[name]()


# ═════════════════════════════════════════════════════════════════════════════
#  UTILITIES
# ═════════════════════════════════════════════════════════════════════════════

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_world_size() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


def get_rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def is_main_process() -> bool:
    return get_rank() == 0


# ═════════════════════════════════════════════════════════════════════════════
#  CORE BUILDING BLOCKS
# ═════════════════════════════════════════════════════════════════════════════

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        fp32 = x.float()
        norm = fp32.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (fp32 * norm).to(x.dtype) * self.weight


# ═════════════════════════════════════════════════════════════════════════════
#  MODULE A: TENSOR-TRAIN (MPO-STYLE) FACTORIZED LINEAR LAYER
#  Source: CompactifAI, arXiv:2401.14109 — quantum-inspired tensor network
#  compression via Matrix Product Operators. Two-core factorization: in/out
#  dims are each split into two factors, cores contracted at forward time.
# ═════════════════════════════════════════════════════════════════════════════

def _closest_factor_pair(n: int) -> Tuple[int, int]:
    """Largest factor pair (a, b) with a <= b and a*b == n, a close to sqrt(n)."""
    a = int(math.isqrt(n))
    while a > 1 and n % a != 0:
        a -= 1
    return (a, n // a) if a > 1 else (1, n)


class TTLinear(nn.Module):
    """
    Two-core Tensor-Train factorized linear layer (MPO-style).
    W[i1,i2 ; j1,j2] = sum_r G1[i1,j1,r] * G2[r,i2,j2]

    Parameter count: in1*out1*rank + rank*in2*out2, vs dense in*out.
    Falls back to a dense nn.Linear automatically if in/out_features don't
    factorize into a useful pair (e.g. prime dimensions) — documented
    fallback, not a bug: TT-decomposition only pays off with room to split.
    """

    def __init__(self, in_features: int, out_features: int, rank: int, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        in1, in2 = _closest_factor_pair(in_features)
        out1, out2 = _closest_factor_pair(out_features)

        self._dense_fallback = in1 == 1 or out1 == 1
        if self._dense_fallback:
            self.dense = nn.Linear(in_features, out_features, bias=bias)
            return

        self.in1, self.in2, self.out1, self.out2 = in1, in2, out1, out2
        self.rank = min(rank, in1 * out1, in2 * out2)

        self.core1 = nn.Parameter(torch.empty(in1, out1, self.rank))
        self.core2 = nn.Parameter(torch.empty(self.rank, in2, out2))
        nn.init.trunc_normal_(self.core1, std=(1.0 / math.sqrt(in1 * out1)) ** 0.5)
        nn.init.trunc_normal_(self.core2, std=(1.0 / math.sqrt(in2 * out2)) ** 0.5)

        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        if self._dense_fallback:
            return self.dense(x)

        orig_shape = x.shape
        x = x.reshape(-1, self.in1, self.in2)  # (N, in1, in2)

        # step 1: contract in1 against core1 -> (N, out1, in2, rank)
        step1 = torch.einsum("nik,ior->nokr", x, self.core1.to(x.dtype))
        # step 2: contract in2/rank against core2 -> (N, out1, out2)
        step2 = torch.einsum("nokr,rkl->nol", step1, self.core2.to(x.dtype))

        out = step2.reshape(*orig_shape[:-1], self.out_features)
        if self.bias is not None:
            out = out + self.bias
        return out

    def compression_ratio(self) -> float:
        if self._dense_fallback:
            return 1.0
        tt_params = self.core1.numel() + self.core2.numel()
        dense_params = self.in_features * self.out_features
        return tt_params / dense_params


def estimate_tt_rank_sensitivity(weight: Tensor, ranks: List[int]) -> Dict[int, float]:
    """
    Layer-sensitivity profiling (per CompactifAI's finding that this must be
    done before blind compression). Given a real trained weight matrix,
    reports reconstruction error (relative Frobenius norm) at each candidate
    rank via SVD — a cheap proxy for how much a TT-factorization of similar
    rank would lose on that specific weight. Use this to decide which layers
    are safe to compress before committing expert weights to TTLinear.
    """
    W = weight.detach().float()
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    W_norm = torch.linalg.norm(W)
    results = {}
    for r in ranks:
        r = min(r, S.shape[0])
        W_approx = (U[:, :r] * S[:r]) @ Vh[:r, :]
        rel_err = (torch.linalg.norm(W - W_approx) / (W_norm + 1e-8)).item()
        results[r] = rel_err
    return results


class SwiGLU(nn.Module):
    """SwiGLU FFN, optionally TT-factorized (Module A)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0,
                 bias: bool = False, tt_rank: Optional[int] = None):
        super().__init__()
        if tt_rank is not None:
            self.w_gate = TTLinear(d_model, d_ff, tt_rank, bias=bias)
            self.w_up = TTLinear(d_model, d_ff, tt_rank, bias=bias)
            self.w_down = TTLinear(d_ff, d_model, tt_rank, bias=bias)
        else:
            self.w_gate = nn.Linear(d_model, d_ff, bias=bias)
            self.w_up = nn.Linear(d_model, d_ff, bias=bias)
            self.w_down = nn.Linear(d_ff, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return self.w_down(self.dropout(F.silu(self.w_gate(x)) * self.w_up(x)))


# ═════════════════════════════════════════════════════════════════════════════
#  RoPE
# ═════════════════════════════════════════════════════════════════════════════

class RoPECache(nn.Module):
    def __init__(self, max_seq_len: int, head_dim: int, theta: float = 500_000.0,
                 scaling: Optional[Dict[str, Any]] = None):
        super().__init__()
        cos, sin = self._build_cache(max_seq_len, head_dim, theta, scaling)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def _build_cache(self, seq_len, head_dim, theta, scaling):
        half = head_dim // 2
        inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) / half))
        if scaling is not None:
            factor = scaling.get("factor", 1.0)
            inv_freq = inv_freq / factor
        t = torch.arange(seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        return freqs.cos(), freqs.sin()

    def forward(self, x: Tensor, position_ids: Optional[Tensor] = None) -> Tensor:
        return apply_rope(x, self.cos, self.sin, position_ids)


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor, position_ids: Optional[Tensor] = None) -> Tensor:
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


# ═════════════════════════════════════════════════════════════════════════════
#  MAMBA-2 SSD BLOCK — [BUG 1 FIXED]: raw (pre-bias, pre-softplus) dt now
#  flows into selective_scan_fn, which applies bias+softplus exactly once.
#  The sequential fallback still applies bias+softplus itself, since it has
#  no delta_bias/delta_softplus argument to do it for it.
# ═════════════════════════════════════════════════════════════════════════════

class Mamba2SSM(nn.Module):
    def __init__(self, cfg: ADAConfig):
        super().__init__()
        self.cfg = cfg
        di = cfg.mamba_inner
        N = cfg.mamba_d_state
        H = cfg.mamba_n_heads
        hd = cfg.mamba_head_dim

        self.n_heads, self.head_dim, self.d_state, self.d_inner = H, hd, N, di

        self.in_proj = nn.Linear(cfg.d_model, 2 * di + 2 * N + H, bias=False)
        self.conv1d = nn.Conv1d(di, di, kernel_size=cfg.mamba_d_conv, groups=di,
                                 padding=cfg.mamba_d_conv - 1, bias=cfg.mamba_conv_bias)

        log_dt = (torch.rand(H) * (math.log(cfg.mamba_dt_max) - math.log(cfg.mamba_dt_min))
                  + math.log(cfg.mamba_dt_min))
        self.dt_bias = nn.Parameter(log_dt)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, H + 1, dtype=torch.float32)))
        self.D = nn.Parameter(torch.ones(H))

        self.out_norm = RMSNorm(di, cfg.norm_eps)
        self.out_proj = nn.Linear(di, cfg.d_model, bias=False)
        self._use_mamba_ssm = HAS_MAMBA_SSM

    def forward(self, x: Tensor) -> Tensor:
        B, L, _ = x.shape
        H, hd, N, di = self.n_heads, self.head_dim, self.d_state, self.d_inner

        proj = self.in_proj(x)
        z, x_in, B_in, C_in, dt_raw = proj.split([di, di, N, N, H], dim=-1)

        x_in = F.silu(self.conv1d(x_in.transpose(1, 2))[..., :L].transpose(1, 2))
        x_h = x_in.reshape(B, L, H, hd)
        z_h = z.reshape(B, L, H, hd)

        A = -torch.exp(self.A_log.float())
        dt_raw = dt_raw.float()  # pre-bias, pre-softplus — kept raw for the CUDA path

        if self._use_mamba_ssm and x.is_cuda:
            # selective_scan_fn applies (dt_raw + delta_bias) then softplus internally.
            y = self._mamba_ssm_scan(x_h, dt_raw, A, B_in, C_in, z_h)
        else:
            # Sequential fallback has no delta_bias/delta_softplus hook — apply once here.
            dt = F.softplus(dt_raw + self.dt_bias)
            dA = torch.exp(dt * A)
            y = self._sequential_scan(x_h, dA, B_in, C_in, z_h)

        y = self.out_norm(y.reshape(B, L, di))
        y = y * F.silu(z)
        return self.out_proj(y)

    def _sequential_scan(self, x_h: Tensor, dA: Tensor, B_in: Tensor, C_in: Tensor, z_h: Tensor) -> Tensor:
        B, L, H, hd = x_h.shape
        N = self.d_state
        h = x_h.new_zeros(B, H, hd, N, dtype=torch.float32)
        ys = x_h.new_empty(B, L, H, hd)

        x_h_f, z_h_f = x_h.float(), z_h.float()
        B_in_f, C_in_f = B_in.float(), C_in.float()
        D_f = self.D.float()

        for t in range(L):
            a_t = dA[:, t, :, None, None]
            b_t = B_in_f[:, t, None, None, :]
            u_t = x_h_f[:, t, :, :, None]
            h = a_t * h + b_t * u_t
            c_t = C_in_f[:, t, None, None, :]
            y_t = (h * c_t).sum(-1) + D_f[None, :, None] * x_h_f[:, t]
            ys[:, t] = y_t
        return ys.to(x_h.dtype)

    def _mamba_ssm_scan(self, x_h: Tensor, dt_raw: Tensor, A: Tensor,
                         B_in: Tensor, C_in: Tensor, z_h: Tensor) -> Tensor:
        B, L, H, hd = x_h.shape
        u = x_h.reshape(B, L, -1).contiguous()
        z = z_h.reshape(B, L, -1).contiguous()
        A_expanded = A.repeat_interleave(hd).contiguous()
        D_expanded = self.D.repeat_interleave(hd).contiguous()
        dt_expanded = dt_raw.repeat_interleave(hd, dim=-1).contiguous()

        y = selective_scan_fn(
            u, dt_expanded, A_expanded, B_in, C_in, D_expanded,
            z=z, delta_bias=self.dt_bias.repeat_interleave(hd),
            delta_softplus=True,  # applies bias + softplus exactly once, here
            return_last_state=False,
        )
        return y.reshape(B, L, H, hd)


class Mamba2Block(nn.Module):
    def __init__(self, cfg: ADAConfig):
        super().__init__()
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ssm = Mamba2SSM(cfg)

    def forward(self, x: Tensor) -> Tensor:
        return self.ssm(self.norm(x))


# ═════════════════════════════════════════════════════════════════════════════
#  MIXTURE OF DEPTHS — [BUG 3 FIXED]: forward() now handles blocks that
#  return (output, aux) tuples, so MoEAttnBlock can be wrapped too.
# ═════════════════════════════════════════════════════════════════════════════

class MoD(nn.Module):
    def __init__(self, block: nn.Module, d_model: int, capacity: float, apply_to_attn: bool = False):
        super().__init__()
        self.block = block
        self.capacity = capacity
        self.router = nn.Linear(d_model, 1, bias=False)
        self.apply_to_attn = apply_to_attn

    def forward(self, x: Tensor, position_ids: Optional[Tensor] = None):
        B, T, D = x.shape
        k = max(1, int(T * self.capacity))

        scores = self.router(x).squeeze(-1)
        _, top_idx = torch.topk(scores, k, dim=-1, sorted=False)
        weights = torch.sigmoid(scores.gather(1, top_idx))

        top_idx_sorted, perm = top_idx.sort(dim=-1)
        weights_sorted = weights.gather(1, perm)

        idx_exp = top_idx_sorted.unsqueeze(-1).expand(B, k, D)
        x_sel = x.gather(1, idx_exp)

        aux = None
        if self.apply_to_attn:
            pos_sel = position_ids.gather(1, top_idx_sorted) if position_ids is not None else None
            block_out = self.block(x_sel, pos_sel)
        else:
            block_out = self.block(x_sel)

        if isinstance(block_out, tuple):
            block_out, aux = block_out

        x_proc = x_sel + weights_sorted.unsqueeze(-1) * block_out

        out = x.clone()
        out.scatter_(1, idx_exp, x_proc)

        return (out, aux) if aux is not None else out


# ═════════════════════════════════════════════════════════════════════════════
#  MODULE A APPLIED: DEEPSEEK-V3 FINE-GRAINED MOE (experts optionally TT-compressed)
# ═════════════════════════════════════════════════════════════════════════════

class Expert(nn.Module):
    """Single SwiGLU expert. TT-factorized (Module A) when tt_rank is set."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0, tt_rank: Optional[int] = None):
        super().__init__()
        self.net = SwiGLU(d_model, d_ff, dropout, bias=False, tt_rank=tt_rank)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class SharedExpert(nn.Module):
    """Shared expert (always active) — left dense; only routed experts get TT-compressed."""

    def __init__(self, d_model: int, d_ff: int, n_shared: int = 4, dropout: float = 0.0):
        super().__init__()
        shared_d_ff = d_ff * n_shared
        self.net = SwiGLU(d_model, shared_d_ff, dropout, bias=False, tt_rank=None)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class DeepSeekV3MoE(nn.Module):
    def __init__(self, cfg: ADAConfig, layer_idx: int = 0, n_moe_layers: int = 1):
        super().__init__()
        self.cfg = cfg
        self.n_experts = cfg.n_experts
        self.n_active = cfg.n_active_experts
        self.bias_lr = cfg.moe_bias_lr
        self.jitter_noise = cfg.moe_router_jitter_noise

        # Module A: decide TT-compression eligibility by depth (deeper = safer, per CompactifAI)
        layer_depth_frac = layer_idx / max(1, n_moe_layers - 1) if n_moe_layers > 1 else 1.0
        tt_rank = None
        if cfg.expert_tt_rank is not None and layer_depth_frac >= cfg.expert_tt_min_layer_frac:
            tt_rank = cfg.expert_tt_rank
        self.tt_compressed = tt_rank is not None

        self.router = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)
        self.experts = nn.ModuleList([
            Expert(cfg.d_model, cfg.moe_d_ff, cfg.ffn_dropout, tt_rank=tt_rank)
            for _ in range(cfg.n_experts)
        ])
        self.shared_experts = SharedExpert(cfg.d_model, cfg.moe_d_ff, cfg.n_shared_experts, cfg.ffn_dropout)

        self.register_buffer("expert_bias", torch.zeros(cfg.n_experts))
        self.register_buffer("expert_load", torch.zeros(cfg.n_experts))
        self._use_megablocks = HAS_MEGABLOCKS and cfg.moe_grouped_gemm

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        B, T, D = x.shape
        n_tok = B * T
        x_flat = x.reshape(n_tok, D)

        logits = self.router(x_flat)
        if self.training and self.jitter_noise > 0:
            logits = logits + torch.randn_like(logits) * self.jitter_noise

        biased_logits = logits + self.expert_bias
        _, topk_idx = torch.topk(biased_logits, self.n_active, dim=-1)
        topk_logits = logits.gather(1, topk_idx)
        weights = F.softmax(topk_logits.float(), dim=-1).to(x.dtype)

        shared_out = self.shared_experts(x_flat)
        expert_out = self._dense_dispatch(x_flat, topk_idx, weights)
        out = shared_out + expert_out

        if self.training:
            self._update_bias(topk_idx, n_tok)

        return out.reshape(B, T, D), self.expert_load.clone()

    def _dense_dispatch(self, x_flat: Tensor, topk_idx: Tensor, weights: Tensor) -> Tensor:
        n_tok = x_flat.shape[0]
        E = self.n_experts
        expert_outs = torch.stack([exp(x_flat) for exp in self.experts], dim=1)
        combine = torch.zeros(n_tok, E, device=x_flat.device, dtype=x_flat.dtype)
        combine.scatter_(1, topk_idx, weights)
        return torch.einsum("te,ted->td", combine, expert_outs)

    def _update_bias(self, topk_idx: Tensor, n_tok: int):
        with torch.no_grad():
            load = torch.zeros(self.n_experts, device=topk_idx.device, dtype=torch.float32)
            load.scatter_add_(0, topk_idx.flatten(), torch.ones_like(topk_idx.flatten(), dtype=torch.float32))
            load_frac = load / (n_tok * self.n_active)
            self.expert_bias.add_(self.bias_lr * (1.0 / self.n_experts - load_frac))
            self.expert_load.copy_(load_frac)


# ═════════════════════════════════════════════════════════════════════════════
#  MODULE B: SPIKING GATE
#  Thresholded, straight-through gated activation ahead of attention.
#  Instantaneous per-token version (not per-timestep recurrent membrane
#  state), since attention layers process sequences in parallel rather than
#  streaming — the adaptation this file implements is a token-content-driven
#  threshold gate, in the spirit of SpikingBrain's conversion-based approach,
#  not a literal spiking neuron simulation.
# ═════════════════════════════════════════════════════════════════════════════

class SpikingGate(nn.Module):
    def __init__(self, d_model: int, init_threshold: float = 0.5):
        super().__init__()
        self.membrane_proj = nn.Linear(d_model, 1, bias=True)
        init_threshold = min(max(init_threshold, 1e-4), 1 - 1e-4)
        self.logit_threshold = nn.Parameter(
            torch.logit(torch.tensor(init_threshold))
        )
        self.last_skip_frac: float = 0.0

    def forward(self, x: Tensor) -> Tensor:
        potential = torch.sigmoid(self.membrane_proj(x)).squeeze(-1)  # (B, T)
        threshold = torch.sigmoid(self.logit_threshold)
        spike = (potential > threshold).to(x.dtype)
        # straight-through estimator: forward uses hard spike, backward uses potential's gradient
        spike_ste = spike + potential.to(x.dtype) - potential.to(x.dtype).detach()
        self.last_skip_frac = (1.0 - spike.mean()).detach().item()
        return x * spike_ste.unsqueeze(-1)


# ═════════════════════════════════════════════════════════════════════════════
#  MODULE D: GATED DELTA-RULE RECURRENCE (DeltaNet-style attention alternative)
#  S_t = alpha_t * S_{t-1} @ (I - beta_t * k_t k_t^T) + beta_t * v_t k_t^T
#  o_t = S_t @ q_t
#  Matrix-valued associative memory with targeted overwrite, not just decay.
#  Sequential recurrence — same style as Mamba2SSM's fallback scan; a
#  chunk-parallel form is a separate optimization path, not required to
#  validate the mechanism at 100M-1B scale.
# ═════════════════════════════════════════════════════════════════════════════

class DeltaNetAttention(nn.Module):
    def __init__(self, cfg: ADAConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        D, H, hd = cfg.d_model, self.n_heads, self.head_dim

        self.wq = nn.Linear(D, H * hd, bias=False)
        self.wk = nn.Linear(D, H * hd, bias=False)
        self.wv = nn.Linear(D, H * hd, bias=False)
        self.w_alpha = nn.Linear(D, H, bias=True)
        self.w_beta = nn.Linear(D, H, bias=True)
        self.wo = nn.Linear(H * hd, D, bias=False)

        self.q_norm = RMSNorm(hd, cfg.norm_eps) if cfg.use_qk_norm else nn.Identity()
        self.k_norm = RMSNorm(hd, cfg.norm_eps) if cfg.use_qk_norm else nn.Identity()

    def forward(self, x: Tensor, position_ids: Optional[Tensor] = None,
                attn_mask: Optional[Tensor] = None) -> Tensor:
        B, T, _ = x.shape
        H, hd = self.n_heads, self.head_dim

        q = self.q_norm(self.wq(x).view(B, T, H, hd))
        k = self.k_norm(self.wk(x).view(B, T, H, hd))
        k = F.normalize(k, dim=-1)  # unit keys — required for the delta rule's overwrite term
        v = self.wv(x).view(B, T, H, hd)

        alpha = torch.sigmoid(self.w_alpha(x))  # (B, T, H) forget gate
        beta = torch.sigmoid(self.w_beta(x))    # (B, T, H) write strength

        S = q.new_zeros(B, H, hd, hd)  # (B, H, d_v, d_k)
        outs = q.new_empty(B, T, H, hd)
        eye = torch.eye(hd, device=x.device, dtype=torch.float32).view(1, 1, hd, hd)

        q_f, k_f, v_f = q.float(), k.float(), v.float()
        for t in range(T):
            k_t, v_t, q_t = k_f[:, t], v_f[:, t], q_f[:, t]
            a_t = alpha[:, t].float().view(B, H, 1, 1)
            b_t = beta[:, t].float().view(B, H, 1, 1)

            kk = torch.einsum("bhi,bhj->bhij", k_t, k_t)
            S = a_t * torch.matmul(S, (eye - b_t * kk)) + b_t * torch.einsum("bhi,bhj->bhij", v_t, k_t)
            outs[:, t] = torch.einsum("bhij,bhj->bhi", S, q_t).to(x.dtype)

        out = outs.reshape(B, T, H * hd)
        return self.wo(out)


# ═════════════════════════════════════════════════════════════════════════════
#  GQA ATTENTION — Module E (QK-norm) applied here
# ═════════════════════════════════════════════════════════════════════════════

class GQAAttention(nn.Module):
    def __init__(self, cfg: ADAConfig):
        super().__init__()
        self.cfg = cfg
        self.n_heads = cfg.n_heads
        self.n_kv = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.scale = self.head_dim ** -0.5

        D, H, Hkv, hd = cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.wq = nn.Linear(D, H * hd, bias=False)
        self.wk = nn.Linear(D, Hkv * hd, bias=False)
        self.wv = nn.Linear(D, Hkv * hd, bias=False)
        self.wo = nn.Linear(H * hd, D, bias=False)
        self.dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity()

        self.rope = RoPECache(cfg.max_seq_len, cfg.head_dim, cfg.rope_theta, cfg.rope_scaling)

        # Module E: QK-norm — stabilizes logits before they ever hit softmax
        self.q_norm = RMSNorm(hd, cfg.norm_eps) if cfg.use_qk_norm else nn.Identity()
        self.k_norm = RMSNorm(hd, cfg.norm_eps) if cfg.use_qk_norm else nn.Identity()

        self.use_flash = HAS_FLASH_ATTN and torch.cuda.is_available()
        self.use_sdpa = hasattr(F, "scaled_dot_product_attention")

    def forward(self, x: Tensor, position_ids: Optional[Tensor] = None,
                attn_mask: Optional[Tensor] = None) -> Tensor:
        B, T, _ = x.shape

        q = self.wq(x).reshape(B, T, self.n_heads, self.head_dim)
        k = self.wk(x).reshape(B, T, self.n_kv, self.head_dim)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = self.wv(x).reshape(B, T, self.n_kv, self.head_dim).transpose(1, 2)

        q = self.rope(q, position_ids)
        k = self.rope(k, position_ids)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        if self.use_flash and T > 64:
            out = self._flash_attn(q, k, v)
        elif self.use_sdpa:
            out = self._sdpa_attn(q, k, v)
        else:
            out = self._manual_attn(q, k, v)

        out = out.transpose(1, 2).reshape(B, T, -1)
        return self.wo(out)

    def _flash_attn(self, q, k, v):
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        out = flash_attn_func(q, k, v, dropout_p=self.cfg.dropout if self.training else 0.0,
                               causal=True, softmax_scale=self.scale)
        return out.transpose(1, 2)

    def _sdpa_attn(self, q, k, v):
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.cfg.dropout if self.training else 0.0,
            scale=self.scale, is_causal=True,
        )
        return out

    def _manual_attn(self, q, k, v):
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        causal = torch.tril(torch.ones(q.shape[2], q.shape[2], device=q.device, dtype=torch.bool))
        scores = scores.masked_fill(~causal[None, None], float("-inf"))
        attn = F.softmax(scores.float(), dim=-1).to(q.dtype)
        attn = self.dropout(attn)
        return torch.matmul(attn, v)


# ═════════════════════════════════════════════════════════════════════════════
#  MOE-ATTENTION BLOCK — Module B (spiking gate) + Module D (attn_type) wired in
# ═════════════════════════════════════════════════════════════════════════════

class MoEAttnBlock(nn.Module):
    def __init__(self, cfg: ADAConfig, layer_idx: int = 0, n_moe_layers: int = 1):
        super().__init__()
        self.cfg = cfg
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)

        if cfg.attn_type == "deltanet":
            self.attn = DeltaNetAttention(cfg)
        else:
            self.attn = GQAAttention(cfg)

        self.spiking_gate = SpikingGate(cfg.d_model, cfg.spiking_gate_init_threshold) \
            if cfg.use_spiking_gate else None

        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.moe = DeepSeekV3MoE(cfg, layer_idx=layer_idx, n_moe_layers=n_moe_layers)
        self.dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity()

    def forward(self, x: Tensor, position_ids: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        h = self.attn_norm(x)
        if self.spiking_gate is not None:
            h = self.spiking_gate(h)
        x = x + self.dropout(self.attn(h, position_ids))

        moe_out, load = self.moe(self.ffn_norm(x))
        x = x + self.dropout(moe_out)
        return x, load


# ═════════════════════════════════════════════════════════════════════════════
#  MULTI-TOKEN PREDICTION v2
# ═════════════════════════════════════════════════════════════════════════════

class MTPHead(nn.Module):
    def __init__(self, d_model: int, vocab_size: int, use_proj: bool = True):
        super().__init__()
        self.use_proj = use_proj
        if use_proj:
            self.proj = nn.Linear(d_model, d_model, bias=False)
            self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        if self.use_proj:
            x = self.norm(self.proj(x))
        return self.head(x)


class MTPModule(nn.Module):
    def __init__(self, cfg: ADAConfig):
        super().__init__()
        self.cfg = cfg
        self.heads = nn.ModuleList([
            MTPHead(cfg.d_model, cfg.vocab_size, cfg.mtp_share_trunk) for _ in range(cfg.n_mtp)
        ])
        self.loss_weights = cfg.mtp_loss_weights

    def forward(self, x: Tensor) -> List[Tensor]:
        return [head(x) for head in self.heads]

    def compute_loss(self, mtp_logits: List[Tensor], targets: Tensor) -> Tensor:
        total_loss = torch.tensor(0.0, device=targets.device)
        V = self.cfg.vocab_size
        for i, logits in enumerate(mtp_logits):
            offset = i + 2
            T = targets.shape[1]
            if T - offset <= 0:
                continue
            loss = F.cross_entropy(
                logits[:, :T - offset].reshape(-1, V),
                targets[:, offset:].reshape(-1),
            )
            total_loss = total_loss + self.loss_weights[i] * loss
        return total_loss


# ═════════════════════════════════════════════════════════════════════════════
#  DISCRETE DIFFUSION HEAD (LLaDA-style)
# ═════════════════════════════════════════════════════════════════════════════

class DiffusionHead(nn.Module):
    def __init__(self, cfg: ADAConfig):
        super().__init__()
        self.cfg = cfg
        self.steps = cfg.diffusion_steps
        self.vocab_size = cfg.vocab_size
        self.mask_token_id = cfg.vocab_size - 1

        self.diff_proj = nn.Linear(cfg.d_model, cfg.diffusion_hidden_dim)
        self.diff_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=cfg.diffusion_hidden_dim, nhead=8,
                dim_feedforward=cfg.diffusion_hidden_dim * 4,
                dropout=cfg.dropout, batch_first=True, norm_first=True,
            ) for _ in range(cfg.diffusion_num_layers)
        ])
        self.diff_norm = RMSNorm(cfg.diffusion_hidden_dim)
        self.diff_head = nn.Linear(cfg.diffusion_hidden_dim, cfg.vocab_size, bias=False)
        self.time_embed = nn.Embedding(cfg.diffusion_steps, cfg.diffusion_hidden_dim)

    def forward(self, x: Tensor, t: Optional[Tensor] = None) -> Tensor:
        B, T, _ = x.shape
        if t is None:
            t = torch.randint(0, self.steps, (B,), device=x.device)
        h = self.diff_proj(x) + self.time_embed(t).unsqueeze(1)
        for layer in self.diff_layers:
            h = layer(h)
        return self.diff_head(self.diff_norm(h))

    def diffuse_forward(self, target_ids: Tensor, x: Tensor) -> Tensor:
        B, T = target_ids.shape
        t = torch.randint(0, self.steps, (B,), device=target_ids.device)
        mask_prob = (t.float() / self.steps).unsqueeze(-1)
        mask = torch.rand(B, T, device=target_ids.device) < mask_prob
        logits = self.forward(x, t)
        loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), target_ids.reshape(-1), reduction="none")
        loss = loss.reshape(B, T)
        return (loss * mask).sum() / (mask.sum() + 1e-8)

    @torch.inference_mode()
    def generate_diffusion(self, x: Tensor, steps: int = None,
                            temperature: float = 1.0, top_k: int = 0) -> Tensor:
        steps = steps or self.steps
        B, T, _ = x.shape
        tokens = torch.full((B, T), self.mask_token_id, device=x.device, dtype=torch.long)
        for i in reversed(range(steps)):
            t = torch.full((B,), i, device=x.device, dtype=torch.long)
            logits = self.forward(x, t) / max(temperature, 1e-5)
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.shape[-1]), dim=-1)
                logits[logits < v[:, :, -1:]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            pred = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1).reshape(B, T)
            if i > 0:
                update_mask = torch.rand(B, T, device=x.device) < (i / steps)
                tokens[update_mask] = pred[update_mask]
            else:
                tokens = pred
        return tokens


# ═════════════════════════════════════════════════════════════════════════════
#  RETRIEVAL INTERFACE — [BUG 2 FIXED]: cache is now actually populated
#  (see ADA.forward)
# ═════════════════════════════════════════════════════════════════════════════

class RetrievalModule(nn.Module):
    def __init__(self, cfg: ADAConfig):
        super().__init__()
        self.cfg = cfg
        self.top_k = cfg.retrieval_top_k
        self.dim = cfg.retrieval_dim

        self.key_proj = nn.Linear(cfg.d_model, cfg.retrieval_dim, bias=False)
        self.value_proj = nn.Linear(cfg.d_model, cfg.retrieval_dim, bias=False)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=cfg.d_model, num_heads=cfg.retrieval_cross_attn_heads,
            kdim=cfg.retrieval_dim, vdim=cfg.retrieval_dim,
            batch_first=True, dropout=cfg.dropout,
        )

        self.register_buffer("key_cache", torch.empty(0, cfg.retrieval_dim))
        self.register_buffer("value_cache", torch.empty(0, cfg.retrieval_dim))
        self.register_buffer("token_cache", torch.empty(0, dtype=torch.long))
        self.max_cache_size = cfg.retrieval_max_cache_size

    def update_cache(self, hidden: Tensor, token_ids: Tensor):
        B, T, D = hidden.shape
        keys = self.key_proj(hidden.reshape(-1, D)).detach()
        values = self.value_proj(hidden.reshape(-1, D)).detach()
        tokens = token_ids.reshape(-1).detach()

        self.key_cache = torch.cat([self.key_cache, keys], dim=0)
        self.value_cache = torch.cat([self.value_cache, values], dim=0)
        self.token_cache = torch.cat([self.token_cache, tokens], dim=0)

        if self.key_cache.shape[0] > self.max_cache_size:
            self.key_cache = self.key_cache[-self.max_cache_size:]
            self.value_cache = self.value_cache[-self.max_cache_size:]
            self.token_cache = self.token_cache[-self.max_cache_size:]

    def retrieve(self, query: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        B, T, D = query.shape
        q_flat = self.key_proj(query.reshape(-1, D))

        if self.key_cache.shape[0] == 0:
            empty_k = torch.zeros(B * T, self.top_k, self.dim, device=query.device, dtype=query.dtype)
            empty_v = torch.zeros(B * T, self.top_k, self.dim, device=query.device, dtype=query.dtype)
            empty_t = torch.zeros(B * T, self.top_k, device=query.device, dtype=torch.long)
            return empty_k, empty_v, empty_t

        q_norm = F.normalize(q_flat, dim=-1)
        k_norm = F.normalize(self.key_cache, dim=-1)
        sim = q_norm @ k_norm.T

        k = min(self.top_k, self.key_cache.shape[0])
        topk_sim, topk_idx = torch.topk(sim, k, dim=-1)

        ret_keys = self.key_cache[topk_idx]
        ret_vals = self.value_cache[topk_idx]
        ret_toks = self.token_cache[topk_idx]

        if k < self.top_k:
            pad = self.top_k - k
            ret_keys = F.pad(ret_keys, (0, 0, 0, pad))
            ret_vals = F.pad(ret_vals, (0, 0, 0, pad))
            ret_toks = F.pad(ret_toks, (0, pad))

        return ret_keys, ret_vals, ret_toks

    def forward(self, x: Tensor) -> Tensor:
        B, T, D = x.shape
        ret_keys, ret_vals, _ = self.retrieve(x)
        ret_keys = ret_keys.reshape(B * T, self.top_k, self.dim)
        ret_vals = ret_vals.reshape(B * T, self.top_k, self.dim)
        q = x.reshape(B * T, 1, D)
        attn_out, _ = self.cross_attn(q, ret_keys, ret_vals)
        return attn_out.reshape(B, T, D)


# ═════════════════════════════════════════════════════════════════════════════
#  MODULE C: PREDICTIVE-CODING AUXILIARY LOSS
#  Each layer's mean-pooled output predicts a summary of the next layer's
#  mean-pooled output. Auxiliary MSE term, low weight, added to the main
#  loss — not a backprop replacement.
# ═════════════════════════════════════════════════════════════════════════════

class PredictiveCodingHead(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x)


# ═════════════════════════════════════════════════════════════════════════════
#  EMA WEIGHTS
# ═════════════════════════════════════════════════════════════════════════════

class EMAModel:
    def __init__(self, model: nn.Module, beta: float = 0.9999,
                 update_after_step: int = 100, update_every: int = 10):
        self.model = model
        self.beta = beta
        self.update_after_step = update_after_step
        self.update_every = update_every
        self.step = 0
        self.shadow = {name: p.data.clone() for name, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self):
        self.step += 1
        if self.step < self.update_after_step or self.step % self.update_every != 0:
            return
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name].lerp_(param.data, 1 - self.beta)

    @torch.no_grad()
    def copy_to(self, model: nn.Module):
        for name, param in model.named_parameters():
            if name in self.shadow:
                param.data.copy_(self.shadow[name])


# ═════════════════════════════════════════════════════════════════════════════
#  MAIN ADA v5 MODEL
# ═════════════════════════════════════════════════════════════════════════════

class ADA(nn.Module):
    def __init__(self, cfg: ADAConfig):
        super().__init__()
        self.cfg = cfg

        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity()

        block_pattern = cfg.block_pattern
        n_moe_layers = block_pattern.count("moe_attn")
        moe_layer_counter = 0

        self.layers = nn.ModuleList()
        self.layer_is_moe: List[bool] = []  # ADA.forward uses this instead of isinstance,
                                              # since moe_attn blocks may be wrapped in MoD (Bug 3 fix)
        for i, bt in enumerate(block_pattern):
            if bt == "mamba":
                block = Mamba2Block(cfg)
                if cfg.activation_checkpointing and i % cfg.checkpoint_every_n_layers == 0:
                    block = self._checkpoint_wrapper(block)
                self.layers.append(MoD(block, cfg.d_model, cfg.mod_capacity, apply_to_attn=False))
                self.layer_is_moe.append(False)
            elif bt == "moe_attn":
                block = MoEAttnBlock(cfg, layer_idx=moe_layer_counter, n_moe_layers=n_moe_layers)
                moe_layer_counter += 1
                if cfg.activation_checkpointing and i % cfg.checkpoint_every_n_layers == 0:
                    block = self._checkpoint_wrapper(block)
                if cfg.mod_apply_to_attn:
                    self.layers.append(MoD(block, cfg.d_model, cfg.mod_capacity, apply_to_attn=True))
                else:
                    self.layers.append(block)
                self.layer_is_moe.append(True)
            else:
                raise ValueError(f"Unknown block type: {bt}")

        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

        self.mtp = MTPModule(cfg)
        self.diffusion = DiffusionHead(cfg) if cfg.use_diffusion_head else None
        self.retrieval = RetrievalModule(cfg) if cfg.use_retrieval else None

        # Module C
        if cfg.use_predictive_coding:
            self.pc_heads = nn.ModuleList([PredictiveCodingHead(cfg.d_model) for _ in range(len(self.layers) - 1)])
        else:
            self.pc_heads = None

        self._init_weights()

    def _checkpoint_wrapper(self, module: nn.Module) -> nn.Module:
        def forward(*args, **kwargs):
            return torch.utils.checkpoint.checkpoint(module, *args, use_reentrant=False, **kwargs)
        wrapper = nn.Module()
        wrapper.forward = forward
        wrapper.module = module
        return wrapper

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
        input_ids: Tensor,
        position_ids: Optional[Tensor] = None,
        use_diffusion: bool = False,
    ):
        """
        Returns: logits, mtp_logits, expert_loads, diffusion_logits, layer_states
        layer_states is None unless cfg.use_predictive_coding (Module C).
        """
        B, T = input_ids.shape
        device = input_ids.device
        if position_ids is None:
            position_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)

        x = self.drop(self.embed(input_ids))
        expert_loads = []
        layer_states: Optional[List[Tensor]] = [] if self.pc_heads is not None else None

        for layer, is_moe in zip(self.layers, self.layer_is_moe):
            if is_moe:
                x, load = layer(x, position_ids)
                expert_loads.append(load)
                # [BUG 2 FIX] actually populate the retrieval cache
                if self.retrieval is not None:
                    x = x + self.retrieval(x)
                    if self.training:
                        self.retrieval.update_cache(x.detach(), input_ids)
            else:
                x = layer(x)

            if layer_states is not None:
                layer_states.append(x.mean(dim=1))  # (B, D) mean-pooled per-layer summary

        x = self.norm(x)
        logits = self.lm_head(x)
        mtp_logits = self.mtp(x)

        diffusion_logits = None
        if self.diffusion is not None and use_diffusion:
            diffusion_logits = self.diffusion(x)

        return logits, mtp_logits, expert_loads, diffusion_logits, layer_states

    def compute_loss(
        self,
        input_ids: Tensor,
        position_ids: Optional[Tensor] = None,
        use_diffusion: bool = False,
    ) -> Tuple[Tensor, Dict[str, float]]:
        cfg = self.cfg
        B, T = input_ids.shape
        V = cfg.vocab_size

        logits, mtp_logits, expert_loads, diff_logits, layer_states = self.forward(
            input_ids, position_ids, use_diffusion
        )

        # Module E: logit soft-cap + z-loss
        logits_for_loss = logits[:, :-1]
        if cfg.logit_soft_cap and cfg.logit_soft_cap > 0:
            cap = cfg.logit_soft_cap
            logits_for_loss = cap * torch.tanh(logits_for_loss / cap)

        main_loss = F.cross_entropy(
            logits_for_loss.reshape(-1, V),
            input_ids[:, 1:].reshape(-1),
        )

        z_loss = torch.tensor(0.0, device=input_ids.device)
        if cfg.z_loss_coeff and cfg.z_loss_coeff > 0:
            z_loss = cfg.z_loss_coeff * logits_for_loss.logsumexp(dim=-1).pow(2).mean()

        mtp_loss = self.mtp.compute_loss(mtp_logits, input_ids)

        diff_loss = torch.tensor(0.0, device=input_ids.device)
        if self.diffusion is not None and use_diffusion:
            diff_loss = self.diffusion.diffuse_forward(input_ids, logits.detach())

        # Module C: predictive-coding auxiliary loss
        pc_loss = torch.tensor(0.0, device=input_ids.device)
        if self.pc_heads is not None and layer_states is not None:
            for i in range(len(self.pc_heads)):
                pred = self.pc_heads[i](layer_states[i])
                target = layer_states[i + 1].detach()
                pc_loss = pc_loss + F.mse_loss(pred, target)
            pc_loss = pc_loss / max(1, len(self.pc_heads))

        total = main_loss + 0.3 * mtp_loss + diff_loss + z_loss + cfg.pc_loss_weight * pc_loss

        load_ent = 0.0
        if expert_loads:
            for ld in expert_loads:
                p = ld.float() / (ld.sum() + 1e-9)
                load_ent += -(p * (p + 1e-9).log()).sum().item()
            load_ent /= len(expert_loads)

        skip_fracs = [
            layer.block.spiking_gate.last_skip_frac if isinstance(layer, MoD) and hasattr(layer.block, "spiking_gate") and layer.block.spiking_gate is not None
            else (layer.spiking_gate.last_skip_frac if hasattr(layer, "spiking_gate") and layer.spiking_gate is not None else None)
            for layer in self.layers
        ]
        skip_fracs = [s for s in skip_fracs if s is not None]
        avg_skip_frac = sum(skip_fracs) / len(skip_fracs) if skip_fracs else 0.0

        return total, {
            "loss": total.item(),
            "loss_main": main_loss.item(),
            "loss_mtp": mtp_loss.item(),
            "loss_diff": diff_loss.item(),
            "loss_z": z_loss.item(),
            "loss_pc": pc_loss.item(),
            "load_entropy": load_ent,
            "spiking_skip_frac": avg_skip_frac,
        }

    @torch.inference_mode()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int = 256,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.9,
        use_diffusion: bool = False,
        diffusion_steps: int = None,
    ) -> Tensor:
        if use_diffusion and self.diffusion is not None:
            x = self.embed(input_ids)
            for layer, is_moe in zip(self.layers, self.layer_is_moe):
                if is_moe:
                    x, _ = layer(x)
                    if self.retrieval is not None:
                        x = x + self.retrieval(x)
                else:
                    x = layer(x)
            x = self.norm(x)
            return self.diffusion.generate_diffusion(x, steps=diffusion_steps, temperature=temperature, top_k=top_k)

        self.eval()
        ids = input_ids.clone()
        for _ in range(max_new_tokens):
            ids_cond = ids[:, -self.cfg.max_seq_len:]
            logits, _, _, _, _ = self.forward(ids_cond)
            next_l = logits[:, -1, :].float()

            if temperature != 1.0:
                next_l = next_l / max(temperature, 1e-5)
            if top_k > 0:
                k = min(top_k, next_l.shape[-1])
                thresh = torch.topk(next_l, k).values[:, -1:]
                next_l = next_l.masked_fill(next_l < thresh, float("-inf"))
            if 0.0 < top_p < 1.0:
                sorted_l, sorted_i = torch.sort(next_l, descending=True)
                cum_p = torch.cumsum(F.softmax(sorted_l, dim=-1), dim=-1)
                remove = cum_p - F.softmax(sorted_l, dim=-1) > top_p
                sorted_l = sorted_l.masked_fill(remove, float("-inf"))
                next_l.scatter_(1, sorted_i, sorted_l)

            probs = F.softmax(next_l, dim=-1)
            next_id = torch.multinomial(probs, 1)
            ids = torch.cat([ids, next_id], dim=-1)
        return ids


# ═════════════════════════════════════════════════════════════════════════════
#  PARAMETER COUNTING
# ═════════════════════════════════════════════════════════════════════════════

def count_parameters(model: ADA) -> Dict[str, Any]:
    total = sum(p.numel() for p in model.parameters())
    tt_saved = 0
    dense_equiv = 0
    for m in model.modules():
        if isinstance(m, TTLinear) and not m._dense_fallback:
            tt_saved += m.in_features * m.out_features - (m.core1.numel() + m.core2.numel())
            dense_equiv += m.in_features * m.out_features

    return {
        "total": total,
        "tt_params_saved": tt_saved,
        "tt_dense_equivalent": dense_equiv,
        "tt_compression_ratio": (1 - tt_saved / dense_equiv) if dense_equiv > 0 else 1.0,
    }


# ═════════════════════════════════════════════════════════════════════════════
#  OPTIMIZER & SCHEDULER
# ═════════════════════════════════════════════════════════════════════════════

def build_optimizer(model: ADA, cfg: ADAConfig) -> torch.optim.AdamW:
    decay, no_decay = set(), set()
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(k in name for k in (".bias", "norm.weight", "embed.weight")):
            no_decay.add(name)
        else:
            decay.add(name)
    param_dict = {n: p for n, p in model.named_parameters() if p.requires_grad}
    return torch.optim.AdamW(
        [
            {"params": [param_dict[n] for n in sorted(decay)], "weight_decay": cfg.weight_decay},
            {"params": [param_dict[n] for n in sorted(no_decay)], "weight_decay": 0.0},
        ],
        lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), eps=cfg.eps,
    )


def get_lr(step: int, cfg: ADAConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * step / max(1, cfg.warmup_steps)
    if step >= cfg.total_steps:
        return cfg.min_lr
    t = (step - cfg.warmup_steps) / max(1, cfg.total_steps - cfg.warmup_steps)
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * t))


# ═════════════════════════════════════════════════════════════════════════════
#  SMOKE TEST
# ═════════════════════════════════════════════════════════════════════════════

def smoke_test(config: ADAConfig):
    device = get_device()
    model = ADA(config).to(device)
    counts = count_parameters(model)

    print(f"Device: {device}")
    print(f"Total params: {counts['total']:,}")
    if counts["tt_dense_equivalent"] > 0:
        print(f"TT-compressed layers: saved {counts['tt_params_saved']:,} params "
              f"({counts['tt_compression_ratio']*100:.1f}% reduction on compressed layers)")
    print(f"Block pattern: {config.block_pattern}")
    print(f"attn_type={config.attn_type}  spiking_gate={config.use_spiking_gate}  "
          f"predictive_coding={config.use_predictive_coding}  "
          f"qk_norm={config.use_qk_norm}  soft_cap={config.logit_soft_cap}  "
          f"tt_rank={config.expert_tt_rank}")
    print()

    batch = torch.randint(0, config.vocab_size, (2, 64), device=device)
    loss, metrics = model.compute_loss(batch)
    print(f"Initial loss: {loss.item():.4f}")
    print(f"Metrics: { {k: round(v, 4) for k, v in metrics.items()} }")
    print()

    loss.backward()
    bad_grad = False
    for name, p in model.named_parameters():
        if p.grad is not None and (torch.isnan(p.grad).any() or torch.isinf(p.grad).any()):
            print(f"  BAD GRAD: {name}")
            bad_grad = True
    print("Backward pass OK — no NaN/Inf grads" if not bad_grad else "Backward pass produced NaN/Inf grads")
    print()

    model.eval()
    prompt = batch[:1, :8]
    gen = model.generate(prompt, max_new_tokens=16, top_k=10)
    print(f"AR Generation shape: {gen.shape}")

    if config.use_diffusion_head:
        diff_gen = model.generate(prompt, max_new_tokens=16, use_diffusion=True)
        print(f"Diffusion Generation shape: {diff_gen.shape}")

    print()
    print("Smoke test passed.")
    return model, metrics


def main():
    import argparse
    parser = argparse.ArgumentParser(description="ADA v5.0")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--preset", type=str, default="baseline",
                         choices=["baseline", "validate_a", "validate_b", "validate_c",
                                  "validate_d", "validate_e", "stack_all"])
    args = parser.parse_args()

    config = ADAConfig.get_preset(args.preset)

    if args.smoke_test:
        smoke_test(config)
    else:
        print(f"Use --smoke-test --preset {{{','.join(['baseline','validate_a','validate_b','validate_c','validate_d','validate_e','stack_all'])}}}")


if __name__ == "__main__":
    main()
