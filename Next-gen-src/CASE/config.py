"""
CASE-0.1: Continuous Adaptive Synthesis Engine — Configuration Architecture
=============================================================================
Synthesizes:
  - DeepSeek-V3 Multi-Head Latent Attention (MLA)
  - Google Titans Test-Time Neural Memory (arXiv:2501.00663)
  - Mamba-2 State Space Duality (Dao & Gu 2024)
  - Mixture of Depths (Raposo et al. 2024)
  - DeepSeek-V3 Zero-Auxiliary-Loss Fine-Grained MoE
  - GPT-6 Astra Looped Latent Reasoning Core (Adaptive Computation Time)
  - Claude Fable / Mythos Process Verifier Trajectory Head
  - Multi-Token Prediction (MTP v2)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


@dataclass
class CASEConfig:
    """Complete CASE-0.1 Model & Training Configuration."""

    # ─── Vocabulary & Core Geometry ─────────────────────────────────────────
    vocab_size: int = 128_256
    d_model: int = 1536
    n_layers: int = 24
    max_seq_len: int = 4096
    dropout: float = 0.0
    norm_eps: float = 1e-6
    rope_theta: float = 500_000.0

    # ─── Attention Topology (DeepSeek-V3 MLA) ─────────────────────────────────
    attn_type: str = "mla"  # "mla" | "deltanet" | "gqa"
    n_heads: int = 16
    kv_lora_rank: int = 256          # d_c: low-rank KV latent dimension
    q_lora_rank: int = 768           # d_c': low-rank query latent dimension
    qk_nope_head_dim: int = 128      # d_h: content key/query head dimension
    qk_rope_head_dim: int = 64       # d_R: decoupled RoPE rotary head dimension
    v_head_dim: int = 128            # d_v: value head dimension

    # ─── Google Titans Test-Time Neural Memory (LMM) ────────────────────────
    use_titans_memory: bool = True
    titans_mode: str = "mag"         # "mag" (Memory as Gate) | "mac" (Memory as Context) | "mal" (Memory as Layer)
    titans_d_mem: int = 256          # Dimension of neural associative memory keys/values
    titans_chunk_size: int = 64      # Chunk size for parallel associative scan
    titans_lr_init: float = 0.1      # Initial learning rate for surprise gradient updates
    titans_decay_init: float = 0.05  # Initial forgetting factor for memory decay

    # ─── Mamba-2 State Space Duality (SSD) ──────────────────────────────────
    mamba_d_state: int = 64          # N: SSM state dimension per head
    mamba_d_conv: int = 4            # Causal depthwise 1D conv kernel width
    mamba_expand: int = 2            # Inner expansion: d_inner = expand * d_model
    mamba_n_heads: int = 32          # H: SSM heads
    mamba_dt_min: float = 0.001
    mamba_dt_max: float = 0.1
    mamba_conv_bias: bool = True

    # ─── Mixture of Depths (MoD) ────────────────────────────────────────────
    mod_capacity: float = 0.5        # Fraction of tokens routed through Mamba layers (50% skip)
    mod_apply_to_attn: bool = False  # Keep attention globally active by default

    # ─── DeepSeek-V3 Fine-Grained MoE ───────────────────────────────────────
    n_experts: int = 64              # E: Total routed experts
    n_active_experts: int = 4        # K: Top-k active routed experts per token
    n_shared_experts: int = 2        # Always-active shared experts (dense anchor)
    moe_d_ff: int = 1024             # SwiGLU intermediate dimension per expert
    moe_bias_lr: float = 1e-3        # Online bias update learning rate
    moe_router_jitter_noise: float = 0.01
    moe_capacity_factor: float = 1.25

    # ─── GPT-6 Astra Looped Latent Reasoning Core ───────────────────────────
    enable_looped_core: bool = True
    max_latent_loops: int = 1        # 1 for standard pretraining, up to 4 for deep reasoning
    ponder_cost_weight: float = 0.01 # Loss penalty on internal thought cycles

    # ─── Claude Fable / Mythos Process Verifier Head ─────────────────────────
    enable_process_verifier: bool = True
    verifier_loss_weight: float = 0.05

    # ─── Multi-Token Prediction (MTP v2) ────────────────────────────────────
    n_mtp: int = 4                   # Number of speculative prediction stages (t+2..t+5)
    mtp_loss_weights: List[float] = field(default_factory=lambda: [1.0, 0.8, 0.5, 0.2])
    mtp_share_trunk: bool = True

    # ─── Numerical Stability Hygiene ────────────────────────────────────────
    use_qk_norm: bool = True
    logit_soft_cap: float = 30.0     # Cap value for tanh logit soft-capping
    z_loss_coeff: float = 1e-4       # Router logsumexp squared loss weight

    # ─── Training & Distributed Engine ──────────────────────────────────────
    bf16: bool = True
    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 1000
    total_steps: int = 100_000
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    grad_accum_steps: int = 1
    activation_checkpointing: bool = True

    use_ema: bool = True
    ema_beta: float = 0.9999
    ema_update_after_step: int = 100
    ema_update_every: int = 10

    train_batch_size: int = 8
    seq_len: int = 2048

    # ─── Derived Properties ─────────────────────────────────────────────────
    @property
    def mamba_inner(self) -> int:
        return self.mamba_expand * self.d_model

    @property
    def mamba_head_dim(self) -> int:
        assert self.mamba_inner % self.mamba_n_heads == 0
        return self.mamba_inner // self.mamba_n_heads

    @property
    def q_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def block_pattern(self) -> List[str]:
        # Hybrid 3:1 ratio: 3 Mamba-2 (MoD) blocks followed by 1 Hybrid Memory-Attention Block
        base = ["mamba", "mamba", "mamba", "attn_moe"]
        return (base * (self.n_layers // 4 + 1))[: self.n_layers]

    @property
    def n_attn_layers(self) -> int:
        return self.block_pattern.count("attn_moe")

    @property
    def n_mamba_layers(self) -> int:
        return self.block_pattern.count("mamba")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, path: Union[str, Path], indent: int = 2) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=indent))

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CASEConfig":
        return cls(**d)

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "CASEConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))

    # ─── Production Presets ─────────────────────────────────────────────────
    @classmethod
    def preset_tiny(cls, **overrides) -> "CASEConfig":
        """Fast smoke test & verification config (<50M params)."""
        base = dict(
            vocab_size=1000,
            d_model=128,
            n_layers=8,
            n_heads=4,
            kv_lora_rank=64,
            q_lora_rank=128,
            qk_nope_head_dim=32,
            qk_rope_head_dim=16,
            v_head_dim=32,
            titans_d_mem=64,
            mamba_d_state=16,
            mamba_n_heads=4,
            mamba_expand=2,
            n_experts=8,
            n_active_experts=2,
            n_shared_experts=1,
            moe_d_ff=256,
            n_mtp=2,
            mtp_loss_weights=[1.0, 0.5],
            max_seq_len=256,
            activation_checkpointing=False,
        )
        base.update(overrides)
        return cls(**base)

    @classmethod
    def preset_1b(cls, **overrides) -> "CASEConfig":
        """1B Parameter Research Configuration (~1.1B total, ~350M active/tok)."""
        base = dict(
            vocab_size=128_256,
            d_model=1536,
            n_layers=24,
            n_heads=16,
            kv_lora_rank=256,
            q_lora_rank=768,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
            titans_d_mem=256,
            mamba_d_state=64,
            mamba_n_heads=32,
            mamba_expand=2,
            n_experts=64,
            n_active_experts=4,
            n_shared_experts=2,
            moe_d_ff=1024,
            n_mtp=4,
            mtp_loss_weights=[1.0, 0.8, 0.5, 0.2],
            max_seq_len=4096,
        )
        base.update(overrides)
        return cls(**base)

    @classmethod
    def preset_3b(cls, **overrides) -> "CASEConfig":
        """3B Parameter Mid-Tier Configuration (~3.2B total, ~950M active/tok)."""
        base = dict(
            vocab_size=128_256,
            d_model=2560,
            n_layers=32,
            n_heads=20,
            kv_lora_rank=384,
            q_lora_rank=1024,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
            titans_d_mem=384,
            mamba_d_state=128,
            mamba_n_heads=40,
            mamba_expand=2,
            n_experts=128,
            n_active_experts=6,
            n_shared_experts=2,
            moe_d_ff=1536,
            n_mtp=4,
            mtp_loss_weights=[1.0, 0.8, 0.5, 0.2],
            max_seq_len=8192,
        )
        base.update(overrides)
        return cls(**base)

    @classmethod
    def preset_7b(cls, **overrides) -> "CASEConfig":
        """7B Production Frontier Target (~7.2B total, ~1.8B active/tok)."""
        base = dict(
            vocab_size=128_256,
            d_model=4096,
            n_layers=32,
            n_heads=32,
            kv_lora_rank=512,
            q_lora_rank=1536,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
            titans_d_mem=512,
            mamba_d_state=128,
            mamba_n_heads=64,
            mamba_expand=2,
            n_experts=256,
            n_active_experts=8,
            n_shared_experts=4,
            moe_d_ff=2048,
            n_mtp=4,
            mtp_loss_weights=[1.0, 0.8, 0.5, 0.2],
            max_seq_len=8192,
        )
        base.update(overrides)
        return cls(**base)

    @classmethod
    def get_preset(cls, name: str) -> "CASEConfig":
        presets = {
            "tiny": cls.preset_tiny,
            "case_tiny": cls.preset_tiny,
            "1b": cls.preset_1b,
            "case_1b": cls.preset_1b,
            "3b": cls.preset_3b,
            "case_3b": cls.preset_3b,
            "7b": cls.preset_7b,
            "case_7b": cls.preset_7b,
        }
        if name not in presets:
            raise ValueError(f"Unknown preset: {name}. Available: {list(presets.keys())}")
        return presets[name]()
