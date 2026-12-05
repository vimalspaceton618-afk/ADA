"""
ANN-0.1: Adaptive Neural Network — Configuration Architecture
============================================================
Foundational parameters for:
  - Bi-level Adaptive Synapses with homeostatic variance tracking
  - Self-Healing Diagnostic & Rejuvenation Engine
  - DeepMind-grade Latent Fixed-Point Contraction Pondering
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


@dataclass
class ANNConfig:
    """Configuration for ANN Self-Healing Primitives and Models."""

    # ─── Core Dimensions ────────────────────────────────────────────────────
    vocab_size: int = 128_256
    d_model: int = 512
    n_layers: int = 8
    max_seq_len: int = 2048
    dropout: float = 0.0
    norm_eps: float = 1e-6

    # ─── Bi-Level Adaptive Synapse Parameters ───────────────────────────────
    target_variance: float = 1.0         # Target activation variance sigma*
    variance_momentum: float = 0.05      # Beta for running mean/var tracking
    homeostatic_gain_power: float = 0.5  # Gamma in (sigma* / sigma)^gamma
    max_homeostatic_gain: float = 3.0    # Clamp upper gain bound
    min_homeostatic_gain: float = 0.33   # Clamp lower gain bound

    # ─── Self-Healing Diagnostic & Rejuvenation Engine ──────────────────────
    enable_self_healing: bool = True
    dead_variance_threshold: float = 1e-4 # Below this variance, neuron is flagged dead
    saturation_threshold: float = 0.95    # Fraction of clamped activations to flag saturation
    rejuvenation_scale: float = 0.05      # Magnitude of orthogonal rejuvenation perturbation
    healing_frequency: int = 5            # Evaluate self-healing every N forward passes
    subspace_projection_repair: bool = True # Project representations out of NaN/Inf corridors

    # ─── DeepMind Latent Fixed-Point Pondering ───────────────────────────────
    enable_fixed_point_reasoning: bool = True
    max_ponder_iterations: int = 5        # Maximum latent thinking cycles
    convergence_tolerance: float = 1e-3   # Residual norm tolerance ||h_{k} - h_{k-1}|| < tau
    spectral_lipschitz_bound: float = 0.95 # Strictly < 1.0 to guarantee Banach contraction
    ponder_regularizer_weight: float = 0.01

    # ─── Training & Optimization ────────────────────────────────────────────
    lr: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 0.1
    warmup_steps: int = 500
    total_steps: int = 50_000
    grad_clip: float = 1.0
    bf16: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, path: Union[str, Path], indent: int = 2) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=indent))

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ANNConfig":
        return cls(**d)

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "ANNConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))

    # ─── Presets ─────────────────────────────────────────────────────────────
    @classmethod
    def preset_tiny(cls, **overrides) -> "ANNConfig":
        """Fast smoke test & trauma demonstration configuration."""
        base = dict(
            vocab_size=1000,
            d_model=128,
            n_layers=4,
            max_seq_len=256,
            healing_frequency=1,
            max_ponder_iterations=4,
            convergence_tolerance=1e-3,
        )
        base.update(overrides)
        return cls(**base)

    @classmethod
    def preset_base(cls, **overrides) -> "ANNConfig":
        """Base research model (~120M parameters)."""
        base = dict(
            vocab_size=50_272,
            d_model=768,
            n_layers=12,
            max_seq_len=2048,
            healing_frequency=5,
            max_ponder_iterations=5,
        )
        base.update(overrides)
        return cls(**base)

    @classmethod
    def preset_large(cls, **overrides) -> "ANNConfig":
        """Frontier-scale self-healing configuration (~1.2B parameters)."""
        base = dict(
            vocab_size=128_256,
            d_model=2048,
            n_layers=24,
            max_seq_len=4096,
            healing_frequency=10,
            max_ponder_iterations=6,
        )
        base.update(overrides)
        return cls(**base)

    @classmethod
    def get_preset(cls, name: str) -> "ANNConfig":
        presets = {
            "tiny": cls.preset_tiny,
            "ann_tiny": cls.preset_tiny,
            "base": cls.preset_base,
            "ann_base": cls.preset_base,
            "large": cls.preset_large,
            "ann_large": cls.preset_large,
        }
        if name not in presets:
            raise ValueError(f"Unknown preset: {name}. Available: {list(presets.keys())}")
        return presets[name]()
