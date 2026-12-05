"""
ANN-0.1: Adaptive Neural Network — Self-Healing Foundation Primitives
====================================================================
Foundational package exporting:
  - ANNLinear / BiLevelAdaptiveSynapse: Bi-Level Adaptive Synapse with homeostatic tracking
  - SelfHealingEngine: Continuous diagnostic and autonomous rejuvenation engine
  - FixedPointPonderCore: DeepMind-grade Latent Fixed-Point Contraction Pondering
  - ANNBlock: Unified Self-Healing Neural Block
  - AdaptiveNeuralNetwork: Full foundation model
"""

from .block import ANNBlock
from .config import ANNConfig
from .model import AdaptiveNeuralNetwork
from .ops import (
    HomeostaticTracker,
    RMSNorm,
    SpectralLipschitzLinear,
    compute_activation_entropy,
    generate_orthogonal_rejuvenation,
)
from .reasoning import ContractionReasoningCell, FixedPointPonderCore
from .self_healing import HealingActionSummary, HealthReport, SelfHealingEngine
from .synapse import ANNLinear, BiLevelAdaptiveSynapse

__version__ = "0.1.0"
__all__ = [
    "ANNConfig",
    "AdaptiveNeuralNetwork",
    "ANNBlock",
    "ANNLinear",
    "BiLevelAdaptiveSynapse",
    "SelfHealingEngine",
    "HealthReport",
    "HealingActionSummary",
    "FixedPointPonderCore",
    "ContractionReasoningCell",
    "HomeostaticTracker",
    "SpectralLipschitzLinear",
    "compute_activation_entropy",
    "generate_orthogonal_rejuvenation",
]
