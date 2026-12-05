"""
CASE-0.1: Continuous Adaptive Synthesis Engine
==============================================
Next-Gen Frontier Foundation Architecture uniting:
  - DeepSeek-V3 Multi-Head Latent Attention (MLA)
  - Google Titans Test-Time Neural Long-Term Memory (LMM)
  - Mamba-2 State Space Duality with Mixture of Depths (MoD)
  - GPT-6 Astra Looped Latent Reasoning Core
  - DeepSeek-V3 Zero-Aux Fine-Grained MoE
  - Claude Fable / Mythos Process Verifier
  - Sequential Multi-Token Prediction (MTP v2)
"""

from .attention import MultiHeadLatentAttention
from .config import CASEConfig
from .engine import CASEEngine, PolyakEMA, build_optimizer
from .looped_core import LoopedCore
from .mamba2 import Mamba2Block, Mamba2SSM
from .mod import MixtureOfDepths
from .moe import DeepSeekMoE, Expert, SharedExpert
from .model import CASEModel, HybridMemoryAttnBlock
from .mtp import MTPModule
from .ops import DecoupledRoPE, LogitSoftCap, RMSNorm, SwiGLU
from .titans import TitansMemory
from .verifier import ProcessVerifierHead

from .ann_adapter import ANNReasoningSuperBlock, ANNSelfHealingFFN

__version__ = "0.1.0"
__all__ = [
    "CASEConfig",
    "CASEModel",
    "CASEEngine",
    "PolyakEMA",
    "build_optimizer",
    "MultiHeadLatentAttention",
    "TitansMemory",
    "Mamba2SSM",
    "Mamba2Block",
    "DeepSeekMoE",
    "MixtureOfDepths",
    "LoopedCore",
    "ProcessVerifierHead",
    "MTPModule",
    "RMSNorm",
    "DecoupledRoPE",
    "LogitSoftCap",
    "SwiGLU",
    "HybridMemoryAttnBlock",
    "ANNSelfHealingFFN",
    "ANNReasoningSuperBlock",
]
