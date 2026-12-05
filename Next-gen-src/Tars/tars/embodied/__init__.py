"""Simulation-only embodied intelligence components for TARS."""

from .agent import GRUPolicy, TarsEmbodiedAgent
from .contracts import ActionDecision, EmbodiedEvaluationReport, PhysicsProfile
from .environment import AdaptiveNavigationEnv, NavigationConfig
from .shield import SafetyShield, ShieldConfig

__all__ = [
    "ActionDecision",
    "AdaptiveNavigationEnv",
    "EmbodiedEvaluationReport",
    "GRUPolicy",
    "NavigationConfig",
    "PhysicsProfile",
    "SafetyShield",
    "ShieldConfig",
    "TarsEmbodiedAgent",
]
