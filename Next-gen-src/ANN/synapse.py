"""
ANN-0.1: Bi-Level Adaptive Synapse (The "New NN" Linear Primitive)
=================================================================
Replaces static nn.Linear with an autonomous, homeostatic synapse:
  - Base structural weights W_0 updated via backpropagation
  - Homeostatic activity tracking (running variance and firing rate)
  - Automatic dynamic gain recalibration g_i = (sigma* / sigma_i)^gamma
  - Integrated dead neuron detection and rejuvenation hooks
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .config import ANNConfig
from .ops import HomeostaticTracker, generate_orthogonal_rejuvenation


class BiLevelAdaptiveSynapse(nn.Module):
    """
    Adaptive Linear Synapse with Homeostatic Self-Stabilization.
    Functions as a direct drop-in replacement for nn.Linear.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        cfg: Optional[ANNConfig] = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Configuration fallbacks
        target_var = cfg.target_variance if cfg else 1.0
        momentum = cfg.variance_momentum if cfg else 0.05
        gain_power = cfg.homeostatic_gain_power if cfg else 0.5
        min_gain = cfg.min_homeostatic_gain if cfg else 0.33
        max_gain = cfg.max_homeostatic_gain if cfg else 3.0
        self.dead_var_thresh = cfg.dead_variance_threshold if cfg else 1e-4

        # Base structural weights
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

        # Homeostatic Activity Tracker
        self.tracker = HomeostaticTracker(
            features=out_features,
            target_variance=target_var,
            momentum=momentum,
            gain_power=gain_power,
            min_gain=min_gain,
            max_gain=max_gain,
        )

        self._init_parameters()

    def _init_parameters(self):
        # Kaiming uniform initialization
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: (..., in_features)
        Returns:
            out: (..., out_features) scaled by homeostatic gain
        """
        # 1. Structural projection
        base_out = F.linear(x, self.weight, self.bias)

        # 2. Compute and apply homeostatic gain
        gain = self.tracker.update_and_get_gain(base_out)

        # 3. Dynamic modulation
        out = base_out * gain
        return out

    def get_dead_neuron_indices(self) -> Tensor:
        """Identifies dead neurons whose activation variance has collapsed."""
        dead_mask = self.tracker.running_var < self.dead_var_thresh
        return torch.nonzero(dead_mask).squeeze(-1)

    def get_saturation_fraction(self) -> float:
        """Calculates fraction of neurons operating at extreme variance bounds."""
        var = self.tracker.running_var
        saturated = (var > 10.0) | (var < self.dead_var_thresh)
        return float(saturated.float().mean().item())

    @torch.no_grad()
    def rejuvenate_dead_neurons(self, scale: float = 0.05) -> int:
        """
        Self-healing operation: revives dead neurons by injecting orthogonal
        perturbations into their structural weights and resetting running variance.
        """
        dead_indices = self.get_dead_neuron_indices()
        num_dead = len(dead_indices)
        if num_dead == 0:
            return 0

        # Inject orthogonal perturbation
        pert = generate_orthogonal_rejuvenation(self.weight, dead_indices, scale=scale)
        self.weight[dead_indices] += pert

        # Reset tracker statistics for revived neurons
        self.tracker.running_var[dead_indices] = self.tracker.target_variance
        self.tracker.running_mean[dead_indices] = 0.0
        self.tracker.firing_rate[dead_indices] = 0.5

        return num_dead

    @torch.no_grad()
    def homeostatic_downscale_saturated(self, factor: float = 0.9):
        """Downscales weights of runaway hyper-active neurons to prevent gradient explosion."""
        hyper_active = self.tracker.running_var > 10.0
        if hyper_active.any():
            self.weight[hyper_active] *= factor
            self.tracker.running_var[hyper_active] *= factor


# Drop-in alias
ANNLinear = BiLevelAdaptiveSynapse
