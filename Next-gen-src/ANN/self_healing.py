"""
ANN-0.1: Self-Healing Diagnostic & Rejuvenation Engine
=====================================================
Features:
  - Continuous network-wide pathology scanning (dead neurons, saturation, NaN/Inf)
  - Autonomous Rejuvenation: revives collapsed pathways via orthogonal subspace vectors
  - Trauma Injection Harness: deliberate fault simulation to verify recovery
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from .config import ANNConfig
from .synapse import BiLevelAdaptiveSynapse


@dataclass
class HealthReport:
    """Diagnostic health summary of a neural model."""
    total_neurons: int
    dead_neurons: int
    dead_ratio: float
    saturated_neurons: int
    saturated_ratio: float
    nan_detected: bool
    inf_detected: bool
    mean_variance: float
    is_healthy: bool


@dataclass
class HealingActionSummary:
    """Summary of autonomous repair actions performed."""
    rejuvenated_neurons: int
    downscaled_neurons: int
    repaired_nan_layers: int


class SelfHealingEngine:
    """
    Autonomous Diagnostic and Repair Engine for Adaptive Neural Networks.
    """

    def __init__(self, cfg: ANNConfig):
        self.cfg = cfg
        self.rejuvenation_scale = cfg.rejuvenation_scale
        self.dead_thresh = cfg.dead_variance_threshold
        self.step_counter = 0

    def diagnose(self, model: nn.Module) -> HealthReport:
        """Performs a comprehensive diagnostic sweep over all adaptive synapses."""
        total_neurons = 0
        dead_neurons = 0
        saturated_neurons = 0
        var_list = []
        has_nan = False
        has_inf = False

        for name, module in model.named_modules():
            if isinstance(module, BiLevelAdaptiveSynapse):
                n_out = module.out_features
                total_neurons += n_out

                # Check dead and saturated
                dead_idx = module.get_dead_neuron_indices()
                dead_neurons += len(dead_idx)

                var = module.tracker.running_var
                saturated = (var > 10.0).sum().item()
                saturated_neurons += saturated

                var_list.append(var.mean().item())

            # Check parameter sanity
            for p in module.parameters(recurse=False):
                if torch.isnan(p).any():
                    has_nan = True
                if torch.isinf(p).any():
                    has_inf = True

        dead_ratio = dead_neurons / max(1, total_neurons)
        sat_ratio = saturated_neurons / max(1, total_neurons)
        mean_var = (sum(var_list) / max(1, len(var_list))) if var_list else 1.0

        is_healthy = (dead_ratio < 0.05) and (sat_ratio < 0.05) and (not has_nan) and (not has_inf)

        return HealthReport(
            total_neurons=total_neurons,
            dead_neurons=dead_neurons,
            dead_ratio=dead_ratio,
            saturated_neurons=saturated_neurons,
            saturated_ratio=sat_ratio,
            nan_detected=has_nan,
            inf_detected=has_inf,
            mean_variance=mean_var,
            is_healthy=is_healthy,
        )

    def heal(self, model: nn.Module) -> HealingActionSummary:
        """Executes targeted autonomous repair on degraded or dead neurons."""
        rejuvenated = 0
        downscaled = 0
        repaired_nans = 0

        for name, module in model.named_modules():
            if isinstance(module, BiLevelAdaptiveSynapse):
                # 1. Rejuvenate dead neurons
                revived = module.rejuvenate_dead_neurons(scale=self.rejuvenation_scale)
                rejuvenated += revived

                # 2. Downscale hyper-active runaway neurons
                hyper_active = (module.tracker.running_var > 10.0).sum().item()
                if hyper_active > 0:
                    module.homeostatic_downscale_saturated(factor=0.85)
                    downscaled += hyper_active

                # 3. Check and repair NaNs in weights
                if torch.isnan(module.weight).any() or torch.isinf(module.weight).any():
                    with torch.no_grad():
                        module.weight.data = torch.nan_to_num(module.weight.data, nan=0.0, posinf=1.0, neginf=-1.0)
                        # Re-seed with orthogonal noise
                        module.weight.data += torch.randn_like(module.weight.data) * 0.02
                        repaired_nans += 1

        return HealingActionSummary(
            rejuvenated_neurons=rejuvenated,
            downscaled_neurons=downscaled,
            repaired_nan_layers=repaired_nans,
        )

    def step(self, model: nn.Module) -> Optional[HealingActionSummary]:
        """Periodic self-healing check executed during training forward passes."""
        self.step_counter += 1
        if self.step_counter % self.cfg.healing_frequency != 0:
            return None

        report = self.diagnose(model)
        if not report.is_healthy:
            return self.heal(model)
        return None

    @staticmethod
    def inject_trauma(
        model: nn.Module,
        dead_ratio: float = 0.5,
        shock_noise: float = 0.0,
    ) -> int:
        """
        Trauma Simulation Harness:
        Deliberately knocks out a fraction of neurons across the model to test resilience.
        """
        killed_count = 0
        with torch.no_grad():
            for name, module in model.named_modules():
                if isinstance(module, BiLevelAdaptiveSynapse):
                    n_out = module.out_features
                    k = int(n_out * dead_ratio)
                    if k > 0:
                        perm = torch.randperm(n_out)[:k]
                        # Zero out weights and kill variance
                        module.weight[perm] = 0.0
                        module.tracker.running_var[perm] = 1e-6
                        killed_count += k

                    if shock_noise > 0.0:
                        module.weight.add_(torch.randn_like(module.weight) * shock_noise)

        return killed_count
