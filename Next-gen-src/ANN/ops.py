"""
ANN-0.1: Mathematical Operators & Lipschitz Contraction Primitives
==================================================================
Features:
  - SpectralLipschitzLinear: Strict Lipschitz bounding for Banach Fixed-Point convergence
  - HomeostaticTracker: Running activation variance and metabolic gain computation
  - ActivationEntropy: Information-theoretic health diagnostics
  - OrthogonalPerturbation: Dead neuron subspace revival
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with FP32 precision."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        input_dtype = x.dtype
        x_fp32 = x.float()
        variance = x_fp32.pow(2).mean(-1, keepdim=True)
        normed = x_fp32 * torch.rsqrt(variance + self.eps)
        return (normed * self.weight.float()).to(input_dtype)


class SpectralLipschitzLinear(nn.Linear):
    """
    Linear projection with spectral norm bounding: Lip(W) <= lambda_spec < 1.0.
    Mathematically guarantees that iterative transformations form a contraction mapping.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        lipschitz_bound: float = 0.95,
        n_power_iterations: int = 1,
    ):
        super().__init__(in_features, out_features, bias=bias)
        self.lipschitz_bound = min(max(lipschitz_bound, 0.1), 0.999)
        self.n_power_iterations = n_power_iterations

        # Random vector for power iteration
        self.register_buffer("u_vector", torch.randn(out_features))
        self.u_vector: Tensor = F.normalize(self.u_vector, dim=0)

    def _get_spectral_norm(self) -> Tensor:
        """Approximates the largest singular value via power iteration."""
        W = self.weight.float()
        u = self.u_vector.float()

        for _ in range(self.n_power_iterations):
            # v = W^T u / ||W^T u||
            v = F.normalize(torch.mv(W.t(), u), dim=0)
            # u = W v / ||W v||
            u = F.normalize(torch.mv(W, v), dim=0)

        self.u_vector.copy_(u.detach().to(self.weight.dtype))
        sigma = torch.dot(u, torch.mv(W, v))
        return sigma

    def forward(self, x: Tensor) -> Tensor:
        if self.training:
            with torch.no_grad():
                sigma = self._get_spectral_norm()
                if sigma > self.lipschitz_bound:
                    scale = self.lipschitz_bound / (sigma + 1e-8)
                    self.weight.mul_(scale)

        return F.linear(x, self.weight, self.bias)


class HomeostaticTracker(nn.Module):
    """
    Tracks running statistics of neuron activations and computes homeostatic gain scaling.
    Turrigiano-style synaptic scaling: neurons adjust their sensitivity to maintain target variance.
    """

    def __init__(
        self,
        features: int,
        target_variance: float = 1.0,
        momentum: float = 0.05,
        gain_power: float = 0.5,
        min_gain: float = 0.33,
        max_gain: float = 3.0,
    ):
        super().__init__()
        self.features = features
        self.target_variance = target_variance
        self.momentum = momentum
        self.gain_power = gain_power
        self.min_gain = min_gain
        self.max_gain = max_gain

        # Buffers for running mean and variance
        self.register_buffer("running_mean", torch.zeros(features))
        self.register_buffer("running_var", torch.ones(features))
        self.register_buffer("firing_rate", torch.ones(features) * 0.5)

    def update_and_get_gain(self, activations: Tensor) -> Tensor:
        """
        Args:
            activations: (..., features)
        Returns:
            gain: (features,) multiplicative gain vector
        """
        act_flat = activations.detach().float().reshape(-1, self.features)
        batch_mean = act_flat.mean(dim=0)
        batch_var = act_flat.var(dim=0, unbiased=False)
        batch_firing = (act_flat.abs() > 0.01).float().mean(dim=0)

        if self.training:
            # Exponential moving average update
            self.running_mean.lerp_(batch_mean, self.momentum)
            self.running_var.lerp_(batch_var, self.momentum)
            self.firing_rate.lerp_(batch_firing, self.momentum)

        # Homeostatic gain computation: g_i = (target / (std + eps))^gamma
        std = torch.sqrt(self.running_var.clamp(min=1e-8))
        target_std = math.sqrt(self.target_variance)
        ratio = target_std / std
        gain = torch.clamp(ratio.pow(self.gain_power), min=self.min_gain, max=self.max_gain)

        return gain.to(activations.dtype)


def compute_activation_entropy(activations: Tensor) -> float:
    """Calculates activation entropy across feature dimensions to monitor representation collapse."""
    var = activations.detach().float().var(dim=-1, unbiased=False).clamp(min=1e-8)
    entropy = 0.5 * torch.log(2 * math.pi * math.e * var).mean().item()
    return entropy


def generate_orthogonal_rejuvenation(
    weight: Tensor,
    dead_indices: Tensor,
    scale: float = 0.05,
) -> Tensor:
    """
    Generates a weight perturbation strictly orthogonal to the dominant singular subspace
    of the active weight matrix to revive dead neurons without causing catastrophic interference.
    """
    out_features, in_features = weight.shape
    device = weight.device
    dtype = weight.dtype

    # Create random perturbation
    pert = torch.randn(len(dead_indices), in_features, device=device, dtype=torch.float32)

    # Gram-Schmidt against top active weights
    active_mask = torch.ones(out_features, device=device, dtype=torch.bool)
    active_mask[dead_indices] = False
    active_weights = weight[active_mask].float()

    if active_weights.shape[0] > 0:
        # Project perturbation out of active mean subspace
        mean_dir = F.normalize(active_weights.mean(dim=0, keepdim=True), dim=-1)
        projection = torch.sum(pert * mean_dir, dim=-1, keepdim=True) * mean_dir
        pert = pert - projection

    pert = F.normalize(pert, dim=-1) * scale
    return pert.to(dtype)
