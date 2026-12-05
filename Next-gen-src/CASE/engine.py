"""
CASE-0.1: Production Training Engine & Optimization Harness
===========================================================
Features:
  - Decoupled parameter grouping (excludes 1D scales, biases, SSM parameters from L2)
  - Polyak EMA (beta=0.9999) shadow weights
  - Gradient accumulation, global gradient norm clipping
  - Mixed precision (BF16 / FP16) training loop
  - Checkpoint serialization and evaluation harness
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor
from torch.optim import AdamW

from .config import CASEConfig
from .model import CASEModel


def build_optimizer(model: CASEModel, cfg: CASEConfig) -> AdamW:
    """
    Builds AdamW with decoupled weight decay:
      - 2D+ parameters (linear weights, embeddings, conv kernels) -> weight decay
      - 1D parameters (RMSNorm scales, biases, SSM dt_bias/A_log/D) -> zero weight decay
    """
    decay_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # Check if parameter is 1D or explicitly bias/norm
        if param.ndim <= 1 or name.endswith(".bias") or "norm" in name or "dt_bias" in name or "A_log" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optim_groups = [
        {"params": decay_params, "weight_decay": cfg.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    return AdamW(
        optim_groups,
        lr=cfg.lr,
        betas=(cfg.beta1, cfg.beta2),
        eps=1e-8,
    )


class PolyakEMA:
    """Exponential Moving Average (Polyak) model tracker."""

    def __init__(
        self,
        model: nn.Module,
        beta: float = 0.9999,
        update_after_step: int = 100,
        update_every: int = 10,
    ):
        self.model = model
        self.beta = beta
        self.update_after_step = update_after_step
        self.update_every = update_every
        self.step_count = 0
        self.shadow = {
            name: p.data.clone().detach()
            for name, p in model.named_parameters()
            if p.requires_grad
        }

    @torch.no_grad()
    def update(self):
        self.step_count += 1
        if self.step_count < self.update_after_step or (self.step_count % self.update_every != 0):
            return

        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name].lerp_(param.data, 1.0 - self.beta)

    @torch.no_grad()
    def copy_to(self, target_model: nn.Module):
        """Copies shadow weights into the target model for evaluation."""
        for name, param in target_model.named_parameters():
            if name in self.shadow:
                param.data.copy_(self.shadow[name])


class CASEEngine:
    """Production Trainer and Execution Engine."""

    def __init__(self, model: CASEModel, cfg: CASEConfig):
        self.model = model
        self.cfg = cfg
        self.device = next(model.parameters()).device
        self.optimizer = build_optimizer(model, cfg)
        self.ema = PolyakEMA(
            model,
            beta=cfg.ema_beta,
            update_after_step=cfg.ema_update_after_step,
            update_every=cfg.ema_update_every,
        ) if cfg.use_ema else None

        self.global_step = 0
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            self.scaler = torch.amp.GradScaler("cuda", enabled=(self.device.type == "cuda"))
        else:
            self.scaler = torch.cuda.amp.GradScaler(enabled=(self.device.type == "cuda"))

    def train_step(self, batch_ids: Tensor) -> Dict[str, float]:
        """Executes a single optimization step."""
        self.model.train()
        batch_ids = batch_ids.to(self.device)

        amp_dtype = torch.bfloat16 if (self.cfg.bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32

        with torch.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=(self.device.type == "cuda")):
            loss, metrics = self.model.compute_loss(batch_ids)
            loss_scaled = loss / self.cfg.grad_accum_steps

        if self.scaler.is_enabled():
            self.scaler.scale(loss_scaled).backward()
        else:
            loss_scaled.backward()

        if (self.global_step + 1) % self.cfg.grad_accum_steps == 0:
            if self.scaler.is_enabled():
                self.scaler.unscale_(self.optimizer)

            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.cfg.grad_clip
            )
            metrics["grad_norm"] = grad_norm.item() if isinstance(grad_norm, Tensor) else grad_norm

            if self.scaler.is_enabled():
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()

            self.optimizer.zero_grad(set_to_none=True)

            if self.ema is not None:
                self.ema.update()

            # Cosine LR decay
            self._update_learning_rate()

        self.global_step += 1
        return metrics

    def _update_learning_rate(self):
        """Cosine schedule with linear warmup."""
        step = self.global_step
        warmup = self.cfg.warmup_steps
        total = self.cfg.total_steps
        lr_max = self.cfg.lr
        lr_min = self.cfg.min_lr

        if step < warmup:
            lr = lr_max * (step / max(1, warmup))
        elif step > total:
            lr = lr_min
        else:
            decay_ratio = (step - warmup) / (total - warmup)
            coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
            lr = lr_min + coeff * (lr_max - lr_min)

        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

    def save_checkpoint(self, path: Union[str, Path]):
        """Saves weights, config, and optimizer state."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        ckpt = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "config": self.cfg.to_dict(),
            "global_step": self.global_step,
        }
        if self.ema is not None:
            ckpt["ema_shadow"] = self.ema.shadow

        torch.save(ckpt, path)

    def load_checkpoint(self, path: Union[str, Path]):
        """Loads weights and optimizer state."""
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])
        if "global_step" in ckpt:
            self.global_step = ckpt["global_step"]
        if self.ema is not None and "ema_shadow" in ckpt:
            self.ema.shadow = ckpt["ema_shadow"]
