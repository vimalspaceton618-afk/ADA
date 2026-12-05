"""
ANN-0.1: Adaptive Neural Network — Full Foundation Architecture
==============================================================
Unifies:
  - Token Embedding with weight tying to LM head
  - Stack of Self-Healing ANNBlocks
  - Integrated SelfHealingEngine for continuous runtime pathology repair
  - DeepMind Fixed-Point Latent Contraction Reasoning
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .block import ANNBlock
from .config import ANNConfig
from .ops import RMSNorm
from .self_healing import HealingActionSummary, HealthReport, SelfHealingEngine


class AdaptiveNeuralNetwork(nn.Module):
    """
    Self-Healing Adaptive Neural Network (ANN) Foundation Model.
    """

    def __init__(self, cfg: ANNConfig):
        super().__init__()
        self.cfg = cfg
        self.vocab_size = cfg.vocab_size
        self.d_model = cfg.d_model

        # Token Embedding
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else nn.Identity()

        # Stack of ANN Blocks
        self.layers = nn.ModuleList([
            ANNBlock(cfg) for _ in range(cfg.n_layers)
        ])

        # Output head
        self.norm_final = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight  # Weight tying

        # Self-Healing Diagnostic & Repair Engine
        self.healing_engine = SelfHealingEngine(cfg)

        self._init_weights()

    def _init_weights(self):
        std = 0.02
        nn.init.trunc_normal_(self.embed.weight, std=std)
        for module in self.modules():
            if isinstance(module, nn.Linear) and not hasattr(module, "tracker"):
                nn.init.trunc_normal_(module.weight, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: Tensor,
        max_ponder_iters: Optional[int] = None,
    ) -> Tuple[Tensor, Dict[str, Any]]:
        """
        Forward pass with integrated self-healing monitoring.
        """
        x = self.drop(self.embed(input_ids))

        total_ponder_loss = torch.tensor(0.0, device=x.device, dtype=x.dtype)
        layer_residuals: List[List[float]] = []

        for layer in self.layers:
            x, p_loss, res = layer(x, max_ponder_iters=max_ponder_iters)
            total_ponder_loss = total_ponder_loss + p_loss
            layer_residuals.append(res)

        x = self.norm_final(x)
        logits = self.lm_head(x)

        # Periodic runtime self-healing sweep
        healing_action = None
        if self.training and self.cfg.enable_self_healing:
            healing_action = self.healing_engine.step(self)

        aux = {
            "ponder_loss": total_ponder_loss,
            "layer_residuals": layer_residuals,
            "healing_action": healing_action,
        }

        return logits, aux

    def compute_loss(
        self,
        input_ids: Tensor,
        max_ponder_iters: Optional[int] = None,
    ) -> Tuple[Tensor, Dict[str, float]]:
        """Computes cross-entropy language modeling loss + ponder regularizer."""
        B, T = input_ids.shape
        logits, aux = self.forward(input_ids, max_ponder_iters=max_ponder_iters)

        pred_logits = logits[:, :-1].reshape(-1, self.vocab_size)
        targets = input_ids[:, 1:].reshape(-1)

        ar_loss = F.cross_entropy(pred_logits, targets)
        ponder_loss = aux["ponder_loss"]

        total_loss = ar_loss + ponder_loss

        metrics = {
            "loss": total_loss.item(),
            "loss_ar": ar_loss.item(),
            "loss_ponder": ponder_loss.item(),
        }

        return total_loss, metrics

    def diagnose(self) -> HealthReport:
        """Runs complete diagnostic health check on the network."""
        return self.healing_engine.diagnose(self)

    def heal(self) -> HealingActionSummary:
        """Triggers immediate autonomous repair of degraded pathways."""
        return self.healing_engine.heal(self)

    def inject_trauma(self, dead_ratio: float = 0.5, shock_noise: float = 0.0) -> int:
        """Simulates catastrophic damage to verify self-healing recovery."""
        return self.healing_engine.inject_trauma(self, dead_ratio=dead_ratio, shock_noise=shock_noise)

    @torch.inference_mode()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int = 32,
        temperature: float = 0.8,
        top_k: int = 50,
    ) -> Tensor:
        """Autoregressive text generation."""
        self.eval()
        generated = input_ids.clone()

        for _ in range(max_new_tokens):
            logits, _ = self.forward(generated)
            next_logits = logits[:, -1, :] / max(temperature, 1e-5)

            if top_k > 0:
                v, _ = torch.topk(next_logits, min(top_k, next_logits.shape[-1]))
                next_logits[next_logits < v[:, -1:]] = float("-inf")

            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            generated = torch.cat([generated, next_token], dim=-1)

        return generated
