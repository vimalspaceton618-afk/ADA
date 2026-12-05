"""Optional PyTorch neural core for scalable TARS model experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


try:
    import torch
    from torch import Tensor, nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - exercised only on minimal installs
    torch = None
    Tensor = Any
    nn = None
    F = None


@dataclass
class NeuralConfig:
    vocab_size: int = 260
    max_seq_len: int = 512
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 256
    n_experts: int = 4
    top_k: int = 2
    dropout: float = 0.0
    router_aux_weight: float = 0.01

    def validate(self) -> None:
        if self.vocab_size < 4 or self.max_seq_len < 2:
            raise ValueError("vocab_size and max_seq_len are too small")
        if self.d_model < 8 or self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_layers < 1 or self.n_heads < 1 or self.d_ff < self.d_model:
            raise ValueError("invalid transformer dimensions")
        if self.n_experts < 1 or self.top_k < 1 or self.top_k > self.n_experts:
            raise ValueError("top_k must be between 1 and n_experts")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")


class ByteTokenizer:
    """Deterministic UTF-8 tokenizer with no vocabulary download."""

    pad_id = 256
    bos_id = 257
    eos_id = 258

    def __init__(self, max_length: int = 512) -> None:
        self.max_length = max_length

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        values = list(text.encode("utf-8"))
        if add_special_tokens:
            values = [self.bos_id] + values + [self.eos_id]
        return values[: self.max_length]

    def decode(self, token_ids: Iterable[int]) -> str:
        values = [int(token) for token in token_ids if 0 <= int(token) <= 255]
        return bytes(values).decode("utf-8", errors="replace")


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for tars.neural; the research kernel still works without it")


if nn is not None:

    class RMSNorm(nn.Module):
        def __init__(self, dimension: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dimension))
            self.eps = eps

        def forward(self, hidden: Tensor) -> Tensor:
            variance = hidden.float().pow(2).mean(dim=-1, keepdim=True)
            normalized = hidden * torch.rsqrt(variance + self.eps).to(hidden.dtype)
            return normalized * self.weight


    class SwiGLU(nn.Module):
        def __init__(self, config: NeuralConfig) -> None:
            super().__init__()
            self.gate = nn.Linear(config.d_model, config.d_ff, bias=False)
            self.value = nn.Linear(config.d_model, config.d_ff, bias=False)
            self.output = nn.Linear(config.d_ff, config.d_model, bias=False)

        def forward(self, hidden: Tensor) -> Tensor:
            return self.output(F.silu(self.gate(hidden)) * self.value(hidden))


    class SparseMoE(nn.Module):
        def __init__(self, config: NeuralConfig) -> None:
            super().__init__()
            self.router = nn.Linear(config.d_model, config.n_experts, bias=False)
            self.experts = nn.ModuleList(SwiGLU(config) for _ in range(config.n_experts))
            self.n_experts = config.n_experts
            self.top_k = config.top_k

        def forward(self, hidden: Tensor) -> Tuple[Tensor, Tensor, Dict[str, Any]]:
            original_shape = hidden.shape
            flat = hidden.reshape(-1, hidden.shape[-1])
            logits = self.router(flat)
            probabilities = F.softmax(logits, dim=-1)
            scores, indices = torch.topk(probabilities, self.top_k, dim=-1)
            scores = scores / scores.sum(dim=-1, keepdim=True).clamp_min(1e-9)
            output = torch.zeros_like(flat)
            active_experts = 0
            for expert_index, expert in enumerate(self.experts):
                selected = indices == expert_index
                token_indices, choice_indices = selected.nonzero(as_tuple=True)
                if token_indices.numel() == 0:
                    continue
                active_experts += 1
                expert_output = expert(flat[token_indices])
                output.index_add_(
                    0,
                    token_indices,
                    expert_output * scores[token_indices, choice_indices].unsqueeze(-1),
                )
            importance = probabilities.mean(dim=0)
            load = F.one_hot(indices, num_classes=self.n_experts).float().mean(dim=(0, 1))
            auxiliary_loss = self.n_experts * torch.sum(importance * load)
            stats = {
                "importance": importance.detach(),
                "load": load.detach(),
                "active_experts": active_experts,
            }
            return output.reshape(original_shape), auxiliary_loss, stats


    class CausalSelfAttention(nn.Module):
        def __init__(self, config: NeuralConfig) -> None:
            super().__init__()
            self.n_heads = config.n_heads
            self.head_dim = config.d_model // config.n_heads
            self.query_key_value = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
            self.output = nn.Linear(config.d_model, config.d_model, bias=False)
            self.dropout = config.dropout
            self.max_seq_len = config.max_seq_len

        def forward(self, hidden: Tensor) -> Tensor:
            batch, sequence, dimension = hidden.shape
            if sequence > self.max_seq_len:
                raise ValueError("sequence exceeds configured max_seq_len")
            qkv = self.query_key_value(hidden)
            qkv = qkv.view(batch, sequence, 3, self.n_heads, self.head_dim)
            query, key, value = qkv.unbind(dim=2)
            query = query.transpose(1, 2)
            key = key.transpose(1, 2)
            value = value.transpose(1, 2)
            attended = F.scaled_dot_product_attention(
                query,
                key,
                value,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )
            attended = attended.transpose(1, 2).contiguous().view(batch, sequence, dimension)
            return self.output(attended)


    class TarsBlock(nn.Module):
        def __init__(self, config: NeuralConfig) -> None:
            super().__init__()
            self.attention_norm = RMSNorm(config.d_model)
            self.attention = CausalSelfAttention(config)
            self.moe_norm = RMSNorm(config.d_model)
            self.moe = SparseMoE(config)

        def forward(self, hidden: Tensor) -> Tuple[Tensor, Tensor, Dict[str, Any]]:
            hidden = hidden + self.attention(self.attention_norm(hidden))
            moe_output, auxiliary_loss, stats = self.moe(self.moe_norm(hidden))
            return hidden + moe_output, auxiliary_loss, stats


    class TarsSparseTransformer(nn.Module):
        """Decoder-only sparse MoE language model for architecture experiments."""

        def __init__(self, config: NeuralConfig | None = None) -> None:
            _require_torch()
            super().__init__()
            self.config = config or NeuralConfig()
            self.config.validate()
            self.token_embedding = nn.Embedding(self.config.vocab_size, self.config.d_model)
            self.position_embedding = nn.Embedding(self.config.max_seq_len, self.config.d_model)
            self.blocks = nn.ModuleList(TarsBlock(self.config) for _ in range(self.config.n_layers))
            self.final_norm = RMSNorm(self.config.d_model)
            self.lm_head = nn.Linear(self.config.d_model, self.config.vocab_size, bias=False)
            self.lm_head.weight = self.token_embedding.weight
            self.apply(self._initialize)

        @staticmethod
        def _initialize(module: nn.Module) -> None:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

        def forward(
            self,
            input_ids: Tensor,
            labels: Optional[Tensor] = None,
        ) -> Dict[str, Any]:
            if input_ids.ndim != 2:
                raise ValueError("input_ids must have shape [batch, sequence]")
            _, sequence = input_ids.shape
            if sequence > self.config.max_seq_len:
                raise ValueError("input sequence exceeds max_seq_len")
            positions = torch.arange(sequence, device=input_ids.device).unsqueeze(0)
            hidden = self.token_embedding(input_ids) + self.position_embedding(positions)
            auxiliary_losses = []
            router_stats = []
            for block in self.blocks:
                hidden, auxiliary_loss, stats = block(hidden)
                auxiliary_losses.append(auxiliary_loss)
                router_stats.append(stats)
            logits = self.lm_head(self.final_norm(hidden))
            loss = None
            if labels is not None:
                if labels.shape != input_ids.shape:
                    raise ValueError("labels must have the same shape as input_ids")
                shift_logits = logits[:, :-1].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                language_loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=ByteTokenizer.pad_id,
                )
                auxiliary_loss = torch.stack(auxiliary_losses).mean()
                loss = language_loss + self.config.router_aux_weight * auxiliary_loss
            return {
                "logits": logits,
                "loss": loss,
                "language_loss": language_loss if labels is not None else None,
                "router_loss": torch.stack(auxiliary_losses).mean(),
                "router_stats": router_stats,
            }

        @torch.no_grad()
        def generate(self, input_ids: Tensor, max_new_tokens: int = 32) -> Tensor:
            self.eval()
            generated = input_ids
            for _ in range(max(0, min(max_new_tokens, 256))):
                context = generated[:, -self.config.max_seq_len :]
                logits = self(context)["logits"][:, -1, :]
                generated = torch.cat([generated, logits.argmax(dim=-1, keepdim=True)], dim=1)
            return generated

        def parameter_count(self, trainable_only: bool = True) -> int:
            parameters = self.parameters()
            return sum(parameter.numel() for parameter in parameters if not trainable_only or parameter.requires_grad)

        def save_checkpoint(self, path: str | Path, optimizer: Any = None, step: int = 0) -> None:
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "config": asdict(self.config),
                "model": self.state_dict(),
                "step": step,
            }
            if optimizer is not None:
                payload["optimizer"] = optimizer.state_dict()
            torch.save(payload, target)

        @classmethod
        def load_checkpoint(cls, path: str | Path, map_location: str = "cpu") -> "TarsSparseTransformer":
            _require_torch()
            payload = torch.load(path, map_location=map_location)
            model = cls(NeuralConfig(**payload["config"]))
            model.load_state_dict(payload["model"])
            return model


else:  # pragma: no cover - class construction gives a useful install error

    class TarsSparseTransformer:
        def __init__(self, config: NeuralConfig | None = None) -> None:
            _require_torch()


def tiny_model() -> "TarsSparseTransformer":
    return TarsSparseTransformer(
        NeuralConfig(
            vocab_size=260,
            max_seq_len=256,
            d_model=64,
            n_layers=2,
            n_heads=4,
            d_ff=128,
            n_experts=4,
            top_k=2,
        )
    )
