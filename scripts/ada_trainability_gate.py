#!/usr/bin/env python3
"""Native ADA trainability gate (not a language-quality benchmark).

Checks the *actual* ADAForCausalLM with reference Mamba-2, TensorNet,
top-1 MoE and Energy Memory. No Megatron or external training framework.
Synthetic repeated tokens show that gradients flow and weights can fit
a tiny batch; this does not prove generalization or reasoning.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from ada.neural import ADAConfig, ADAForCausalLM, Mamba2ReferenceMixer, TensorNetAttention


def make_config(profile: str, *, seq_length: int) -> ADAConfig:
    if profile == "tiny":
        return ADAConfig(
            vocab_size=256, dim=32, n_layers=2, n_heads=4,
            attention_rank=8, max_seq_len=seq_length,
            num_experts=2, num_slots=8, expansion_factor=1,
            mixer_expand=2, mixer_kernel_size=3, dropout=0.0,
            mixer_backend="mamba2_reference", mamba2_d_state=8,
            mamba2_headdim=16, mamba2_ngroups=1, mamba2_chunk_size=8,
            tie_embeddings=True,
        )
    if profile == "pilot":
        return ADAConfig(
            vocab_size=2048, dim=128, n_layers=4, n_heads=4,
            attention_rank=32, max_seq_len=seq_length,
            num_experts=4, num_slots=64, expansion_factor=2,
            mixer_expand=2, mixer_kernel_size=4, dropout=0.0,
            mixer_backend="mamba2_reference", mamba2_d_state=16,
            mamba2_headdim=64, mamba2_ngroups=1, mamba2_chunk_size=32,
            tie_embeddings=True,
        )
    if profile == "ada50m":
        return ADAConfig(
            vocab_size=12288, dim=384, n_layers=10, n_heads=6,
            attention_rank=32, max_seq_len=seq_length,
            num_experts=4, num_slots=128, expansion_factor=2,
            mixer_expand=2, mixer_kernel_size=4, dropout=0.0,
            mixer_backend="mamba2_reference", mamba2_d_state=16,
            mamba2_headdim=64, mamba2_ngroups=1, mamba2_chunk_size=32,
            tie_embeddings=True,
        )
    raise ValueError(f"unknown profile: {profile}")


def inspect_architecture(model: ADAForCausalLM) -> dict:
    names = []
    for index, layer in enumerate(model.layers):
        target = Mamba2ReferenceMixer if index % 2 == 0 else TensorNetAttention
        if not isinstance(layer.mixer, target):
            raise RuntimeError(f"incorrect ADA mixer at layer {index}")
        if not hasattr(layer.ffn, "energy_memory") or not hasattr(layer.ffn, "experts"):
            raise RuntimeError(f"missing ADA FFN mechanism at layer {index}")
        names.append(type(layer.mixer).__name__)
        # Reproducible smoke test; retain real MoE dispatch and router gradients.
        layer.ffn.router_noise = False
    return {
        "mixer_layout": names,
        "moe_layers": len(model.layers),
        "memory_layers": len(model.layers),
    }


def run(
    profile: str = "tiny", *,
    device: str = "cpu",
    steps: int = 8,
    batch_size: int = 1,
    seq_length: int = 16,
    learning_rate: float = 2e-3,
    output_dir: Path | None = None,
) -> dict:
    if steps < 1 or batch_size < 1 or seq_length < 2:
        raise ValueError("steps and batch must be positive; sequence length >= 2")
    if not (math.isfinite(learning_rate) and learning_rate > 0):
        raise ValueError("learning_rate must be finite and positive")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; enable Kaggle GPU acceleration")

    torch.manual_seed(2026)
    if device == "cuda":
        torch.cuda.manual_seed_all(2026)
        torch.cuda.reset_peak_memory_stats()
    else:
        torch.set_num_threads(min(torch.get_num_threads(), 4))

    config = make_config(profile, seq_length=seq_length)
    model = ADAForCausalLM(config).to(device).train()
    architecture = inspect_architecture(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=0.0
    )
    # Memorization-only test: same batch at every step, deliberately not a
    # held-out dataset and never represented as a model-quality benchmark.
    token_ids = (torch.arange(seq_length, device=device) % 32).long()
    tokens = token_ids.unsqueeze(0).repeat(batch_size, 1)

    probes = {
        "mamba2": model.layers[0].mixer.in_proj.weight,
        "tensornet_attention": model.layers[1].mixer.q_proj.weight,
        "moe_router": model.layers[0].ffn.W_r.weight,
        "energy_memory": model.layers[0].ffn.energy_memory.energy_mem,
    }
    initial_weights = {name: p.detach().clone() for name, p in probes.items()}
    model.eval()
    with torch.no_grad():
        initial_loss = float(model(tokens, labels=tokens).loss)
    model.train()

    train_losses = []
    start = time.perf_counter()
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        out = model(tokens, labels=tokens)
        loss = out.loss + 0.01 * out.auxiliary_loss
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"nonfinite ADA training loss at step {step}")
        loss.backward()
        if step == 0:
            for name, p in probes.items():
                if p.grad is None or not torch.isfinite(p.grad).all().item():
                    raise RuntimeError(f"missing/nonfinite gradient: {name}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        train_losses.append(float(out.loss.detach()))
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    changes = {
        name: float((p.detach() - initial_weights[name]).abs().max())
        for name, p in probes.items()
    }
    if any(not math.isfinite(v) or v <= 0 for v in changes.values()):
        raise RuntimeError(f"ADA parameter path not updated: {changes}")
    model.eval()
    with torch.no_grad():
        final_loss = float(model(tokens, labels=tokens).loss)
    improved = math.isfinite(final_loss) and final_loss < initial_loss

    report = {
        "status": "PASS" if improved else "LOSS_NOT_REDUCED",
        "claim_scope": "fixed-batch synthetic trainability gate; not generalization",
        "profile": profile,
        "device": device,
        "parameter_count": model.parameter_count(),
        "config": config.to_dict(),
        **architecture,
        "steps": steps,
        "batch_size": batch_size,
        "seq_length": seq_length,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "train_losses": train_losses,
        "parameter_max_updates": changes,
        "elapsed_seconds": round(elapsed, 3),
        "peak_cuda_memory_mib": (
            round(torch.cuda.max_memory_allocated() / 1048576, 2)
            if device == "cuda" else None
        ),
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(output_dir / "model")
        torch.save(
            {"optimizer": optimizer.state_dict(), "torch_rng_state": torch.get_rng_state(),
             "cuda_rng_state": torch.cuda.get_rng_state_all() if device == "cuda" else None},
            output_dir / "training_state.pt",
        )
        (output_dir / "report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        report["report_path"] = str(output_dir / "report.json")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("tiny", "pilot", "ada50m"), default="tiny")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-length", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/ada-trainability"))
    args = parser.parse_args()
    result = run(args.profile, device=args.device, steps=args.steps,
                 batch_size=args.batch_size, seq_length=args.seq_length,
                 learning_rate=args.learning_rate, output_dir=args.output_dir)
    print(json.dumps(result, indent=2))
    if result["status"] != "PASS":
        raise SystemExit("Training ran but fixed-batch loss did not decrease")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
