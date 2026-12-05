"""Small from-scratch training loop for validating the neural architecture."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from .neural import ByteTokenizer, NeuralConfig, TarsSparseTransformer, _require_torch


@dataclass
class TrainingConfig:
    steps: int = 10
    learning_rate: float = 3e-4
    sequence_length: int = 128
    seed: int = 7
    device: str = "auto"
    batch_size: int = 1
    gradient_accumulation_steps: int = 1
    validation_fraction: float = 0.1
    eval_interval: int = 0
    eval_steps: int = 2
    warmup_steps: int = 0
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    amp: bool = True
    pin_memory: bool = True
    checkpoint_path: Optional[str] = None
    checkpoint_interval: int = 0
    resume_from: Optional[str] = None


def train_text(
    text: str,
    model: TarsSparseTransformer | None = None,
    config: TrainingConfig | None = None,
) -> Dict[str, Any]:
    _require_torch()
    import torch

    settings = config or TrainingConfig()
    if settings.steps < 1 or settings.steps > 10000:
        raise ValueError("steps must be between 1 and 10000")
    torch.manual_seed(settings.seed)
    tokenizer = ByteTokenizer(max_length=max(2, settings.sequence_length))
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) < 4:
        raise ValueError("training text is too short")
    model = model or TarsSparseTransformer(
        NeuralConfig(max_seq_len=settings.sequence_length, d_model=64, n_layers=2, n_heads=4, d_ff=128)
    )
    device = "cuda" if settings.device == "auto" and torch.cuda.is_available() else settings.device
    if device == "auto":
        device = "cpu"
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate)
    losses = []
    model.train()
    for step in range(settings.steps):
        start = (step * settings.sequence_length) % max(1, len(ids) - 2)
        window = ids[start : start + settings.sequence_length]
        if len(window) < 3:
            window = (ids * ((settings.sequence_length // len(ids)) + 1))[: settings.sequence_length]
        batch = torch.tensor([window], dtype=torch.long, device=device)
        output = model(batch, labels=batch)
        optimizer.zero_grad(set_to_none=True)
        output["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(output["loss"].detach().cpu()))
    return {
        "model": model,
        "steps": settings.steps,
        "device": device,
        "losses": losses,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "parameter_count": model.parameter_count(),
    }


def train_corpus(
    text: str,
    model: TarsSparseTransformer | None = None,
    config: TrainingConfig | None = None,
) -> Dict[str, Any]:
    """Train on a corpus with validation, AMP, accumulation, and checkpoints."""

    _require_torch()
    import torch

    settings = config or TrainingConfig()
    _validate_training_config(settings)
    torch.manual_seed(settings.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(settings.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
    model = model or TarsSparseTransformer(
        NeuralConfig(
            max_seq_len=settings.sequence_length,
            d_model=64,
            n_layers=2,
            n_heads=4,
            d_ff=128,
        )
    )
    if settings.sequence_length > model.config.max_seq_len:
        raise ValueError("sequence_length exceeds the model max_seq_len")
    tokenizer = ByteTokenizer(max_length=model.config.max_seq_len)
    ids = torch.tensor(tokenizer.encode(text, add_special_tokens=False), dtype=torch.long)
    minimum_tokens = settings.sequence_length + 2
    if ids.numel() < max(16, minimum_tokens * 2):
        raise ValueError("training corpus is too short for the requested split")
    split = int(ids.numel() * (1.0 - settings.validation_fraction))
    split = max(settings.sequence_length + 2, min(split, ids.numel() - settings.sequence_length - 2))
    train_ids, validation_ids = ids[:split], ids[split:]
    device = _resolve_device(settings.device, torch)
    pin_memory_enabled = bool(settings.pin_memory and device == "cuda")
    if pin_memory_enabled:
        train_ids = train_ids.pin_memory()
        validation_ids = validation_ids.pin_memory()
    train_windows = _window_bank(train_ids, settings.sequence_length)
    validation_windows = _window_bank(validation_ids, settings.sequence_length)
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    amp_enabled = bool(settings.amp and device == "cuda")
    scaler = _make_scaler(torch, amp_enabled)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(settings.seed)
    history: List[Dict[str, Any]] = []
    start_step = 0
    if settings.resume_from:
        start_step = _load_training_checkpoint(
            settings.resume_from, model, optimizer, scaler, device, torch
        )
    model.train()
    for step in range(start_step, start_step + settings.steps):
        optimizer.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device=device)
        language_loss = torch.zeros((), device=device)
        router_loss = torch.zeros((), device=device)
        for _ in range(settings.gradient_accumulation_steps):
            batch = _sample_batch(
                train_windows, settings.batch_size, generator, device, torch,
                non_blocking=pin_memory_enabled,
            )
            with _autocast(torch, amp_enabled):
                output = model(batch, labels=batch)
                loss = output["loss"] / settings.gradient_accumulation_steps
            scaler.scale(loss).backward()
            total_loss += output["loss"].detach()
            language_loss += output["language_loss"].detach()
            router_loss += output["router_loss"].detach()
        if settings.warmup_steps:
            progress = min(1.0, (step + 1) / settings.warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = settings.learning_rate * progress
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), settings.max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        # Read diagnostics after the optimizer step so CUDA synchronizes once per step.
        total_loss_value = float(total_loss.cpu())
        language_loss_value = float(language_loss.cpu())
        router_loss_value = float(router_loss.cpu())
        record = {
            "step": step + 1,
            "loss": round(total_loss_value / settings.gradient_accumulation_steps, 8),
            "language_loss": round(language_loss_value / settings.gradient_accumulation_steps, 8),
            "router_loss": round(router_loss_value / settings.gradient_accumulation_steps, 8),
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        if settings.eval_interval and (step + 1) % settings.eval_interval == 0:
            record["validation_loss"] = round(
                _evaluate_loss(
                    model, validation_windows, settings, device, torch,
                    non_blocking=pin_memory_enabled,
                ), 8
            )
        history.append(record)
        if settings.checkpoint_path and settings.checkpoint_interval:
            if (step + 1) % settings.checkpoint_interval == 0:
                _save_training_checkpoint(
                    settings.checkpoint_path, model, optimizer, scaler,
                    step + 1, history, settings, torch
                )
    if settings.checkpoint_path:
        _save_training_checkpoint(
            settings.checkpoint_path, model, optimizer, scaler,
            start_step + settings.steps, history, settings, torch
        )
    final_validation_loss = _evaluate_loss(
        model, validation_windows, settings, device, torch,
        non_blocking=pin_memory_enabled,
    )
    return {
        "model": model,
        "steps": settings.steps,
        "start_step": start_step,
        "device": device,
        "amp_enabled": amp_enabled,
        "pin_memory_enabled": pin_memory_enabled,
        "parameter_count": model.parameter_count(),
        "train_tokens": int(train_ids.numel()),
        "validation_tokens": int(validation_ids.numel()),
        "history": history,
        "initial_loss": history[0]["loss"],
        "final_loss": history[-1]["loss"],
        "final_validation_loss": round(final_validation_loss, 8),
        "checkpoint_path": settings.checkpoint_path,
    }


def load_text_corpus(path: str | Path) -> str:
    """Load supported text files from one path or a directory."""

    target = Path(path)
    allowed = {".txt", ".md", ".py", ".json", ".csv", ".rst"}
    files = [target] if target.is_file() else sorted(
        item for item in target.rglob("*") if item.is_file() and item.suffix.lower() in allowed
    )
    if not files:
        raise ValueError(f"no supported text files found at {target}")
    return "".join(
        f"\n\n--- SOURCE: {item.name} ---\n\n"
        + item.read_text(encoding="utf-8", errors="replace")
        for item in files
    )


def _validate_training_config(settings: TrainingConfig) -> None:
    if settings.steps < 1 or settings.steps > 100000:
        raise ValueError("steps must be between 1 and 100000")
    if settings.sequence_length < 4 or settings.sequence_length > 4096:
        raise ValueError("sequence_length must be between 4 and 4096")
    if settings.batch_size < 1 or settings.batch_size > 256:
        raise ValueError("batch_size must be between 1 and 256")
    if settings.gradient_accumulation_steps < 1 or settings.gradient_accumulation_steps > 128:
        raise ValueError("gradient_accumulation_steps must be between 1 and 128")
    if not 0.0 < settings.validation_fraction < 0.5:
        raise ValueError("validation_fraction must be between 0 and 0.5")
    if settings.eval_interval < 0 or settings.eval_steps < 1:
        raise ValueError("evaluation settings are invalid")
    if settings.warmup_steps < 0 or settings.learning_rate <= 0 or settings.weight_decay < 0:
        raise ValueError("optimizer settings are invalid")
    if settings.max_grad_norm <= 0 or settings.checkpoint_interval < 0:
        raise ValueError("gradient or checkpoint settings are invalid")


def _resolve_device(requested: str, torch: Any) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no CUDA device is available")
    if requested not in {"cpu", "cuda"}:
        raise ValueError("device must be auto, cpu, or cuda")
    return requested


def _window_bank(data: Any, sequence_length: int) -> Any:
    """Create all overlapping token windows once instead of slicing per batch."""

    if data.dim() != 1 or data.numel() < sequence_length:
        raise ValueError("data must be a 1D tensor at least sequence_length tokens long")
    return data.unfold(0, sequence_length, 1)


def _sample_batch(
    windows: Any,
    batch_size: int,
    generator: Any,
    device: str,
    torch: Any,
    non_blocking: bool = False,
) -> Any:
    if windows.dim() != 2 or windows.size(0) < 1:
        raise ValueError("windows must contain at least one sequence")
    starts = torch.randint(windows.size(0), (batch_size,), generator=generator)
    inputs = windows.index_select(0, starts)
    return inputs.to(device=device, non_blocking=non_blocking)


def _autocast(torch: Any, enabled: bool):
    return torch.autocast(device_type="cuda", dtype=torch.float16) if enabled else nullcontext()


def _make_scaler(torch: Any, enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _evaluate_loss(
    model: Any,
    windows: Any,
    settings: TrainingConfig,
    device: str,
    torch: Any,
    non_blocking: bool = False,
) -> float:
    model.eval()
    values = []
    generator = torch.Generator(device="cpu")
    generator.manual_seed(settings.seed + 1)
    with torch.no_grad():
        for _ in range(settings.eval_steps):
            batch = _sample_batch(
                windows, settings.batch_size, generator, device, torch,
                non_blocking=non_blocking,
            )
            with _autocast(torch, settings.amp and device == "cuda"):
                output = model(batch, labels=batch)
            values.append(float(output["loss"].detach().cpu()))
    model.train()
    return sum(values) / max(1, len(values))


def _save_training_checkpoint(
    path: str, model: Any, optimizer: Any, scaler: Any, step: int,
    history: List[Dict[str, Any]], settings: TrainingConfig, torch: Any
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "tars-training-v1",
            "config": asdict(model.config),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "step": step,
            "history": history,
            "training_config": asdict(settings),
        },
        target,
    )


def _load_training_checkpoint(
    path: str, model: Any, optimizer: Any, scaler: Any, device: str, torch: Any
) -> int:
    payload = torch.load(path, map_location=device)
    if payload.get("format") != "tars-training-v1":
        raise ValueError("checkpoint is not a TARS training checkpoint")
    if payload.get("config") != asdict(model.config):
        raise ValueError("checkpoint model config does not match the requested model")
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    if payload.get("scaler"):
        scaler.load_state_dict(payload["scaler"])
    return int(payload.get("step", 0))
