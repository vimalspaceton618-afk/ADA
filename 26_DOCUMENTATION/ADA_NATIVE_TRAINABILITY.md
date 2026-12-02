# ADA native trainability gate — Kaggle + GitHub Actions

This is the **actual** ADA PyTorch architecture, not a Megatron approximation:
Mamba-2 reference SSD, TensorNet causal attention, top-1 MoE, and Energy Memory.

## Stage 1: CPU or Kaggle GPU trainability gate

In a Kaggle Notebook, enable **GPU** and **Internet** in Settings, then:

```python
!git clone -q --branch feat/ada-native-trainability-gate-20261202 --single-branch https://github.com/vimalspaceton618-afk/ADA.git
%cd /kaggle/working/ADA
!python -m pip install -q -e ".[pretraining]"
!python scripts/ada_trainability_gate.py --profile tiny --device cuda --steps 10 --output-dir /kaggle/working/ada_tiny
```

Only after the tiny test passes, try the **49M parameter full-native ADA**:

```python
!python scripts/ada_trainability_gate.py --profile ada50m --device cuda --steps 3 --batch-size 1 --seq-length 16 --learning-rate 0.0003 --output-dir /kaggle/working/ada50m_gate
```

The gate verifies: correct layer classes, finite losses, gradients into
Mamba/attention/router/memory, parameter updates, repeated-batch loss
reduction, saved model, optimizer state, and written JSON metrics.

A short synthetic memorization test is **not** evidence of generalization,
benchmark superiority, or successful pretraining on natural text.

## Stage 2: native pretraining on real FineWeb-Edu records

After the GPU gate passes:

```python
!python scripts/ada_pretrain_fineweb_edu.py \
    --device cuda \
    --model-profile ada50m \
    --output-dir /kaggle/working/ada50m_fineweb \
    --vocab-size 12288 \
    --tokenizer-docs 3000 \
    --max-steps 50 \
    --batch-size 1 \
    --sequence-length 32 \
    --eval-every 10 \
    --eval-batches 2 \
    --save-every 10 \
    --warmup-steps 5
```

For a longer experiment, increase token budget and sequence length only
after checking GPU memory, throughput and validation loss. This is a
bounded data-pipeline test, NOT a meaningful 50M pretraining budget.

## Status and limitations

- Actual native ADA-50M profile (at vocab 12,288 and context 512):
  approximately 49.1M parameters, subject to actual model count.
- Reference Mamba-2 SSD is correctness-oriented PyTorch, **not** a
  fused CUDA/Triton training kernel; throughput may be poor.
- The original main-branch default `pdf_conv` mixer is a gated
  convolution, **not** Mamba-2 recurrence. This gate explicitly sets
  `mixer_backend="mamba2_reference"`.
- Data streaming, Kaggle Internet availability and GPU allocation are
  external; this tool cannot turn on GPU resources for the user.
- Kaggle runtime files may not persist automatically. Save an immutable
  version or copy the checkpoint and metrics to persistent storage.
- Do not compare models using synthetic memorization results. Train
  against a controlled, equal-data baseline and held-out metrics.
- Use `--resume` only with matching tokenizer, dataset revision, and
  training hyperparameters as validated by the existing pipeline.
