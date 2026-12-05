# TARS Research Intelligence Kernel

TARS is a research-lab intelligence foundation for mathematics, physics,
quantum science, biology, chemistry, materials, ecology, and space systems.
The first implementation is intentionally dependency-light and runs on CPU.
Real model, GPU, cluster, symbolic, theorem-proving, and simulation backends
can be connected through replaceable adapters.

## Run the smoke test

```text
python -m tars smoke
python -m tars neural-smoke
```

## Ask a research task

```text
python -m tars ask "Compare two approaches to a small PDE experiment" --domain physics --json
```

Run a permitted arithmetic computation as part of a task:

```text
python -m tars ask "Check the expression" --domain math --expression "2 + 2 * 5" --json
```

Available built-in scientific checks include `quantum_simulator`,
`heat_equation`, `dimensional_check`, `calculator`, and optional `symbolic`.
The workbench also includes `linear_system`, `biological_graph`,
`material_ranker`, `equation_search`, `counterexample_search`, and
`hypothesis_evolution`.
Tool arguments can be passed through the Python API or `--arguments-json`.
Unregistered tools are denied by default.

`hypothesis_evolution` ranks candidate explanations using fit, holdout
generalization, simplicity, novelty, and evidence support. Its output is a
research hypothesis and test plan, never a scientific claim by itself.

## Ingest local research material

```text
python -m tars ingest path\to\papers
python -m tars fetch https://arxiv.org/abs/2010.08895
python -m tars search "quantum simulation"
python -m tars metrics
python -m tars review RUN_ID reviewer request_changes --notes "Add a baseline."
```

TARS labels the default backend as a deterministic orchestration kernel. It is
not a trained scientific foundation model and must not be used as a substitute
for qualified scientific, medical, laboratory, or engineering review.

The optional PyTorch neural path is an architecture and training experiment:

```text
python -m tars neural-smoke --steps 2 --json
python -m tars benchmark --json
```

## Governed architecture improvement

TARS can search a fixed orchestration architecture space on CPU. It archives
each proposal, evaluates it against a local holdout, requires a ten-percent
target improvement plus non-regression gates, and waits for named human
approval before loading the profile on a later run:

```text
python -m tars improve --json
python -m tars improve-promote PROPOSAL_ID researcher --notes "Reviewed holdout and safety gates."
```

The loop may change retrieval depth, falsification budget, bounded critic
passes, planner branching, active-learning weights, or verification
strictness. It never edits source code, mission goals, permissions, or safety
policy automatically.

It starts with random weights and is not a production intelligence model.

## Real corpus training on Colab T4

The T4 path trains the current TARS sparse-MoE transformer from scratch on a
local text corpus. It uses vectorized overlapping token windows, pinned host
memory with non-blocking CUDA transfers, CUDA float16 AMP, gradient
accumulation, warmup, and resumable checkpoints. A T4 is suitable
for this small research model or domain adaptation, not frontier-scale
pretraining.

In Colab, enable **Runtime -> Change runtime type -> T4 GPU**, upload or clone
this repository, then run:

```text
!nvidia-smi
!python -m pip install -e .
!python scripts/train_tars_t4.py --data /content/tars_corpus --config configs/t4.json
```

Resume after a disconnect with:

```text
!python scripts/train_tars_t4.py --data /content/tars_corpus --config configs/t4.json --resume checkpoints/tars_t4.pt
```

Copy `checkpoints/` to persistent Google Drive storage before the runtime is
deleted. Keep evaluation text separate from training text when measuring
generalization; the built-in validation loss is only a first diagnostic.

## Embodied intelligence in simulation

TARS now includes a simulation-only adaptive-navigation intelligence stack.
It learns from deterministic demonstrations, trains a latent world model,
uses bounded imagined planning, and applies a deterministic action shield
before every simulated step. It has no physical robot, device, laboratory, or
network-control connector.

Run the CPU smoke test:

```text
python -m tars embodied smoke --json
```

Run a small complete CPU training and evaluation cycle:

```text
python -m tars embodied train --config configs/embodied_cpu.json --json
python -m tars embodied eval --checkpoint checkpoints/tars_embodied_cpu.pt --suite heldout --episodes 5 --json
```

For Colab T4 training, install the optional free dependencies and run the
state stage before attempting pixel observations:

```text
!python -m pip install -e ".[embodied]"
!python scripts/train_tars_embodied.py --config configs/embodied_t4.json
!python -m tars embodied eval --checkpoint checkpoints/tars_embodied.pt --suite heldout --json
```

The T4 profile is a research prototype. Its benchmark report records seeds,
trajectories, safety interventions, and held-out simulated dynamics; it does
not establish physical-world competence.
