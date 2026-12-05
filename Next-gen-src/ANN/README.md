# ANN-0.1: Adaptive Neural Network (Self-Healing Architecture)

`ANN-0.1` is a ground-up redesign of foundational neural network primitives (`nn.Module`, `nn.Linear`) into **Autonomous, Self-Healing Neural Primitives** featuring **Bi-Level Adaptive Synapses**, **Dynamic Homeostatic Plasticity**, and **DeepMind-grade Latent Fixed-Point Contraction Pondering**.

---

## 1. Core Architectural Pillars

### 1. The "New NN" — Bi-Level Adaptive Synapse (`ann.Linear`)
Traditional artificial neurons compute static linear projections ($y = W x + b$) with no internal awareness of their own health or firing dynamics.
`ANNLinear` provides:
- **Homeostatic Synaptic Scaling**: Monitors running activation variance $\sigma_t^2$ and firing rate $f_t$.
- **Dynamic Gain Modulation**:
  $$g_i = \text{clamp}\left( \left(\frac{\sigma^*}{\sigma_{t, i} + \epsilon}\right)^\gamma, g_{\min}, g_{\max} \right)$$
  $$y_t = g \odot (W_0 x + b)$$
  Automatically boosts responsiveness on sluggish neurons and dampens hyper-active saturated neurons.

### 2. Autonomous Self-Healing & Rejuvenation Engine
- **Dead Pathway Detection**: Identifies neurons where variance has collapsed ($\sigma_t^2 < 10^{-4}$).
- **Orthogonal Subspace Rejuvenation**: When a dead neuron is detected, the engine injects a perturbation vector strictly orthogonal to the dominant active weight subspace:
  $$W_0[i] \leftarrow W_0[i] + \eta_{\text{heal}} \cdot v_{\text{ortho}}$$
  Revives dead pathways without disrupting surviving learned representations.
- **Catastrophic Trauma Recovery**: Demonstrated ability to survive the deliberate destruction of 50% of the network's neurons and automatically restore healthy variance and loss convergence.

### 3. DeepMind Latent Fixed-Point Contraction Pondering
- Replaces unconstrained recurrent thinking with **Banach Contraction Mappings**:
  $$h^{(k)} = (1 - \alpha) h^{(k-1)} + \alpha \cdot T(h^{(k-1)}, x)$$
- **Spectral Lipschitz Bound**: Enforces $\text{Lip}(T) \le \lambda_{\text{spec}} < 1.0$ via power iteration. By Banach's Fixed-Point Theorem, internal contemplation is mathematically guaranteed to converge geometrically to a unique fixed-point solution $h^*$.
- **Adaptive Halting**: Exits early as soon as the relative contraction residual $\|h^{(k)} - h^{(k-1)}\| < \tau$.

---

## 2. Directory Layout

```
d:\ARcHi\ANN\
├── __init__.py           # Package exports (ann.Linear, ann.SelfHealingBlock, etc.)
├── config.py             # ANNConfig dataclass + presets (Tiny, Base, Large)
├── ops.py                # RMSNorm, SpectralLipschitzLinear, HomeostaticTracker
├── synapse.py            # Bi-level Adaptive Synapse (the new nn.Linear)
├── self_healing.py       # SelfHealingEngine & trauma injection harness
├── reasoning.py          # FixedPointPonderCore (DeepMind contraction engine)
├── block.py              # ANNBlock unifying synapses and pondering
├── model.py              # AdaptiveNeuralNetwork full foundation model
├── cli.py                # Unified CLI with trauma verification commands
└── README.md             # Architecture documentation
```

---

## 3. Quickstart & Verification Commands

### Run Full Smoke Test
```bash
python -m ANN.cli --smoke-test
```

### Run Autonomous Self-Healing Trauma Test
Destroys 50% of the neurons across all layers and proves autonomous recovery:
```bash
python -m ANN.cli --test-self-healing
```

### Run DeepMind Latent Fixed-Point Convergence Test
Verifies monotonic contraction and equilibrium convergence:
```bash
python -m ANN.cli --test-fixed-point
```
