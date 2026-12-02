"""Native ADA trainability regression tests.

Tiny CPU test covers real gradients, weight updates and loss reduction.
Meta-device count verifies the large profile without allocating 50M weights.
"""
import json

import pytest

torch = pytest.importorskip("torch")

from ada.neural import ADAForCausalLM, Mamba2ReferenceMixer, TensorNetAttention
from scripts.ada_trainability_gate import make_config, run


def test_native_ada_tiny_model_reduces_repeated_batch_loss(tmp_path):
    report = run(
        "tiny", device="cpu", steps=10, batch_size=1, seq_length=12,
        learning_rate=2e-3, output_dir=tmp_path,
    )
    assert report["status"] == "PASS", report
    assert report["final_loss"] < report["initial_loss"]
    assert report["mixer_layout"] == [
        "Mamba2ReferenceMixer", "TensorNetAttention",
    ]
    assert report["moe_layers"] == report["memory_layers"] == 2
    assert all(value > 0 for value in report["parameter_max_updates"].values())
    assert (tmp_path / "model" / "model.pt").is_file()
    assert (tmp_path / "training_state.pt").is_file()
    assert json.loads((tmp_path / "report.json").read_text())["status"] == "PASS"


def test_native_ada_50m_profile_is_original_architecture_and_near_target():
    # Use meta device so CI can check all ~50M parameters without training them.
    with torch.device("meta"):
        model = ADAForCausalLM(make_config("ada50m", seq_length=512))
    count = model.parameter_count()
    assert 48_000_000 <= count <= 51_000_000, count
    assert model.config.mixer_backend == "mamba2_reference"
    assert all(
        isinstance(block.mixer, Mamba2ReferenceMixer if i % 2 == 0 else TensorNetAttention)
        for i, block in enumerate(model.layers)
    )
    assert all(
        len(block.ffn.experts) == 4 and block.ffn.energy_memory.energy_mem.shape == (128, 384)
        for block in model.layers
    )
