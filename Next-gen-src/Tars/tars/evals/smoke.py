"""Fast, deterministic acceptance test for the research kernel."""

from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Any, Dict, List

from ..contracts import ResearchTask
from ..engine import TarsEngine


def run_smoke(workspace: str | Path | None = None) -> Dict[str, Any]:
    checks: List[Dict[str, str]] = []
    with tempfile.TemporaryDirectory(prefix="tars_smoke_") as temporary:
        root = Path(workspace) if workspace is not None else Path(temporary)
        engine = TarsEngine(root)
        try:
            source = root / "smoke_source.md"
            source.write_text(
                "A reproducible research workflow records assumptions, evidence, and validation.\n"
                "Quantum simulation can be checked against a known small-system result.\n",
                encoding="utf-8",
            )
            engine.ingest(source)
            report = engine.run(
                ResearchTask(
                    objective="Verify a small arithmetic result for a reproducible quantum research workflow.",
                    domain="quantum",
                    compute_budget="small",
                    metadata={"expression": "2 + 2 * 5"},
                )
            )
            checks.append({
                "name": "report_created",
                "status": "passed" if report.run_id and report.answer else "failed",
            })
            checks.append({
                "name": "safe_calculation",
                "status": "passed"
                if report.computations and report.computations[0].output == 12
                else "failed",
            })
            checks.append({
                "name": "retrieval_citation",
                "status": "passed" if report.evidence else "failed",
            })
            checks.append({
                "name": "persistence",
                "status": "passed" if engine.memory.get_report(report.run_id) else "failed",
            })
            checks.append({
                "name": "research_graph",
                "status": "passed"
                if report.graph_id == report.run_id
                and engine.graph.get_graph(report.run_id)["edges"]
                else "failed",
            })
            checks.append({
                "name": "artifact_manifest",
                "status": "passed"
                if report.reproducibility_artifacts
                and report.reproducibility_artifacts[0].path
                and (root / report.reproducibility_artifacts[0].path).exists()
                else "failed",
            })
            checks.append({
                "name": "experiment_ledger",
                "status": "passed"
                if engine.ledger.summary()["runs"] == 1
                else "failed",
            })
            checks.append({
                "name": "tool_boundary",
                "status": "passed"
                if engine.tools.run("unregistered", {}).status == "denied"
                else "failed",
            })
            bell = engine.tools.run(
                "quantum_simulator",
                {
                    "qubits": 2,
                    "gates": [
                        {"name": "h", "target": 0},
                        {"name": "cnot", "control": 0, "target": 1},
                    ],
                },
            )
            checks.append({
                "name": "quantum_normalization",
                "status": "passed"
                if bell.status == "ok" and bell.output["normalization"] == 1.0
                else "failed",
            })
            heat = engine.tools.run(
                "heat_equation",
                {"points": 9, "steps": 2, "alpha": 1.0, "dx": 0.125, "dt": 0.001},
            )
            checks.append({
                "name": "pde_stability_gate",
                "status": "passed"
                if heat.status == "ok" and heat.output["stability_number"] <= 0.5
                else "failed",
            })
            linear = engine.tools.run(
                "linear_system",
                {"matrix": [[3, 2], [1, 2]], "vector": [8, 4]},
            )
            checks.append({
                "name": "linear_solver_residual",
                "status": "passed"
                if linear.status == "ok" and linear.output["residual_norm"] < 1e-9
                else "failed",
            })
            counterexample = engine.tools.run(
                "counterexample_search",
                {
                    "left": "x * x",
                    "right": "x",
                    "variables": {"x": [0, 1, 2]},
                },
            )
            checks.append({
                "name": "counterexample_falsification",
                "status": "passed"
                if counterexample.status == "ok" and counterexample.output["falsified"]
                else "failed",
            })
        except Exception as exc:
            checks.append({"name": "exception_free", "status": f"failed: {type(exc).__name__}: {exc}"})
        finally:
            engine.close()
    passed = all(item["status"] == "passed" for item in checks)
    return {"status": "passed" if passed else "failed", "checks": checks}


def run_neural_smoke(steps: int = 2) -> Dict[str, Any]:
    """Validate the optional PyTorch sparse-transformer path."""
    checks: List[Dict[str, str]] = []
    try:
        import torch

        from ..neural import ByteTokenizer, tiny_model
        from ..training import TrainingConfig, train_text

        model = tiny_model()
        tokenizer = ByteTokenizer(max_length=model.config.max_seq_len)
        tokens = tokenizer.encode("TARS research verifies equations and evidence.")
        batch = torch.tensor([tokens], dtype=torch.long)
        output = model(batch, labels=batch)
        checks.append({
            "name": "neural_forward",
            "status": "passed"
            if output["logits"].shape[:2] == batch.shape and output["loss"] is not None
            else "failed",
        })
        generated = model.generate(batch[:, :4], max_new_tokens=2)
        checks.append({
            "name": "neural_generation",
            "status": "passed" if generated.shape[1] == 6 else "failed",
        })
        trained = train_text(
            "TARS builds verified scientific research systems. " * 4,
            model=model,
            config=TrainingConfig(steps=steps, sequence_length=64, device="cpu"),
        )
        checks.append({
            "name": "neural_training_step",
            "status": "passed"
            if len(trained["losses"]) == steps
            and all(value == value for value in trained["losses"])
            else "failed",
        })
        result = {
            "status": "passed" if all(item["status"] == "passed" for item in checks) else "failed",
            "checks": checks,
            "parameter_count": trained["parameter_count"],
            "device": trained["device"],
            "initial_loss": trained["initial_loss"],
            "final_loss": trained["final_loss"],
        }
        return result
    except ImportError as exc:
        return {
            "status": "skipped",
            "checks": [{"name": "pytorch_available", "status": f"skipped: {exc}"}],
        }
    except Exception as exc:
        checks.append({"name": "neural_exception_free", "status": f"failed: {type(exc).__name__}: {exc}"})
        return {"status": "failed", "checks": checks}
