"""Cross-domain baseline benchmark for the TARS research workbench."""

from __future__ import annotations

from typing import Any, Callable, Dict, List

from ..tools import ToolRegistry


def run_benchmark() -> Dict[str, Any]:
    registry = ToolRegistry.default()
    cases: List[Dict[str, Any]] = []

    def record(name: str, domain: str, function: Callable[[], bool]) -> None:
        try:
            passed = bool(function())
            cases.append({"name": name, "domain": domain, "status": "passed" if passed else "failed"})
        except Exception as exc:
            cases.append({
                "name": name,
                "domain": domain,
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            })

    record(
        "quadratic_equation_search",
        "math",
        lambda: registry.run(
            "equation_search",
            {
                "x_values": [-2, -1, 0, 1, 2],
                "y_values": [4, 1, 0, 1, 4],
                "basis": ["1", "x", "x2"],
                "max_terms": 2,
            },
        ).output["candidates"][0]["rmse"] < 1e-6,
    )
    record(
        "linear_system",
        "physics",
        lambda: registry.run(
            "linear_system", {"matrix": [[3, 2], [1, 2]], "vector": [8, 4]}
        ).output["residual_norm"] < 1e-9,
    )
    record(
        "heat_stability",
        "physics",
        lambda: registry.run(
            "heat_equation", {"points": 9, "steps": 2, "dx": 0.125, "dt": 0.001}
        ).output["stability_number"] <= 0.5,
    )
    record(
        "bell_state",
        "quantum",
        lambda: registry.run(
            "quantum_simulator",
            {
                "qubits": 2,
                "gates": [
                    {"name": "h", "target": 0},
                    {"name": "cnot", "control": 0, "target": 1},
                ],
            },
        ).output["normalization"] == 1.0,
    )
    record(
        "pathway_graph",
        "biology",
        lambda: registry.run(
            "biological_graph", {"nodes": ["A", "B"], "edges": [["A", "B"]]}
        ).output["edge_count"] == 1,
    )
    record(
        "material_ranking",
        "materials",
        lambda: registry.run(
            "material_ranker",
            {
                "weights": {"stability": 2, "conductivity": 1},
                "candidates": [{"name": "A", "stability": 1, "conductivity": 2}],
            },
        ).output["ranked"][0]["score"] == 4.0,
    )
    record(
        "hypothesis_tournament",
        "general",
        lambda: registry.run(
            "hypothesis_evolution",
            {
                "evidence_text": "quadratic model fits held out observations",
                "candidates": [
                    {"statement": "quadratic model", "rmse": 0.0, "holdout_rmse": 0.0, "complexity": 2},
                    {"statement": "linear model", "rmse": 1.0, "holdout_rmse": 2.0, "complexity": 1},
                ],
            },
        ).output["ranked_hypotheses"][0]["statement"] == "quadratic model",
    )
    record(
        "active_learning_selection",
        "materials",
        lambda: registry.run(
            "active_learning",
            {
                "budget": 2,
                "candidates": [
                    {"id": "known", "predicted_value": 1.0, "uncertainty": 1.0, "validated": True},
                    {"id": "new", "predicted_value": 0.7, "uncertainty": 0.8, "novelty": 0.9, "features": [1, 0]},
                    {"id": "safe", "predicted_value": 0.3, "uncertainty": 0.2, "novelty": 0.1, "features": [0, 1]},
                ],
            },
        ).output["selected"][0]["candidate_id"] == "new",
    )
    record(
        "counterexample_falsification",
        "math",
        lambda: registry.run(
            "counterexample_search",
            {
                "left": "x * x",
                "right": "x",
                "variables": {"x": [0, 1, 2]},
            },
        ).output["falsified"],
    )
    return {
        "status": "passed" if all(case["status"] == "passed" for case in cases) else "failed",
        "cases": cases,
        "domains": sorted({case["domain"] for case in cases}),
    }
