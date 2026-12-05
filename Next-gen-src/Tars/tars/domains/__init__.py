"""Domain guidance used by the research planner and future specialist models."""

from __future__ import annotations

from typing import Dict


_GUIDANCE: Dict[str, Dict[str, object]] = {
    "math": {
        "focus": "formal proof, symbolic algebra, counterexamples, and program search",
        "tools": ["calculator", "symbolic", "linear_system", "equation_search", "counterexample_search", "hypothesis_evolution", "active_learning", "lean", "smt"],
        "validation": "formal proof or independently checked numerical counterexample",
    },
    "physics": {
        "focus": "equations, units, conservation laws, PDEs, and simulation",
        "tools": ["calculator", "symbolic", "linear_system", "equation_search", "counterexample_search", "hypothesis_evolution", "active_learning", "numerical_solver", "neural_operator"],
        "validation": "trusted numerical solver, analytical solution, or experiment",
    },
    "quantum": {
        "focus": "circuits, Hamiltonians, noise, quantum chemistry, and error correction",
        "tools": ["calculator", "circuit_simulator", "hypothesis_evolution", "active_learning", "quantum_chemistry"],
        "validation": "classical simulation, known solution, or quantum-hardware measurement",
    },
    "biology": {
        "focus": "mechanisms, pathways, molecular interactions, and evidence synthesis",
        "tools": ["retrieval", "biological_graph", "hypothesis_evolution", "active_learning", "graph_analysis", "screening"],
        "validation": "independent dataset, qualified review, or approved experiment",
    },
    "chemistry": {
        "focus": "molecular structure, reaction hypotheses, and property prediction",
        "tools": ["calculator", "molecular_model", "simulation"],
        "validation": "trusted computational chemistry method or qualified experiment",
    },
    "materials": {
        "focus": "structure-property prediction, stability, and active learning",
        "tools": ["material_ranker", "hypothesis_evolution", "active_learning", "graph_model", "dft", "molecular_dynamics"],
        "validation": "DFT, molecular dynamics, database match, or experiment",
    },
    "ecology": {
        "focus": "system dynamics, uncertainty, resources, and environmental impact",
        "tools": ["timeseries", "simulator", "optimization"],
        "validation": "held-out observations and domain-expert review",
    },
    "space": {
        "focus": "mission design, orbital simulation, telemetry, and fault analysis",
        "tools": ["simulator", "optimizer", "telemetry_analyzer"],
        "validation": "independent simulator, historical telemetry, or mission review",
    },
    "embodied": {
        "focus": "simulation-only navigation, world models, adaptive control, and deterministic safety shielding",
        "tools": ["adaptive_navigation", "world_model", "safety_shield"],
        "validation": "held-out simulated dynamics, seed-controlled trajectories, and safety-shield stress testing",
    },
    "general": {
        "focus": "retrieval, decomposition, computation, and verification",
        "tools": ["calculator", "retrieval"],
        "validation": "independent check and qualified review",
    },
}


def get_guidance(domain: str) -> Dict[str, object]:
    return dict(_GUIDANCE.get(domain.lower(), _GUIDANCE["general"]))
