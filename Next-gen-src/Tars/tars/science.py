"""Small, inspectable scientific algorithms used as trusted baselines."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Sequence, Tuple

from .tools import Tool, ToolResult


def solve_linear_system(matrix: Sequence[Sequence[float]], vector: Sequence[float]) -> Tuple[List[float], float]:
    """Solve Ax=b with pivoted Gaussian elimination and return residual norm."""
    size = len(matrix)
    if size < 1 or size > 32 or len(vector) != size:
        raise ValueError("matrix must be square with size between 1 and 32")
    augmented = []
    for row, value in zip(matrix, vector):
        if len(row) != size:
            raise ValueError("matrix must be square")
        augmented.append([float(item) for item in row] + [float(value)])
    for pivot in range(size):
        pivot_row = max(range(pivot, size), key=lambda row: abs(augmented[row][pivot]))
        if abs(augmented[pivot_row][pivot]) < 1e-12:
            raise ValueError("matrix is singular or ill-conditioned")
        augmented[pivot], augmented[pivot_row] = augmented[pivot_row], augmented[pivot]
        divisor = augmented[pivot][pivot]
        augmented[pivot] = [value / divisor for value in augmented[pivot]]
        for row in range(size):
            if row == pivot:
                continue
            factor = augmented[row][pivot]
            augmented[row] = [
                value - factor * pivot_value
                for value, pivot_value in zip(augmented[row], augmented[pivot])
            ]
    solution = [augmented[index][-1] for index in range(size)]
    residual = math.sqrt(
        sum(
            (sum(float(matrix[row][column]) * solution[column] for column in range(size)) - float(vector[row])) ** 2
            for row in range(size)
        )
    )
    return solution, residual


class LinearSystemTool(Tool):
    name = "linear_system"

    def run(self, arguments: Dict[str, Any]) -> ToolResult:
        started = time.perf_counter()
        try:
            solution, residual = solve_linear_system(arguments.get("matrix", []), arguments.get("vector", []))
            return ToolResult(
                tool=self.name,
                status="ok",
                output={"solution": [round(value, 12) for value in solution], "residual_norm": residual},
                duration_ms=(time.perf_counter() - started) * 1000,
                metadata={"solver": "pivoted_gaussian_elimination"},
            )
        except Exception as exc:
            return ToolResult(
                tool=self.name,
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                duration_ms=(time.perf_counter() - started) * 1000,
            )


class BiologicalGraphTool(Tool):
    """Validate and summarize a directed biological interaction graph."""

    name = "biological_graph"

    def run(self, arguments: Dict[str, Any]) -> ToolResult:
        started = time.perf_counter()
        try:
            nodes = [str(node) for node in arguments.get("nodes", [])]
            edges = arguments.get("edges", [])
            if len(nodes) > 10000 or len(edges) > 50000:
                raise ValueError("graph exceeds the safe size limit")
            node_set = set(nodes)
            if len(node_set) != len(nodes):
                raise ValueError("nodes must be unique")
            incoming = {node: 0 for node in nodes}
            outgoing = {node: 0 for node in nodes}
            normalized_edges = []
            for edge in edges:
                if not isinstance(edge, (list, tuple)) or len(edge) != 2:
                    raise ValueError("each edge must be [source, target]")
                source, target = str(edge[0]), str(edge[1])
                if source not in node_set or target not in node_set:
                    raise ValueError("edge references an unknown node")
                outgoing[source] += 1
                incoming[target] += 1
                normalized_edges.append([source, target])
            hubs = sorted(
                ({"node": node, "degree": incoming[node] + outgoing[node]} for node in nodes),
                key=lambda item: (-item["degree"], item["node"]),
            )[:10]
            return ToolResult(
                tool=self.name,
                status="ok",
                output={
                    "node_count": len(nodes),
                    "edge_count": len(normalized_edges),
                    "top_nodes": hubs,
                    "incoming": incoming,
                    "outgoing": outgoing,
                    "edges": normalized_edges,
                },
                duration_ms=(time.perf_counter() - started) * 1000,
                metadata={"graph_type": "directed_interaction_graph", "hypothesis_only": True},
            )
        except Exception as exc:
            return ToolResult(
                tool=self.name,
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                duration_ms=(time.perf_counter() - started) * 1000,
            )


class MaterialRankerTool(Tool):
    """Rank structured candidates using explicit user-supplied property weights."""

    name = "material_ranker"

    def run(self, arguments: Dict[str, Any]) -> ToolResult:
        started = time.perf_counter()
        try:
            candidates = arguments.get("candidates", [])
            weights = arguments.get("weights", {})
            if not isinstance(candidates, list) or not isinstance(weights, dict):
                raise ValueError("candidates must be a list and weights must be an object")
            if len(candidates) > 10000 or not weights:
                raise ValueError("candidate list or weights are invalid")
            ranked = []
            for candidate in candidates:
                if not isinstance(candidate, dict) or "name" not in candidate:
                    raise ValueError("each candidate needs a name and numeric properties")
                score = 0.0
                contributions = {}
                for property_name, weight in weights.items():
                    value = float(candidate.get(property_name, 0.0))
                    contribution = float(weight) * value
                    if not math.isfinite(contribution):
                        raise ValueError("candidate properties must be finite")
                    score += contribution
                    contributions[str(property_name)] = contribution
                ranked.append({
                    "name": str(candidate["name"]),
                    "score": round(score, 12),
                    "contributions": contributions,
                })
            ranked.sort(key=lambda item: (-item["score"], item["name"]))
            return ToolResult(
                tool=self.name,
                status="ok",
                output={"ranked": ranked, "weights": weights, "hypothesis_only": True},
                duration_ms=(time.perf_counter() - started) * 1000,
                metadata={"ranking": "weighted_property_score"},
            )
        except Exception as exc:
            return ToolResult(
                tool=self.name,
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                duration_ms=(time.perf_counter() - started) * 1000,
            )

