"""Bounded equation discovery for turning hypotheses into scored candidates."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import itertools
import math
import time
from typing import Any, Callable, Dict, Iterable, List, Sequence

from .tools import Tool, ToolResult


@dataclass
class EquationCandidate:
    expression: str
    coefficients: List[float]
    rmse: float
    complexity: int
    basis: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def discover_equations(
    x_values: Sequence[float],
    y_values: Sequence[float],
    basis: Iterable[str] | None = None,
    max_terms: int = 2,
    limit: int = 10,
) -> List[EquationCandidate]:
    """Search a small interpretable basis with regularized least squares.

    This is a hypothesis generator, not a proof of a physical law. The search
    is deliberately bounded so every candidate can be inspected and replayed.
    """
    if len(x_values) != len(y_values) or len(x_values) < 2:
        raise ValueError("x_values and y_values must have equal length >= 2")
    if len(x_values) > 200:
        raise ValueError("at most 200 observations are allowed")
    max_terms = max(1, min(int(max_terms), 3))
    limit = max(1, min(int(limit), 100))
    functions: Dict[str, Callable[[float], float]] = {
        "1": lambda _: 1.0,
        "x": lambda value: value,
        "x2": lambda value: value * value,
        "x3": lambda value: value * value * value,
        "sin(x)": math.sin,
        "cos(x)": math.cos,
        "exp(x)": lambda value: math.exp(max(-20.0, min(20.0, value))),
        "log1p(abs(x))": lambda value: math.log1p(abs(value)),
    }
    names = list(basis or functions)
    if not names or any(name not in functions for name in names):
        raise ValueError(f"basis must use only: {', '.join(functions)}")
    observations = [(float(x), float(y)) for x, y in zip(x_values, y_values)]
    candidates: List[EquationCandidate] = []
    for width in range(1, max_terms + 1):
        for selected in itertools.combinations(names, width):
            matrix = [[functions[name](x) for name in selected] for x, _ in observations]
            target = [y for _, y in observations]
            coefficients = _least_squares(matrix, target)
            if coefficients is None:
                continue
            predictions = [
                sum(coefficient * row[index] for index, coefficient in enumerate(coefficients))
                for row in matrix
            ]
            rmse = math.sqrt(sum((prediction - y) ** 2 for prediction, y in zip(predictions, target)) / len(target))
            terms = []
            for coefficient, name in zip(coefficients, selected):
                if abs(coefficient) < 1e-10:
                    continue
                terms.append(f"{coefficient:.6g}*{name}")
            expression = " + ".join(terms) if terms else "0"
            candidates.append(
                EquationCandidate(
                    expression=expression,
                    coefficients=[round(value, 10) for value in coefficients],
                    rmse=round(rmse, 10),
                    complexity=width,
                    basis=list(selected),
                )
            )
    candidates.sort(key=lambda item: (item.rmse, item.complexity, item.expression))
    return candidates[:limit]


def _least_squares(matrix: List[List[float]], target: List[float]) -> List[float] | None:
    width = len(matrix[0])
    normal = [[0.0 for _ in range(width + 1)] for _ in range(width)]
    for row, value in zip(matrix, target):
        for left in range(width):
            for right in range(width):
                normal[left][right] += row[left] * row[right]
            normal[left][width] += row[left] * value
    for index in range(width):
        normal[index][index] += 1e-12
    for pivot in range(width):
        row = max(range(pivot, width), key=lambda candidate: abs(normal[candidate][pivot]))
        if abs(normal[row][pivot]) < 1e-12:
            return None
        normal[pivot], normal[row] = normal[row], normal[pivot]
        divisor = normal[pivot][pivot]
        normal[pivot] = [value / divisor for value in normal[pivot]]
        for row_index in range(width):
            if row_index == pivot:
                continue
            factor = normal[row_index][pivot]
            normal[row_index] = [
                value - factor * pivot_value
                for value, pivot_value in zip(normal[row_index], normal[pivot])
            ]
    return [normal[index][width] for index in range(width)]


class EquationSearchTool(Tool):
    name = "equation_search"

    def run(self, arguments: Dict[str, Any]) -> ToolResult:
        started = time.perf_counter()
        try:
            x_values = arguments.get("x_values", [])
            y_values = arguments.get("y_values", [])
            split = float(arguments.get("validation_split", 0.0))
            if not 0 <= split < 0.8:
                raise ValueError("validation_split must be between 0 and 0.8")
            if split:
                split_index = max(2, int(len(x_values) * (1 - split)))
                train_x, test_x = x_values[:split_index], x_values[split_index:]
                train_y, test_y = y_values[:split_index], y_values[split_index:]
            else:
                train_x, train_y = x_values, y_values
                test_x, test_y = [], []
            result = discover_equations(
                train_x,
                train_y,
                basis=arguments.get("basis"),
                max_terms=arguments.get("max_terms", 2),
                limit=arguments.get("limit", 10),
            )
            if test_x:
                result = _add_holdout_scores(result, test_x, test_y)
            return ToolResult(
                tool=self.name,
                status="ok",
                output={"candidates": [candidate.to_dict() for candidate in result]},
                duration_ms=(time.perf_counter() - started) * 1000,
                metadata={
                    "candidate_count": len(result),
                    "hypothesis_only": True,
                    "validation_split": split,
                },
            )
        except Exception as exc:
            return ToolResult(
                tool=self.name,
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                duration_ms=(time.perf_counter() - started) * 1000,
            )


def _add_holdout_scores(
    candidates: List[EquationCandidate],
    x_values: Sequence[float],
    y_values: Sequence[float],
) -> List[EquationCandidate]:
    functions: Dict[str, Callable[[float], float]] = {
        "1": lambda _: 1.0,
        "x": lambda value: value,
        "x2": lambda value: value * value,
        "x3": lambda value: value * value * value,
        "sin(x)": math.sin,
        "cos(x)": math.cos,
        "exp(x)": lambda value: math.exp(max(-20.0, min(20.0, value))),
        "log1p(abs(x))": lambda value: math.log1p(abs(value)),
    }
    scored = []
    for candidate in candidates:
        try:
            errors = []
            for x_value, y_value in zip(x_values, y_values):
                prediction = sum(
                    coefficient * functions[name](float(x_value))
                    for coefficient, name in zip(candidate.coefficients, candidate.basis)
                )
                errors.append((prediction - float(y_value)) ** 2)
            holdout_rmse = math.sqrt(sum(errors) / len(errors))
        except (KeyError, ValueError, OverflowError):
            holdout_rmse = float("inf")
        candidate.metadata["holdout_rmse"] = round(holdout_rmse, 10)
        scored.append((holdout_rmse, candidate))
    scored.sort(key=lambda item: (item[0], item[1].rmse, item[1].expression))
    return [candidate for _, candidate in scored]
