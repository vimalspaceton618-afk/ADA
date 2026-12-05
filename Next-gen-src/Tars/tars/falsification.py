"""Bounded, deterministic counterexample search for equations and claims."""

from __future__ import annotations

import ast
import itertools
import math
import operator
import time
from typing import Any, Dict, List

from .tools import Tool, ToolResult


class CounterexampleSearchTool(Tool):
    """Search a user-supplied finite grid without executing arbitrary code."""

    name = "counterexample_search"
    _binary = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod,
    }
    _unary = {ast.UAdd: operator.pos, ast.USub: operator.neg}
    _functions = {
        "abs": abs,
        "cos": math.cos,
        "exp": math.exp,
        "log": math.log,
        "sin": math.sin,
        "sqrt": math.sqrt,
        "tan": math.tan,
    }

    def run(self, arguments: Dict[str, Any]) -> ToolResult:
        started = time.perf_counter()
        try:
            left = str(arguments.get("left", "")).strip()
            right = str(arguments.get("right", "")).strip()
            if not left or not right:
                raise ValueError("left and right expressions are required")
            variables = self._variables(arguments.get("variables", {}))
            max_points = int(arguments.get("max_points", 1024))
            if max_points < 1 or max_points > 10000:
                raise ValueError("max_points must be between 1 and 10000")
            tolerance = float(arguments.get("tolerance", 1e-9))
            if not math.isfinite(tolerance) or tolerance < 0:
                raise ValueError("tolerance must be a finite non-negative number")
            value_lists = list(variables.values())
            point_count = math.prod(len(values) for values in value_lists) if value_lists else 1
            if point_count > max_points:
                raise ValueError(
                    f"grid contains {point_count} points, above max_points={max_points}"
                )
            points = itertools.product(*value_lists) if value_lists else [()]
            left_tree = ast.parse(left, mode="eval").body
            right_tree = ast.parse(right, mode="eval").body
            counterexample = None
            residual = 0.0
            tested = 0
            names = list(variables)
            for point in points:
                assignment = dict(zip(names, point))
                left_value = self._evaluate(left_tree, assignment)
                right_value = self._evaluate(right_tree, assignment)
                if not math.isfinite(left_value) or not math.isfinite(right_value):
                    continue
                residual = abs(left_value - right_value)
                tested += 1
                scale = max(1.0, abs(left_value), abs(right_value))
                if residual > tolerance * scale:
                    counterexample = {
                        "variables": assignment,
                        "left_value": left_value,
                        "right_value": right_value,
                        "residual": residual,
                    }
                    break
            return ToolResult(
                tool=self.name,
                status="ok",
                output={
                    "falsified": counterexample is not None,
                    "counterexample": counterexample,
                    "tested_points": tested,
                    "tolerance": tolerance,
                    "left": left,
                    "right": right,
                },
                duration_ms=(time.perf_counter() - started) * 1000,
                metadata={
                    "method": "deterministic_finite_grid",
                    "bounded": True,
                    "human_validation_required": True,
                },
            )
        except Exception as exc:
            return ToolResult(
                tool=self.name,
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                duration_ms=(time.perf_counter() - started) * 1000,
                metadata={"method": "deterministic_finite_grid", "bounded": True},
            )

    @staticmethod
    def _variables(value: Any) -> Dict[str, List[float]]:
        if not isinstance(value, dict):
            raise ValueError("variables must be a mapping of names to finite value lists")
        if len(value) > 6:
            raise ValueError("at most 6 variables are allowed")
        result = {}
        for name, values in value.items():
            if not isinstance(name, str) or not name.isidentifier() or name in {"pi", "e"}:
                raise ValueError("variable names must be identifiers other than pi and e")
            if not isinstance(values, list) or not values or len(values) > 100:
                raise ValueError("each variable needs 1 to 100 values")
            converted = [float(item) for item in values]
            if not all(math.isfinite(item) for item in converted):
                raise ValueError("variable values must be finite")
            result[name] = converted
        return result

    @classmethod
    def _evaluate(cls, node: ast.AST, variables: Dict[str, float]) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id == "pi":
                return math.pi
            if node.id == "e":
                return math.e
            if node.id in variables:
                return variables[node.id]
            raise ValueError(f"unknown variable: {node.id}")
        if isinstance(node, ast.UnaryOp) and type(node.op) in cls._unary:
            return float(cls._unary[type(node.op)](cls._evaluate(node.operand, variables)))
        if isinstance(node, ast.BinOp) and type(node.op) in cls._binary:
            left = cls._evaluate(node.left, variables)
            right = cls._evaluate(node.right, variables)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent is too large")
            return float(cls._binary[type(node.op)](left, right))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            function = cls._functions.get(node.func.id)
            if function is None or node.keywords:
                raise ValueError("function is not allowed")
            return float(function(*(cls._evaluate(arg, variables) for arg in node.args)))
        raise ValueError("only approved numeric expressions are allowed")
