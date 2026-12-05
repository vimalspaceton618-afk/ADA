"""Explicitly registered, restricted tools for reproducible computation."""

from __future__ import annotations

import ast
import math
import operator
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List


@dataclass
class ToolResult:
    tool: str
    status: str
    output: Any = None
    error: str | None = None
    duration_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


class Tool:
    name = "tool"

    def run(self, arguments: Dict[str, Any]) -> ToolResult:
        raise NotImplementedError


class CalculatorTool(Tool):
    name = "calculator"

    _binary = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod,
        ast.FloorDiv: operator.floordiv,
    }
    _unary = {ast.UAdd: operator.pos, ast.USub: operator.neg}
    _functions = {
        "abs": abs,
        "ceil": math.ceil,
        "cos": math.cos,
        "exp": math.exp,
        "floor": math.floor,
        "log": math.log,
        "log10": math.log10,
        "sin": math.sin,
        "sqrt": math.sqrt,
        "tan": math.tan,
    }

    def run(self, arguments: Dict[str, Any]) -> ToolResult:
        started = time.perf_counter()
        expression = str(arguments.get("expression", "")).strip()
        try:
            if not expression:
                raise ValueError("expression is required")
            tree = ast.parse(expression, mode="eval")
            value = self._evaluate(tree.body)
            return ToolResult(
                tool=self.name,
                status="ok",
                output=value,
                duration_ms=(time.perf_counter() - started) * 1000,
                metadata={"expression": expression},
            )
        except Exception as exc:
            return ToolResult(
                tool=self.name,
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                duration_ms=(time.perf_counter() - started) * 1000,
                metadata={"expression": expression},
            )

    def _evaluate(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name) and node.id == "pi":
            return math.pi
        if isinstance(node, ast.UnaryOp) and type(node.op) in self._unary:
            return self._unary[type(node.op)](self._evaluate(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in self._binary:
            left = self._evaluate(node.left)
            right = self._evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("exponent is too large")
            return self._binary[type(node.op)](left, right)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            function = self._functions.get(node.func.id)
            if function is None or node.keywords:
                raise ValueError("function is not allowed")
            return function(*(self._evaluate(arg) for arg in node.args))
        raise ValueError("only numeric arithmetic and approved math functions are allowed")


class SymbolicTool(Tool):
    """Optional SymPy adapter with a deliberately small operation surface."""

    name = "symbolic"

    def run(self, arguments: Dict[str, Any]) -> ToolResult:
        started = time.perf_counter()
        try:
            import sympy  # type: ignore

            expression = str(arguments.get("expression", "")).strip()
            operation = str(arguments.get("operation", "simplify"))
            if not expression:
                raise ValueError("expression is required")
            symbols = {
                name: sympy.Symbol(name)
                for name in arguments.get("symbols", ["x", "y", "t"])
                if isinstance(name, str) and name.isidentifier()
            }
            parsed = sympy.sympify(expression, locals=symbols)
            if operation == "simplify":
                output = sympy.simplify(parsed)
            elif operation == "differentiate":
                variable = symbols.get(str(arguments.get("variable", "x")))
                if variable is None:
                    raise ValueError("variable must be one of the declared symbols")
                output = sympy.diff(parsed, variable)
            elif operation == "factor":
                output = sympy.factor(parsed)
            else:
                raise ValueError("operation must be simplify, differentiate, or factor")
            return ToolResult(
                tool=self.name,
                status="ok",
                output=str(output),
                duration_ms=(time.perf_counter() - started) * 1000,
                metadata={"operation": operation, "expression": expression},
            )
        except ImportError:
            return ToolResult(
                tool=self.name,
                status="unavailable",
                error="SymPy is not installed; install it to enable symbolic workflows.",
                duration_ms=(time.perf_counter() - started) * 1000,
            )
        except Exception as exc:
            return ToolResult(
                tool=self.name,
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                duration_ms=(time.perf_counter() - started) * 1000,
            )


class QuantumCircuitTool(Tool):
    """Dependency-free state-vector simulator for small circuit checks."""

    name = "quantum_simulator"

    def run(self, arguments: Dict[str, Any]) -> ToolResult:
        started = time.perf_counter()
        try:
            qubits = int(arguments.get("qubits", 1))
            if qubits < 1 or qubits > 8:
                raise ValueError("qubits must be between 1 and 8")
            gates = arguments.get("gates", [])
            if not isinstance(gates, list):
                raise ValueError("gates must be a list")
            state = [0j] * (1 << qubits)
            state[0] = 1 + 0j
            for gate in gates:
                self._apply_gate(state, qubits, gate)
            probabilities = {
                format(index, f"0{qubits}b"): round(abs(amplitude) ** 2, 12)
                for index, amplitude in enumerate(state)
                if abs(amplitude) > 1e-10
            }
            total = sum(probabilities.values())
            return ToolResult(
                tool=self.name,
                status="ok",
                output={"probabilities": probabilities, "normalization": round(total, 12)},
                duration_ms=(time.perf_counter() - started) * 1000,
                metadata={"qubits": qubits, "gate_count": len(gates)},
            )
        except Exception as exc:
            return ToolResult(
                tool=self.name,
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                duration_ms=(time.perf_counter() - started) * 1000,
            )

    @staticmethod
    def _apply_gate(state: List[complex], qubits: int, gate: Any) -> None:
        if not isinstance(gate, dict):
            raise ValueError("each gate must be an object")
        name = str(gate.get("name", "")).lower()
        target = int(gate.get("target", 0))
        if target < 0 or target >= qubits:
            raise ValueError("gate target is outside the circuit")
        if name == "cnot":
            control = int(gate.get("control", -1))
            if control < 0 or control >= qubits or control == target:
                raise ValueError("CNOT control is invalid")
            for index in range(len(state)):
                if ((index >> control) & 1) and not ((index >> target) & 1):
                    swapped = index | (1 << target)
                    state[index], state[swapped] = state[swapped], state[index]
            return
        matrices = {
            "x": ((0j, 1 + 0j), (1 + 0j, 0j)),
            "z": ((1 + 0j, 0j), (0j, -1 + 0j)),
            "h": (
                (1 / math.sqrt(2) + 0j, 1 / math.sqrt(2) + 0j),
                (1 / math.sqrt(2) + 0j, -1 / math.sqrt(2) + 0j),
            ),
        }
        matrix = matrices.get(name)
        if matrix is None:
            raise ValueError("supported gates are H, X, Z, and CNOT")
        bit = 1 << target
        for index in range(len(state)):
            if index & bit:
                continue
            partner = index | bit
            first, second = state[index], state[partner]
            state[index] = matrix[0][0] * first + matrix[0][1] * second
            state[partner] = matrix[1][0] * first + matrix[1][1] * second


class HeatEquationTool(Tool):
    """Explicit finite-difference solver for a one-dimensional heat equation."""

    name = "heat_equation"

    def run(self, arguments: Dict[str, Any]) -> ToolResult:
        started = time.perf_counter()
        try:
            points = int(arguments.get("points", 21))
            steps = int(arguments.get("steps", 20))
            alpha = float(arguments.get("alpha", 1.0))
            dx = float(arguments.get("dx", 0.05))
            dt = float(arguments.get("dt", 0.001))
            if points < 3 or points > 1000 or steps < 1 or steps > 10000:
                raise ValueError("points or steps is outside the safe range")
            if alpha <= 0 or dx <= 0 or dt <= 0:
                raise ValueError("alpha, dx, and dt must be positive")
            stability = alpha * dt / (dx * dx)
            if stability > 0.5:
                raise ValueError(f"unstable explicit step: alpha*dt/dx^2={stability:.4g} > 0.5")
            profile = arguments.get("initial")
            if profile is None:
                profile = [math.sin(math.pi * index / (points - 1)) for index in range(points)]
            if not isinstance(profile, list) or len(profile) != points:
                raise ValueError("initial must contain exactly points values")
            values = [float(value) for value in profile]
            for _ in range(steps):
                previous = values[:]
                for index in range(1, points - 1):
                    values[index] = previous[index] + stability * (
                        previous[index - 1] - 2 * previous[index] + previous[index + 1]
                    )
                values[0], values[-1] = previous[0], previous[-1]
            return ToolResult(
                tool=self.name,
                status="ok",
                output={
                    "profile": [round(value, 10) for value in values],
                    "stability_number": round(stability, 10),
                    "steps": steps,
                },
                duration_ms=(time.perf_counter() - started) * 1000,
                metadata={"points": points, "alpha": alpha, "dx": dx, "dt": dt},
            )
        except Exception as exc:
            return ToolResult(
                tool=self.name,
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                duration_ms=(time.perf_counter() - started) * 1000,
            )


class DimensionalCheckTool(Tool):
    """Compare dimensions represented as JSON-compatible exponent mappings."""

    name = "dimensional_check"

    def run(self, arguments: Dict[str, Any]) -> ToolResult:
        started = time.perf_counter()
        try:
            left = arguments.get("left", {})
            right = arguments.get("right", {})
            if not isinstance(left, dict) or not isinstance(right, dict):
                raise ValueError("left and right must be dimension maps")
            normalized_left = {str(key): float(value) for key, value in left.items() if value}
            normalized_right = {str(key): float(value) for key, value in right.items() if value}
            matches = normalized_left == normalized_right
            return ToolResult(
                tool=self.name,
                status="ok",
                output={"dimensionally_consistent": matches, "left": normalized_left, "right": normalized_right},
                duration_ms=(time.perf_counter() - started) * 1000,
            )
        except Exception as exc:
            return ToolResult(
                tool=self.name,
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                duration_ms=(time.perf_counter() - started) * 1000,
            )


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools: Dict[str, Tool] = {}
        for tool in tools:
            self.register(tool)

    @classmethod
    def default(cls, active_learning_weights: Dict[str, float] | None = None) -> "ToolRegistry":
        from .active_learning import ActiveLearningSelector, ActiveLearningTool
        from .falsification import CounterexampleSearchTool
        from .hypotheses import HypothesisEvolutionTool
        from .search import EquationSearchTool
        from .science import BiologicalGraphTool, LinearSystemTool, MaterialRankerTool
        from .web import WebFetchTool

        return cls(
            [
                CalculatorTool(),
                SymbolicTool(),
                QuantumCircuitTool(),
                HeatEquationTool(),
                DimensionalCheckTool(),
                EquationSearchTool(),
                LinearSystemTool(),
                BiologicalGraphTool(),
                MaterialRankerTool(),
                WebFetchTool(),
                CounterexampleSearchTool(),
                HypothesisEvolutionTool(),
                ActiveLearningTool(ActiveLearningSelector(active_learning_weights)),
            ]
        )

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def names(self) -> List[str]:
        return sorted(self._tools)

    def run(self, name: str, arguments: Dict[str, Any]) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(tool=name, status="denied", error="tool is not registered")
        return tool.run(arguments)
