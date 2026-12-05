"""Execution backends for local, threaded, and future distributed workers."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable, Dict, Protocol


@dataclass
class ExecutionResult:
    status: str
    value: Any = None
    error: str | None = None
    backend: str = "local"
    duration_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


class ExecutionBackend(Protocol):
    name: str

    def run(self, function: Callable[..., Any], *args: Any, **kwargs: Any) -> ExecutionResult:
        ...


class LocalExecutionBackend:
    name = "local"

    def run(self, function: Callable[..., Any], *args: Any, **kwargs: Any) -> ExecutionResult:
        started = time.perf_counter()
        try:
            return ExecutionResult(
                status="ok",
                value=function(*args, **kwargs),
                backend=self.name,
                duration_ms=(time.perf_counter() - started) * 1000,
            )
        except Exception as exc:
            return ExecutionResult(
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                backend=self.name,
                duration_ms=(time.perf_counter() - started) * 1000,
            )


class ThreadExecutionBackend:
    """Small parallel backend for independent candidate evaluations."""

    name = "threaded"

    def __init__(self, workers: int = 2) -> None:
        if workers < 1 or workers > 32:
            raise ValueError("workers must be between 1 and 32")
        self.workers = workers

    def run(self, function: Callable[..., Any], *args: Any, **kwargs: Any) -> ExecutionResult:
        from concurrent.futures import ThreadPoolExecutor

        started = time.perf_counter()
        try:
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                value = pool.submit(function, *args, **kwargs).result()
            return ExecutionResult(
                status="ok",
                value=value,
                backend=self.name,
                duration_ms=(time.perf_counter() - started) * 1000,
                metadata={"workers": self.workers},
            )
        except Exception as exc:
            return ExecutionResult(
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                backend=self.name,
                duration_ms=(time.perf_counter() - started) * 1000,
                metadata={"workers": self.workers},
            )

