"""Verification gates for evidence, computation, and review state."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List

from .contracts import Computation, Evidence, ResearchTask


class VerificationSuite:
    def __init__(self, mode: str = "standard") -> None:
        if mode not in {"standard", "strict"}:
            raise ValueError("verification mode must be standard or strict")
        self.mode = mode

    def verify_evidence(self, evidence: Iterable[Evidence]) -> Dict[str, Any]:
        items = list(evidence)
        valid = [
            item
            for item in items
            if item.source
            and item.excerpt.strip()
            and item.metadata.get("kind") != "user-controlled-memory"
        ]
        strict_quality = all(item.score >= 0.05 for item in valid) if valid else False
        evidence_verified = bool(items) and len(valid) == len(items)
        if self.mode == "strict":
            evidence_verified = evidence_verified and strict_quality
        return {
            "evidence_total": len(items),
            "evidence_with_source": len(valid),
            "memory_context_items": sum(
                1 for item in items if item.metadata.get("kind") == "user-controlled-memory"
            ),
            "mode": self.mode,
            "status": "verified" if evidence_verified else "warning",
        }

    def verify_computations(self, computations: Iterable[Computation]) -> Dict[str, Any]:
        items = list(computations)
        failed = [item for item in items if item.status != "ok"]
        return {
            "computations_total": len(items),
            "computations_failed": len(failed),
            "mode": self.mode,
            "status": "verified" if not failed else "warning",
        }

    def verify_task(self, task: ResearchTask) -> Dict[str, Any]:
        warnings: List[str] = []
        if not task.objective.strip():
            warnings.append("objective is empty")
        if task.risk_level.lower() not in {"low", "minimal"}:
            warnings.append("qualified human review is required")
        return {
            "mode": self.mode,
            "status": "warning" if warnings else "verified",
            "warnings": warnings,
        }

    def verify(
        self,
        task: ResearchTask,
        evidence: Iterable[Evidence],
        computations: Iterable[Computation],
    ) -> Dict[str, Any]:
        checks = {
            "task": self.verify_task(task),
            "evidence": self.verify_evidence(evidence),
            "computations": self.verify_computations(computations),
        }
        statuses = [check["status"] for check in checks.values()]
        return {
            "mode": self.mode,
            "status": "verified" if all(status == "verified" for status in statuses) else "warning",
            "checks": checks,
        }
