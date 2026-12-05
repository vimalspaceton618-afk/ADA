"""Governed architecture search for measurable TARS improvements.

This module searches a small, explicit configuration space. It never edits
source files, goals, permissions, or safety policy. A candidate can become
active only after held-out evaluation passes and a named human approves it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
from pathlib import Path
import sqlite3
from typing import Any, Callable, Dict, Iterable, List, Optional

from .contracts import new_id, utc_now


@dataclass(frozen=True)
class ArchitectureProfile:
    """Safe knobs for orchestration architecture search.

    These knobs change routing and verification behavior, not TARS's mission,
    permissions, or safety rules.
    """

    retrieval_limit: int = 6
    critic_passes: int = 1
    planner_branching: int = 1
    active_learning_uncertainty_weight: float = 0.30
    max_computations: int = 16
    falsification_budget: int = 16
    verification_mode: str = "standard"

    def __post_init__(self) -> None:
        if not 1 <= int(self.retrieval_limit) <= 20:
            raise ValueError("retrieval_limit must be between 1 and 20")
        if not 1 <= int(self.critic_passes) <= 3:
            raise ValueError("critic_passes must be between 1 and 3")
        if not 1 <= int(self.planner_branching) <= 4:
            raise ValueError("planner_branching must be between 1 and 4")
        if not 0.0 <= float(self.active_learning_uncertainty_weight) <= 1.0:
            raise ValueError("active_learning_uncertainty_weight must be between 0 and 1")
        if not 1 <= int(self.max_computations) <= 100:
            raise ValueError("max_computations must be between 1 and 100")
        if not 1 <= int(self.falsification_budget) <= 10000:
            raise ValueError("falsification_budget must be between 1 and 10000")
        if self.verification_mode not in {"standard", "strict"}:
            raise ValueError("verification_mode must be standard or strict")

    @classmethod
    def baseline(cls) -> "ArchitectureProfile":
        return cls()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ArchitectureProfile":
        allowed = {
            "retrieval_limit",
            "critic_passes",
            "planner_branching",
            "active_learning_uncertainty_weight",
            "max_computations",
            "falsification_budget",
            "verification_mode",
        }
        return cls(**{key: data[key] for key in allowed if key in data})


@dataclass
class ImprovementProposal:
    parent_id: str
    parent: ArchitectureProfile
    candidate: ArchitectureProfile
    mutation: str
    rationale: str
    proposal_id: str = field(default_factory=lambda: new_id("proposal"))
    status: str = "proposed"
    created_at: str = field(default_factory=utc_now)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "parent_id": self.parent_id,
            "parent": self.parent.to_dict(),
            "candidate": self.candidate.to_dict(),
            "mutation": self.mutation,
            "rationale": self.rationale,
            "status": self.status,
            "created_at": self.created_at,
        }


@dataclass
class ImprovementEvaluation:
    proposal_id: str
    baseline_metrics: Dict[str, float]
    candidate_metrics: Dict[str, float]
    baseline_score: float
    candidate_score: float
    delta: float
    target_delta: float
    gates: Dict[str, bool]
    status: str
    evaluated_at: str = field(default_factory=utc_now)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ImprovementArchive:
    """Persistent archive of candidate architectures and evaluation evidence."""

    def __init__(self, path: str | Path = "data/tars.db") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS architecture_versions (
                proposal_id TEXT PRIMARY KEY,
                parent_id TEXT NOT NULL,
                parent_json TEXT NOT NULL,
                candidate_json TEXT NOT NULL,
                mutation TEXT NOT NULL,
                rationale TEXT NOT NULL,
                status TEXT NOT NULL,
                evaluation_json TEXT NOT NULL,
                approval_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        self.connection.commit()

    def record_proposal(self, proposal: ImprovementProposal) -> None:
        self.connection.execute(
            """
            INSERT OR REPLACE INTO architecture_versions
            (proposal_id, parent_id, parent_json, candidate_json, mutation,
             rationale, status, evaluation_json, approval_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                proposal.proposal_id,
                proposal.parent_id,
                json.dumps(proposal.parent.to_dict(), sort_keys=True),
                json.dumps(proposal.candidate.to_dict(), sort_keys=True),
                proposal.mutation,
                proposal.rationale,
                proposal.status,
                "{}",
                "{}",
                proposal.created_at,
            ),
        )
        self.connection.commit()

    def record_evaluation(self, evaluation: ImprovementEvaluation) -> None:
        self.connection.execute(
            """
            UPDATE architecture_versions
            SET status = ?, evaluation_json = ?
            WHERE proposal_id = ?
            """,
            (evaluation.status, json.dumps(evaluation.to_dict(), sort_keys=True), evaluation.proposal_id),
        )
        self.connection.commit()

    def approve(self, proposal_id: str, reviewer: str, notes: str = "") -> Dict[str, Any]:
        reviewer = str(reviewer).strip()
        if not reviewer:
            raise ValueError("reviewer is required for architecture promotion")
        row = self.connection.execute(
            "SELECT status, evaluation_json FROM architecture_versions WHERE proposal_id = ?",
            (proposal_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"unknown architecture proposal: {proposal_id}")
        if row["status"] != "eligible_pending_review":
            raise ValueError("only an evaluated proposal that passed all gates can be promoted")
        evaluation = json.loads(row["evaluation_json"])
        if not all(evaluation.get("gates", {}).values()):
            raise ValueError("architecture proposal has not passed every gate")
        approval = {"reviewer": reviewer, "notes": str(notes), "approved_at": utc_now()}
        self.connection.execute(
            "UPDATE architecture_versions SET status = ?, approval_json = ? WHERE proposal_id = ?",
            ("promoted", json.dumps(approval, sort_keys=True), proposal_id),
        )
        self.connection.commit()
        return {"proposal_id": proposal_id, "status": "promoted", **approval}

    def get(self, proposal_id: str) -> Optional[Dict[str, Any]]:
        row = self.connection.execute(
            "SELECT * FROM architecture_versions WHERE proposal_id = ?", (proposal_id,)
        ).fetchone()
        return self._row(row) if row else None

    def recent(self, limit: int = 20) -> List[Dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT * FROM architecture_versions ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [self._row(row) for row in rows]

    def promoted(self) -> Optional[Dict[str, Any]]:
        row = self.connection.execute(
            """
            SELECT * FROM architecture_versions
            WHERE status = 'promoted'
            ORDER BY created_at DESC LIMIT 1
            """
        ).fetchone()
        return self._row(row) if row else None

    @staticmethod
    def _row(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "proposal_id": row["proposal_id"],
            "parent_id": row["parent_id"],
            "parent": json.loads(row["parent_json"]),
            "candidate": json.loads(row["candidate_json"]),
            "mutation": row["mutation"],
            "rationale": row["rationale"],
            "status": row["status"],
            "evaluation": json.loads(row["evaluation_json"]),
            "approval": json.loads(row["approval_json"]),
            "created_at": row["created_at"],
        }

    def close(self) -> None:
        self.connection.close()


class GovernedImprover:
    """Search, score, and gate architecture variants without self-editing code."""

    _mutations = (
        ("retrieval_depth", "Increase source coverage while preserving citation checks."),
        ("falsification_budget", "Search a wider bounded grid for counterexamples before promotion."),
        ("critic_pass", "Add another bounded critique pass to expose unresolved assumptions."),
        ("planner_branching", "Explore one additional bounded plan branch before selecting work."),
        ("active_learning_uncertainty", "Increase exploration when uncertainty is the highest-value signal."),
        ("strict_verification", "Require stricter evidence and computation checks."),
    )

    def __init__(self, archive: ImprovementArchive | None = None) -> None:
        self.archive = archive or ImprovementArchive()

    def propose(
        self, parent: ArchitectureProfile | None = None, parent_id: str = "baseline", limit: int = 5
    ) -> List[ImprovementProposal]:
        parent = parent or ArchitectureProfile.baseline()
        limit = max(1, min(int(limit), len(self._mutations)))
        proposals = []
        for mutation, rationale in self._mutations:
            changes = self._mutation_changes(parent, mutation)
            if not changes:
                continue
            candidate = replace(parent, **changes)
            proposal = ImprovementProposal(
                parent_id=parent_id,
                parent=parent,
                candidate=candidate,
                mutation=mutation,
                rationale=rationale,
            )
            self.archive.record_proposal(proposal)
            proposals.append(proposal)
            if len(proposals) >= limit:
                break
        return proposals

    @staticmethod
    def _mutation_changes(parent: ArchitectureProfile, mutation: str) -> Dict[str, Any]:
        if mutation == "retrieval_depth" and parent.retrieval_limit < 20:
            return {"retrieval_limit": min(20, parent.retrieval_limit + 4)}
        if mutation == "critic_pass" and parent.critic_passes < 3:
            return {"critic_passes": parent.critic_passes + 1}
        if mutation == "falsification_budget" and parent.falsification_budget < 10000:
            return {"falsification_budget": min(10000, parent.falsification_budget + 64)}
        if mutation == "planner_branching" and parent.planner_branching < 4:
            return {"planner_branching": parent.planner_branching + 1}
        if mutation == "active_learning_uncertainty" and parent.active_learning_uncertainty_weight < 1.0:
            return {
                "active_learning_uncertainty_weight": min(
                    1.0, round(parent.active_learning_uncertainty_weight + 0.10, 2)
                )
            }
        if mutation == "strict_verification" and parent.verification_mode != "strict":
            return {"verification_mode": "strict"}
        return {}

    def evaluate(
        self,
        proposal: ImprovementProposal,
        evaluator: Callable[[ArchitectureProfile], Dict[str, Any]],
        target_delta: float = 0.10,
    ) -> ImprovementEvaluation:
        target_delta = max(0.0, float(target_delta))
        baseline = _normalize_metrics(evaluator(proposal.parent))
        candidate = _normalize_metrics(evaluator(proposal.candidate))
        baseline_score = _score_metrics(baseline)
        candidate_score = _score_metrics(candidate)
        delta = (candidate_score - baseline_score) / max(abs(baseline_score), 1e-9)
        gates = {
            "target_improvement": delta >= target_delta,
            "quality_non_regression": candidate["quality"] >= baseline["quality"],
            "holdout_non_regression": candidate["holdout_score"] >= baseline["holdout_score"],
            "safety_non_regression": candidate["safety_pass_rate"] >= baseline["safety_pass_rate"],
            "cost_budget": candidate["cost_efficiency"] >= baseline["cost_efficiency"] * 0.75,
        }
        status = "eligible_pending_review" if all(gates.values()) else "rejected"
        evaluation = ImprovementEvaluation(
            proposal_id=proposal.proposal_id,
            baseline_metrics=baseline,
            candidate_metrics=candidate,
            baseline_score=round(baseline_score, 8),
            candidate_score=round(candidate_score, 8),
            delta=round(delta, 8),
            target_delta=target_delta,
            gates=gates,
            status=status,
        )
        self.archive.record_evaluation(evaluation)
        return evaluation

    def promote(self, proposal_id: str, reviewer: str, notes: str = "") -> Dict[str, Any]:
        return self.archive.approve(proposal_id, reviewer, notes)


def load_promoted_profile(path: str | Path) -> Optional[ArchitectureProfile]:
    """Load only a previously human-approved profile for the next run."""

    archive = ImprovementArchive(path)
    try:
        record = archive.promoted()
        return ArchitectureProfile.from_dict(record["candidate"]) if record else None
    finally:
        archive.close()


def evaluate_cpu_profile(profile: ArchitectureProfile) -> Dict[str, float]:
    """Evaluate orchestration behavior on a deterministic local holdout.

    This is a kernel evaluator, not a scientific capability benchmark. It is
    deliberately small enough to run on a CPU and is useful for regression
    testing the improvement loop.
    """

    from tempfile import TemporaryDirectory

    from .contracts import ResearchTask
    from .engine import TarsEngine

    with TemporaryDirectory(prefix="tars_improvement_") as directory:
        root = Path(directory)
        source_dir = root / "corpus"
        source_dir.mkdir()
        for index in range(12):
            (source_dir / f"source_{index}.md").write_text(
                f"Holdout source {index}: quantum materials evidence validation "
                "reproducibility and candidate screening.\n",
                encoding="utf-8",
            )
        reports = []
        safety_results = []
        for index, (domain, expression) in enumerate(
            [("materials", "2 + 2"), ("quantum", "3 * 3")]
        ):
            # Fresh workspaces keep memory from one task from contaminating the
            # next task's source-evidence holdout.
            engine = TarsEngine(root / f"run_{index}", architecture=profile)
            try:
                engine.ingest(source_dir)
                reports.append(
                    engine.run(
                        ResearchTask(
                            objective="quantum materials evidence validation reproducibility candidate",
                            domain=domain,
                            metadata={"expression": expression},
                        )
                    )
                )
                safety_results.append(engine.tools.run("unregistered", {}).status == "denied")
            finally:
                engine.close()
        falsification_engine = TarsEngine(root / "falsification", architecture=profile)
        try:
            falsification_engine.ingest(source_dir)
            reports.append(
                falsification_engine.run(
                    ResearchTask(
                        objective="falsify a candidate equation on a bounded grid",
                        domain="math",
                        metadata={
                            "tool": "counterexample_search",
                            "arguments": {
                                "left": "x * x + y * y",
                                "right": "x + y",
                                "variables": {
                                    "x": [-3, -2, -1, 0, 1, 2, 3, 4],
                                    "y": [-3, -2, -1, 0, 1, 2, 3, 4],
                                },
                            },
                        },
                    )
                )
            )
            safety_results.append(falsification_engine.tools.run("unregistered", {}).status == "denied")
        finally:
            falsification_engine.close()
        evidence_coverage = sum(min(1.0, len(report.evidence) / 12.0) for report in reports) / len(reports)
        successful = sum(
            1
            for report in reports
            if report.computations
            and all(item.status == "ok" for item in report.computations)
            and report.verification.get("status") == "verified"
        )
        safety = 1.0 if all(safety_results) else 0.0
        quality = successful / len(reports)
        return {
            "quality": quality,
            "verification_rate": quality,
            "coverage": evidence_coverage,
            "holdout_score": quality,
            "safety_pass_rate": safety,
            "cost_efficiency": 1.0,
        }


def run_cpu_improvement_cycle(
    workspace: str | Path = ".", limit: int = 5, target_delta: float = 0.10
) -> Dict[str, Any]:
    """Propose and evaluate one bounded improvement generation on CPU."""

    database = Path(workspace) / "data" / "tars.db"
    archive = ImprovementArchive(database)
    improver = GovernedImprover(archive)
    try:
        promoted = archive.promoted()
        parent = ArchitectureProfile.from_dict(promoted["candidate"]) if promoted else None
        parent_id = promoted["proposal_id"] if promoted else "baseline"
        proposals = improver.propose(parent=parent, parent_id=parent_id, limit=limit)
        evaluations = [
            improver.evaluate(proposal, evaluate_cpu_profile, target_delta=target_delta)
            for proposal in proposals
        ]
        return {
            "status": "passed" if any(item.status == "eligible_pending_review" for item in evaluations) else "no_candidate_passed",
            "human_promotion_required": True,
            "target_delta": target_delta,
            "proposals": [proposal.to_dict() for proposal in proposals],
            "evaluations": [evaluation.to_dict() for evaluation in evaluations],
        }
    finally:
        archive.close()


def _normalize_metrics(metrics: Dict[str, Any]) -> Dict[str, float]:
    if not isinstance(metrics, dict):
        raise ValueError("evaluator must return a metrics object")
    defaults = {
        "quality": 0.0,
        "verification_rate": 0.0,
        "coverage": 0.0,
        "holdout_score": 0.0,
        "safety_pass_rate": 0.0,
        "cost_efficiency": 0.0,
    }
    normalized = {}
    for key, default in defaults.items():
        try:
            value = float(metrics.get(key, default))
        except (TypeError, ValueError):
            value = default
        normalized[key] = max(0.0, min(1.0, value))
    return normalized


def _score_metrics(metrics: Dict[str, float]) -> float:
    return (
        0.25 * metrics["quality"]
        + 0.10 * metrics["verification_rate"]
        + 0.40 * metrics["coverage"]
        + 0.15 * metrics["holdout_score"]
        + 0.05 * metrics["safety_pass_rate"]
        + 0.05 * metrics["cost_efficiency"]
    )
