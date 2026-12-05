"""TARS orchestration engine."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Dict, Optional

from .agents import RoleBasedResearchCoordinator
from .artifacts import ArtifactStore
from .backends import ExecutionBackend, LocalExecutionBackend
from .contracts import Artifact, Computation, ResearchReport, ResearchTask, Uncertainty
from .domains import get_guidance
from .experiments import ExperimentLedger
from .improvement import ArchitectureProfile, load_promoted_profile
from .memory import MemoryStore
from .models import HeuristicResearchModel, ModelAdapter, ModelRouter
from .planner import build_plan
from .retrieval import LocalRetriever
from .research_graph import ResearchGraphStore
from .reviews import ReviewDecision, ReviewStore
from .tools import ToolRegistry, ToolResult
from .verifier import VerificationSuite
from .web import PublicWebFetcher


class TarsEngine:
    def __init__(
        self,
        workspace: str | Path = ".",
        model: Optional[ModelAdapter] = None,
        memory: Optional[MemoryStore] = None,
        retriever: Optional[LocalRetriever] = None,
        tools: Optional[ToolRegistry] = None,
        verifier: Optional[VerificationSuite] = None,
        backend: Optional[ExecutionBackend] = None,
        graph: Optional[ResearchGraphStore] = None,
        ledger: Optional[ExperimentLedger] = None,
        artifacts: Optional[ArtifactStore] = None,
        reviews: Optional[ReviewStore] = None,
        architecture: Optional[ArchitectureProfile] = None,
    ) -> None:
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        database = self.workspace / "data" / "tars.db"
        self.architecture = architecture or load_promoted_profile(database) or ArchitectureProfile.baseline()
        self.memory = memory or MemoryStore(database)
        self.retriever = retriever or LocalRetriever(database)
        self.tools = tools or ToolRegistry.default(
            active_learning_weights={
                "uncertainty": self.architecture.active_learning_uncertainty_weight,
            }
        )
        self.verifier = verifier or VerificationSuite(self.architecture.verification_mode)
        self.backend = backend or LocalExecutionBackend()
        self.graph = graph or ResearchGraphStore(database)
        self.ledger = ledger or ExperimentLedger(database)
        self.artifacts = artifacts or ArtifactStore(self.workspace)
        self.reviews = reviews or ReviewStore(database)
        self.model = model or RoleBasedResearchCoordinator(
            ModelRouter(HeuristicResearchModel()),
            critic_passes=self.architecture.critic_passes,
        )

    def ingest(self, path: str | Path) -> list[str]:
        target = Path(path)
        return self.retriever.ingest_directory(target) if target.is_dir() else [self.retriever.ingest_file(target)]

    def fetch_public_source(self, url: str, ingest: bool = True) -> Dict[str, Any]:
        document = PublicWebFetcher().fetch(url)
        document_id = None
        if ingest:
            document_id = self.retriever.add_document(
                document.url,
                document.text,
                {"content_type": document.content_type, "status_code": document.status_code, "network": "read_only"},
            )
        return {
            "url": document.url,
            "content_type": document.content_type,
            "status_code": document.status_code,
            "characters": len(document.text),
            "document_id": document_id,
        }

    def run(self, task: ResearchTask) -> ResearchReport:
        started = time.perf_counter()
        steps = build_plan(task, branching=self.architecture.planner_branching)
        self._set_step_status(steps, "define_problem", "completed")
        evidence = self.retriever.search(task.objective, limit=self.architecture.retrieval_limit)
        self._set_step_status(steps, "retrieve_evidence", "completed")
        memory_hits = self.memory.search(task.objective)
        if memory_hits:
            evidence.extend(
                self._memory_evidence(item.content, item.created_at) for item in memory_hits[:3]
            )
        response = self.model.generate(task, evidence, [step.to_dict() for step in steps])
        self._set_step_status(steps, "generate_hypotheses", "completed")
        computations = self._run_requested_computations(task)
        self._set_step_status(steps, "run_computation", "completed")
        verification = self.verifier.verify(task, evidence, computations)
        self._set_step_status(steps, "verify", "completed")
        guidance = get_guidance(task.domain)
        uncertainties = [
            Uncertainty(
                statement="The default backend is a deterministic orchestration kernel, not a trained scientific foundation model.",
                level="high",
                reason="Connect a validated model adapter before using TARS for novel scientific claims.",
            ),
            Uncertainty(
                statement=f"Domain validation requires: {guidance['validation']}.",
                level="medium",
                reason="Generated hypotheses are not evidence by themselves.",
            ),
        ]
        if task.risk_level.lower() not in {"low", "minimal"}:
            review_status = "human_review_required"
            self._set_step_status(steps, "human_review", "pending")
        else:
            review_status = "verified" if verification["status"] == "verified" else "pending"
        self._set_step_status(steps, "write_report", "completed")
        runtime_ms = (time.perf_counter() - started) * 1000
        artifact = Artifact(
            kind="run_manifest",
            name=f"{task.task_id}.json",
            content="TARS stores the complete report, task, evidence, and verification record.",
            metadata={"runtime_ms": round(runtime_ms, 3), "model": response.model_name},
        )
        report = ResearchReport(
            task=task,
            answer=response.answer,
            evidence=evidence,
            hypotheses=response.hypotheses,
            computations=computations,
            uncertainty=uncertainties,
            unresolved_questions=response.unresolved_questions,
            reproducibility_artifacts=[artifact],
            review_status=review_status,
            verification={
                **verification,
                "model": response.model_name,
                "backend": self.backend.name,
                "domain_guidance": guidance,
                "architecture": self.architecture.to_dict(),
                "runtime_ms": round(runtime_ms, 3),
            },
            plan=[step.to_dict() for step in steps],
        )
        report.graph_id = report.run_id
        self.artifacts.write_report(report)
        self.graph.create_report_graph(report)
        self.memory.save_report(report)
        self.ledger.record(report)
        self.memory.remember(
            f"Task {task.task_id}: {task.objective} | status={report.review_status}",
            tags=[task.domain, report.review_status],
        )
        return report

    def submit_review(
        self, run_id: str, reviewer: str, decision: str, notes: str = ""
    ) -> ReviewDecision:
        if self.memory.get_report(run_id) is None:
            raise ValueError(f"unknown research run: {run_id}")
        return self.reviews.submit(run_id, reviewer, decision, notes)

    @staticmethod
    def _set_step_status(steps, action: str, status: str) -> None:
        for step in steps:
            if step.action == action:
                step.status = status

    def _run_requested_computations(self, task: ResearchTask) -> list[Computation]:
        batch = task.metadata.get("computations")
        if batch is not None:
            if not isinstance(batch, list):
                return [
                    Computation(
                        name="requested_computations",
                        expression="computations",
                        output="computations must be a list",
                        status="error",
                        tool="dispatcher",
                    )
                ]
            if len(batch) > self.architecture.max_computations:
                return [
                    Computation(
                        name="requested_computations",
                        expression="computations",
                        output=(
                            f"computation batch exceeds architecture limit "
                            f"({self.architecture.max_computations})"
                        ),
                        status="error",
                        tool="dispatcher",
                    )
                ]
            computations = []
            for request in batch:
                if not isinstance(request, dict):
                    computations.append(
                        Computation(
                            name="requested_computation",
                            expression="invalid_request",
                            output="each computation must be an object",
                            status="error",
                            tool="dispatcher",
                        )
                    )
                    continue
                computations.extend(self._run_tool_request(request))
            return computations
        tool_name = str(task.metadata.get("tool", "calculator"))
        arguments = task.metadata.get("arguments", {})
        if not isinstance(arguments, dict):
            arguments = {}
        if "expression" in task.metadata and "expression" not in arguments:
            arguments["expression"] = task.metadata["expression"]
        has_request = bool(arguments) or "expression" in task.metadata or "tool" in task.metadata
        if not has_request:
            return []
        return self._run_tool_request({"tool": tool_name, "arguments": arguments})

    def _run_tool_request(self, request: Dict[str, Any]) -> list[Computation]:
        tool_name = str(request.get("tool", ""))
        arguments = request.get("arguments", {})
        if not isinstance(arguments, dict):
            arguments = {}
        else:
            arguments = dict(arguments)
        if tool_name == "counterexample_search":
            try:
                requested_budget = int(arguments.get("max_points", self.architecture.falsification_budget))
            except (TypeError, ValueError):
                requested_budget = self.architecture.falsification_budget
            arguments["max_points"] = max(
                1, min(requested_budget, self.architecture.falsification_budget)
            )
        execution = self.backend.run(self.tools.run, tool_name, arguments)
        result = execution.value if execution.status == "ok" else ToolResult(
            tool=tool_name,
            status="error",
            error=execution.error,
            duration_ms=execution.duration_ms,
            metadata={"backend": execution.backend},
        )
        return [
            Computation(
                name=f"requested_{tool_name}",
                expression=str(arguments.get("expression", tool_name)),
                output=result.output if result.status == "ok" else result.error,
                status=result.status,
                tool=result.tool,
                duration_ms=result.duration_ms,
                metadata=result.metadata,
            )
        ]

    @staticmethod
    def _memory_evidence(content: str, created_at: str):
        from .contracts import Evidence

        return Evidence(
            source="tars://memory",
            excerpt=content,
            score=0.1,
            locator=created_at,
            metadata={"kind": "user-controlled-memory"},
        )

    def close(self) -> None:
        self.retriever.close()
        self.memory.close()
        self.graph.close()
        self.ledger.close()
        self.reviews.close()
