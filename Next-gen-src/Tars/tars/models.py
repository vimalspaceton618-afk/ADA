"""Replaceable model interfaces and a deterministic no-download backend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Protocol

from .contracts import Evidence, Hypothesis, ResearchTask


@dataclass
class ModelResponse:
    answer: str
    hypotheses: List[Hypothesis]
    unresolved_questions: List[str]
    model_name: str
    metadata: Dict[str, Any]


class ModelAdapter(Protocol):
    name: str

    def generate(
        self,
        task: ResearchTask,
        evidence: List[Evidence],
        plan: List[Dict[str, Any]],
    ) -> ModelResponse:
        ...


class HeuristicResearchModel:
    """A deterministic backend for orchestration and smoke testing.

    It is deliberately not presented as a scientific foundation model. A
    local or hosted model can implement ModelAdapter without changing TARS.
    """

    name = "tars-heuristic-kernel"

    _domain_focus = {
        "math": "formal proof, symbolic transformation, and counterexample search",
        "physics": "equations, units, conservation laws, and numerical simulation",
        "quantum": "Hamiltonians, circuits, noise models, and classical simulation",
        "biology": "evidence synthesis, biological mechanisms, and computational screening",
        "chemistry": "molecular representations, reaction hypotheses, and validation",
        "materials": "structure-property prediction, stability, and active learning",
        "ecology": "system dynamics, uncertainty, and resource constraints",
        "space": "mission models, telemetry, fault analysis, and simulation",
        "general": "evidence retrieval, decomposition, computation, and verification",
    }

    def generate(
        self,
        task: ResearchTask,
        evidence: List[Evidence],
        plan: List[Dict[str, Any]],
    ) -> ModelResponse:
        focus = self._domain_focus.get(task.domain.lower(), self._domain_focus["general"])
        evidence_note = (
            f"Retrieved {len(evidence)} local evidence item(s)."
            if evidence
            else "No local evidence was retrieved; the result is a planning scaffold."
        )
        answer = (
            f"TARS analyzed the {task.domain} research objective using {focus}. "
            f"{evidence_note} The next defensible step is to run the proposed "
            "computation, verify it independently, and have a qualified researcher "
            "review the assumptions before treating any hypothesis as a result."
        )
        hypothesis = Hypothesis(
            statement=(
                f"A staged {task.domain} workflow combining retrieval, computation, "
                "and independent verification can improve this objective."
            ),
            rationale="The workflow separates evidence, hypotheses, computation, and review.",
            confidence=0.35 if not evidence else 0.5,
            tests=[
                "Compare against a trusted baseline.",
                "Repeat with held-out evidence or parameters.",
                "Record uncertainty and expert review.",
            ],
        )
        unresolved = [
            "Which trusted reference dataset or solver should define success?",
            "Which assumptions require domain-expert review?",
        ]
        return ModelResponse(
            answer=answer,
            hypotheses=[hypothesis],
            unresolved_questions=unresolved,
            model_name=self.name,
            metadata={"plan_steps": len(plan), "evidence_count": len(evidence)},
        )


class CallableModelAdapter:
    """Adapter for connecting a real model without coupling the engine to an SDK."""

    def __init__(self, function, name: str = "callable-model") -> None:
        self.function = function
        self.name = name

    def generate(
        self,
        task: ResearchTask,
        evidence: List[Evidence],
        plan: List[Dict[str, Any]],
    ) -> ModelResponse:
        result = self.function(task=task, evidence=evidence, plan=plan)
        if isinstance(result, ModelResponse):
            return result
        return ModelResponse(
            answer=str(result),
            hypotheses=[],
            unresolved_questions=[],
            model_name=self.name,
            metadata={},
        )


class ModelRouter:
    """Select a specialist adapter by domain with a deterministic fallback."""

    name = "tars-model-router"

    def __init__(self, default: ModelAdapter | None = None) -> None:
        self.default = default or HeuristicResearchModel()
        self.specialists: Dict[str, ModelAdapter] = {}

    def register(self, domain: str, adapter: ModelAdapter) -> None:
        self.specialists[domain.lower()] = adapter

    def select(self, domain: str) -> ModelAdapter:
        return self.specialists.get(domain.lower(), self.default)

    def generate(
        self,
        task: ResearchTask,
        evidence: List[Evidence],
        plan: List[Dict[str, Any]],
    ) -> ModelResponse:
        adapter = self.select(task.domain)
        response = adapter.generate(task, evidence, plan)
        response.metadata = {**response.metadata, "router": self.name, "selected_model": adapter.name}
        return response


class TorchByteModelAdapter:
    """Explicit adapter for experiments with ``TarsSparseTransformer``.

    The caller supplies trained weights. This adapter never becomes the default
    backend because untrained neural output is not evidence or scientific fact.
    """

    name = "tars-sparse-transformer"

    def __init__(self, model: Any, tokenizer: Any, max_new_tokens: int = 64) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = max(1, min(int(max_new_tokens), 256))

    def generate(
        self,
        task: ResearchTask,
        evidence: List[Evidence],
        plan: List[Dict[str, Any]],
    ) -> ModelResponse:
        try:
            import torch

            prompt = self._prompt(task, evidence)
            token_ids = self.tokenizer.encode(prompt)
            device = next(self.model.parameters()).device
            inputs = torch.tensor([token_ids], dtype=torch.long, device=device)
            generated = self.model.generate(inputs, max_new_tokens=self.max_new_tokens)
            text = self.tokenizer.decode(generated[0].detach().cpu().tolist())
            return ModelResponse(
                answer=text,
                hypotheses=[],
                unresolved_questions=[
                    "Neural output requires evidence verification and domain-expert review."
                ],
                model_name=self.name,
                metadata={"trained_weights_required": True, "evidence_count": len(evidence)},
            )
        except Exception as exc:
            return ModelResponse(
                answer="The neural model adapter failed before producing a result.",
                hypotheses=[],
                unresolved_questions=[f"Adapter error: {type(exc).__name__}: {exc}"],
                model_name=self.name,
                metadata={"status": "error"},
            )

    @staticmethod
    def _prompt(task: ResearchTask, evidence: List[Evidence]) -> str:
        sources = "\n".join(f"SOURCE: {item.source}\n{item.excerpt}" for item in evidence[:4])
        return (
            f"Domain: {task.domain}\nObjective: {task.objective}\n"
            f"Evidence:\n{sources}\nAnswer with uncertainty and proposed validation steps:\n"
        )
