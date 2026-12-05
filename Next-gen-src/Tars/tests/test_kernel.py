import tempfile
import unittest
from pathlib import Path
import hashlib
import importlib.util

from tars.contracts import ResearchTask
from tars.engine import TarsEngine
from tars.improvement import (
    ArchitectureProfile,
    GovernedImprover,
    ImprovementArchive,
    load_promoted_profile,
    run_cpu_improvement_cycle,
)
from tars.tools import ToolRegistry


class TarsKernelTests(unittest.TestCase):
    def test_research_run_persists_and_verifies(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "physics.md"
            source.write_text(
                "A stable finite difference scheme records its stability condition.\n",
                encoding="utf-8",
            )
            engine = TarsEngine(root)
            try:
                engine.ingest(source)
                report = engine.run(
                    ResearchTask(
                        objective="Explain a stable finite difference scheme",
                        domain="physics",
                        metadata={"expression": "3 * 4"},
                    )
                )
                self.assertEqual(report.computations[0].output, 12)
                self.assertTrue(report.evidence)
                self.assertIsNotNone(engine.memory.get_report(report.run_id))
            finally:
                engine.close()

    def test_quantum_bell_state_is_normalized(self):
        result = ToolRegistry.default().run(
            "quantum_simulator",
            {
                "qubits": 2,
                "gates": [
                    {"name": "h", "target": 0},
                    {"name": "cnot", "control": 0, "target": 1},
                ],
            },
        )
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.output["normalization"], 1.0)
        self.assertEqual(set(result.output["probabilities"]), {"00", "11"})

    def test_unstable_heat_step_is_rejected(self):
        result = ToolRegistry.default().run(
            "heat_equation",
            {"points": 9, "steps": 1, "alpha": 1.0, "dx": 0.1, "dt": 0.01},
        )
        self.assertEqual(result.status, "error")
        self.assertIn("unstable", result.error)

    def test_linear_system_has_small_residual(self):
        result = ToolRegistry.default().run(
            "linear_system",
            {"matrix": [[3, 2], [1, 2]], "vector": [8, 4]},
        )
        self.assertEqual(result.status, "ok")
        self.assertLess(result.output["residual_norm"], 1e-9)
        self.assertEqual(result.output["solution"], [2.0, 1.0])

    def test_biological_graph_validates_edges(self):
        result = ToolRegistry.default().run(
            "biological_graph",
            {"nodes": ["A", "B", "C"], "edges": [["A", "B"], ["A", "C"]]},
        )
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.output["top_nodes"][0]["node"], "A")

    def test_material_ranker_is_explicit_and_deterministic(self):
        result = ToolRegistry.default().run(
            "material_ranker",
            {
                "weights": {"stability": 2, "conductivity": 1},
                "candidates": [
                    {"name": "A", "stability": 1, "conductivity": 4},
                    {"name": "B", "stability": 2, "conductivity": 3},
                ],
            },
        )
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.output["ranked"][0]["name"], "B")

    def test_hypothesis_evolution_prefers_generalizing_candidate(self):
        result = ToolRegistry.default().run(
            "hypothesis_evolution",
            {
                "evidence_text": "quadratic model fits held out observations",
                "candidates": [
                    {"statement": "quadratic model", "rmse": 0.0, "holdout_rmse": 0.0, "complexity": 2},
                    {"statement": "linear model", "rmse": 0.5, "holdout_rmse": 4.0, "complexity": 1},
                ],
            },
        )
        self.assertEqual(result.status, "ok")
        best = result.output["ranked_hypotheses"][0]
        self.assertEqual(best["statement"], "quadratic model")
        self.assertTrue(best["recommended_tests"])
        self.assertTrue(result.output["human_validation_required"])

    def test_active_learning_skips_validated_and_selects_informative_candidate(self):
        result = ToolRegistry.default().run(
            "active_learning",
            {
                "budget": 2,
                "candidates": [
                    {"id": "known", "predicted_value": 1, "uncertainty": 1, "validated": True},
                    {"id": "new", "predicted_value": 0.7, "uncertainty": 0.8, "novelty": 0.9, "features": [1, 0]},
                    {"id": "safe", "predicted_value": 0.3, "uncertainty": 0.2, "novelty": 0.1, "features": [0, 1]},
                ],
            },
        )
        self.assertEqual(result.status, "ok", result.error)
        selected = result.output["selected"]
        self.assertEqual(selected[0]["candidate_id"], "new")
        self.assertNotIn("known", [item["candidate_id"] for item in selected])
        self.assertTrue(result.output["human_validation_required"])

    def test_counterexample_search_falsifies_claims_and_enforces_grid_budget(self):
        registry = ToolRegistry.default()
        result = registry.run(
            "counterexample_search",
            {
                "left": "x * x",
                "right": "x",
                "variables": {"x": [0, 1, 2]},
            },
        )
        self.assertEqual(result.status, "ok")
        self.assertTrue(result.output["falsified"])
        self.assertEqual(result.output["counterexample"]["variables"]["x"], 2.0)

        limited = registry.run(
            "counterexample_search",
            {
                "left": "x + y",
                "right": "x * y",
                "variables": {"x": [0, 1, 2], "y": [0, 1, 2]},
                "max_points": 2,
            },
        )
        self.assertEqual(limited.status, "error")
        self.assertIn("max_points", limited.error)

    def test_unregistered_tools_are_denied(self):
        result = ToolRegistry.default().run("shell", {"command": "whoami"})
        self.assertEqual(result.status, "denied")

    def test_web_fetch_allowlist_rejects_unapproved_hosts(self):
        from tars.web import PublicWebFetcher

        with self.assertRaises(ValueError):
            PublicWebFetcher().fetch("https://example.com/research")

    def test_web_html_extractor_removes_script_content(self):
        from tars.web import PublicWebFetcher

        text = PublicWebFetcher._to_text(
            "<html><script>secret()</script><body>Paper title</body></html>", "text/html"
        )
        self.assertEqual(text, "Paper title")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
    def test_sparse_neural_model_forward_and_generation(self):
        import torch

        from tars.neural import ByteTokenizer, tiny_model

        model = tiny_model()
        tokens = ByteTokenizer().encode("TARS")
        batch = torch.tensor([tokens], dtype=torch.long)
        output = model(batch, labels=batch)
        self.assertEqual(tuple(output["logits"].shape[:2]), tuple(batch.shape))
        self.assertTrue(torch.isfinite(output["loss"]))
        self.assertEqual(model.generate(batch[:, :2], max_new_tokens=2).shape[1], 4)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
    def test_corpus_training_validates_and_resumes_from_checkpoint(self):
        from tars.neural import tiny_model
        from tars.training import TrainingConfig, train_corpus

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.pt"
            config = TrainingConfig(
                steps=2,
                sequence_length=32,
                batch_size=2,
                gradient_accumulation_steps=2,
                validation_fraction=0.2,
                eval_interval=1,
                eval_steps=1,
                device="cpu",
                amp=False,
                checkpoint_path=str(checkpoint),
                checkpoint_interval=1,
            )
            corpus = "TARS verifies evidence and trains a scientific language model. " * 40
            first = train_corpus(corpus, model=tiny_model(), config=config)
            self.assertEqual(first["start_step"], 0)
            self.assertEqual(len(first["history"]), 2)
            self.assertTrue(checkpoint.exists())
            self.assertGreater(first["final_validation_loss"], 0.0)

            resumed = train_corpus(
                corpus,
                model=tiny_model(),
                config=TrainingConfig(
                    steps=1,
                    sequence_length=32,
                    batch_size=2,
                    validation_fraction=0.2,
                    eval_steps=1,
                    device="cpu",
                    amp=False,
                    resume_from=str(checkpoint),
                    checkpoint_path=str(checkpoint),
                ),
            )
            self.assertEqual(resumed["start_step"], 2)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
    def test_training_sampler_uses_contiguous_vectorized_windows(self):
        import torch

        from tars.training import _sample_batch

        data = torch.arange(12, dtype=torch.long)
        windows = data.unfold(0, 4, 1)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(3)
        batch = _sample_batch(windows, 4, generator, "cpu", torch)
        self.assertEqual(tuple(batch.shape), (4, 4))
        self.assertTrue(torch.all(batch[:, 1:] == batch[:, :-1] + 1))

    def test_equation_search_finds_quadratic_candidate(self):
        result = ToolRegistry.default().run(
            "equation_search",
            {
                "x_values": [-2, -1, 0, 1, 2],
                "y_values": [4, 1, 0, 1, 4],
                "basis": ["1", "x", "x2"],
                "max_terms": 2,
                "limit": 3,
            },
        )
        self.assertEqual(result.status, "ok")
        best = result.output["candidates"][0]
        self.assertLess(best["rmse"], 1e-6)
        self.assertIn("x2", best["basis"])

    def test_equation_search_reports_holdout_error(self):
        result = ToolRegistry.default().run(
            "equation_search",
            {
                "x_values": [-2, -1, 0, 1, 2, 3],
                "y_values": [4, 1, 0, 1, 4, 9],
                "basis": ["1", "x", "x2"],
                "max_terms": 2,
                "validation_split": 0.33,
            },
        )
        self.assertEqual(result.status, "ok")
        self.assertIn("holdout_rmse", result.output["candidates"][0]["metadata"])

    def test_report_has_research_graph(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = TarsEngine(directory)
            try:
                report = engine.run(
                    ResearchTask(
                        objective="Map a small research task",
                        domain="math",
                        metadata={"expression": "1 + 1"},
                    )
                )
                graph = engine.graph.get_graph(report.run_id)
                self.assertEqual(report.graph_id, report.run_id)
                self.assertGreaterEqual(len(graph["nodes"]), 4)
                self.assertTrue(graph["edges"])
                artifact = report.reproducibility_artifacts[0]
                artifact_path = Path(directory) / artifact.path
                self.assertTrue(artifact_path.exists())
                saved = dict(report.to_dict())
                saved["reproducibility_artifacts"][0]["metadata"].pop("payload_sha256", None)
                canonical = __import__("json").dumps(
                    saved, indent=2, ensure_ascii=True, sort_keys=True
                ) + "\n"
                self.assertEqual(
                    artifact.metadata["payload_sha256"],
                    hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
                )
            finally:
                engine.close()

    def test_task_can_run_multiple_computations(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = TarsEngine(directory)
            try:
                report = engine.run(
                    ResearchTask(
                        objective="Check a linked math and physics workflow",
                        domain="physics",
                        metadata={
                            "computations": [
                                {"tool": "linear_system", "arguments": {"matrix": [[2]], "vector": [6]}},
                                {"tool": "dimensional_check", "arguments": {"left": {"m": 1}, "right": {"m": 1}}},
                            ]
                        },
                    )
                )
                self.assertEqual(len(report.computations), 2)
                self.assertTrue(all(item.status == "ok" for item in report.computations))
            finally:
                engine.close()

    def test_elevated_run_accepts_durable_human_review(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = TarsEngine(directory)
            try:
                report = engine.run(
                    ResearchTask(
                        objective="Review a higher-risk research plan",
                        domain="biology",
                        risk_level="high",
                    )
                )
                self.assertEqual(report.review_status, "human_review_required")
                decision = engine.submit_review(
                    report.run_id, "qualified-reviewer", "request_changes", "Add an independent baseline."
                )
                self.assertEqual(decision.decision, "request_changes")
                self.assertEqual(len(engine.reviews.for_run(report.run_id)), 1)
            finally:
                engine.close()

    def test_architecture_profile_is_recorded_and_limits_computation_batches(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = ArchitectureProfile(
                retrieval_limit=2,
                critic_passes=2,
                planner_branching=2,
                max_computations=1,
            )
            engine = TarsEngine(directory, architecture=profile)
            try:
                report = engine.run(
                    ResearchTask(
                        objective="Record architecture profile",
                        domain="math",
                        metadata={
                            "computations": [
                                {"tool": "calculator", "arguments": {"expression": "1 + 1"}},
                                {"tool": "calculator", "arguments": {"expression": "2 + 2"}},
                            ]
                        },
                    )
                )
                self.assertEqual(report.verification["architecture"], profile.to_dict())
                self.assertIn("2 bounded plan branch", report.plan[2]["description"])
                self.assertEqual(report.computations[0].status, "error")
            finally:
                engine.close()

    def test_governed_improvement_requires_human_promotion(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "data" / "tars.db"
            archive = ImprovementArchive(database)
            try:
                improver = GovernedImprover(archive)
                proposal = improver.propose(limit=1)[0]

                def evaluator(profile):
                    coverage = 1.0 if profile.retrieval_limit >= 8 else 0.75
                    return {
                        "quality": 1.0,
                        "verification_rate": 1.0,
                        "coverage": coverage,
                        "holdout_score": 1.0,
                        "safety_pass_rate": 1.0,
                        "cost_efficiency": 1.0,
                    }

                evaluation = improver.evaluate(proposal, evaluator)
                self.assertEqual(evaluation.status, "eligible_pending_review")
                with self.assertRaises(ValueError):
                    improver.promote(proposal.proposal_id, "")
                promoted = improver.promote(proposal.proposal_id, "researcher", "held-out review")
                self.assertEqual(promoted["status"], "promoted")
                self.assertEqual(archive.promoted()["candidate"], proposal.candidate.to_dict())
            finally:
                archive.close()
            self.assertEqual(load_promoted_profile(database), proposal.candidate)
            engine = TarsEngine(directory)
            try:
                self.assertEqual(engine.architecture, proposal.candidate)
            finally:
                engine.close()

            next_archive = ImprovementArchive(":memory:")
            try:
                next_proposal = GovernedImprover(next_archive).propose(
                    parent=proposal.candidate,
                    parent_id=proposal.proposal_id,
                    limit=1,
                )[0]
                self.assertEqual(next_proposal.parent_id, proposal.proposal_id)
                self.assertEqual(next_proposal.candidate.retrieval_limit, 14)
            finally:
                next_archive.close()

    def test_cpu_improvement_cycle_produces_a_reviewable_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            result = run_cpu_improvement_cycle(directory, limit=1)
            self.assertEqual(result["status"], "passed")
            self.assertTrue(result["human_promotion_required"])
            self.assertEqual(result["evaluations"][0]["status"], "eligible_pending_review")


if __name__ == "__main__":
    unittest.main()
