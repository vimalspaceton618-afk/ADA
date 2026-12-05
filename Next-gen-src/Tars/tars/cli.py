"""Command-line interface for the TARS research kernel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .contracts import ResearchTask
from .engine import TarsEngine
from .evals.benchmark import run_benchmark
from .evals.smoke import run_neural_smoke, run_smoke
from .improvement import ImprovementArchive, GovernedImprover, run_cpu_improvement_cycle


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tars", description="TARS research intelligence kernel")
    parser.add_argument("--workspace", default=".", help="persistent TARS workspace")
    subparsers = parser.add_subparsers(dest="command", required=True)

    smoke = subparsers.add_parser("smoke", help="run the dependency-light CPU smoke test")
    smoke.add_argument("--json", action="store_true", help="print machine-readable output")

    neural_smoke = subparsers.add_parser(
        "neural-smoke", help="run the optional PyTorch sparse-transformer smoke test"
    )
    neural_smoke.add_argument("--steps", type=int, default=2)
    neural_smoke.add_argument("--json", action="store_true")

    benchmark = subparsers.add_parser("benchmark", help="run the deterministic cross-domain benchmark")
    benchmark.add_argument("--json", action="store_true")

    improve = subparsers.add_parser(
        "improve", help="propose and evaluate bounded architecture improvements on CPU"
    )
    improve.add_argument("--limit", type=int, default=5)
    improve.add_argument("--target-delta", type=float, default=0.10)
    improve.add_argument("--json", action="store_true")

    promote = subparsers.add_parser(
        "improve-promote", help="human-approve an eligible architecture proposal"
    )
    promote.add_argument("proposal_id")
    promote.add_argument("reviewer")
    promote.add_argument("--notes", default="")

    ask = subparsers.add_parser("ask", help="run a research task")
    ask.add_argument("objective", nargs="+", help="research objective")
    ask.add_argument("--domain", default="general")
    ask.add_argument("--tool", default="calculator")
    ask.add_argument("--expression", default=None)
    ask.add_argument("--arguments-json", default=None, help="JSON object passed to the selected tool")
    ask.add_argument("--risk", default="low", choices=["low", "medium", "high"])
    ask.add_argument("--json", action="store_true")

    ingest = subparsers.add_parser("ingest", help="ingest a text-like file or directory")
    ingest.add_argument("path")

    fetch = subparsers.add_parser("fetch", help="fetch and ingest an allowlisted public research source")
    fetch.add_argument("url")
    fetch.add_argument("--no-ingest", action="store_true")

    search = subparsers.add_parser("search", help="search ingested documents and memory")
    search.add_argument("query")

    metrics = subparsers.add_parser("metrics", help="show the local experiment ledger")
    metrics.add_argument("--recent", type=int, default=10)

    review = subparsers.add_parser("review", help="record a human review decision")
    review.add_argument("run_id")
    review.add_argument("reviewer")
    review.add_argument("decision", choices=["approve", "reject", "request_changes"])
    review.add_argument("--notes", default="")

    embodied = subparsers.add_parser("embodied", help="run simulation-only embodied intelligence experiments")
    embodied_subparsers = embodied.add_subparsers(dest="embodied_command", required=True)
    embodied_smoke = embodied_subparsers.add_parser("smoke", help="run the embodied CPU smoke test")
    embodied_smoke.add_argument("--json", action="store_true")
    embodied_train = embodied_subparsers.add_parser("train", help="train the embodied world-model agent")
    embodied_train.add_argument("--config", default="configs/embodied_t4.json")
    embodied_train.add_argument("--stage", choices=["state", "pixels"], default=None)
    embodied_train.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    embodied_train.add_argument("--output", default=None)
    embodied_train.add_argument("--resume", default=None)
    embodied_train.add_argument("--json", action="store_true")
    embodied_eval = embodied_subparsers.add_parser("eval", help="evaluate an embodied checkpoint in simulation")
    embodied_eval.add_argument("--checkpoint", required=True)
    embodied_eval.add_argument("--suite", choices=["heldout", "test", "ood"], default="heldout")
    embodied_eval.add_argument("--episodes", type=int, default=20)
    embodied_eval.add_argument("--output", default=None)
    embodied_eval.add_argument("--json", action="store_true")
    embodied_demo = embodied_subparsers.add_parser("demo", help="run short simulated embodied rollouts")
    embodied_demo.add_argument("--checkpoint", required=True)
    embodied_demo.add_argument("--episodes", type=int, default=3)
    embodied_demo.add_argument("--json", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "smoke":
        result = run_smoke()
        if args.json:
            print(json.dumps(result, indent=2, sort_keys=True))
        else:
            print(f"TARS smoke test: {result['status']}")
            for check in result["checks"]:
                print(f"- {check['name']}: {check['status']}")
        raise SystemExit(0 if result["status"] == "passed" else 1)
    if args.command == "neural-smoke":
        result = run_neural_smoke(args.steps)
        if args.json:
            print(json.dumps(result, indent=2, sort_keys=True))
        else:
            print(f"TARS neural smoke test: {result['status']}")
            for check in result["checks"]:
                print(f"- {check['name']}: {check['status']}")
        raise SystemExit(0 if result["status"] in {"passed", "skipped"} else 1)
    if args.command == "benchmark":
        result = run_benchmark()
        if args.json:
            print(json.dumps(result, indent=2, sort_keys=True))
        else:
            print(f"TARS benchmark: {result['status']}")
            for case in result["cases"]:
                print(f"- {case['domain']}/{case['name']}: {case['status']}")
        raise SystemExit(0 if result["status"] == "passed" else 1)
    if args.command == "improve":
        result = run_cpu_improvement_cycle(
            args.workspace, limit=args.limit, target_delta=args.target_delta
        )
        print(json.dumps(result, indent=2, sort_keys=True) if args.json else result["status"])
        raise SystemExit(0 if result["status"] in {"passed", "no_candidate_passed"} else 1)
    if args.command == "improve-promote":
        archive = ImprovementArchive(Path(args.workspace) / "data" / "tars.db")
        try:
            result = GovernedImprover(archive).promote(args.proposal_id, args.reviewer, args.notes)
            print(json.dumps(result, indent=2, sort_keys=True))
        finally:
            archive.close()
        raise SystemExit(0)
    if args.command == "embodied":
        from .embodied.evaluation import comparative_evaluation, evaluate_agent, export_evaluation, heldout_evaluation, run_embodied_smoke
        from .embodied.environment import NavigationConfig
        from .embodied.training import EmbodiedTrainingConfig, load_embodied_checkpoint, train_embodied

        if args.embodied_command == "smoke":
            result = run_embodied_smoke()
            print(json.dumps(result, indent=2, sort_keys=True) if args.json else f"TARS embodied smoke: {result['status']}")
            raise SystemExit(0 if result["status"] == "passed" else 1)
        if args.embodied_command == "train":
            values = json.loads(Path(args.config).read_text(encoding="utf-8"))
            if not isinstance(values, dict):
                raise ValueError("embodied config must be a JSON object")
            if args.stage is not None:
                values["stage"] = args.stage
            if args.device is not None:
                values["device"] = args.device
            if args.output is not None:
                values["checkpoint_path"] = args.output
            if args.resume is not None:
                values["resume_from"] = args.resume
            result = train_embodied(EmbodiedTrainingConfig(**values))
            summary = {key: value for key, value in result.items() if key not in {"agent", "world_model", "baseline"}}
            print(json.dumps(summary, indent=2, sort_keys=True) if args.json else f"TARS embodied training complete: {summary['checkpoint_path']}")
            raise SystemExit(0)
        loaded = load_embodied_checkpoint(args.checkpoint)
        navigation = NavigationConfig(**loaded["navigation_config"])
        if args.embodied_command == "demo":
            result = evaluate_agent(
                loaded["agent"], loaded["world_model"], split="test", episodes=args.episodes,
                navigation=navigation,
            ).to_dict()
            display = _compact_embodied_result(result)
            print(json.dumps(display, indent=2, sort_keys=True) if args.json else f"TARS embodied demo success: {result['success_rate']:.2%}")
            raise SystemExit(0)
        if args.suite == "heldout":
            result = heldout_evaluation(
                loaded["agent"], loaded["world_model"], loaded["baseline"],
                episodes=args.episodes, navigation=navigation,
            )
        else:
            result = comparative_evaluation(
                loaded["agent"], loaded["world_model"], loaded["baseline"],
                split=args.suite, episodes=args.episodes, navigation=navigation,
            )
        if args.output:
            result["report_path"] = export_evaluation(result, args.output, args.checkpoint)
        display = _compact_embodied_result(result)
        print(json.dumps(display, indent=2, sort_keys=True) if args.json else "TARS embodied evaluation complete")
        raise SystemExit(0)

    engine = TarsEngine(args.workspace)
    try:
        if args.command == "ingest":
            ids = engine.ingest(args.path)
            print(json.dumps({"ingested": len(ids), "document_ids": ids}, indent=2))
        elif args.command == "fetch":
            print(json.dumps(engine.fetch_public_source(args.url, ingest=not args.no_ingest), indent=2))
        elif args.command == "search":
            evidence = engine.retriever.search(args.query)
            memory = engine.memory.search(args.query)
            print(json.dumps({
                "evidence": [item.to_dict() for item in evidence],
                "memory": [item.__dict__ for item in memory],
            }, indent=2))
        elif args.command == "metrics":
            print(json.dumps({
                "summary": engine.ledger.summary(),
                "recent": engine.ledger.recent(args.recent),
            }, indent=2, sort_keys=True))
        elif args.command == "review":
            review = engine.submit_review(args.run_id, args.reviewer, args.decision, args.notes)
            print(json.dumps(review.to_dict(), indent=2, sort_keys=True))
        elif args.command == "ask":
            metadata = {}
            if args.arguments_json:
                parsed = json.loads(args.arguments_json)
                if not isinstance(parsed, dict):
                    raise ValueError("--arguments-json must be a JSON object")
                metadata["arguments"] = parsed
                metadata["tool"] = args.tool
            if args.expression:
                metadata["expression"] = args.expression
                metadata["tool"] = args.tool
            report = engine.run(
                ResearchTask(
                    objective=" ".join(args.objective),
                    domain=args.domain,
                    risk_level=args.risk,
                    metadata=metadata,
                )
            )
            print(report.to_json() if args.json else report.answer)
    finally:
        engine.close()


def _compact_embodied_result(value):
    """Keep terminal JSON readable while preserving full traces in exported reports."""

    if isinstance(value, dict):
        compact = {}
        for key, item in value.items():
            if key == "trajectories" and isinstance(item, list):
                compact["trajectory_count"] = len(item)
            else:
                compact[key] = _compact_embodied_result(item)
        return compact
    if isinstance(value, list):
        return [_compact_embodied_result(item) for item in value]
    return value
