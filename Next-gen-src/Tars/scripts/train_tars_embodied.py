"""Run a TARS embodied-intelligence training job on CPU or Colab T4."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tars.embodied.training import EmbodiedTrainingConfig, train_embodied


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train TARS embodied intelligence in simulation")
    parser.add_argument("--config", default="configs/embodied_t4.json")
    parser.add_argument("--stage", choices=["state", "pixels"], default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--resume", default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    values = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.stage:
        values["stage"] = args.stage
    if args.device:
        values["device"] = args.device
    if args.output:
        values["checkpoint_path"] = args.output
    if args.resume:
        values["resume_from"] = args.resume
    result = train_embodied(EmbodiedTrainingConfig(**values))
    summary = {key: value for key, value in result.items() if key not in {"agent", "world_model", "baseline"}}
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
