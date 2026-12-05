"""Run a real TARS corpus-training job on a Colab T4 or another CUDA GPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tars.neural import NeuralConfig, TarsSparseTransformer
from tars.training import TrainingConfig, load_text_corpus, train_corpus


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train TARS from scratch on a text corpus")
    parser.add_argument("--data", required=True, help="text file or directory of text files")
    parser.add_argument("--config", default="configs/t4.json")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    parser.add_argument("--output", default=None, help="checkpoint path override")
    parser.add_argument("--resume", default=None, help="resume from a TARS training checkpoint")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config_path = Path(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    model = TarsSparseTransformer(NeuralConfig(**config.get("model", {})))
    training_values = dict(config.get("training", {}))
    if args.steps is not None:
        training_values["steps"] = args.steps
    if args.device is not None:
        training_values["device"] = args.device
    if args.output is not None:
        training_values["checkpoint_path"] = args.output
    if args.resume is not None:
        training_values["resume_from"] = args.resume
    training = TrainingConfig(**training_values)
    result = train_corpus(load_text_corpus(args.data), model=model, config=training)
    summary = {key: value for key, value in result.items() if key != "model" and key != "history"}
    summary["last_record"] = result["history"][-1]
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
