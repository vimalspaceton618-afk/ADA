"""Syntax and real ADA-Datasets v0.4 release integration tests for TARS-131B."""
from __future__ import annotations

import ast
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import types
import unittest


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "Next-gen-src/Tars/notebooks/TARS_131B_End_to_End.ipynb"


def notebook_cells():
    book = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    if book["nbformat"] != 4:
        raise ValueError("Unsupported TARS notebook version")
    return [(i, "".join(cell["source"])) for i, cell in enumerate(book["cells"])
            if cell["cell_type"] == "code"]


class NotebookSyntaxTests(unittest.TestCase):
    def test_each_code_cell_parses_and_compiles(self):
        cells = notebook_cells()
        self.assertGreaterEqual(len(cells), 10)
        for i, source in cells:
            with self.subTest(cell=i):
                tree = ast.parse(source, filename=f"TARS_131B_End_to_End.ipynb:cell_{i}")
                self.assertIsNotNone(
                    compile(tree, filename=f"cell_{i}", mode="exec")
                )

    def test_release_integration_replaces_unsafe_duplicate_pipeline(self):
        source = "\n".join(text for _, text in notebook_cells())
        self.assertIn("from ada_datasets.training import TrainingRelease", source)
        self.assertIn("from ada_datasets.release_governance import assert_release_active", source)
        self.assertIn("checked_parquet", source)
        self.assertIn("release.check_active()", source)
        self.assertIn("release.tokenizer_sha256", source)
        self.assertIn("TARS_ADA_RELEASE_SHA256", source)
        self.assertIn("_text_document", source)  # Pinned Megatron version may use suffix or direct prefix
        self.assertNotIn("def stable_split(", source)
        self.assertNotIn("def train_tokenizer(", source)
        self.assertNotIn("load_dataset(SOURCE_DATASET", source)

    def test_compile_tars_and_pinned_curator_sources(self):
        # Syntax compile each Python source file line-by-line without import side effects.
        trees = [ROOT / "Next-gen-src/Tars/tars"]
        curator = os.environ.get("ADA_DATASETS_CHECKOUT")
        if curator:
            trees.append(Path(curator) / "src/ada_datasets")
        total = 0
        for tree in trees:
            self.assertTrue(tree.is_dir(), str(tree))
            for source in sorted(tree.rglob("*.py")):
                with self.subTest(source=str(source)):
                    text = source.read_text(encoding="utf-8")
                    compile(ast.parse(text, filename=str(source)), filename=str(source), mode="exec")
                    total += 1
        self.assertGreaterEqual(total, 15)

    def test_scaled_reference_parameter_formula(self):
        from dataclasses import asdict, dataclass
        from pathlib import Path

        cells = dict(notebook_cells())
        with tempfile.TemporaryDirectory() as folder:
            g = {"dataclass": dataclass, "asdict": asdict, "WORK": Path(folder),
                 "json": json}
            exec(compile(ast.parse(cells[3]), "TARS_reference_model", "exec"), g)
            self.assertEqual(g["COUNTS"]["total"], 131_687_321_600)
            self.assertGreater(g["COUNTS"]["active_per_token_estimate"], 0)


@unittest.skipUnless(
    importlib.util.find_spec("ada_datasets") is not None
    and importlib.util.find_spec("pyarrow") is not None,
    "ADA-Datasets [release] and PyArrow required for real integration fixture"
)
class ADAReleaseIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.fixture = root / "fixture"
        self.output = root / "release"
        self.work = root / "work"
        self.status = root / "status.json"
        self.tars_work = root / "tars_private"
        self.tars_work.mkdir()

        checkout = os.environ.get("ADA_DATASETS_CHECKOUT")
        if checkout:
            fixture_script = Path(checkout) / "examples/make_release_fixture.py"
        else:
            self.skipTest("Provide ADA_DATASETS_CHECKOUT to run ADA producer fixture")
        if not fixture_script.is_file():
            self.skipTest("Pinned ADA-Datasets fixture generator is unavailable")

        self._run([sys.executable, str(fixture_script), "--output-dir", str(self.fixture)])
        self._curate("governance", "--status", str(self.status), "init")
        self._curate(
            "release", "--recipe", str(self.fixture / "recipe.json"),
            "--work-dir", str(self.work), "--output", str(self.output),
            "--workers", "1", "--status", str(self.status),
        )
        self.manifest_sha = sha256((self.output / "manifest.json").read_bytes()).hexdigest()
        self._curate(
            "verify", "--output", str(self.output),
            "--expected-manifest-sha256", self.manifest_sha,
        )

    def _run(self, command):
        proc = subprocess.run(command, capture_output=True, text=True, timeout=180)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def _curate(self, *args):
        self._run([sys.executable, "-m", "ada_datasets.cli", *args])

    def _bridge(self, *, manifest_sha=None, dir_override=None):
        from dataclasses import asdict, dataclass

        cells = dict(notebook_cells())
        old = {
            name: os.environ.get(name)
            for name in ("TARS_ADA_RELEASE_DIR", "TARS_ADA_STATUS_PATH", "TARS_ADA_RELEASE_SHA256")
        }
        os.environ.update({
            "TARS_ADA_RELEASE_DIR": str(dir_override or self.output),
            "TARS_ADA_STATUS_PATH": str(self.status),
            "TARS_ADA_RELEASE_SHA256": manifest_sha or self.manifest_sha,
        })
        self.addCleanup(self._restore_env, old)
        # Cell 7 only defines release/curation/export functions when default execution is disabled.
        from pathlib import Path
        import hashlib
        import re
        import shutil
        import subprocess
        import tempfile

        g = {"WORK": self.tars_work, "RUN_DATA_PIPELINE": False,
             "SCALE": types.SimpleNamespace(vocab_size=32768),
             "Path": Path, "os": os, "sys": sys, "json": json,
             "hashlib": hashlib, "re": re, "shutil": shutil,
             "subprocess": subprocess, "tempfile": tempfile}
        exec(compile(ast.parse(cells[7]), "TARS_ada_release_adapter", "exec"), g)
        return g

    @staticmethod
    def _restore_env(before):
        for k, v in before.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_real_ada_v04_release_export_and_no_resplitting(self):
        g = self._bridge()
        with self.assertRaisesRegex(ValueError, "Release vocab"):
            with g["checked_release"]():
                pass  # Refuse small fixture vocabulary for 131B pretraining.

        manifest = g["export_ada_documents"](strict_vocab=False)
        self.assertEqual(manifest["release_manifest_sha256"], self.manifest_sha)
        self.assertEqual(
            set(manifest["split_counts"]), {"train", "validation", "test"}
        )
        for release_split, export_split in g["SOURCE_TO_MEGATRON_SPLITS"].items():
            lines = (g["DATA_DIR"] / (export_split + ".jsonl")).read_text(
                encoding="utf-8"
            ).splitlines()
            self.assertEqual(len(lines), manifest["split_counts"][release_split])
            self.assertTrue(all("text" in json.loads(line) for line in lines))
        # Exercise the real release-tokenizer conversion on the same fixture.
        tokenizer_cell = dict(notebook_cells())[9]
        g["TOKENIZER_DIR"] = self.tars_work / "tokenizer"
        exec(compile(ast.parse(tokenizer_cell), "TARS_tokenizer_adapter", "exec"), g)
        from tokenizers import Tokenizer
        from transformers import AutoTokenizer
        token_report = g["prepare_megatron_tokenizer"](strict_vocab=False)
        self.assertTrue(token_report["mapping_equal"])
        original = Tokenizer.from_file(str(self.output / "tokenizer.json"))
        converted = AutoTokenizer.from_pretrained(str(g["TOKENIZER_DIR"]), use_fast=True)
        self.assertEqual(converted.get_vocab(), original.get_vocab())
        with self.assertRaises(FileExistsError):
            g["export_ada_documents"](strict_vocab=False)

    def test_release_sha_tampering_fails_closed(self):
        g = self._bridge(manifest_sha="0" * 64)
        with self.assertRaises(ValueError):
            g["export_ada_documents"](strict_vocab=False)
        self.assertFalse(g["DATA_DIR"].exists())


if __name__ == "__main__":
    unittest.main()
