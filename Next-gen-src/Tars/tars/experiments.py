"""Metrics ledger for reproducible research runs."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List

from .contracts import ResearchReport, utc_now


class ExperimentLedger:
    def __init__(self, path: str | Path = "data/tars.db") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS experiment_runs (
                run_id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL,
                domain TEXT NOT NULL,
                model TEXT NOT NULL,
                backend TEXT NOT NULL,
                status TEXT NOT NULL,
                verification_status TEXT NOT NULL,
                runtime_ms REAL NOT NULL,
                evidence_count INTEGER NOT NULL,
                computation_count INTEGER NOT NULL,
                metrics TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        self.connection.commit()

    def record(self, report: ResearchReport) -> None:
        verification = report.verification
        self.connection.execute(
            """
            INSERT OR REPLACE INTO experiment_runs
            (run_id, task_id, domain, model, backend, status, verification_status,
             runtime_ms, evidence_count, computation_count, metrics, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                report.run_id,
                report.task.task_id,
                report.task.domain,
                str(verification.get("model", "unknown")),
                str(verification.get("backend", "local")),
                report.review_status,
                str(verification.get("status", "unknown")),
                float(verification.get("runtime_ms", 0.0)),
                len(report.evidence),
                len(report.computations),
                json.dumps({
                    "compute_budget": report.task.compute_budget,
                    "risk_level": report.task.risk_level,
                    "tool_names": [item.tool for item in report.computations],
                }),
                report.created_at or utc_now(),
            ),
        )
        self.connection.commit()

    def recent(self, limit: int = 20) -> List[Dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT * FROM experiment_runs ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(row) for row in rows]

    def summary(self) -> Dict[str, Any]:
        row = self.connection.execute(
            """
            SELECT COUNT(*) AS runs,
                   COALESCE(AVG(runtime_ms), 0) AS average_runtime_ms,
                   COALESCE(SUM(evidence_count), 0) AS evidence_items,
                   COALESCE(SUM(computation_count), 0) AS computations
            FROM experiment_runs
            """
        ).fetchone()
        return dict(row)

    def close(self) -> None:
        self.connection.close()

