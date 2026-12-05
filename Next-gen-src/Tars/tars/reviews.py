"""Durable human-review decisions for research runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import sqlite3
from typing import Any, Dict, List

from .contracts import new_id, utc_now


@dataclass
class ReviewDecision:
    review_id: str
    run_id: str
    reviewer: str
    decision: str
    notes: str
    created_at: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ReviewStore:
    DECISIONS = {"approve", "reject", "request_changes"}

    def __init__(self, path: str | Path = "data/tars.db") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS review_decisions (
                review_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                reviewer TEXT NOT NULL,
                decision TEXT NOT NULL,
                notes TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        self.connection.commit()

    def submit(self, run_id: str, reviewer: str, decision: str, notes: str = "") -> ReviewDecision:
        if decision not in self.DECISIONS:
            raise ValueError(f"decision must be one of: {', '.join(sorted(self.DECISIONS))}")
        if not reviewer.strip():
            raise ValueError("reviewer is required")
        review = ReviewDecision(
            review_id=new_id("review"),
            run_id=run_id,
            reviewer=reviewer.strip(),
            decision=decision,
            notes=notes.strip(),
            created_at=utc_now(),
        )
        self.connection.execute(
            """
            INSERT INTO review_decisions
            (review_id, run_id, reviewer, decision, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                review.review_id,
                review.run_id,
                review.reviewer,
                review.decision,
                review.notes,
                review.created_at,
            ),
        )
        self.connection.commit()
        return review

    def for_run(self, run_id: str) -> List[ReviewDecision]:
        rows = self.connection.execute(
            "SELECT * FROM review_decisions WHERE run_id = ? ORDER BY created_at DESC", (run_id,)
        ).fetchall()
        return [ReviewDecision(**dict(row)) for row in rows]

    def close(self) -> None:
        self.connection.close()

