"""Small persistent memory store for research notes and completed runs."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, Iterable, List, Optional

from .contracts import ResearchReport, utc_now, new_id


@dataclass
class MemoryItem:
    memory_id: str
    content: str
    tags: List[str]
    created_at: str


class MemoryStore:
    def __init__(self, path: str | Path = "data/tars.db") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        self._initialize()

    def _initialize(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (
                memory_id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                tags TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS research_runs (
                run_id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL,
                task_json TEXT NOT NULL,
                report_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        self.connection.commit()

    def remember(self, content: str, tags: Iterable[str] = ()) -> str:
        memory_id = new_id("memory")
        self.connection.execute(
            "INSERT INTO memories(memory_id, content, tags, created_at) VALUES (?, ?, ?, ?)",
            (memory_id, content, json.dumps(list(tags)), utc_now()),
        )
        self.connection.commit()
        return memory_id

    def search(self, query: str, limit: int = 8) -> List[MemoryItem]:
        terms = [term for term in re.findall(r"[a-zA-Z0-9_]+", query.lower()) if len(term) > 1]
        rows = self.connection.execute(
            "SELECT memory_id, content, tags, created_at FROM memories ORDER BY created_at DESC"
        ).fetchall()
        scored = []
        for row in rows:
            haystack = f"{row['content']} {row['tags']}".lower()
            score = sum(haystack.count(term) for term in terms)
            if score:
                scored.append((score, row))
        scored.sort(key=lambda item: (item[0], item[1]["created_at"]), reverse=True)
        return [
            MemoryItem(
                memory_id=row["memory_id"],
                content=row["content"],
                tags=json.loads(row["tags"]),
                created_at=row["created_at"],
            )
            for _, row in scored[:limit]
        ]

    def save_report(self, report: ResearchReport) -> None:
        self.connection.execute(
            """
            INSERT OR REPLACE INTO research_runs
            (run_id, task_id, task_json, report_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                report.run_id,
                report.task.task_id,
                json.dumps(report.task.to_dict(), ensure_ascii=True),
                report.to_json(),
                report.created_at,
            ),
        )
        self.connection.commit()

    def get_report(self, run_id: str) -> Optional[Dict[str, Any]]:
        row = self.connection.execute(
            "SELECT report_json FROM research_runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        return json.loads(row["report_json"]) if row else None

    def delete_memory(self, memory_id: str) -> bool:
        cursor = self.connection.execute(
            "DELETE FROM memories WHERE memory_id = ?", (memory_id,)
        )
        self.connection.commit()
        return cursor.rowcount > 0

    def close(self) -> None:
        self.connection.close()

