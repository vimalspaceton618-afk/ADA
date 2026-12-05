"""Local, citation-preserving retrieval over small research corpora."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, Iterable, List

from .contracts import Evidence, utc_now


@dataclass
class CorpusDocument:
    source: str
    text: str
    metadata: Dict[str, Any]


def _tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-zA-Z0-9_]+", text.lower()) if len(token) > 1}


class LocalRetriever:
    def __init__(self, path: str | Path = "data/tars.db") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS corpus_documents (
                document_id TEXT PRIMARY KEY,
                source TEXT UNIQUE NOT NULL,
                text TEXT NOT NULL,
                metadata TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        self.connection.commit()

    def add_document(
        self, source: str, text: str, metadata: Dict[str, Any] | None = None
    ) -> str:
        document_id = hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]
        self.connection.execute(
            """
            INSERT OR REPLACE INTO corpus_documents
            (document_id, source, text, metadata, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (document_id, source, text, json.dumps(metadata or {}), utc_now()),
        )
        self.connection.commit()
        return document_id

    def ingest_file(self, path: str | Path) -> str:
        file_path = Path(path)
        text = file_path.read_text(encoding="utf-8", errors="replace")
        return self.add_document(
            str(file_path.resolve()),
            text,
            {"suffix": file_path.suffix.lower(), "bytes": file_path.stat().st_size},
        )

    def ingest_directory(self, path: str | Path) -> List[str]:
        root = Path(path)
        allowed = {".txt", ".md", ".py", ".json", ".csv", ".rst"}
        ids = []
        for file_path in sorted(root.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() in allowed:
                ids.append(self.ingest_file(file_path))
        return ids

    def search(self, query: str, limit: int = 6) -> List[Evidence]:
        query_terms = _tokens(query)
        if not query_terms:
            return []
        rows = self.connection.execute(
            "SELECT source, text, metadata FROM corpus_documents"
        ).fetchall()
        matches = []
        for row in rows:
            document_terms = _tokens(row["text"])
            overlap = query_terms.intersection(document_terms)
            if not overlap:
                continue
            score = len(overlap) / max(1, len(query_terms))
            matches.append((score, row, overlap))
        matches.sort(key=lambda item: item[0], reverse=True)
        results = []
        for score, row, overlap in matches[:limit]:
            excerpt = self._excerpt(row["text"], overlap)
            results.append(
                Evidence(
                    source=row["source"],
                    excerpt=excerpt,
                    score=round(score, 4),
                    metadata=json.loads(row["metadata"]),
                )
            )
        return results

    @staticmethod
    def _excerpt(text: str, terms: Iterable[str], width: int = 420) -> str:
        lowered = text.lower()
        positions = [lowered.find(term.lower()) for term in terms]
        positions = [position for position in positions if position >= 0]
        start = max(0, min(positions) - 80) if positions else 0
        excerpt = text[start : start + width].strip()
        return excerpt if len(excerpt) < len(text) else excerpt

    def close(self) -> None:
        self.connection.close()

