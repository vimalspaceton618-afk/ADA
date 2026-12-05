"""Persistent experiment graph connecting every research artifact."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List

from .contracts import ResearchReport, new_id, utc_now


@dataclass
class GraphNode:
    node_id: str
    run_id: str
    kind: str
    label: str
    payload: Dict[str, Any]


class ResearchGraphStore:
    def __init__(self, path: str | Path = "data/tars.db") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS graph_nodes (
                node_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                label TEXT NOT NULL,
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS graph_edges (
                edge_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                source_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                relation TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_graph_nodes_run ON graph_nodes(run_id);
            CREATE INDEX IF NOT EXISTS idx_graph_edges_run ON graph_edges(run_id);
            """
        )
        self.connection.commit()

    def add_node(self, run_id: str, kind: str, label: str, payload: Dict[str, Any]) -> str:
        node_id = new_id("node")
        self.connection.execute(
            """
            INSERT INTO graph_nodes(node_id, run_id, kind, label, payload, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (node_id, run_id, kind, label, json.dumps(payload, ensure_ascii=True), utc_now()),
        )
        return node_id

    def add_edge(self, run_id: str, source_id: str, target_id: str, relation: str) -> str:
        edge_id = new_id("edge")
        self.connection.execute(
            """
            INSERT INTO graph_edges(edge_id, run_id, source_id, target_id, relation, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (edge_id, run_id, source_id, target_id, relation, utc_now()),
        )
        return edge_id

    def create_report_graph(self, report: ResearchReport) -> str:
        run_id = report.run_id
        root = self.add_node(run_id, "task", report.task.objective, report.task.to_dict())
        report_node = self.add_node(
            run_id,
            "report",
            "research_report",
            {"review_status": report.review_status, "answer": report.answer},
        )
        self.add_edge(run_id, root, report_node, "produces")
        for item in report.evidence:
            node = self.add_node(run_id, "evidence", item.source, item.to_dict())
            self.add_edge(run_id, node, root, "informs")
        for item in report.hypotheses:
            node = self.add_node(run_id, "hypothesis", item.statement, item.to_dict())
            self.add_edge(run_id, root, node, "proposes")
        for item in report.computations:
            node = self.add_node(run_id, "computation", item.name, item.to_dict())
            self.add_edge(run_id, root, node, "tests")
        for item in report.reproducibility_artifacts:
            node = self.add_node(run_id, "artifact", item.name, item.to_dict())
            self.add_edge(run_id, report_node, node, "materializes")
        verification = self.add_node(run_id, "verification", "verification", report.verification)
        self.add_edge(run_id, report_node, verification, "checked_by")
        self.connection.commit()
        return run_id

    def get_graph(self, run_id: str) -> Dict[str, Any]:
        nodes = self.connection.execute(
            "SELECT node_id, run_id, kind, label, payload FROM graph_nodes WHERE run_id = ?",
            (run_id,),
        ).fetchall()
        edges = self.connection.execute(
            "SELECT edge_id, source_id, target_id, relation FROM graph_edges WHERE run_id = ?",
            (run_id,),
        ).fetchall()
        return {
            "run_id": run_id,
            "nodes": [
                {
                    "node_id": row["node_id"],
                    "run_id": row["run_id"],
                    "kind": row["kind"],
                    "label": row["label"],
                    "payload": json.loads(row["payload"]),
                }
                for row in nodes
            ],
            "edges": [dict(row) for row in edges],
        }

    def close(self) -> None:
        self.connection.close()
