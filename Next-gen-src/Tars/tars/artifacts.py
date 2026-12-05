"""Content-addressed report artifacts for replayable research runs."""

from __future__ import annotations

import hashlib
from pathlib import Path

from .contracts import ResearchReport


class ArtifactStore:
    def __init__(self, workspace: str | Path = ".") -> None:
        self.workspace = Path(workspace)
        self.root = self.workspace / "artifacts"
        self.root.mkdir(parents=True, exist_ok=True)

    def write_report(self, report: ResearchReport) -> Path:
        target = self.root / f"{report.run_id}.json"
        relative = target.relative_to(self.workspace)
        if report.reproducibility_artifacts:
            report.reproducibility_artifacts[0].path = str(relative)
        if report.reproducibility_artifacts:
            report.reproducibility_artifacts[0].metadata.pop("payload_sha256", None)
        canonical_payload = report.to_json() + "\n"
        digest = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()
        if report.reproducibility_artifacts:
            report.reproducibility_artifacts[0].metadata["payload_sha256"] = digest
        target.write_text(report.to_json() + "\n", encoding="utf-8")
        return target
