from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ArtifactReadResult:
    path: Path
    exists: bool
    data: Any = None
    error: str | None = None

    @property
    def status(self) -> str:
        if self.exists and self.error is None:
            return "ok"
        if not self.exists:
            return "missing"
        return "invalid"


class ArtifactReader:
    def __init__(self, run_dir: Path):
        self.run_dir = run_dir

    def read_json(self, relative_path: str) -> ArtifactReadResult:
        path = self.run_dir / relative_path
        if not path.exists():
            return ArtifactReadResult(path=path, exists=False)
        try:
            return ArtifactReadResult(path=path, exists=True, data=json.loads(path.read_text()))
        except json.JSONDecodeError as exc:
            return ArtifactReadResult(path=path, exists=True, error=f"Invalid JSON: {exc}")
        except OSError as exc:
            return ArtifactReadResult(path=path, exists=True, error=str(exc))

    def read_jsonl(self, relative_path: str) -> ArtifactReadResult:
        path = self.run_dir / relative_path
        if not path.exists():
            return ArtifactReadResult(path=path, exists=False)

        rows: list[dict[str, Any]] = []
        try:
            for line_no, line in enumerate(path.read_text().splitlines(), start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                if isinstance(row, dict):
                    rows.append(row)
                else:
                    return ArtifactReadResult(
                        path=path,
                        exists=True,
                        error=f"Line {line_no} is not a JSON object",
                    )
        except json.JSONDecodeError as exc:
            return ArtifactReadResult(path=path, exists=True, error=f"Invalid JSONL: {exc}")
        except OSError as exc:
            return ArtifactReadResult(path=path, exists=True, error=str(exc))
        return ArtifactReadResult(path=path, exists=True, data=rows)

