from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from badminton_platform.ui.services.artifact_reader import ArtifactReader


def test_artifact_reader_handles_missing_json(tmp_path: Path) -> None:
    result = ArtifactReader(tmp_path).read_json("run_manifest.json")

    assert result.status == "missing"


def test_artifact_reader_reports_invalid_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "shots" / "shot_records.jsonl"
    path.parent.mkdir()
    path.write_text('{"ok": true}\nnot-json\n')

    result = ArtifactReader(tmp_path).read_jsonl("shots/shot_records.jsonl")

    assert result.status == "invalid"
    assert "Invalid JSONL" in (result.error or "")

