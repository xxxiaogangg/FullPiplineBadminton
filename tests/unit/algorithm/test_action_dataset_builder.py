from __future__ import annotations

import json
import pickle
import importlib.util
from pathlib import Path

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "build_action_pose_dataset.py"
_SPEC = importlib.util.spec_from_file_location("build_action_pose_dataset", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
main = _MODULE.main


def test_action_dataset_builder_localizes_and_reports(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source"
    source.mkdir()
    rows = [_row(label=0, split="train"), _row(label=1, split="val")]
    (source / "badminton_train.pkl").write_bytes(pickle.dumps([rows[0]]))
    (source / "badminton_val.pkl").write_bytes(pickle.dumps([rows[1]]))
    (source / "label_map_minor.txt").write_text("a 0\nb 1\n", encoding="utf-8")
    (source / "label_map_major.txt").write_text("A 0\n", encoding="utf-8")
    (source / "split_manifest.json").write_text("{}", encoding="utf-8")
    (source / "split_class_counts.tsv").write_text("split\tlabel\tcount\n", encoding="utf-8")
    output = tmp_path / "out"

    monkeypatch.setattr(
        "sys.argv",
        [
            "build_action_pose_dataset.py",
            "--source-dir",
            str(source),
            "--output-dir",
            str(output),
        ],
    )

    assert main() == 0
    report = json.loads((output / "pose_source_report.json").read_text(encoding="utf-8"))
    ready = json.loads((output / "ACTION_DATA_READY.json").read_text(encoding="utf-8"))

    assert ready["ready"] is True
    assert report["sources"]["existing_coco17_dataset"]["quality"]["shot_count"] == 2
    assert (output / "existing_coco17_dataset" / "badminton_train.pkl").exists()
    assert report["sources"]["rtmpose_l_coco17"]["status"] == "not_generated"


def _row(*, label: int, split: str) -> dict:
    keypoint = np.ones((1, 30, 17, 3), dtype=np.float32)
    keypoint[..., 0] = 0.5
    keypoint[..., 1] = 0.5
    keypoint[..., 2] = 0.8
    return {
        "keypoint": keypoint,
        "label": label,
        "label_minor": str(label),
        "holdout_split": split,
        "video_path": "clip",
        "total_frames": 30,
        "num_keypoints": 17,
        "pose_layout": "coco",
    }
