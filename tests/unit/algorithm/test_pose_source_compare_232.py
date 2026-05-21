from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "build_pose_source_compare_232.py"
_SPEC = importlib.util.spec_from_file_location("build_pose_source_compare_232", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


def test_build_pairs_uses_video_path_and_computes_deltas() -> None:
    existing = _row(video_path="shot/a", label=4, split="train", score=0.6, wrist_score=0.5, offset=0.0)
    vitpose = _row(video_path="shot/a", label=4, split="train", score=0.7, wrist_score=0.8, offset=0.1)

    pairs = _MODULE.build_pairs(
        existing_rows=[existing],
        vitpose_rows=[vitpose],
        label_map={4: "net"},
        preview_frames=4,
        score_threshold=0.05,
    )

    assert len(pairs) == 1
    pair = pairs[0]
    assert pair["video_path"] == "shot/a"
    assert pair["label"] == 4
    assert pair["label_map_name"] == "net"
    assert pair["existing"]["keypoint_shape"] == [1, 4, 17, 3]
    assert pair["vitpose"]["metrics"]["wrist_score"] > pair["existing"]["metrics"]["wrist_score"]
    assert pair["delta"]["wrist_score"] > 0


def test_index_rows_rejects_duplicate_video_path() -> None:
    rows = [_row(video_path="dup", label=0, split="train"), _row(video_path="dup", label=0, split="val")]

    try:
        _MODULE.index_rows(rows)
    except ValueError as exc:
        assert "duplicate video_path" in str(exc)
    else:  # pragma: no cover - explicit failure path.
        raise AssertionError("duplicate video_path was accepted")


def _row(
    *,
    video_path: str,
    label: int,
    split: str,
    score: float = 0.8,
    wrist_score: float = 0.8,
    offset: float = 0.0,
) -> dict:
    keypoint = np.zeros((1, 4, 17, 3), dtype=np.float32)
    for frame in range(4):
        keypoint[0, frame, :, 0] = np.linspace(0.2, 0.8, 17) + offset + frame * 0.01
        keypoint[0, frame, :, 1] = np.linspace(0.3, 0.9, 17) + offset
        keypoint[0, frame, :, 2] = score
    keypoint[..., [9, 10], 2] = wrist_score
    return {
        "keypoint": keypoint,
        "label": label,
        "label_minor": str(label),
        "holdout_split": split,
        "video_path": video_path,
        "total_frames": 4,
        "num_keypoints": 17,
        "pose_layout": "coco17",
    }
