from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from badminton_platform.adapters.vitpose_coco17 import coco17_pose_to_action_keypoint, ensure_local_checkpoint, write_coco17_json


def test_ensure_local_checkpoint_symlinks_source(tmp_path: Path) -> None:
    source = tmp_path / "source.pth"
    source.write_bytes(b"checkpoint")
    destination = tmp_path / "models" / "vitpose.pth"

    result = ensure_local_checkpoint(source=source, destination=destination, prefer_symlink=True)

    assert result == destination
    assert destination.exists()
    assert destination.resolve() == source.resolve()


def test_coco17_pose_to_action_keypoint_normalizes_and_writes_json(tmp_path: Path) -> None:
    pose = np.zeros((2, 17, 3), dtype=np.float32)
    pose[..., 0] = 50.0
    pose[..., 1] = 25.0
    pose[..., 2] = 0.9

    keypoint = coco17_pose_to_action_keypoint(pose, width=100.0, height=50.0)
    assert keypoint.shape == (1, 2, 17, 3)
    assert np.allclose(keypoint[..., 0], 0.5)
    assert np.allclose(keypoint[..., 1], 0.5)
    assert np.allclose(keypoint[..., 2], 0.9)

    output = tmp_path / "pose.json"
    write_coco17_json(output, keypoint, source="unit")
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["schema"] == "coco17"
    assert payload["shape"] == [1, 2, 17, 3]
