from __future__ import annotations

import importlib.util
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "cache_action_frames.py"
_SPEC = importlib.util.spec_from_file_location("cache_action_frames", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)
main = _MODULE.main


def test_cache_action_frames_writes_ready_manifest_and_log(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source"
    train_rows = [
        _make_shot(source, "训练片段一", label=1, frame_count=2),
        _make_shot(source, "train_two", label=2, frame_count=3),
    ]
    val_rows = [_make_shot(source, "val_one", label=3, frame_count=1)]
    train_pkl = source / "badminton_train.pkl"
    val_pkl = source / "badminton_val.pkl"
    train_pkl.write_bytes(pickle.dumps(train_rows))
    val_pkl.write_bytes(pickle.dumps(val_rows))
    ready_path = source / "ACTION_DATA_READY.json"
    ready_path.write_text(
        json.dumps({"ready": True, "train_pkl": str(train_pkl), "val_pkl": str(val_pkl)}),
        encoding="utf-8",
    )
    output = tmp_path / "cache"

    fake_cv2 = _FakeCv2()
    monkeypatch.setattr(_MODULE, "_cv2", lambda: fake_cv2)
    monkeypatch.setattr(
        "sys.argv",
        [
            "cache_action_frames.py",
            "--source-ready",
            str(ready_path),
            "--output-dir",
            str(output),
            "--size",
            "64x36",
            "--jobs",
            "1",
            "--quality",
            "85",
        ],
    )

    assert main() == 0

    ready = json.loads((output / "ACTION_FRAME_CACHE_READY.json").read_text(encoding="utf-8"))
    manifest_rows = _read_jsonl(output / "frame_cache_manifest.jsonl")
    log_text = (output / "run.log").read_text(encoding="utf-8")

    assert ready["ready"] is True
    assert ready["schema"] == "action_frame_cache_manifest_v1"
    assert ready["cache_size"] == [64, 36]
    assert ready["shot_count"] == 3
    assert len(manifest_rows) == 3
    first = manifest_rows[0]
    assert set(first) >= {
        "source_video_path",
        "cache_shot_dir",
        "source_frame_count",
        "cached_frame_count",
        "source_size",
        "cache_size",
        "total_source_bytes",
        "total_cached_bytes",
    }
    assert first["cache_size"] == [64, 36]
    assert Path(first["cache_shot_dir"]).parent.parent == output
    assert "训练片段一" not in str(Path(first["cache_shot_dir"]).name)
    assert '"phase": "START"' in log_text
    assert '"phase": "DATASET_SCAN"' in log_text
    assert '"phase": "MANIFEST_READY"' in log_text
    assert '"phase": "CACHE_START"' in log_text
    assert '"phase": "CACHE_PROGRESS"' in log_text
    assert '"phase": "CACHE_END"' in log_text
    assert '"phase": "ARTIFACTS_WRITTEN"' in log_text
    assert '"phase": "DONE"' in log_text


def test_cache_action_frames_limit_shots(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source"
    train_rows = [_make_shot(source, f"train_{index}", label=index, frame_count=1) for index in range(3)]
    train_pkl = source / "badminton_train.pkl"
    train_pkl.write_bytes(pickle.dumps(train_rows))
    output = tmp_path / "cache"

    monkeypatch.setattr(_MODULE, "_cv2", lambda: _FakeCv2())
    monkeypatch.setattr(
        "sys.argv",
        [
            "cache_action_frames.py",
            "--train-pkl",
            str(train_pkl),
            "--output-dir",
            str(output),
            "--limit-shots",
            "1",
        ],
    )

    assert main() == 0

    ready = json.loads((output / "ACTION_FRAME_CACHE_READY.json").read_text(encoding="utf-8"))
    manifest_rows = _read_jsonl(output / "frame_cache_manifest.jsonl")
    assert ready["shot_count"] == 1
    assert ready["limit_shots"] == 1
    assert len(manifest_rows) == 1
    assert manifest_rows[0]["source_video_path"].endswith("train_0")


def test_cache_action_frames_limit_shots_keeps_validation_representation(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source"
    train_rows = [_make_shot(source, f"train_{index}", label=index, frame_count=1) for index in range(8)]
    val_rows = [_make_shot(source, f"val_{index}", label=index, frame_count=1) for index in range(2)]
    train_pkl = source / "badminton_train.pkl"
    val_pkl = source / "badminton_val.pkl"
    train_pkl.write_bytes(pickle.dumps(train_rows))
    val_pkl.write_bytes(pickle.dumps(val_rows))
    ready_path = source / "ACTION_DATA_READY.json"
    ready_path.write_text(json.dumps({"ready": True, "train_pkl": str(train_pkl), "val_pkl": str(val_pkl)}), encoding="utf-8")
    output = tmp_path / "cache"

    monkeypatch.setattr(_MODULE, "_cv2", lambda: _FakeCv2())
    monkeypatch.setattr(
        "sys.argv",
        [
            "cache_action_frames.py",
            "--source-ready",
            str(ready_path),
            "--output-dir",
            str(output),
            "--limit-shots",
            "5",
        ],
    )

    assert main() == 0

    manifest_rows = _read_jsonl(output / "frame_cache_manifest.jsonl")
    paths = [row["source_video_path"] for row in manifest_rows]
    assert len(paths) == 5
    assert any(path.endswith("val_0") for path in paths)


def test_cache_action_frames_hit_window_only_writes_selected_frames(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source"
    train_rows = [_make_shot(source, "train_hit", label=1, frame_count=5, hit_index=2)]
    train_pkl = source / "badminton_train.pkl"
    train_pkl.write_bytes(pickle.dumps(train_rows))
    output = tmp_path / "cache"

    monkeypatch.setattr(_MODULE, "_cv2", lambda: _FakeCv2())
    monkeypatch.setattr(
        "sys.argv",
        [
            "cache_action_frames.py",
            "--train-pkl",
            str(train_pkl),
            "--output-dir",
            str(output),
            "--hit-window-radius",
            "1",
        ],
    )

    assert main() == 0

    ready = json.loads((output / "ACTION_FRAME_CACHE_READY.json").read_text(encoding="utf-8"))
    manifest_rows = _read_jsonl(output / "frame_cache_manifest.jsonl")
    assert ready["hit_window_radius"] == 1
    assert len(manifest_rows) == 1
    row = manifest_rows[0]
    assert row["hit_index"] == 2
    assert row["hit_window_radius"] == 1
    assert row["selected_frame_indices"] == [1, 2, 3]
    assert row["source_frame_count"] == 5
    assert row["cached_frame_count"] == 3
    cached_names = sorted(path.name for path in Path(row["cache_shot_dir"]).glob("*.jpg"))
    assert cached_names == ["000001.jpg", "000002.jpg", "000003.jpg"]


def _make_shot(source: Path, name: str, *, label: int, frame_count: int, hit_index: int | None = None) -> dict:
    shot_dir = source / name
    frame_dir = shot_dir / "frames"
    frame_dir.mkdir(parents=True)
    for index in range(frame_count):
        (frame_dir / f"{index:06d}.jpg").write_bytes(f"frame-{index}".encode("utf-8"))
    row = {"video_path": str(shot_dir), "label": label}
    if hit_index is not None:
        row["hit_index"] = hit_index
    return row


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class _FakeCv2(SimpleNamespace):
    IMREAD_COLOR = 1
    IMWRITE_JPEG_QUALITY = 1
    INTER_AREA = 3

    def imread(self, _path: str, _flags: int = IMREAD_COLOR) -> np.ndarray:
        return np.zeros((20, 40, 3), dtype=np.uint8)

    def resize(self, image: np.ndarray, size: tuple[int, int], interpolation: int | None = None) -> np.ndarray:
        width, height = size
        return np.zeros((height, width, image.shape[2]), dtype=image.dtype)

    def imwrite(self, path: str, _image: np.ndarray, _params: list[int]) -> bool:
        Path(path).write_bytes(b"cached jpg")
        return True
