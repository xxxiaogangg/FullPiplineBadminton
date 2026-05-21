from __future__ import annotations

import importlib.util
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "build_action_trajectory_dataset.py"
_SPEC = importlib.util.spec_from_file_location("build_action_trajectory_dataset", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)
main = _MODULE.main


def test_build_action_trajectory_dataset_enriches_rows_and_writes_ready(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source"
    train_shot = _make_shot(source, "train_shot", label=3, split="train", frame_count=3)
    val_shot = _make_shot(source, "val_shot", label=4, split="val", frame_count=2)
    (source / "badminton_train.pkl").write_bytes(pickle.dumps([train_shot]))
    (source / "badminton_val.pkl").write_bytes(pickle.dumps([val_shot]))
    output = tmp_path / "out"

    monkeypatch.setattr(_MODULE, "_load_tracknet_runtime", lambda _args: _fake_runtime())
    monkeypatch.setattr(_MODULE, "_predict_shuttle_for_frame_paths", _fake_predict)
    monkeypatch.setattr(
        "sys.argv",
        [
            "build_action_trajectory_dataset.py",
            "--source-dir",
            str(source),
            "--output-dir",
            str(output),
            "--limit-shots",
            "512",
        ],
    )

    assert main() == 0

    train_rows = _read_pickle(output / "badminton_train.pkl")
    val_rows = _read_pickle(output / "badminton_val.pkl")
    stats = json.loads((output / "feature_stats.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "feature_manifest.json").read_text(encoding="utf-8"))
    ready = json.loads((output / "ACTION_DATA_READY.json").read_text(encoding="utf-8"))
    log_text = (output / "run.log").read_text(encoding="utf-8")

    assert len(train_rows) == 1
    assert len(val_rows) == 1
    assert train_rows[0]["trajectory_source"] == "tracknet_v3"
    assert train_rows[0]["total_frames"] == 3
    assert train_rows[0]["frames"][0]["frame_index"] == 0
    assert train_rows[0]["frames"][0]["shuttle"] == {
        "visible": True,
        "xy": [10.0, 20.0],
        "confidence": 0.9,
        "image_shape": [100, 200],
        "source": "tracknet_v3",
        "evaluated": True,
        "court_xy": [0.05, 0.2],
    }
    assert stats["shot_count"] == 2
    assert stats["frame_count"] == 5
    assert stats["visible_frame_count"] == 5
    assert stats["evaluated_frames"] == 5
    assert stats["visible_evaluated_frames"] == 5
    assert stats["evaluated_visibility_ratio"] == 1.0
    assert manifest["tracknet_v3"]["checkpoint"] == "fake.pt"
    assert ready["ready"] is True
    assert ready["train_pkl"] == str(output / "badminton_train.pkl")
    assert '"phase": "ACTION_DATA_READY"' in log_text
    assert '"phase": "EVAL_PROGRESS"' in log_text


def test_limit_shots_applies_across_train_then_val(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source"
    train_rows = [_make_shot(source, f"train_{index}", label=index, split="train", frame_count=1) for index in range(2)]
    val_rows = [_make_shot(source, "val_0", label=9, split="val", frame_count=1)]
    (source / "badminton_train.pkl").write_bytes(pickle.dumps(train_rows))
    (source / "badminton_val.pkl").write_bytes(pickle.dumps(val_rows))
    output = tmp_path / "out"

    monkeypatch.setattr(_MODULE, "_load_tracknet_runtime", lambda _args: _fake_runtime())
    monkeypatch.setattr(_MODULE, "_predict_shuttle_for_frame_paths", _fake_predict)
    monkeypatch.setattr(
        "sys.argv",
        [
            "build_action_trajectory_dataset.py",
            "--source-dir",
            str(source),
            "--output-dir",
            str(output),
            "--limit-shots",
            "1",
        ],
    )

    assert main() == 0

    assert len(_read_pickle(output / "badminton_train.pkl")) == 1
    assert len(_read_pickle(output / "badminton_val.pkl")) == 0
    ready = json.loads((output / "ACTION_DATA_READY.json").read_text(encoding="utf-8"))
    assert ready["shot_count"] == 1
    assert ready["limit_shots"] == 1


def test_build_action_trajectory_dataset_uses_frame_cache_paths(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source"
    train_shot = _make_shot(source, "train_shot", label=3, split="train", frame_count=2)
    (source / "badminton_train.pkl").write_bytes(pickle.dumps([train_shot]))
    (source / "badminton_val.pkl").write_bytes(pickle.dumps([]))
    cache_dir = tmp_path / "cache"
    cache_shot_dir = cache_dir / "ab" / "abcdef_train_shot"
    cache_shot_dir.mkdir(parents=True)
    for index in range(2):
        (cache_shot_dir / f"{index:06d}.jpg").write_bytes(b"cached jpg")
    manifest_path = cache_dir / "frame_cache_manifest.jsonl"
    manifest_path.write_text(
        json.dumps(
            {
                "source_video_path": train_shot["video_path"],
                "cache_shot_dir": str(cache_shot_dir),
                "source_frame_count": 2,
                "cached_frame_count": 2,
                "source_size": [200, 100],
                "cache_size": [64, 36],
                "total_source_bytes": 16,
                "total_cached_bytes": 20,
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    ready_path = cache_dir / "ACTION_FRAME_CACHE_READY.json"
    ready_path.write_text(
        json.dumps({"ready": True, "cache_manifest": str(manifest_path), "cache_size": [64, 36]}),
        encoding="utf-8",
    )
    output = tmp_path / "out"
    seen_paths: list[Path] = []

    def fake_predict(runtime: SimpleNamespace, frame_paths: list[Path]) -> list[dict]:
        seen_paths.extend(frame_paths)
        return _fake_predict(runtime, frame_paths)

    monkeypatch.setattr(_MODULE, "_load_tracknet_runtime", lambda _args: _fake_runtime())
    monkeypatch.setattr(_MODULE, "_predict_shuttle_for_frame_paths", fake_predict)
    monkeypatch.setattr(
        "sys.argv",
        [
            "build_action_trajectory_dataset.py",
            "--source-dir",
            str(source),
            "--output-dir",
            str(output),
            "--frame-cache-ready",
            str(ready_path),
        ],
    )

    assert main() == 0

    train_rows = _read_pickle(output / "badminton_train.pkl")
    assert seen_paths == [cache_shot_dir / "000000.jpg", cache_shot_dir / "000001.jpg"]
    assert train_rows[0]["frames"][0]["frame_path"] == str(cache_shot_dir / "000000.jpg")
    assert train_rows[0]["frames"][0]["original_frame_path"].endswith("train_shot/frames/000000.jpg")
    detail = train_rows[0]["trajectory_source_detail"]
    assert detail["frame_cache_ready"] is True
    assert detail["cache_size"] == [64, 36]
    assert detail["cache_manifest"] == str(manifest_path)
    assert detail["eval_mode"] == "weight"


def test_build_action_trajectory_dataset_expands_selected_cache_to_full_timeline(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source"
    train_shot = _make_shot(source, "train_window", label=3, split="train", frame_count=5)
    (source / "badminton_train.pkl").write_bytes(pickle.dumps([train_shot]))
    (source / "badminton_val.pkl").write_bytes(pickle.dumps([]))
    cache_dir = tmp_path / "cache"
    cache_shot_dir = cache_dir / "ab" / "abcdef_train_window"
    cache_shot_dir.mkdir(parents=True)
    for index in [1, 2, 3]:
        (cache_shot_dir / f"{index:06d}.jpg").write_bytes(b"cached jpg")
    manifest_path = cache_dir / "frame_cache_manifest.jsonl"
    manifest_path.write_text(
        json.dumps(
            {
                "source_video_path": train_shot["video_path"],
                "cache_shot_dir": str(cache_shot_dir),
                "hit_index": 2,
                "hit_window_radius": 1,
                "selected_frame_indices": [1, 2, 3],
                "source_frame_count": 5,
                "cached_frame_count": 3,
                "source_size": [200, 100],
                "cache_size": [64, 36],
                "total_source_bytes": 40,
                "total_cached_bytes": 30,
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    ready_path = cache_dir / "ACTION_FRAME_CACHE_READY.json"
    ready_path.write_text(
        json.dumps({"ready": True, "cache_manifest": str(manifest_path), "cache_size": [64, 36], "hit_window_radius": 1}),
        encoding="utf-8",
    )
    output = tmp_path / "out"
    seen_paths: list[Path] = []

    def fake_predict(runtime: SimpleNamespace, frame_paths: list[Path]) -> list[dict]:
        seen_paths.extend(frame_paths)
        return _fake_predict(runtime, frame_paths)

    monkeypatch.setattr(_MODULE, "_load_tracknet_runtime", lambda _args: _fake_runtime())
    monkeypatch.setattr(_MODULE, "_predict_shuttle_for_frame_paths", fake_predict)
    monkeypatch.setattr(
        "sys.argv",
        [
            "build_action_trajectory_dataset.py",
            "--source-dir",
            str(source),
            "--output-dir",
            str(output),
            "--frame-cache-ready",
            str(ready_path),
        ],
    )

    assert main() == 0

    train_rows = _read_pickle(output / "badminton_train.pkl")
    frames = train_rows[0]["frames"]
    assert seen_paths == [cache_shot_dir / "000001.jpg", cache_shot_dir / "000002.jpg", cache_shot_dir / "000003.jpg"]
    assert len(frames) == 5
    assert train_rows[0]["total_frames"] == 5
    assert [frame["frame_index"] for frame in frames] == [0, 1, 2, 3, 4]
    assert [frame["shuttle"]["visible"] for frame in frames] == [False, True, True, True, False]
    assert [frame["shuttle"]["evaluated"] for frame in frames] == [False, True, True, True, False]
    assert [frame["shuttle"]["confidence"] for frame in frames] == [0.0, 0.9, 0.9, 0.9, 0.0]
    assert frames[0]["frame_path"].endswith("train_window/frames/000000.jpg")
    assert frames[1]["frame_path"] == str(cache_shot_dir / "000001.jpg")
    assert frames[1]["original_frame_path"].endswith("train_window/frames/000001.jpg")
    assert "original_frame_path" not in frames[0]
    detail = train_rows[0]["trajectory_source_detail"]
    assert detail["hit_window_radius"] == 1
    assert detail["selected_frame_count"] == 3
    stats = json.loads((output / "feature_stats.json").read_text(encoding="utf-8"))
    assert stats["frame_count"] == 5
    assert stats["visible_frame_count"] == 3
    assert stats["visibility_ratio"] == 3 / 5
    assert stats["evaluated_frames"] == 3
    assert stats["visible_evaluated_frames"] == 3
    assert stats["evaluated_visibility_ratio"] == 1.0
    assert stats["visible_evaluated_frames_per_shot"]["mean"] == 3.0
    assert stats["shots_with_ge8_visible_evaluated_frames_ratio"] == 0.0


def _make_shot(source: Path, name: str, *, label: int, split: str, frame_count: int) -> dict:
    shot_dir = source / name
    frame_dir = shot_dir / "frames"
    frame_dir.mkdir(parents=True)
    for index in range(frame_count):
        (frame_dir / f"{index:06d}.jpg").write_bytes(b"fake jpg")
    keypoint = np.ones((1, 30, 17, 3), dtype=np.float32)
    return {
        "video_path": str(shot_dir),
        "label": label,
        "label_minor": str(label),
        "holdout_split": split,
        "keypoint": keypoint,
        "num_keypoints": 17,
        "pose_layout": "coco17",
    }


def _fake_runtime() -> SimpleNamespace:
    config = SimpleNamespace(
        checkpoint=Path("fake.pt"),
        device="cpu",
        threshold=0.5,
        input_size=(512, 288),
        seq_len=8,
        bg_mode="subtract",
        eval_mode="weight",
        median_strategy="window",
        batch_size=16,
        top_k=1,
        nms_radius=0,
    )
    return SimpleNamespace(config=config)


def _fake_predict(_runtime: SimpleNamespace, frame_paths: list[Path]) -> list[dict]:
    return [
        {
            "visible": True,
            "xy": [10.0 + index, 20.0 + index],
            "confidence": 0.9,
            "image_shape": [100, 200],
        }
        for index, _path in enumerate(frame_paths)
    ]


def _read_pickle(path: Path) -> list[dict]:
    with path.open("rb") as handle:
        return pickle.load(handle)
