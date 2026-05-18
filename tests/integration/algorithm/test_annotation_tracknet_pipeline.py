from __future__ import annotations

import json
from pathlib import Path

import pytest

from badminton_platform.annotation_pipeline import run_annotation_pipeline
from badminton_platform.io import read_json


ROOT = Path(__file__).resolve().parents[3]
ANNOTATION = ROOT / "tests" / "fixtures" / "annotations" / "synthetic_bwf_shots.json"


def test_annotation_tracknet_pipeline_missing_checkpoint_writes_failed_manifest(tmp_path):
    video = tmp_path / "input.mp4"
    video.write_bytes(b"mp4 placeholder")
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"mp4 placeholder")
    config = _write_config(
        tmp_path,
        checkpoint=tmp_path / "missing.pth",
        clips=[{"file": str(clip), "start_frame": 100}],
    )

    with pytest.raises(RuntimeError, match="TrackNetV2 checkpoint does not exist") as excinfo:
        run_annotation_pipeline(video, ANNOTATION, config, tmp_path / "runs")

    run_dir = _run_dir_from_error(str(excinfo.value))
    manifest = read_json(run_dir / "run_manifest.json")
    quality = read_json(run_dir / "qa" / "quality_report.json")

    assert manifest["status"] == "failed"
    assert "TrackNetV2 checkpoint does not exist" in manifest["error"]
    assert quality["status"] == "failed"
    assert quality["summary"]["visual_observations"] == "skipped"
    assert quality["summary"]["shuttle_observations"] == 0
    assert quality["errors"] == [manifest["error"]]


def test_annotation_tracknet_pipeline_missing_clip_writes_failed_manifest(tmp_path):
    video = tmp_path / "input.mp4"
    video.write_bytes(b"mp4 placeholder")
    root = tmp_path / "TrackNetV2"
    root.mkdir()
    checkpoint = tmp_path / "best_model.pth"
    checkpoint.write_bytes(b"not loaded because clip validation fails first")
    missing_clip = tmp_path / "missing_clip.mp4"
    config = _write_config(
        tmp_path,
        root=root,
        checkpoint=checkpoint,
        clips=[{"file": str(missing_clip), "start_frame": 200}],
    )

    with pytest.raises(RuntimeError, match="clip file does not exist") as excinfo:
        run_annotation_pipeline(video, ANNOTATION, config, tmp_path / "runs")

    run_dir = _run_dir_from_error(str(excinfo.value))
    manifest = read_json(run_dir / "run_manifest.json")
    quality = read_json(run_dir / "qa" / "quality_report.json")

    assert manifest["status"] == "failed"
    assert "clip file does not exist" in manifest["error"]
    assert str(missing_clip) in manifest["error"]
    assert quality["status"] == "failed"
    assert quality["summary"]["tracknet_skipped_tail_frames"] == 0
    assert quality["errors"] == [manifest["error"]]


def _write_config(
    tmp_path: Path,
    *,
    clips: list[dict],
    checkpoint: Path,
    root: Path | None = None,
) -> Path:
    manifest = tmp_path / "metadata.json"
    manifest.write_text(json.dumps({"fps": 30.0, "clips": clips}), encoding="utf-8")
    root = root or (tmp_path / "TrackNetV2")
    root.mkdir(exist_ok=True)
    config = tmp_path / "tracknet.yaml"
    config.write_text(
        "\n".join(
            [
                "pipeline:",
                "  mode: bwf_annotation",
                "  rally_limit: 3",
                "  include_serves: true",
                "  shuttle_tracker: tracknet_v2",
                f"  clip_manifest: {manifest}",
                "  tracknet_v2:",
                f"    root: {root}",
                f"    checkpoint: {checkpoint}",
                "    device: cpu",
                "    threshold: 0.5",
                "    input_size: [512, 288]",
            ]
        ),
        encoding="utf-8",
    )
    return config


def _run_dir_from_error(message: str) -> Path:
    return Path(message.split("run_dir=", 1)[1].split(":", 1)[0])
