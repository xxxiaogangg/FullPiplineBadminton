import json
import subprocess
import sys
from pathlib import Path

from badminton_platform.io import read_json, read_jsonl


ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs" / "pipelines" / "baseline_bwf_annotation.yaml"
ANNOTATION = ROOT / "tests" / "fixtures" / "annotations" / "synthetic_bwf_shots.json"


def test_cli_annotation_pipeline_writes_gold_artifacts(tmp_path):
    video = tmp_path / "input.mp4"
    video.write_bytes(b"mp4 placeholder")
    runs_dir = tmp_path / "runs"

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_pipeline.py"),
            "--video",
            str(video),
            "--annotation",
            str(ANNOTATION),
            "--config",
            str(CONFIG),
            "--runs-dir",
            str(runs_dir),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    run_dir = Path(result.stdout.strip())
    manifest = read_json(run_dir / "run_manifest.json")
    video_manifest = read_json(run_dir / "video_manifest.json")
    quality = read_json(run_dir / "qa" / "quality_report.json")
    observations = read_jsonl(run_dir / "observations" / "frame_observations.jsonl")
    events = read_jsonl(run_dir / "events" / "event_proposals.jsonl")
    shots = read_jsonl(run_dir / "shots" / "shot_records.jsonl")
    actions = read_jsonl(run_dir / "shots" / "action_predictions.jsonl")

    assert manifest["status"] == "ok"
    assert video_manifest["fps"] == 25.0
    assert video_manifest["frame_count"] == 500
    assert video_manifest["metadata"]["annotation_video_info"]["total_frames"] == 500
    assert video_manifest["width"] == 1280
    assert video_manifest["height"] == 720
    assert observations == []
    assert len(events) == 13
    assert [event["event_type"] for event in events[:5]] == [
        "rally_start",
        "shot_annotation",
        "shot_annotation",
        "shot_annotation",
        "rally_end",
    ]
    assert events[1]["metadata"]["source_event_id"] == "evt_start_1"
    assert events[1]["metadata"]["source_details"]["serving_player"] == "An"

    assert len(shots) == 7
    assert len(actions) == len(shots)
    assert shots[0]["rally_id"] == "rally_0001"
    assert shots[0]["hit_frame"] == 50
    assert shots[0]["start_frame"] == 50
    assert shots[0]["end_frame"] == 62
    assert shots[0]["hitter"]["player_name"] == "An"
    assert actions[0]["top_k"] == [{"label": "short_serve", "confidence": 1.0}]
    assert actions[0]["metadata"] == {
        "major": "serve",
        "minor": "short_serve",
        "hand": "right",
        "source_event_id": "evt_start_1",
    }
    assert actions[0]["provenance"]["method_id"] == "bwf_annotation_gold_v1"
    assert quality["summary"]["rally_count"] == 3
    assert quality["summary"]["shot_records"] == 7
    assert quality["summary"]["action_predictions"] == 7
    assert quality["summary"]["frame_observations"] == 0
    assert quality["summary"]["visual_observations"] == "skipped"


def test_cli_annotation_mode_requires_annotation(tmp_path):
    video = tmp_path / "input.mp4"
    video.write_bytes(b"mp4 placeholder")

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_pipeline.py"),
            "--video",
            str(video),
            "--config",
            str(CONFIG),
            "--runs-dir",
            str(tmp_path / "runs"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    assert "--annotation is required" in result.stderr


def test_cli_annotation_pipeline_failure_writes_failed_manifest(tmp_path):
    data = json.loads(ANNOTATION.read_text(encoding="utf-8"))
    data["events"] = data["events"][:3]
    annotation = tmp_path / "missing_rally_end.json"
    annotation.write_text(json.dumps(data), encoding="utf-8")
    video = tmp_path / "input.mp4"
    video.write_bytes(b"mp4 placeholder")

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_pipeline.py"),
            "--video",
            str(video),
            "--annotation",
            str(annotation),
            "--config",
            str(CONFIG),
            "--runs-dir",
            str(tmp_path / "runs"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    assert "missing RALLY_END" in result.stderr
    run_dir = Path(result.stderr.split("run_dir=", 1)[1].split(":", 1)[0])
    manifest = read_json(run_dir / "run_manifest.json")
    quality = read_json(run_dir / "qa" / "quality_report.json")

    assert manifest["status"] == "failed"
    assert "missing RALLY_END" in manifest["error"]
    assert quality["status"] == "failed"
    assert quality["errors"] == [manifest["error"]]
