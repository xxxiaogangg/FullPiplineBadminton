import json
import subprocess
import sys
from pathlib import Path

from badminton_platform.fake_pipeline import run_fake_pipeline
from badminton_platform.io import read_json, read_jsonl


ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs" / "pipelines" / "baseline_fake.yaml"


def test_fake_pipeline_writes_expected_artifacts(tmp_path):
    video = tmp_path / "input.mp4"
    video.write_bytes(b"fake mp4 placeholder")

    run_dir = run_fake_pipeline(video, CONFIG, tmp_path / "runs")

    expected = [
        "run_manifest.json",
        "video_manifest.json",
        "cache_index.json",
        "observations/frame_observations.jsonl",
        "events/event_proposals.jsonl",
        "shots/shot_records.jsonl",
        "shots/action_predictions.jsonl",
        "qa/quality_report.json",
    ]
    for relative in expected:
        assert (run_dir / relative).exists(), relative

    run_manifest = read_json(run_dir / "run_manifest.json")
    quality = read_json(run_dir / "qa" / "quality_report.json")
    observations = read_jsonl(run_dir / "observations" / "frame_observations.jsonl")
    events = read_jsonl(run_dir / "events" / "event_proposals.jsonl")
    shots = read_jsonl(run_dir / "shots" / "shot_records.jsonl")
    actions = read_jsonl(run_dir / "shots" / "action_predictions.jsonl")

    assert run_manifest["status"] == "ok"
    assert run_manifest["stages"]
    assert all(stage["status"] == "ok" for stage in run_manifest["stages"])
    assert len(observations) == 20
    assert len(events) == 2
    assert 1 <= len(shots) <= 2
    assert len(actions) == len(shots)
    assert shots[0]["window"]["start_frame"] <= shots[0]["hit_frame"]
    assert "hitter" in shots[0]
    assert actions[0]["provenance"]["method_id"] == "baseline_fake_action_classifier"
    assert actions[0]["top_k"][0]["label"] == "clear"
    assert quality["summary"] == {
        "frame_observations": 20,
        "event_proposals": 2,
        "shot_records": len(shots),
        "action_predictions": len(actions),
    }


def test_cli_run_and_inspect(tmp_path):
    video = tmp_path / "input.mp4"
    video.write_bytes(b"fake mp4 placeholder")
    runs_dir = tmp_path / "runs"

    run_result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_pipeline.py"),
            "--video",
            str(video),
            "--config",
            str(CONFIG),
            "--runs-dir",
            str(runs_dir),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert run_result.returncode == 0, run_result.stderr
    run_dir = Path(run_result.stdout.strip())
    inspect_result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "inspect_run.py"), str(run_dir)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert inspect_result.returncode == 0
    assert "status: ok" in inspect_result.stdout
    assert "observations=20" in inspect_result.stdout


def test_fake_pipeline_failure_writes_failed_manifest(tmp_path):
    missing_video = tmp_path / "missing.mp4"

    try:
        run_fake_pipeline(missing_video, CONFIG, tmp_path / "runs")
    except RuntimeError as exc:
        message = str(exc)
    else:
        raise AssertionError("pipeline should fail for missing video")

    run_dir_text = message.split("run_dir=", 1)[1].split(":", 1)[0]
    run_dir = Path(run_dir_text)
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    quality = json.loads((run_dir / "qa" / "quality_report.json").read_text(encoding="utf-8"))

    assert manifest["status"] == "failed"
    assert manifest["stages"]
    assert all(stage["status"] == "failed" for stage in manifest["stages"])
    assert "video does not exist" in manifest["error"]
    assert quality["status"] == "failed"
