from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from badminton_platform.contracts import ActionCandidate, ActionPrediction, Provenance


def _load_script_module():
    root = Path(__file__).resolve().parents[3]
    script = root / "scripts" / "diagnose_ctrgcn_input_ab.py"
    spec = importlib.util.spec_from_file_location("diagnose_ctrgcn_input_ab", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_diagnose_ctrgcn_input_ab_runs_modes_without_overwriting_actions(tmp_path, monkeypatch):
    module = _load_script_module()
    run_dir = tmp_path / "runs" / "run_a"
    annotation = tmp_path / "annotation.json"
    config = tmp_path / "pipeline.yaml"
    output = run_dir / "analysis" / "ab.json"
    _seed_run(run_dir, annotation, config)
    original_actions = (run_dir / "shots" / "action_predictions.jsonl").read_text(encoding="utf-8")
    seen_modes: list[str] = []

    def fake_run_ctrgcn(config_data, observations, shots):
        mode = config_data["pipeline"]["ctrgcn_coco17"]["coordinate_mode"]
        seen_modes.append(mode)
        top1 = "clear" if mode == "normalized" else "smash"
        top2 = "smash" if mode == "normalized" else "clear"

        class FakeResult:
            device = "cpu"
            failed_count = 0
            summary = {"action_top1_count": len(shots), "action_top1_dominant_label": top1}
            actions = [
                ActionPrediction(
                    shot_id=shot.shot_id,
                    status="ok",
                    confidence=0.8,
                    provenance=Provenance(producer="test_ctrgcn", source=mode),
                    top_k=[
                        ActionCandidate(label=top1, confidence=0.8),
                        ActionCandidate(label=top2, confidence=0.2),
                    ],
                    metadata={
                        "diagnostics": {
                            "coordinate_mode": mode,
                            "valid_pose_frames": 3,
                            "effective_pose_frames": 2,
                            "total_pose_frames": 3,
                            "effective_pose_ratio": 2 / 3,
                            "window_length_frames": 3,
                            "top_k_requested": 5,
                            "top_k_returned": 2,
                            "entropy": 0.5,
                            "top1_top2_margin": 0.6,
                        }
                    },
                )
                for shot in shots
            ]

        return FakeResult()

    monkeypatch.setattr(module, "run_ctrgcn_coco17", fake_run_ctrgcn)

    report = module.run_ab_diagnosis(
        run_dir,
        label_remap={},
        output_path=output,
    )

    assert seen_modes == ["normalized", "raw_pixel"]
    assert output.exists()
    assert (run_dir / "shots" / "action_predictions.jsonl").read_text(encoding="utf-8") == original_actions
    assert report["output_path"] == str(output)
    assert set(report["modes"]) == {"normalized", "raw_pixel"}
    assert report["modes"]["normalized"]["evaluation"]["top1_accuracy"] == 0.5
    assert report["modes"]["raw_pixel"]["evaluation"]["top1_accuracy"] == 0.5
    assert report["modes"]["normalized"]["evaluation"]["confusion_matrix"] == {
        "clear": {"clear": 1},
        "smash": {"clear": 1},
    }
    assert report["modes"]["raw_pixel"]["diagnostics_summary"]["mean_effective_pose_ratio"] == 2 / 3
    assert report["comparison"]["top1_changed_count"] == 2
    assert report["comparison"]["compared_shot_count"] == 2

    written = json.loads(output.read_text(encoding="utf-8"))
    assert written["modes"]["raw_pixel"]["predictions"][0]["diagnostics"]["coordinate_mode"] == "raw_pixel"


def _seed_run(run_dir: Path, annotation: Path, config: Path) -> None:
    annotation.write_text(
        json.dumps(
            {
                "events": [
                    {"event_id": "evt_1", "details": {"minor": "clear"}},
                    {"event_id": "evt_2", "details": {"minor": "smash"}},
                ]
            }
        ),
        encoding="utf-8",
    )
    config.write_text(
        "pipeline:\n"
        "  player_role_map:\n"
        "    An: top\n"
        "  ctrgcn_coco17:\n"
        "    config: fake.py\n"
        "    checkpoint: fake.pth\n"
        "    label_map: labels.txt\n",
        encoding="utf-8",
    )
    _write_json(run_dir / "run_manifest.json", {"run_id": "run_a", "status": "ok", "config_path": str(config)})
    _write_json(run_dir / "video_manifest.json", {"provenance": {"source": str(annotation)}})
    _write_jsonl(
        run_dir / "observations" / "frame_observations.jsonl",
        [
            {
                "frame_index": 1,
                "timestamp_s": 1 / 30,
                "confidence": 1.0,
                "provenance": {"producer": "test"},
                "features": {},
            }
        ],
    )
    _write_jsonl(
        run_dir / "shots" / "shot_records.jsonl",
        [
            _shot("shot_0001", "evt_1", 1),
            _shot("shot_0002", "evt_2", 2),
        ],
    )
    _write_jsonl(
        run_dir / "shots" / "action_predictions.jsonl",
        [{"shot_id": "shot_0001", "top_k": [{"label": "original", "confidence": 1.0}]}],
    )


def _shot(shot_id: str, event_id: str, frame: int) -> dict:
    return {
        "shot_id": shot_id,
        "rally_id": "rally_0001",
        "start_frame": frame,
        "hit_frame": frame,
        "end_frame": frame + 2,
        "start_time_s": frame / 30,
        "hit_time_s": frame / 30,
        "end_time_s": (frame + 2) / 30,
        "confidence": 1.0,
        "provenance": {"producer": "test", "source": event_id},
        "hitter": {"player_name": "An"},
        "event_ids": [event_id],
        "summary": {"minor": "wrong"},
    }


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
