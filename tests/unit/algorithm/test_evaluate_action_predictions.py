from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def _load_script_module():
    root = Path(__file__).resolve().parents[3]
    script = root / "scripts" / "evaluate_action_predictions.py"
    spec = importlib.util.spec_from_file_location("evaluate_action_predictions", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_evaluate_action_predictions_remaps_gold_and_topk_to_group24(tmp_path):
    module = _load_script_module()
    annotation = tmp_path / "video.mp4.json"
    annotation.write_text(
        json.dumps(
            {
                "events": [
                    {"event_id": "evt_1", "type": "SHOT", "details": {"minor": "正手挑球"}},
                    {"event_id": "evt_2", "type": "SHOT", "details": {"minor": "头顶杀球"}},
                    {"event_id": "evt_3", "type": "SHOT", "details": {"minor": "反手搓球"}},
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    label_remap = tmp_path / "minor_label_remap_group24.json"
    label_remap.write_text(
        json.dumps(
            {
                "正手挑球": "正手推挑球",
                "正手推球": "正手推挑球",
                "反手搓球": "反手搓放网前球",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    run_dir = tmp_path / "run"
    (run_dir / "shots").mkdir(parents=True)
    (run_dir / "video_manifest.json").write_text(
        json.dumps({"provenance": {"source": str(annotation)}}),
        encoding="utf-8",
    )
    _write_jsonl(
        run_dir / "shots" / "shot_records.jsonl",
        [
            _shot("shot_0001", "evt_1", "wrong_summary"),
            _shot("shot_0002", "evt_2", "wrong_summary"),
            _shot("shot_0003", "evt_3", "wrong_summary"),
        ],
    )
    _write_jsonl(
        run_dir / "shots" / "action_predictions.jsonl",
        [
            _action("shot_0001", [("正手推球", 0.90), ("头顶杀球", 0.05)]),
            _action("shot_0002", [("正手杀球", 0.80), ("头顶杀球", 0.15)]),
            _action("shot_0003", [("反手搓放网前球", 0.95), ("正手杀球", 0.02)]),
        ],
    )

    report = module.evaluate_action_predictions(run_dir, label_remap=label_remap)

    assert report["gold_count"] == 3
    assert report["evaluated_count"] == 3
    assert report["missing_prediction_count"] == 0
    assert report["failed_prediction_count"] == 0
    assert report["empty_prediction_count"] == 0
    assert report["missing_gold_count"] == 0
    assert report["top1_accuracy"] == 2 / 3
    assert report["top5_accuracy"] == 1.0
    assert report["top1_accuracy_on_evaluated"] == 2 / 3
    assert report["top5_accuracy_on_evaluated"] == 1.0
    assert report["top1_label_distribution"] == {
        "反手搓放网前球": 1,
        "正手推挑球": 1,
        "正手杀球": 1,
    }
    assert report["gold_label_distribution"] == {
        "反手搓放网前球": 1,
        "头顶杀球": 1,
        "正手推挑球": 1,
    }
    assert report["top5_label_distribution"] == {
        "反手搓放网前球": 1,
        "头顶杀球": 2,
        "正手推挑球": 1,
        "正手杀球": 2,
    }
    assert report["confusion_matrix"] == {
        "反手搓放网前球": {"反手搓放网前球": 1},
        "头顶杀球": {"正手杀球": 1},
        "正手推挑球": {"正手推挑球": 1},
    }
    assert report["top1_collapse_ratio"] == 1 / 3
    assert report["mean_top1_confidence"] == 0.8833333333333333
    assert report["confusion_top_pairs"] == [{"gold": "头顶杀球", "pred": "正手杀球", "count": 1}]
    assert report["per_shot"][0]["top5_raw"] == ["正手推球", "头顶杀球"]


def test_evaluate_action_predictions_counts_missing_failed_and_empty_as_full_misses(tmp_path):
    module = _load_script_module()
    annotation = tmp_path / "video.mp4.json"
    annotation.write_text(
        json.dumps(
            {
                "events": [
                    {"event_id": f"evt_{index}", "type": "SHOT", "details": {"minor": "头顶杀球"}}
                    for index in range(1, 7)
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    run_dir = tmp_path / "run"
    (run_dir / "shots").mkdir(parents=True)
    (run_dir / "video_manifest.json").write_text(
        json.dumps({"provenance": {"source": str(annotation)}}),
        encoding="utf-8",
    )
    _write_jsonl(
        run_dir / "shots" / "shot_records.jsonl",
        [
            _shot("shot_0001", "evt_1", "wrong_summary"),
            _shot("shot_0002", "evt_2", "wrong_summary"),
            _shot("shot_0003", "evt_3", "wrong_summary"),
            _shot("shot_0004", "evt_4", "wrong_summary"),
            _shot("shot_0005", "evt_5", "wrong_summary"),
            _shot("shot_0006", "evt_6", "wrong_summary"),
            {"shot_id": "shot_no_gold", "event_ids": ["evt_missing"], "summary": {}},
        ],
    )
    _write_jsonl(
        run_dir / "shots" / "action_predictions.jsonl",
        [
            _action("shot_0001", [("头顶杀球", 0.90), ("正手杀球", 0.05)]),
            _action("shot_0002", [("正手杀球", 0.80), ("头顶杀球", 0.15)]),
            _action("shot_0004", [], status="failed"),
            _action("shot_0005", []),
            {"shot_id": "shot_0006", "status": "ok", "top_k": "invalid"},
        ],
    )

    report = module.evaluate_action_predictions(run_dir, label_remap=None)

    assert report["gold_count"] == 6
    assert report["evaluated_count"] == 2
    assert report["missing_prediction_count"] == 1
    assert report["failed_prediction_count"] == 1
    assert report["empty_prediction_count"] == 2
    assert report["missing_gold_count"] == 1
    assert report["top1_accuracy_on_evaluated"] == 1 / 2
    assert report["top5_accuracy_on_evaluated"] == 1.0
    assert report["top1_accuracy"] == 1 / 6
    assert report["top5_accuracy"] == 2 / 6


def test_evaluate_action_rows_accepts_in_memory_actions_and_topk_alias():
    module = _load_script_module()
    annotation = {
        "events": [
            {"event_id": "evt_1", "type": "SHOT", "details": {"minor": "正手挑球"}},
        ]
    }
    shots = [_shot("shot_0001", "evt_1", "wrong_summary")]
    actions = [
        {
            "shot_id": "shot_0001",
            "status": "ok",
            "topk": [{"label": "正手推球", "score": 0.75}],
        }
    ]

    report = module.evaluate_action_rows(
        shots,
        actions,
        annotation,
        label_remap={"正手挑球": "正手推挑球", "正手推球": "正手推挑球"},
    )

    assert report["run_dir"] is None
    assert report["annotation_json"] is None
    assert report["label_remap"] == "in_memory"
    assert report["top1_accuracy"] == 1.0
    assert report["top1_label_distribution"] == {"正手推挑球": 1}


def test_evaluate_action_predictions_can_write_trajectory_fused_actions(tmp_path):
    module = _load_script_module()
    annotation = tmp_path / "video.mp4.json"
    annotation.write_text(
        json.dumps(
            {"events": [{"event_id": "evt_1", "type": "SHOT", "details": {"minor": "正手挑球"}}]},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    run_dir = tmp_path / "run"
    (run_dir / "shots").mkdir(parents=True)
    (run_dir / "observations").mkdir(parents=True)
    (run_dir / "video_manifest.json").write_text(
        json.dumps({"provenance": {"source": str(annotation)}}),
        encoding="utf-8",
    )
    shot = {
        **_shot("shot_0001", "evt_1", "wrong_summary"),
        "rally_id": "rally_0001",
        "start_frame": 10,
        "hit_frame": 11,
        "end_frame": 12,
        "hitter": {"role": "top"},
        "summary": {
            "landing_proxy": {
                "status": "ok",
                "confidence": 0.8,
                "court": {"x": 0.5, "y": 0.1},
                "zone": {"depth": "back", "lane": "center", "half": "top", "zone_label": "top_back"},
            }
        },
    }
    _write_jsonl(run_dir / "shots" / "shot_records.jsonl", [shot])
    _write_jsonl(
        run_dir / "shots" / "action_predictions.jsonl",
        [_action("shot_0001", [("正手搓放网前球", 0.55), ("正手推挑球", 0.45)])],
    )
    _write_jsonl(
        run_dir / "observations" / "frame_observations.jsonl",
        [_observation(frame, 120.0 + frame, 130.0 + frame) for frame in range(10, 13)],
    )

    report = module.evaluate_action_predictions(
        run_dir,
        label_remap={"正手挑球": "正手推挑球"},
        trajectory_fusion={"enabled": True, "allow_style_top1_change": True},
    )

    assert report["top1_accuracy"] == 1.0
    assert report["trajectory_fusion"]["changed_top1_count"] == 1
    assert Path(report["actions_jsonl"]).exists()


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")


def _shot(shot_id: str, event_id: str, summary_minor: str) -> dict:
    return {
        "shot_id": shot_id,
        "event_ids": [event_id],
        "provenance": {"producer": "test", "method_id": "test", "source": event_id},
        "summary": {"minor": summary_minor},
    }


def _action(shot_id: str, labels: list[tuple[str, float]], *, status: str = "ok") -> dict:
    return {
        "shot_id": shot_id,
        "status": status,
        "top_k": [{"label": label, "confidence": confidence} for label, confidence in labels],
    }


def _observation(frame_index: int, shuttle_x: float, shuttle_y: float) -> dict:
    return {
        "frame_index": frame_index,
        "timestamp_s": frame_index / 30.0,
        "shuttle": {
            "visible": True,
            "xy": [shuttle_x, shuttle_y],
            "confidence": 0.9,
            "image_shape": [720, 1280],
        },
        "features": {
            "pose_coco17": {
                "image_shape": [720, 1280],
                "instances": [
                    {
                        "role": "top",
                        "bbox": [100.0, 100.0, 160.0, 220.0],
                        "keypoints": [[120.0, 120.0]] * 17,
                        "scores": [0.9] * 17,
                    }
                ],
            }
        },
    }
