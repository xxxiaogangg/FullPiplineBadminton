from __future__ import annotations

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[3]
DEMO_CONFIG = ROOT / "configs" / "pipelines" / "demo_bwf_10.yaml"


def test_demo_pipeline_uses_repo_local_runtime_paths() -> None:
    config = yaml.safe_load(DEMO_CONFIG.read_text(encoding="utf-8"))
    pipeline = config["pipeline"]

    assert pipeline["rally_limit"] == 10
    assert pipeline["clip_manifest"] == "tests/fixtures/media/real_rallies/metadata.json"
    assert pipeline["shuttle_tracker"] == "tracknet_v3"
    assert pipeline["action_recognizer"] == "action_24class_v1"
    assert pipeline["tracknet_v3"]["model_source"] == "internal"
    assert pipeline["tracknet_v3"]["checkpoint"] == (
        "models/experiments/tracknet_full_20260519/v3/phase2_medium_20260519_232158/TrackNet_best.pt"
    )
    assert pipeline["tracknet_v3"]["seq_len"] == 8
    assert pipeline["tracknet_v3"]["bg_mode"] == "subtract"
    assert pipeline["tracknet_v3"]["median_strategy"] == "window"
    assert pipeline["tracknet_v3"]["eval_mode"] == "weight"
    assert pipeline["solo_court_net"]["solo_root"] == "third_party/solo_shuttle_pose"
    assert pipeline["solo_court_net"]["reference_strategy"] == "first_n"
    assert pipeline["solo_court_net"]["reference_frame_count"] == 10
    assert "sample_video_path" not in pipeline["solo_court_net"]
    assert "sample_frame_indices" not in pipeline["solo_court_net"]
    assert pipeline["action_24class"]["checkpoint"] == (
        "models/experiments/action_24class_scale/"
        "20260520_round04_hit12_full/models_long/models/round03_pose_traj/best.pt"
    )
    assert pipeline["action_24class"]["label_map"] == "configs/action/ctrgcn_coco17/label_map_minor_group24.txt"
    assert pipeline["ctrgcn_coco17"]["mmaction2_path"] == "third_party/mmaction2"

    flattened = yaml.safe_dump(config, allow_unicode=True)
    assert "../2DActionRecognition" not in flattened
    assert "../TrackNetV2" not in flattened
    assert "../CodeStore/SoloShuttlePose" not in flattened


def test_demo_pipeline_non_weight_runtime_files_exist() -> None:
    config = yaml.safe_load(DEMO_CONFIG.read_text(encoding="utf-8"))
    pipeline = config["pipeline"]

    expected_files = [
        pipeline["clip_manifest"],
        "demo_assets/annotations/bwf_asy_hanyue_2025_china_masters.json",
        "src/badminton_platform/models/tracknet_v3.py",
        "src/badminton_platform/adapters/tracknet_v3.py",
        "third_party/solo_shuttle_pose/src/models/CourtDetect.py",
        "third_party/solo_shuttle_pose/src/models/NetDetect.py",
        "third_party/mmaction2/mmaction/apis/inference.py",
        "third_party/mmaction2/projects/ctrgcn/models/ctrgcn.py",
        pipeline["ctrgcn_coco17"]["config"],
        pipeline["ctrgcn_coco17"]["label_map"],
        pipeline["action_24class"]["label_map"],
    ]

    for relative_path in expected_files:
        assert (ROOT / relative_path).exists(), relative_path
