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
    assert pipeline["tracknet_v2"]["root"] == "third_party/tracknet_v2"
    assert pipeline["solo_court_net"]["solo_root"] == "third_party/solo_shuttle_pose"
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
        "third_party/tracknet_v2/models/tracknetv2.py",
        "third_party/solo_shuttle_pose/src/models/CourtDetect.py",
        "third_party/solo_shuttle_pose/src/models/NetDetect.py",
        "third_party/mmaction2/mmaction/apis/inference.py",
        "third_party/mmaction2/projects/ctrgcn/models/ctrgcn.py",
        pipeline["ctrgcn_coco17"]["config"],
        pipeline["ctrgcn_coco17"]["label_map"],
    ]

    for relative_path in expected_files:
        assert (ROOT / relative_path).exists(), relative_path
