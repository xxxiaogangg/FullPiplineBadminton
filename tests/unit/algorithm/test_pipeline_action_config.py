from __future__ import annotations

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[3]
ACTION_PIPELINES = [
    ROOT / "configs" / "pipelines" / "baseline_bwf_tracknet_pose_action.yaml",
    ROOT / "configs" / "pipelines" / "baseline_bwf_tracknet_pose_action_stabilized.yaml",
    ROOT / "configs" / "pipelines" / "baseline_bwf_tracknet_pose_action_stabilized_10.yaml",
]


def test_action_pipelines_use_exp8_group24_configuration() -> None:
    for config_path in ACTION_PIPELINES:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        action_config = config["pipeline"]["ctrgcn_coco17"]

        assert action_config["config"] == "../2DActionRecognition/TrainingFileCOCO17/ctrgcn_exp8_cb_focal/ctrgcn_badminton.py"
        assert (
            action_config["checkpoint"]
            == "../2DActionRecognition/TrainingFileCOCO17/ctrgcn_exp8_cb_focal/best_acc_mean1_epoch_70.pth"
        )
        assert (
            action_config["label_map"]
            == "../2DActionRecognition/TrainingFileCOCO17/ctrgcn_exp6_group24/label_map_minor_group24.txt"
        )
