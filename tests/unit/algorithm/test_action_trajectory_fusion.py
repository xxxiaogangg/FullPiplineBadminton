from __future__ import annotations

import pytest

from badminton_platform.action.trajectory_fusion import (
    TrajectoryFusionConfig,
    build_trajectory_contexts,
    extract_trajectory_features,
    fuse_action_rows,
)


def test_trajectory_fusion_falls_back_without_shuttle_data():
    shots = [_shot("shot_0001", landing_depth=None)]
    actions = [_action("shot_0001", [("正手推挑球", 0.55), ("反手发球", 0.45)])]

    fused, summary = fuse_action_rows(shots, actions, [], TrajectoryFusionConfig(enabled=True))

    assert summary["fallback_feature_count"] == 1
    assert fused[0]["top_k"][0]["label"] == "正手推挑球"
    diagnostics = fused[0]["metadata"]["trajectory_fusion"]
    assert diagnostics["features"]["usable"] is False
    assert diagnostics["changed_top1"] is False


def test_trajectory_fusion_promotes_landing_consistent_backcourt_candidate():
    shots = [_shot("shot_0001", landing_depth="back")]
    actions = [_action("shot_0001", [("正手搓放网前球", 0.55), ("正手推挑球", 0.45)])]
    observations = [
        _observation(10, 120.0, 120.0, role="top"),
        _observation(11, 160.0, 160.0, role="top"),
        _observation(12, 220.0, 210.0, role="top"),
    ]

    fused, summary = fuse_action_rows(
        shots,
        actions,
        observations,
        TrajectoryFusionConfig(enabled=True, allow_style_top1_change=True),
    )

    assert summary["usable_feature_count"] == 1
    assert summary["changed_top1_count"] == 1
    assert fused[0]["top_k"][0]["label"] == "正手推挑球"
    diagnostics = fused[0]["metadata"]["trajectory_fusion"]
    assert diagnostics["features"]["landing_depth"] == "back"
    assert diagnostics["features"]["visibility_ratio"] == 1.0


def test_trajectory_features_include_hitter_relative_distance():
    shot = _shot("shot_0001", landing_depth="front")
    observations = {
        10: _observation(10, 120.0, 120.0, role="top"),
        11: _observation(11, 122.0, 122.0, role="top"),
        12: _observation(12, 124.0, 124.0, role="top"),
    }
    context = build_trajectory_contexts([shot])["shot_0001"]

    features = extract_trajectory_features(shot, observations, context=context)

    assert features["usable"] is True
    assert features["hitter_role"] == "top"
    assert features["hit_to_hitter_dist_norm"] is not None
    assert features["hit_to_hitter_wrist_dist_norm"] is not None
    assert features["landing_depth"] == "front"


def _shot(shot_id: str, *, landing_depth: str | None) -> dict:
    landing_proxy = None
    if landing_depth is not None:
        landing_proxy = {
            "status": "ok",
            "confidence": 0.8,
            "court": {"x": 0.5, "y": 0.1},
            "zone": {"depth": landing_depth, "lane": "center", "half": "top", "zone_label": f"{landing_depth}_zone"},
        }
    return {
        "shot_id": shot_id,
        "rally_id": "rally_0001",
        "start_frame": 10,
        "hit_frame": 11,
        "end_frame": 12,
        "hitter": {"role": "top"},
        "summary": {"landing_proxy": landing_proxy} if landing_proxy else {},
    }


def _action(shot_id: str, labels: list[tuple[str, float]]) -> dict:
    return {
        "shot_id": shot_id,
        "status": "ok",
        "confidence": labels[0][1],
        "top_k": [{"label": label, "confidence": confidence} for label, confidence in labels],
        "metadata": {},
    }


def _observation(frame_index: int, shuttle_x: float, shuttle_y: float, *, role: str) -> dict:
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
                        "role": role,
                        "bbox": [100.0, 100.0, 160.0, 220.0],
                        "keypoints": [[120.0, 120.0]] * 17,
                        "scores": [0.9] * 17,
                    }
                ],
            }
        },
    }
