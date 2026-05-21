from __future__ import annotations

import numpy as np

from badminton_platform.action.dataset import build_numpy_arrays, load_label_map, synthetic_action_rows
from badminton_platform.action.trajectory_feature_masks import resolve_trajectory_feature_mask
from badminton_platform.action.trajectory_features import build_trajectory_feature_vector, trajectory_feature_names


def test_pose_only_mask_zeros_every_trajectory_feature():
    names = trajectory_feature_names(clip_len=2)
    mask, metadata = resolve_trajectory_feature_mask(names, {"mode": "pose_only"})

    assert metadata["mode"] == "zero"
    assert metadata["kept_count"] == 0
    assert metadata["dropped_count"] == len(names)
    assert float(mask.sum()) == 0.0


def test_shuttle_dynamics_mask_excludes_court_and_player_relative_features():
    names = trajectory_feature_names(clip_len=2)
    mask, metadata = resolve_trajectory_feature_mask(names, {"mode": "shuttle_dynamics"})
    kept = {name for name, value in zip(names, mask) if value > 0.0}

    assert metadata["kept_groups"] == ["shuttle", "velocity", "dynamics"]
    assert "t00_shuttle_x" in kept
    assert "t00_shuttle_evaluated" in kept
    assert "t01_shuttle_vx" in kept
    assert "mean_speed" in kept
    assert "direction_change_cos" in kept
    assert "landing_confidence" in kept
    assert "t00_court_x" not in kept
    assert "landing_court_x" not in kept
    assert "t00_rel_hitter_x" not in kept
    assert "hit_to_opponent_dist" not in kept


def test_court_lite_mask_keeps_court_coordinates_without_player_relative_features():
    names = trajectory_feature_names(clip_len=2)
    mask, metadata = resolve_trajectory_feature_mask(names, {"mode": "court_lite"})
    kept = {name for name, value in zip(names, mask) if value > 0.0}

    assert metadata["kept_groups"] == ["shuttle", "velocity", "dynamics", "court_lite"]
    assert "t00_shuttle_speed" in kept
    assert "t00_court_x" in kept
    assert "landing_court_y" in kept
    assert "hit_court_x" in kept
    assert "t00_rel_opponent_y" not in kept
    assert "hitter_to_opponent_dist" not in kept


def test_build_numpy_arrays_applies_mask_without_changing_trajectory_dim():
    rows = synthetic_action_rows(count=4, clip_len=3)
    labels = load_label_map()

    full = build_numpy_arrays(rows, label_map=labels, clip_len=3)
    pose_only = build_numpy_arrays(rows, label_map=labels, clip_len=3, trajectory_feature_mask={"mode": "pose_only"})
    pose_traj = build_numpy_arrays(rows, label_map=labels, clip_len=3, trajectory_feature_mask={"mode": "shuttle_dynamics"})

    assert pose_only["trajectory"].shape == full["trajectory"].shape
    assert pose_traj["trajectory"].shape == full["trajectory"].shape
    assert np.count_nonzero(pose_only["trajectory"]) == 0
    assert pose_only["trajectory_feature_mask"]["mode"] == "zero"

    names = list(full["trajectory_feature_names"])
    court_index = names.index("t00_court_x")
    shuttle_index = names.index("t00_shuttle_x")
    assert np.count_nonzero(pose_traj["trajectory"][:, court_index]) == 0
    assert np.count_nonzero(pose_traj["trajectory"][:, shuttle_index]) > 0


def test_pixel_shuttle_coordinates_are_normalized_to_pose_scale():
    labels = load_label_map()
    rows = synthetic_action_rows(count=1, clip_len=3)
    rows[0]["frames"] = [
        {"shuttle": {"xy": [100.0, 50.0], "confidence": 0.9, "visible": True, "image_shape": [100, 200]}},
        {"shuttle": {"xy": [120.0, 60.0], "confidence": 0.9, "visible": True, "image_shape": [100, 200]}},
        {"shuttle": {"xy": [140.0, 70.0], "confidence": 0.9, "visible": True, "image_shape": [100, 200]}},
    ]

    arrays = build_numpy_arrays(rows, label_map=labels, clip_len=3, trajectory_feature_mask={"mode": "shuttle_dynamics"})
    names = list(arrays["trajectory_feature_names"])

    assert np.isclose(arrays["trajectory"][0, names.index("t00_shuttle_x")], 0.5)
    assert np.isclose(arrays["trajectory"][0, names.index("t00_shuttle_y")], 0.5)
    assert np.isclose(arrays["trajectory"][0, names.index("t01_shuttle_vx")], 0.1)


def test_trajectory_features_ignore_unevaluated_window_edges_for_visibility_and_dynamics():
    sample = {
        "hit_index": 2,
        "frames": [
            {"shuttle": {"xy": [0.9, 0.9], "confidence": 0.0, "visible": False, "evaluated": False}},
            {"shuttle": {"xy": [0.1, 0.1], "confidence": 0.8, "visible": True, "evaluated": True}},
            {"shuttle": {"xy": [0.2, 0.2], "confidence": 0.9, "visible": True, "evaluated": True}},
            {"shuttle": {"xy": [0.3, 0.3], "confidence": 0.7, "visible": False, "evaluated": True}},
            {"shuttle": {"xy": [0.0, 0.0], "confidence": 0.0, "visible": False, "evaluated": False}},
        ],
    }
    names = trajectory_feature_names(clip_len=5)
    vector = build_trajectory_feature_vector(sample, clip_len=5)

    assert np.isclose(vector[names.index("visibility_ratio")], 2 / 3)
    assert np.isclose(vector[names.index("t00_shuttle_evaluated")], 0.0)
    assert np.isclose(vector[names.index("t01_shuttle_evaluated")], 1.0)
    assert np.isclose(vector[names.index("t01_shuttle_vx")], 0.0)
    assert np.isclose(vector[names.index("t02_shuttle_vx")], 0.1)
    assert np.isclose(vector[names.index("t03_shuttle_vx")], 0.0)
    assert np.isclose(vector[names.index("mean_speed")], np.sqrt(0.02))
    assert np.isclose(vector[names.index("max_speed")], np.sqrt(0.02))
