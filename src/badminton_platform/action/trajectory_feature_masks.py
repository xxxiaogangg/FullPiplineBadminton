from __future__ import annotations

from typing import Any

import numpy as np


MASK_MODES = ("full", "zero", "shuttle_dynamics", "court_lite")


def apply_trajectory_feature_mask(trajectory: np.ndarray, feature_names: list[str], config: Any) -> tuple[np.ndarray, dict[str, Any]]:
    mask, metadata = resolve_trajectory_feature_mask(feature_names, config)
    if trajectory.ndim != 2:
        raise ValueError(f"trajectory must be NxD, got {trajectory.shape}")
    if trajectory.shape[1] != mask.shape[0]:
        raise ValueError(f"trajectory dim {trajectory.shape[1]} does not match mask dim {mask.shape[0]}")
    return (trajectory * mask.reshape(1, -1).astype(trajectory.dtype)).astype(np.float32), metadata


def resolve_trajectory_feature_mask(feature_names: list[str], config: Any) -> tuple[np.ndarray, dict[str, Any]]:
    mode = _mask_mode(config)
    keep = np.asarray([_keeps_feature(name, mode) for name in feature_names], dtype=np.float32)
    kept_indices = np.flatnonzero(keep > 0.0).astype(int).tolist()
    metadata = {
        "mode": mode,
        "dim": len(feature_names),
        "kept_count": len(kept_indices),
        "dropped_count": len(feature_names) - len(kept_indices),
        "kept_indices": kept_indices,
        "kept_groups": _kept_groups(mode),
    }
    return keep, metadata


def _mask_mode(config: Any) -> str:
    if config is None:
        return "full"
    if isinstance(config, str):
        mode = config
    elif isinstance(config, dict):
        if config.get("enabled") is False:
            return "full"
        mode = str(config.get("mode", "full"))
    else:
        raise ValueError("trajectory_feature_mask must be a string or object")
    aliases = {
        "all": "full",
        "none": "zero",
        "all_zero": "zero",
        "pose_only": "zero",
        "traj": "shuttle_dynamics",
        "trajectory": "shuttle_dynamics",
        "non_court": "shuttle_dynamics",
        "shuttle": "shuttle_dynamics",
        "shuttle_velocity_dynamics": "shuttle_dynamics",
        "pose_traj": "shuttle_dynamics",
        "court": "court_lite",
        "pose_traj_court_lite": "court_lite",
    }
    mode = aliases.get(mode.strip().lower().replace("-", "_"), mode.strip().lower().replace("-", "_"))
    if mode not in MASK_MODES:
        raise ValueError(f"unknown trajectory feature mask mode: {mode!r}; expected one of {MASK_MODES}")
    return mode


def _keeps_feature(name: str, mode: str) -> bool:
    if mode == "full":
        return True
    if mode == "zero":
        return False
    base = _base_feature_name(name)
    if _is_shuttle_dynamics(base):
        return True
    if mode == "court_lite" and _is_court_lite(base):
        return True
    return False


def _base_feature_name(name: str) -> str:
    if len(name) > 4 and name[0] == "t" and name[1:3].isdigit() and name[3] == "_":
        return name[4:]
    return name


def _is_shuttle_dynamics(name: str) -> bool:
    return name in {
        "shuttle_x",
        "shuttle_y",
        "shuttle_conf",
        "shuttle_visible",
        "shuttle_evaluated",
        "shuttle_vx",
        "shuttle_vy",
        "shuttle_speed",
        "shuttle_ax",
        "shuttle_ay",
        "shuttle_accel",
        "visibility_ratio",
        "mean_confidence",
        "mean_speed",
        "max_speed",
        "mean_accel",
        "max_accel",
        "pre_dx",
        "pre_dy",
        "pre_speed",
        "post_dx",
        "post_dy",
        "post_speed",
        "direction_change_cos",
        "landing_confidence",
        "is_first_rally_shot",
    }


def _is_court_lite(name: str) -> bool:
    return name in {
        "court_x",
        "court_y",
        "landing_court_x",
        "landing_court_y",
        "hit_court_x",
        "hit_court_y",
    }


def _kept_groups(mode: str) -> list[str]:
    if mode == "full":
        return ["all"]
    if mode == "zero":
        return []
    if mode == "shuttle_dynamics":
        return ["shuttle", "velocity", "dynamics"]
    return ["shuttle", "velocity", "dynamics", "court_lite"]
