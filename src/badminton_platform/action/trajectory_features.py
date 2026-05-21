from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


SEQUENCE_FEATURES = (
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
    "court_x",
    "court_y",
    "rel_hitter_x",
    "rel_hitter_y",
    "rel_opponent_x",
    "rel_opponent_y",
    "rel_hitter_wrist_dist",
)

GLOBAL_FEATURES = (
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
    "landing_court_x",
    "landing_court_y",
    "landing_confidence",
    "hit_court_x",
    "hit_court_y",
    "hit_to_hitter_dx",
    "hit_to_hitter_dy",
    "hit_to_hitter_dist",
    "hit_to_opponent_dx",
    "hit_to_opponent_dy",
    "hit_to_opponent_dist",
    "hit_to_hitter_wrist_dist",
    "hitter_wrist_dist",
    "opponent_wrist_dist",
    "hitter_to_opponent_dist",
    "is_first_rally_shot",
)


@dataclass(frozen=True)
class TrajectoryFeatureSpec:
    clip_len: int = 30

    @property
    def names(self) -> list[str]:
        names: list[str] = []
        for frame_index in range(self.clip_len):
            names.extend(f"t{frame_index:02d}_{name}" for name in SEQUENCE_FEATURES)
        names.extend(GLOBAL_FEATURES)
        return names


def trajectory_feature_names(clip_len: int = 30) -> list[str]:
    return TrajectoryFeatureSpec(clip_len=clip_len).names


def build_trajectory_feature_vector(sample: dict[str, Any], *, clip_len: int = 30) -> np.ndarray:
    """Build fixed trajectory/court/player-relative features for one action sample.

    The input format is deliberately permissive because the pose/data agent may
    publish either compact arrays or frame-observation rows. Missing values are
    encoded as zeros with visibility/confidence channels carrying the quality.
    """

    frames = _frame_rows(sample, clip_len=clip_len)
    shuttle = np.zeros((clip_len, 4), dtype=np.float32)
    court_xy = np.zeros((clip_len, 2), dtype=np.float32)
    hitter = np.zeros((clip_len, 2), dtype=np.float32)
    opponent = np.zeros((clip_len, 2), dtype=np.float32)
    hitter_wrist_dist = np.zeros((clip_len,), dtype=np.float32)

    for index, frame in enumerate(frames[:clip_len]):
        shuttle[index] = _shuttle_xy_conf_visible(frame)
        court = _court_xy(frame, shuttle[index, :2])
        if court is not None:
            court_xy[index] = court
        hitter_center, opponent_center = _player_centers(frame, sample)
        if hitter_center is not None:
            hitter[index] = hitter_center
        if opponent_center is not None:
            opponent[index] = opponent_center
        hitter_wrist_dist[index] = _wrist_distance(frame, role=_hitter_role(sample)) or 0.0

    evaluated = np.asarray([_shuttle_evaluated(frame) for frame in frames[:clip_len]], dtype=bool)
    visible = shuttle[:, 3] > 0.0
    valid = evaluated & visible
    xy = shuttle[:, :2]
    conf = shuttle[:, 2]
    velocity, velocity_valid = _diff_with_padding_mask(xy, valid)
    acceleration, acceleration_valid = _diff_with_padding_mask(velocity, velocity_valid)
    speed = np.linalg.norm(velocity, axis=1)
    accel = np.linalg.norm(acceleration, axis=1)
    rel_hitter = xy - hitter
    rel_opponent = xy - opponent

    sequence = np.column_stack(
        [
            xy[:, 0],
            xy[:, 1],
            conf,
            shuttle[:, 3],
            evaluated.astype(np.float32),
            velocity[:, 0],
            velocity[:, 1],
            speed,
            acceleration[:, 0],
            acceleration[:, 1],
            accel,
            court_xy[:, 0],
            court_xy[:, 1],
            rel_hitter[:, 0],
            rel_hitter[:, 1],
            rel_opponent[:, 0],
            rel_opponent[:, 1],
            hitter_wrist_dist,
        ]
    )

    hit_index = _hit_index(sample, clip_len=clip_len)
    pre_vector = _window_direction(xy, valid, end=hit_index, before=True)
    post_vector = _window_direction(xy, valid, end=hit_index, before=False)
    direction_change = _cosine(pre_vector, post_vector)
    landing_x, landing_y, landing_conf = _landing_proxy(sample)
    hit_court = court_xy[hit_index] if 0 <= hit_index < clip_len else np.zeros((2,), dtype=np.float32)
    hit_to_hitter = rel_hitter[hit_index] if 0 <= hit_index < clip_len else np.zeros((2,), dtype=np.float32)
    hit_to_opponent = rel_opponent[hit_index] if 0 <= hit_index < clip_len else np.zeros((2,), dtype=np.float32)
    opponent_wrist_dist = _wrist_distance(frames[hit_index], role=_opponent_role(_hitter_role(sample))) if frames else None
    hitter_to_opponent = float(np.linalg.norm(hitter[hit_index] - opponent[hit_index])) if frames else 0.0

    global_values = np.array(
        [
            float(valid.sum() / evaluated.sum()) if evaluated.any() else 0.0,
            float(conf[valid].mean()) if valid.any() else 0.0,
            float(speed[velocity_valid].mean()) if velocity_valid.any() else 0.0,
            float(speed[velocity_valid].max()) if velocity_valid.any() else 0.0,
            float(accel[acceleration_valid].mean()) if acceleration_valid.any() else 0.0,
            float(accel[acceleration_valid].max()) if acceleration_valid.any() else 0.0,
            float(pre_vector[0]),
            float(pre_vector[1]),
            float(np.linalg.norm(pre_vector)),
            float(post_vector[0]),
            float(post_vector[1]),
            float(np.linalg.norm(post_vector)),
            direction_change,
            landing_x,
            landing_y,
            landing_conf,
            float(hit_court[0]),
            float(hit_court[1]),
            float(hit_to_hitter[0]),
            float(hit_to_hitter[1]),
            float(np.linalg.norm(hit_to_hitter)),
            float(hit_to_opponent[0]),
            float(hit_to_opponent[1]),
            float(np.linalg.norm(hit_to_opponent)),
            float(hitter_wrist_dist[hit_index]) if 0 <= hit_index < clip_len else 0.0,
            float(hitter_wrist_dist[hit_index]) if 0 <= hit_index < clip_len else 0.0,
            float(opponent_wrist_dist or 0.0),
            hitter_to_opponent,
            1.0 if _rally_shot_index(sample) == 1 else 0.0,
        ],
        dtype=np.float32,
    )
    vector = np.concatenate([sequence.reshape(-1), global_values]).astype(np.float32)
    vector[~np.isfinite(vector)] = 0.0
    return vector


def build_pose_tensor(sample: dict[str, Any], *, clip_len: int = 30, num_joints: int = 17) -> np.ndarray:
    keypoints = _first(sample, "keypoint", "keypoints", "pose", "pose_coco17")
    if isinstance(keypoints, dict):
        keypoints = keypoints.get("keypoint", keypoints.get("keypoints", keypoints.get("points")))
    array = np.asarray(keypoints if keypoints is not None else [], dtype=np.float32)
    if array.ndim == 4:
        array = array[0]
    if array.ndim != 3:
        return np.zeros((clip_len, num_joints, 3), dtype=np.float32)
    if array.shape[-1] == 2:
        scores = np.ones((*array.shape[:-1], 1), dtype=np.float32)
        array = np.concatenate([array, scores], axis=-1)
    output = np.zeros((clip_len, num_joints, 3), dtype=np.float32)
    length = min(clip_len, array.shape[0])
    joints = min(num_joints, array.shape[1])
    output[:length, :joints, : min(3, array.shape[2])] = array[:length, :joints, :3]
    output[~np.isfinite(output)] = 0.0
    return output


def _frame_rows(sample: dict[str, Any], *, clip_len: int) -> list[dict[str, Any]]:
    frames = _first(sample, "frames", "observations", "frame_observations")
    if isinstance(frames, list):
        rows = [row for row in frames if isinstance(row, dict)]
    else:
        rows = []
    if not rows:
        shuttle = _first(sample, "shuttle", "shuttle_track", "trajectory")
        if isinstance(shuttle, list):
            rows = [{"shuttle": row} if isinstance(row, dict) else {"shuttle": row} for row in shuttle]
    while len(rows) < clip_len:
        rows.append({})
    return rows[:clip_len]


def _shuttle_xy_conf_visible(frame: dict[str, Any]) -> np.ndarray:
    shuttle = frame.get("shuttle", frame)
    if not isinstance(shuttle, dict):
        if isinstance(shuttle, (list, tuple)) and len(shuttle) >= 2:
            return np.array([_float(shuttle[0]), _float(shuttle[1]), 1.0, 1.0], dtype=np.float32)
        return np.zeros((4,), dtype=np.float32)
    x, y = _xy(shuttle)
    x, y = _normalise_xy_if_pixel(x, y, _image_shape(frame))
    visible = 1.0 if bool(shuttle.get("visible", x is not None and y is not None)) else 0.0
    conf = _float(shuttle.get("confidence", shuttle.get("conf", shuttle.get("score", visible))))
    return np.array([_float(x), _float(y), conf, visible], dtype=np.float32)


def _shuttle_evaluated(frame: dict[str, Any]) -> bool:
    shuttle = frame.get("shuttle", frame)
    if not isinstance(shuttle, dict):
        return isinstance(shuttle, (list, tuple)) and len(shuttle) >= 2
    if not shuttle:
        return False
    if "evaluated" in shuttle:
        return bool(shuttle.get("evaluated"))
    return any(key in shuttle for key in ("visible", "xy", "x", "y", "confidence", "conf", "score"))


def _court_xy(frame: dict[str, Any], xy: np.ndarray) -> np.ndarray | None:
    shuttle = frame.get("shuttle") if isinstance(frame.get("shuttle"), dict) else frame
    for payload in (shuttle, frame.get("court"), frame):
        if not isinstance(payload, dict):
            continue
        value = payload.get("court_xy") or payload.get("court_normalized_xy")
        if isinstance(value, (list, tuple)) and len(value) >= 2:
            return np.array([_float(value[0]), _float(value[1])], dtype=np.float32)
    image_shape = _image_shape(frame)
    if image_shape is None:
        return None
    height, width = image_shape
    if width <= 0 or height <= 0:
        return None
    if abs(float(xy[0])) <= 1.5 and abs(float(xy[1])) <= 1.5:
        return xy.astype(np.float32)
    return np.array([xy[0] / width, xy[1] / height], dtype=np.float32)


def _player_centers(frame: dict[str, Any], sample: dict[str, Any]) -> tuple[np.ndarray | None, np.ndarray | None]:
    role = _hitter_role(sample)
    opponent = _opponent_role(role)
    return _role_center(frame, role), _role_center(frame, opponent)


def _role_center(frame: dict[str, Any], role: str | None) -> np.ndarray | None:
    if role is None:
        return None
    pose = _pose_instance(frame, role)
    if pose is None:
        return None
    bbox = pose.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        return np.array([(_float(bbox[0]) + _float(bbox[2])) / 2.0, (_float(bbox[1]) + _float(bbox[3])) / 2.0], dtype=np.float32)
    keypoints = pose.get("keypoints", pose.get("points"))
    if isinstance(keypoints, list) and keypoints:
        points = np.asarray([point[:2] for point in keypoints if isinstance(point, (list, tuple)) and len(point) >= 2], dtype=np.float32)
        if points.size:
            return points.mean(axis=0).astype(np.float32)
    return None


def _wrist_distance(frame: dict[str, Any], *, role: str | None) -> float | None:
    pose = _pose_instance(frame, role)
    if pose is None:
        return None
    keypoints = pose.get("keypoints", pose.get("points"))
    if not isinstance(keypoints, list) or len(keypoints) <= 10:
        return None
    left = keypoints[9]
    right = keypoints[10]
    if not (_is_xy(left) and _is_xy(right)):
        return None
    image_shape = _image_shape(frame)
    diag = math.hypot(float(image_shape[1]), float(image_shape[0])) if image_shape else 1.0
    return math.dist((_float(left[0]), _float(left[1])), (_float(right[0]), _float(right[1]))) / max(diag, 1e-6)


def _pose_instance(frame: dict[str, Any], role: str | None) -> dict[str, Any] | None:
    features = frame.get("features") if isinstance(frame.get("features"), dict) else frame
    pose = features.get("pose_coco17") if isinstance(features, dict) else None
    if not isinstance(pose, dict):
        pose = frame.get("pose_coco17") if isinstance(frame.get("pose_coco17"), dict) else None
    if not isinstance(pose, dict):
        return None
    instances = pose.get("instances")
    if not isinstance(instances, list):
        return None
    for instance in instances:
        if isinstance(instance, dict) and instance.get("role") == role:
            return instance
    return None


def _diff_with_padding(values: np.ndarray) -> np.ndarray:
    if values.shape[0] == 0:
        return values
    diff = np.zeros_like(values, dtype=np.float32)
    diff[1:] = values[1:] - values[:-1]
    return diff


def _diff_with_padding_mask(values: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if values.shape[0] == 0:
        return values, valid
    diff = np.zeros_like(values, dtype=np.float32)
    diff_valid = np.zeros((values.shape[0],), dtype=bool)
    if values.shape[0] > 1:
        pair_valid = valid[1:] & valid[:-1]
        diff[1:][pair_valid] = values[1:][pair_valid] - values[:-1][pair_valid]
        diff_valid[1:] = pair_valid
    return diff, diff_valid


def _window_direction(xy: np.ndarray, valid: np.ndarray, *, end: int, before: bool) -> np.ndarray:
    indices = np.flatnonzero(valid)
    if indices.size < 2:
        return np.zeros((2,), dtype=np.float32)
    if before:
        selected = indices[indices <= end]
        selected = selected[-2:] if selected.size >= 2 else indices[:2]
    else:
        selected = indices[indices >= end]
        selected = selected[:2] if selected.size >= 2 else indices[-2:]
    if selected.size < 2:
        return np.zeros((2,), dtype=np.float32)
    return (xy[selected[-1]] - xy[selected[0]]).astype(np.float32)


def _cosine(first: np.ndarray, second: np.ndarray) -> float:
    denom = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denom <= 1e-6:
        return 0.0
    return float(np.dot(first, second) / denom)


def _landing_proxy(sample: dict[str, Any]) -> tuple[float, float, float]:
    landing = sample.get("landing_proxy")
    if not isinstance(landing, dict):
        summary = sample.get("summary")
        landing = summary.get("landing_proxy") if isinstance(summary, dict) else None
    if not isinstance(landing, dict):
        return 0.0, 0.0, 0.0
    court = landing.get("court") if isinstance(landing.get("court"), dict) else landing
    return _float(court.get("x")), _float(court.get("y")), _float(landing.get("confidence", 0.0))


def _hit_index(sample: dict[str, Any], *, clip_len: int) -> int:
    for key in ("hit_index", "hit_frame_offset"):
        value = sample.get(key)
        if value is not None:
            return max(0, min(clip_len - 1, int(value)))
    start = sample.get("start_frame")
    hit = sample.get("hit_frame")
    if start is not None and hit is not None:
        return max(0, min(clip_len - 1, int(hit) - int(start)))
    return clip_len // 2


def _rally_shot_index(sample: dict[str, Any]) -> int | None:
    value = sample.get("rally_shot_index")
    if value is None and isinstance(sample.get("context"), dict):
        value = sample["context"].get("rally_shot_index")
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _hitter_role(sample: dict[str, Any]) -> str | None:
    hitter = sample.get("hitter")
    if isinstance(hitter, dict):
        role = hitter.get("role", hitter.get("role_hint"))
        if role in {"top", "bottom"}:
            return str(role)
    role = sample.get("hitter_role")
    return str(role) if role in {"top", "bottom"} else None


def _opponent_role(role: str | None) -> str | None:
    if role == "top":
        return "bottom"
    if role == "bottom":
        return "top"
    return None


def _image_shape(frame: dict[str, Any]) -> tuple[int, int] | None:
    for payload in (frame.get("shuttle"), frame.get("features"), frame.get("court"), frame):
        if not isinstance(payload, dict):
            continue
        value = payload.get("image_shape")
        if isinstance(value, (list, tuple)) and len(value) >= 2:
            return int(value[0]), int(value[1])
        pose = payload.get("pose_coco17")
        if isinstance(pose, dict) and isinstance(pose.get("image_shape"), (list, tuple)):
            return int(pose["image_shape"][0]), int(pose["image_shape"][1])
    return None


def _first(row: dict[str, Any], *names: str) -> Any:
    for name in names:
        if name in row:
            return row[name]
    return None


def _xy(payload: dict[str, Any]) -> tuple[float | None, float | None]:
    value = payload.get("xy")
    if _is_xy(value):
        return _float(value[0]), _float(value[1])
    return _maybe_float(payload.get("x")), _maybe_float(payload.get("y"))


def _normalise_xy_if_pixel(x: float | None, y: float | None, image_shape: tuple[int, int] | None) -> tuple[float | None, float | None]:
    if x is None or y is None or image_shape is None:
        return x, y
    if abs(float(x)) <= 1.5 and abs(float(y)) <= 1.5:
        return x, y
    height, width = image_shape
    if width <= 0 or height <= 0:
        return x, y
    return float(x) / float(width), float(y) / float(height)


def _is_xy(value: Any) -> bool:
    return isinstance(value, (list, tuple)) and len(value) >= 2 and value[0] is not None and value[1] is not None


def _maybe_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _float(value: Any) -> float:
    result = _maybe_float(value)
    return result if result is not None else 0.0
