from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from badminton_platform.adapters.haoge_court_zones import build_court_geometry
from badminton_platform.contracts import FrameObservation, Provenance


METHOD_ID = "solo_reference_v0"


@dataclass(frozen=True)
class CourtReferenceResult:
    observations: list[FrameObservation]
    summary: dict[str, Any]


def run_court_reference(
    observations: list[FrameObservation],
    reference_file: Path | str,
    config: dict[str, Any] | None = None,
) -> CourtReferenceResult:
    path = Path(reference_file)
    data = _load_reference(path)
    court_info = _points(data.get("court_info"), "court_info", expected_count=6)
    net_info = _points(data.get("net_info"), "net_info", expected_count=4)
    image_shape = _image_shape(data, config or {}, observations, [*court_info, *net_info])
    frame = _frame_index(data.get("frame", 0))
    confidence = _confidence(data.get("confidence", (config or {}).get("confidence", 1.0)))
    homography = _homography(court_info)
    homography_confidence = confidence if homography else 0.0
    court_reference_id = _court_reference_id(court_info, net_info, homography)
    provenance = Provenance(
        producer="court_reference_adapter",
        method_id=METHOD_ID,
        source=str(path),
        config={"reference_file": str(path)},
    )
    court = {
        "schema": METHOD_ID,
        "source": METHOD_ID,
        "frame": frame,
        "court_reference_id": court_reference_id,
        "reference_strategy": "reference_file",
        "sample_frames": [frame],
        "success_frames": [frame],
        "detection_count": 1,
        "consensus_rms_px": 0.0,
        "confidence": confidence,
        "homography": homography,
        "homography_confidence": homography_confidence,
        "court_info": court_info,
        "net_info": net_info,
        "grid_points": _grid_points(court_info),
        "image_shape": image_shape,
        "reference_file": str(path),
        "provenance": provenance.model_dump(mode="json"),
    }
    updated = [observation.model_copy(update={"court": dict(court)}) for observation in observations]
    return CourtReferenceResult(
        observations=updated,
        summary={
            "court_reference_status": "ok",
            "court_reference_count": len(updated),
            "court_reference_source": METHOD_ID,
            "court_reference_frame": frame,
            "court_reference_confidence": confidence,
            "court_reference_homography_confidence": homography_confidence,
            "court_reference_id": court_reference_id,
        },
    )


def _load_reference(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("court reference JSON must be an object")
    return data


def _points(value: Any, key: str, *, expected_count: int) -> list[list[float]]:
    if not isinstance(value, list) or len(value) != expected_count:
        raise ValueError(f"court reference {key} must contain {expected_count} points")
    return [_point(item, f"{key}[{index}]") for index, item in enumerate(value)]


def _point(value: Any, key: str) -> list[float]:
    if isinstance(value, dict):
        x = value.get("x")
        y = value.get("y")
    elif isinstance(value, (list, tuple)) and len(value) >= 2:
        x, y = value[0], value[1]
    else:
        raise ValueError(f"court reference {key} must be [x, y] or an object with x/y")
    if isinstance(x, bool) or isinstance(y, bool) or not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
        raise ValueError(f"court reference {key} must contain numeric x/y")
    return [float(x), float(y)]


def _frame_index(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("court reference frame must be a non-negative integer")
    return value


def _confidence(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0 or value > 1:
        raise ValueError("court reference confidence must be between 0 and 1")
    return float(value)


def _image_shape(
    data: dict[str, Any],
    config: dict[str, Any],
    observations: list[FrameObservation],
    points: list[list[float]],
) -> list[int]:
    configured = config.get("image_shape")
    if configured is not None:
        return _shape(configured, "court_reference.image_shape")
    if data.get("image_shape") is not None:
        return _shape(data["image_shape"], "court reference image_shape")
    if data.get("height") is not None and data.get("width") is not None:
        return _shape([data["height"], data["width"]], "court reference height/width")
    if data.get("image_height") is not None and data.get("image_width") is not None:
        return _shape([data["image_height"], data["image_width"]], "court reference image_height/image_width")
    for observation in observations:
        pose = observation.features.get("pose_coco17")
        if isinstance(pose, dict) and pose.get("image_shape") is not None:
            return _shape(pose["image_shape"], "pose_coco17.image_shape")
    max_x = max((point[0] for point in points), default=0.0)
    max_y = max((point[1] for point in points), default=0.0)
    return [max(0, math.ceil(max_y) + 1), max(0, math.ceil(max_x) + 1)]


def _shape(value: Any, key: str) -> list[int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{key} must be [height, width]")
    height, width = value
    if (
        isinstance(height, bool)
        or isinstance(width, bool)
        or not isinstance(height, int)
        or not isinstance(width, int)
        or height < 0
        or width < 0
    ):
        raise ValueError(f"{key} must contain non-negative integer height/width")
    return [height, width]


def _grid_points(court_info: list[list[float]]) -> list[list[float]]:
    top_left, top_right, mid_left, mid_right, bottom_left, bottom_right = court_info
    rows = [
        (top_left, top_right),
        (_lerp_point(top_left, mid_left, 1 / 3), _lerp_point(top_right, mid_right, 1 / 3)),
        (_lerp_point(top_left, mid_left, 2 / 3), _lerp_point(top_right, mid_right, 2 / 3)),
        (mid_left, mid_right),
        (_lerp_point(mid_left, bottom_left, 1 / 3), _lerp_point(mid_right, bottom_right, 1 / 3)),
        (_lerp_point(mid_left, bottom_left, 2 / 3), _lerp_point(mid_right, bottom_right, 2 / 3)),
        (bottom_left, bottom_right),
    ]
    return [_lerp_point(left, right, ratio) for left, right in rows for ratio in (0.0, 0.25, 0.5, 0.75, 1.0)]


def _homography(court_info: list[list[float]]) -> list[list[float]] | None:
    geometry = build_court_geometry(court_info=court_info)
    if geometry is None:
        return None
    return [[float(value) for value in row] for row in geometry.homography]


def _court_reference_id(
    court_info: list[list[float]],
    net_info: list[list[float]],
    homography: list[list[float]] | None,
) -> str:
    data = {
        "court_info": _rounded_points(court_info),
        "net_info": _rounded_points(net_info),
        "homography": _rounded_matrix(homography or []),
    }
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"court_ref_{hashlib.sha1(encoded).hexdigest()[:12]}"


def _rounded_points(points: list[list[float]]) -> list[list[float]]:
    return [[round(float(value), 6) for value in point[:2]] for point in points]


def _rounded_matrix(rows: list[list[float]]) -> list[list[float]]:
    return [[round(float(value), 9) for value in row] for row in rows]


def _lerp_point(left: list[float], right: list[float], ratio: float) -> list[float]:
    return [
        left[0] + (right[0] - left[0]) * ratio,
        left[1] + (right[1] - left[1]) * ratio,
    ]
