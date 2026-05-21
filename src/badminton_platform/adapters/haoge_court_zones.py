from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


METHOD_ID = "haoge_court_zones_v0"

HAOGE_COURT_WIDTH = 606.0
HAOGE_COURT_HEIGHT = 1340.0
HAOGE_SINGLE_DOUBLE_GAP = 46.0
HAOGE_LONG_SERVICE_GAP = 76.0
HAOGE_SHORT_SERVICE_FROM_BASELINE = 468.0

LEFT_INNER_X = HAOGE_SINGLE_DOUBLE_GAP / HAOGE_COURT_WIDTH
RIGHT_INNER_X = 1.0 - LEFT_INNER_X
TOP_LONG_SERVICE_Y = HAOGE_LONG_SERVICE_GAP / HAOGE_COURT_HEIGHT
BOTTOM_LONG_SERVICE_Y = 1.0 - TOP_LONG_SERVICE_Y
TOP_SHORT_SERVICE_Y = HAOGE_SHORT_SERVICE_FROM_BASELINE / HAOGE_COURT_HEIGHT
BOTTOM_SHORT_SERVICE_Y = 1.0 - TOP_SHORT_SERVICE_Y
NET_Y = 0.5

_EPSILON = 1e-9
_COURT_TOLERANCE = 1e-6


@dataclass(frozen=True)
class CourtZone:
    id: int
    label: str
    bounds: tuple[float, float, float, float]

    @property
    def area(self) -> float:
        left, top, right, bottom = self.bounds
        return max(0.0, right - left) * max(0.0, bottom - top)

    def contains(self, x: float, y: float, *, tolerance: float = _COURT_TOLERANCE) -> bool:
        left, top, right, bottom = self.bounds
        return (left - tolerance) <= x <= (right + tolerance) and (top - tolerance) <= y <= (bottom + tolerance)

    def as_dict(self) -> dict[str, Any]:
        left, top, right, bottom = self.bounds
        return {
            "id": self.id,
            "label": self.label,
            "bounds": {"left": left, "top": top, "right": right, "bottom": bottom},
        }


@dataclass(frozen=True)
class CourtGeometry:
    homography: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]

    def normalize(self, point: Any) -> dict[str, float] | None:
        source = _point(point)
        if source is None:
            return None
        x, y = _project(self.homography, source)
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        if x < -_COURT_TOLERANCE or x > 1.0 + _COURT_TOLERANCE:
            return None
        if y < -_COURT_TOLERANCE or y > 1.0 + _COURT_TOLERANCE:
            return None
        return {"x": _clamp01(x), "y": _clamp01(y)}

    def locate(self, point: Any) -> dict[str, Any] | None:
        normalized = self.normalize(point)
        if normalized is None:
            return None
        return classify_normalized_point(normalized["x"], normalized["y"])


HAOGE_REFERENCE_ZONES: tuple[CourtZone, ...] = (
    CourtZone(1, "doubles_court", (0.0, 0.0, 1.0, 1.0)),
    CourtZone(2, "singles_court", (LEFT_INNER_X, 0.0, RIGHT_INNER_X, 1.0)),
    CourtZone(3, "right_wide_court", (LEFT_INNER_X, 0.0, 1.0, 1.0)),
    CourtZone(4, "left_wide_court", (0.0, 0.0, RIGHT_INNER_X, 1.0)),
    CourtZone(5, "service_corridor", (0.0, TOP_LONG_SERVICE_Y, 1.0, BOTTOM_LONG_SERVICE_Y)),
    CourtZone(6, "lower_long_court", (0.0, TOP_LONG_SERVICE_Y, 1.0, 1.0)),
    CourtZone(7, "upper_long_court", (0.0, 0.0, 1.0, BOTTOM_LONG_SERVICE_Y)),
    CourtZone(8, "right_doubles_alley", (RIGHT_INNER_X, 0.0, 1.0, 1.0)),
    CourtZone(9, "left_doubles_alley", (0.0, 0.0, LEFT_INNER_X, 1.0)),
    CourtZone(10, "top_left_back_half", (0.0, 0.0, 0.5, TOP_SHORT_SERVICE_Y)),
    CourtZone(11, "top_right_back_half", (0.5, 0.0, 1.0, TOP_SHORT_SERVICE_Y)),
    CourtZone(12, "bottom_left_back_half", (0.0, BOTTOM_SHORT_SERVICE_Y, 0.5, 1.0)),
    CourtZone(13, "bottom_right_back_half", (0.5, BOTTOM_SHORT_SERVICE_Y, 1.0, 1.0)),
    CourtZone(14, "bottom_rear_strip", (0.0, BOTTOM_LONG_SERVICE_Y, 1.0, 1.0)),
    CourtZone(15, "top_rear_strip", (0.0, 0.0, 1.0, TOP_LONG_SERVICE_Y)),
    CourtZone(16, "top_service_band", (0.0, TOP_LONG_SERVICE_Y, 1.0, TOP_SHORT_SERVICE_Y)),
    CourtZone(17, "bottom_service_band", (0.0, BOTTOM_SHORT_SERVICE_Y, 1.0, BOTTOM_LONG_SERVICE_Y)),
    CourtZone(18, "bottom_back_half", (0.0, BOTTOM_SHORT_SERVICE_Y, 1.0, 1.0)),
    CourtZone(19, "top_back_half", (0.0, 0.0, 1.0, TOP_SHORT_SERVICE_Y)),
    CourtZone(20, "bottom_left_service_box", (0.0, BOTTOM_SHORT_SERVICE_Y, 0.5, BOTTOM_LONG_SERVICE_Y)),
    CourtZone(21, "bottom_right_service_box", (0.5, BOTTOM_SHORT_SERVICE_Y, 1.0, BOTTOM_LONG_SERVICE_Y)),
    CourtZone(22, "top_left_service_box", (0.0, TOP_LONG_SERVICE_Y, 0.5, TOP_SHORT_SERVICE_Y)),
    CourtZone(23, "top_right_service_box", (0.5, TOP_LONG_SERVICE_Y, 1.0, TOP_SHORT_SERVICE_Y)),
)

_ZONE_PRIORITY = {
    zone_id: priority
    for priority, zone_id in enumerate(
        (
            9,
            8,
            15,
            14,
            22,
            23,
            20,
            21,
            10,
            11,
            12,
            13,
            16,
            17,
            19,
            18,
            5,
            2,
            4,
            3,
            6,
            7,
            1,
        )
    )
}


def build_court_geometry(
    *,
    court_info: Sequence[Any] | None = None,
    grid_points: Sequence[Any] | None = None,
    homography: Sequence[Any] | None = None,
    corners: Sequence[Any] | None = None,
) -> CourtGeometry | None:
    matrix = _homography_matrix(homography)
    if matrix is not None:
        return CourtGeometry(homography=matrix)
    court_corners = _corners_from_court_info(court_info) if court_info is not None else None
    if court_corners is None and grid_points is not None:
        court_corners = _corners_from_grid_points(grid_points)
    if court_corners is None and corners is not None:
        court_corners = _corners_from_payload(corners)
    if court_corners is None:
        return None
    matrix = _homography(court_corners, ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))
    if matrix is None:
        return None
    return CourtGeometry(homography=matrix)


def build_court_geometry_from_payload(court: Mapping[str, Any] | None) -> CourtGeometry | None:
    if not isinstance(court, Mapping):
        return None
    return build_court_geometry(
        homography=court.get("homography"),
        court_info=court.get("court_info"),
        grid_points=court.get("grid_points"),
        corners=court.get("corners"),
    )


def normalize_court_point(
    point: Any,
    *,
    court_info: Sequence[Any] | None = None,
    grid_points: Sequence[Any] | None = None,
    homography: Sequence[Any] | None = None,
    corners: Sequence[Any] | None = None,
) -> dict[str, float] | None:
    geometry = build_court_geometry(
        court_info=court_info,
        grid_points=grid_points,
        homography=homography,
        corners=corners,
    )
    if geometry is None:
        return None
    return geometry.normalize(point)


def normalize_court_payload_point(point: Any, court: Mapping[str, Any] | None) -> dict[str, float] | None:
    geometry = build_court_geometry_from_payload(court)
    if geometry is None:
        return None
    return geometry.normalize(point)


def locate_court_point(
    point: Any,
    *,
    court_info: Sequence[Any] | None = None,
    grid_points: Sequence[Any] | None = None,
    homography: Sequence[Any] | None = None,
    corners: Sequence[Any] | None = None,
) -> dict[str, Any] | None:
    geometry = build_court_geometry(
        court_info=court_info,
        grid_points=grid_points,
        homography=homography,
        corners=corners,
    )
    if geometry is None:
        return None
    return geometry.locate(point)


def locate_court_payload_point(point: Any, court: Mapping[str, Any] | None) -> dict[str, Any] | None:
    geometry = build_court_geometry_from_payload(court)
    if geometry is None:
        return None
    return geometry.locate(point)


def classify_normalized_point(x: float, y: float) -> dict[str, Any] | None:
    if not _inside_unit_court(x, y):
        return None
    x = _clamp01(float(x))
    y = _clamp01(float(y))
    matches = tuple(zone for zone in HAOGE_REFERENCE_ZONES if zone.contains(x, y))
    if not matches:
        return None
    primary = min(matches, key=lambda zone: (_ZONE_PRIORITY.get(zone.id, 999), zone.area, zone.id))
    tactical = _tactical_zone(x, y)
    return {
        "schema": METHOD_ID,
        "normalized": {"x": x, "y": y},
        "zone_id": primary.id,
        "zone_label": primary.label,
        "matching_zone_ids": [zone.id for zone in matches],
        "matching_zone_labels": [zone.label for zone in matches],
        **tactical,
    }


def reference_zones() -> list[dict[str, Any]]:
    return [zone.as_dict() for zone in HAOGE_REFERENCE_ZONES]


def _corners_from_court_info(court_info: Sequence[Any] | None) -> tuple[tuple[float, float], ...] | None:
    if not isinstance(court_info, Sequence) or len(court_info) < 6:
        return None
    top_left = _point(court_info[0])
    top_right = _point(court_info[1])
    bottom_left = _point(court_info[4])
    bottom_right = _point(court_info[5])
    if None in (top_left, top_right, bottom_left, bottom_right):
        return None
    return (top_left, top_right, bottom_right, bottom_left)


def _corners_from_grid_points(grid_points: Sequence[Any] | None) -> tuple[tuple[float, float], ...] | None:
    if not isinstance(grid_points, Sequence):
        return None
    column_count = _grid_column_count(len(grid_points))
    if column_count is None:
        return None
    row_count = len(grid_points) // column_count
    top_left = _point(grid_points[0])
    top_right = _point(grid_points[column_count - 1])
    bottom_left = _point(grid_points[(row_count - 1) * column_count])
    bottom_right = _point(grid_points[row_count * column_count - 1])
    if None in (top_left, top_right, bottom_left, bottom_right):
        return None
    return (top_left, top_right, bottom_right, bottom_left)


def _corners_from_payload(corners: Sequence[Any] | None) -> tuple[tuple[float, float], ...] | None:
    if not isinstance(corners, Sequence) or isinstance(corners, (str, bytes)) or len(corners) < 4:
        return None
    parsed = tuple(_point(point) for point in corners[:4])
    if None in parsed:
        return None
    top_left, top_right, bottom_right, bottom_left = parsed
    return (top_left, top_right, bottom_right, bottom_left)


def _grid_column_count(point_count: int) -> int | None:
    if point_count >= 10 and point_count % 5 == 0:
        return 5
    if point_count >= 8 and point_count % 4 == 0:
        return 4
    return None


def _homography_matrix(
    value: Sequence[Any] | None,
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]] | None:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 3:
        return None
    rows: list[tuple[float, float, float]] = []
    for row in value:
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or len(row) != 3:
            return None
        values = []
        for item in row:
            if isinstance(item, bool):
                return None
            try:
                number = float(item)
            except (TypeError, ValueError):
                return None
            if not math.isfinite(number):
                return None
            values.append(number)
        rows.append((values[0], values[1], values[2]))
    return (rows[0], rows[1], rows[2])


def _point(value: Any) -> tuple[float, float] | None:
    if isinstance(value, Mapping):
        xy = value.get("xy")
        if isinstance(xy, Sequence) and not isinstance(xy, (str, bytes)) and len(xy) >= 2:
            return _xy(xy[0], xy[1])
        return _xy(value.get("x"), value.get("y"))
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) >= 2:
        return _xy(value[0], value[1])
    return None


def _xy(x: Any, y: Any) -> tuple[float, float] | None:
    if isinstance(x, bool) or isinstance(y, bool):
        return None
    try:
        fx = float(x)
        fy = float(y)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(fx) and math.isfinite(fy)):
        return None
    return fx, fy


def _homography(
    source: Sequence[tuple[float, float]],
    target: Sequence[tuple[float, float]],
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]] | None:
    if len(source) != 4 or len(target) != 4:
        return None
    rows: list[list[float]] = []
    values: list[float] = []
    for (x, y), (u, v) in zip(source, target):
        rows.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y])
        values.append(u)
        rows.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y])
        values.append(v)
    solved = _solve_linear_system(rows, values)
    if solved is None:
        return None
    h00, h01, h02, h10, h11, h12, h20, h21 = solved
    return ((h00, h01, h02), (h10, h11, h12), (h20, h21, 1.0))


def _solve_linear_system(matrix: list[list[float]], values: list[float]) -> list[float] | None:
    size = len(values)
    augmented = [list(row) + [value] for row, value in zip(matrix, values)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < _EPSILON:
            return None
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        pivot_value = augmented[column][column]
        for item in range(column, size + 1):
            augmented[column][item] /= pivot_value
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            if abs(factor) < _EPSILON:
                continue
            for item in range(column, size + 1):
                augmented[row][item] -= factor * augmented[column][item]
    return [augmented[row][size] for row in range(size)]


def _project(
    matrix: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]],
    point: tuple[float, float],
) -> tuple[float, float]:
    x, y = point
    denominator = matrix[2][0] * x + matrix[2][1] * y + matrix[2][2]
    if abs(denominator) < _EPSILON:
        return math.inf, math.inf
    projected_x = (matrix[0][0] * x + matrix[0][1] * y + matrix[0][2]) / denominator
    projected_y = (matrix[1][0] * x + matrix[1][1] * y + matrix[1][2]) / denominator
    return projected_x, projected_y


def _inside_unit_court(x: float, y: float) -> bool:
    if isinstance(x, bool) or isinstance(y, bool):
        return False
    try:
        fx = float(x)
        fy = float(y)
    except (TypeError, ValueError):
        return False
    return (-_COURT_TOLERANCE) <= fx <= (1.0 + _COURT_TOLERANCE) and (
        -_COURT_TOLERANCE
    ) <= fy <= (1.0 + _COURT_TOLERANCE)


def _tactical_zone(x: float, y: float) -> dict[str, Any]:
    half = "top" if y < NET_Y else "bottom"
    lane_index, lane = _lane(x)
    depth_index, depth = _depth(half, y)
    half_zone_id = depth_index * 3 + lane_index + 1
    tactical_zone_id = half_zone_id if half == "top" else half_zone_id + 9
    return {
        "half": half,
        "lane": lane,
        "depth": depth,
        "half_zone_id": half_zone_id,
        "half_zone_label": f"{lane}_{depth}",
        "tactical_zone_id": tactical_zone_id,
        "tactical_zone_label": f"{half}_{lane}_{depth}",
    }


def _lane(x: float) -> tuple[int, str]:
    if x < 1.0 / 3.0:
        return 0, "left"
    if x < 2.0 / 3.0:
        return 1, "center"
    return 2, "right"


def _depth(half: str, y: float) -> tuple[int, str]:
    if half == "top":
        relative = y / NET_Y
        if relative < 1.0 / 3.0:
            return 2, "back"
        if relative < 2.0 / 3.0:
            return 1, "mid"
        return 0, "front"
    relative = (y - NET_Y) / (1.0 - NET_Y)
    if relative < 1.0 / 3.0:
        return 0, "front"
    if relative < 2.0 / 3.0:
        return 1, "mid"
    return 2, "back"


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))
