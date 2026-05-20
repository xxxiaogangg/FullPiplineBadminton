from __future__ import annotations

import pytest

from badminton_platform.adapters.haoge_court_zones import (
    build_court_geometry_from_payload,
    classify_normalized_point,
    locate_court_point,
    locate_court_payload_point,
    normalize_court_point,
    normalize_court_payload_point,
    reference_zones,
)


COURT_INFO = [
    [0, 0],
    [100, 0],
    [0, 50],
    [100, 50],
    [0, 100],
    [100, 100],
]

GRID_POINTS = [[column * 25.0, row * (100.0 / 6.0)] for row in range(7) for column in range(5)]


def test_reference_zones_expose_haoge_23_region_model():
    zones = reference_zones()

    assert len(zones) == 23
    assert zones[0]["label"] == "doubles_court"
    assert zones[-1]["label"] == "top_right_service_box"


def test_normalizes_image_point_from_court_info():
    normalized = normalize_court_point([25, 75], court_info=COURT_INFO)

    assert normalized == pytest.approx({"x": 0.25, "y": 0.75})


def test_normalizes_image_point_from_grid_points():
    normalized = normalize_court_point([75, 25], grid_points=GRID_POINTS)

    assert normalized == pytest.approx({"x": 0.75, "y": 0.25})


def test_payload_helpers_prefer_cached_homography_over_court_info():
    court = {
        "homography": [
            [0.005, 0.0, 0.0],
            [0.0, 0.005, 0.0],
            [0.0, 0.0, 1.0],
        ],
        "court_info": COURT_INFO,
    }

    geometry = build_court_geometry_from_payload(court)
    normalized = normalize_court_payload_point([100, 100], court)
    located = locate_court_payload_point([100, 100], court)

    assert geometry is not None
    assert normalized == pytest.approx({"x": 0.5, "y": 0.5})
    assert located is not None
    assert located["normalized"] == pytest.approx({"x": 0.5, "y": 0.5})


def test_payload_helpers_support_homography_only_payload():
    court = {
        "homography": [
            [0.005, 0.0, 0.0],
            [0.0, 0.005, 0.0],
            [0.0, 0.0, 1.0],
        ]
    }

    normalized = normalize_court_payload_point([100, 100], court)
    located = locate_court_payload_point([100, 100], court)

    assert normalized == pytest.approx({"x": 0.5, "y": 0.5})
    assert located is not None
    assert located["normalized"] == pytest.approx({"x": 0.5, "y": 0.5})


def test_payload_helpers_support_corners_only_payload():
    court = {
        "corners": [
            [0.0, 0.0],
            [200.0, 0.0],
            [200.0, 200.0],
            [0.0, 200.0],
        ]
    }

    normalized = normalize_court_payload_point([50, 150], court)
    located = locate_court_payload_point([50, 150], court)

    assert normalized == pytest.approx({"x": 0.25, "y": 0.75})
    assert located is not None
    assert located["normalized"] == pytest.approx({"x": 0.25, "y": 0.75})


def test_payload_helpers_fall_back_to_court_info_when_homography_is_missing():
    court = {"court_info": COURT_INFO}

    normalized = normalize_court_payload_point([25, 75], court)

    assert normalized == pytest.approx({"x": 0.25, "y": 0.75})


def test_locates_top_bottom_halves_and_left_right_lanes():
    top_left = locate_court_point([25, 45], court_info=COURT_INFO)
    bottom_right = locate_court_point([75, 55], court_info=COURT_INFO)

    assert top_left is not None
    assert top_left["normalized"] == pytest.approx({"x": 0.25, "y": 0.45})
    assert top_left["half"] == "top"
    assert top_left["lane"] == "left"
    assert top_left["depth"] == "front"

    assert bottom_right is not None
    assert bottom_right["normalized"] == pytest.approx({"x": 0.75, "y": 0.55})
    assert bottom_right["half"] == "bottom"
    assert bottom_right["lane"] == "right"
    assert bottom_right["depth"] == "front"


def test_locates_front_mid_back_depths_with_stable_labels():
    top_back = locate_court_point([50, 5], court_info=COURT_INFO)
    top_mid = locate_court_point([50, 25], court_info=COURT_INFO)
    bottom_back = locate_court_point([50, 95], court_info=COURT_INFO)

    assert top_back is not None
    assert top_back["half"] == "top"
    assert top_back["lane"] == "center"
    assert top_back["depth"] == "back"
    assert top_back["zone_label"] == "top_rear_strip"

    assert top_mid is not None
    assert top_mid["half"] == "top"
    assert top_mid["lane"] == "center"
    assert top_mid["depth"] == "mid"
    assert top_mid["zone_label"] == "top_left_service_box"

    assert bottom_back is not None
    assert bottom_back["half"] == "bottom"
    assert bottom_back["lane"] == "center"
    assert bottom_back["depth"] == "back"
    assert bottom_back["zone_label"] == "bottom_rear_strip"


def test_left_and_right_doubles_alleys_are_specific_zones():
    left_alley = locate_court_point([5, 75], court_info=COURT_INFO)
    right_alley = locate_court_point([95, 25], court_info=COURT_INFO)

    assert left_alley is not None
    assert left_alley["zone_id"] == 9
    assert left_alley["zone_label"] == "left_doubles_alley"

    assert right_alley is not None
    assert right_alley["zone_id"] == 8
    assert right_alley["zone_label"] == "right_doubles_alley"


def test_boundary_points_are_included_deterministically():
    center_net = locate_court_point([50, 50], court_info=COURT_INFO)
    far_corner = locate_court_point([100, 100], court_info=COURT_INFO)

    assert center_net is not None
    assert center_net["normalized"] == pytest.approx({"x": 0.5, "y": 0.5})
    assert center_net["half"] == "bottom"
    assert center_net["lane"] == "center"
    assert center_net["depth"] == "front"
    assert center_net["zone_label"] == "service_corridor"

    assert far_corner is not None
    assert far_corner["normalized"] == pytest.approx({"x": 1.0, "y": 1.0})
    assert far_corner["half"] == "bottom"
    assert far_corner["lane"] == "right"
    assert far_corner["depth"] == "back"


def test_missing_court_or_outside_point_returns_none():
    assert locate_court_point([50, 50]) is None
    assert normalize_court_point([50, 50], grid_points=[]) is None
    assert locate_court_point([120, 50], court_info=COURT_INFO) is None
    assert classify_normalized_point(1.2, 0.5) is None
