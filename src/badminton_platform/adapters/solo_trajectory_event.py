from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from badminton_platform.contracts import EventProposal, FrameObservation, Provenance


METHOD_ID = "solo_trajectory_v0"


@dataclass(frozen=True)
class ShuttleSample:
    frame_index: int
    timestamp_s: float
    x: float | None
    y: float | None
    visible: bool
    confidence: float
    raw_visible: bool
    interpolated: bool = False
    outlier_removed: bool = False
    image_width: float | None = None
    image_height: float | None = None
    trajectory_segment_id: int = 1
    near_boundary: bool = False
    offscreen_gap: bool = False
    segment_break_reason: str | None = None
    filter_reason: str | None = None


@dataclass(frozen=True)
class SoloTrajectoryEventResult:
    observations: list[FrameObservation]
    events: list[EventProposal]
    summary: dict[str, Any]


def run_solo_trajectory_event(
    observations: list[FrameObservation],
    config: dict[str, Any] | None = None,
) -> SoloTrajectoryEventResult:
    cfg = _config(config)
    association_summary: dict[str, Any] | None = None
    if cfg["association_enabled"]:
        from badminton_platform.trajectory.association import associate_shuttle_observations

        association_result = associate_shuttle_observations(observations, cfg["association"])
        observations = association_result.observations
        association_summary = association_result.summary
    samples = [
        _sample_from_observation(observation)
        for observation in sorted(observations, key=lambda row: row.frame_index)
    ]
    denoised = _denoise_samples(samples, cfg)
    events = _detect_hit_candidates(denoised, cfg)
    updated_observations = _apply_denoised_shuttle(observations, denoised)
    summary = {
        "solo_trajectory_event_detector": METHOD_ID,
        "hit_candidate_count": len(events),
        "denoised_shuttle_count": sum(1 for sample in denoised if sample.visible),
        "denoised_shuttle_interpolated_count": sum(1 for sample in denoised if sample.interpolated),
        "denoised_shuttle_outlier_count": sum(1 for sample in denoised if sample.outlier_removed),
        "denoised_shuttle_filter_reasons": _filter_reason_counts(denoised),
    }
    if association_summary is not None:
        summary["trajectory_association"] = association_summary
    return SoloTrajectoryEventResult(observations=updated_observations, events=events, summary=summary)


def associate_tracknet_candidates(
    observations: list[FrameObservation],
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Callable bridge for TrackNetV2 top-k candidate association."""
    from badminton_platform.trajectory.association import associate_shuttle_candidates

    return associate_shuttle_candidates(observations, config)


def _config(config: dict[str, Any] | None) -> dict[str, Any]:
    config = dict(config or {})
    max_outlier_jump_px = _positive_float(config.get("max_outlier_jump_px", 120.0), "max_outlier_jump_px")
    max_single_frame_speed_px = _positive_float(
        config.get("max_single_frame_speed_px", max_outlier_jump_px * 1.5),
        "max_single_frame_speed_px",
    )
    association_config = config.get("association", {})
    if not isinstance(association_config, dict):
        raise ValueError("solo_trajectory_event.association must be an object")
    return {
        "association_enabled": _bool(
            config.get("association_enabled", association_config.get("enabled", False)),
            "association_enabled",
        ),
        "association": dict(association_config),
        "min_observations": _positive_int(config.get("min_observations", 5), "min_observations"),
        "turn_window_frames": _positive_int(config.get("turn_window_frames", 2), "turn_window_frames"),
        "min_turn_velocity_px": _positive_float(config.get("min_turn_velocity_px", 4.0), "min_turn_velocity_px"),
        "min_turn_prominence_px": _positive_float(config.get("min_turn_prominence_px", 5.0), "min_turn_prominence_px"),
        "min_gap_between_hits_frames": _positive_int(
            config.get("min_gap_between_hits_frames", 5),
            "min_gap_between_hits_frames",
        ),
        "max_outlier_jump_px": max_outlier_jump_px,
        "max_outlier_run_frames": _positive_int(
            config.get("max_outlier_run_frames", 3),
            "max_outlier_run_frames",
        ),
        "max_single_frame_speed_px": max_single_frame_speed_px,
        "max_acceleration_px": _positive_float(
            config.get("max_acceleration_px", max_single_frame_speed_px * 1.5),
            "max_acceleration_px",
        ),
        "max_interpolation_gap_frames": _positive_int(
            config.get("max_interpolation_gap_frames", 3),
            "max_interpolation_gap_frames",
        ),
        "edge_margin_px": _non_negative_float(config.get("edge_margin_px", 24.0), "edge_margin_px"),
        "max_edge_gap_frames": _positive_int(
            config.get("max_edge_gap_frames", 18),
            "max_edge_gap_frames",
        ),
        "disable_edge_gap_interpolation": _bool(
            config.get("disable_edge_gap_interpolation", True),
            "disable_edge_gap_interpolation",
        ),
        "frame_width": _optional_positive_float(config.get("frame_width"), "frame_width"),
        "frame_height": _optional_positive_float(config.get("frame_height"), "frame_height"),
    }


def _sample_from_observation(observation: FrameObservation) -> ShuttleSample:
    shuttle = observation.shuttle if isinstance(observation.shuttle, dict) else {}
    x: float | None = None
    y: float | None = None
    xy = shuttle.get("xy")
    if isinstance(xy, (list, tuple)) and len(xy) >= 2:
        x = _float_or_none(xy[0])
        y = _float_or_none(xy[1])
    else:
        x = _float_or_none(shuttle.get("x"))
        y = _float_or_none(shuttle.get("y"))

    visible = bool(shuttle.get("visible", x is not None and y is not None))
    confidence = _float_or_none(shuttle.get("confidence")) or observation.confidence
    has_point = x is not None and y is not None
    image_width, image_height = _image_size_from_observation(observation)
    return ShuttleSample(
        frame_index=observation.frame_index,
        timestamp_s=observation.timestamp_s,
        x=x,
        y=y,
        visible=visible and has_point,
        confidence=_clamp01(confidence),
        raw_visible=visible and has_point,
        image_width=image_width,
        image_height=image_height,
    )


def _denoise_samples(samples: list[ShuttleSample], config: dict[str, Any]) -> list[ShuttleSample]:
    if len(samples) < config["min_observations"]:
        return _annotate_edge_segments(samples, config)
    without_spikes = _remove_distance_spikes(samples, config["max_outlier_jump_px"])
    without_excursions = _remove_short_excursions(
        without_spikes,
        config["max_outlier_jump_px"],
        config["max_outlier_run_frames"],
    )
    motion_gated = _apply_motion_gates(without_excursions, config)
    segmented = _annotate_edge_segments(motion_gated, config)
    return _interpolate_short_gaps(segmented, config)


def _remove_distance_spikes(samples: list[ShuttleSample], max_jump_px: float) -> list[ShuttleSample]:
    updated = list(samples)
    for index in range(1, len(samples) - 1):
        previous = updated[index - 1]
        current = updated[index]
        following = updated[index + 1]
        if not (previous.visible and current.visible and following.visible):
            continue
        if not _contiguous_frames([previous, current, following]):
            continue
        if _distance(previous, current) <= max_jump_px or _distance(current, following) <= max_jump_px:
            continue
        if _distance(previous, following) > max_jump_px:
            continue
        updated[index] = _mark_outlier_removed(current, "distance_spike")
    return updated


def _remove_short_excursions(
    samples: list[ShuttleSample],
    max_jump_px: float,
    max_run_frames: int,
) -> list[ShuttleSample]:
    updated = list(samples)
    index = 1
    while index < len(updated) - 1:
        removed = False
        for run_length in range(max_run_frames, 1, -1):
            end = index + run_length - 1
            right_index = end + 1
            if right_index >= len(updated):
                continue
            window = updated[index - 1 : right_index + 1]
            if not all(sample.visible for sample in window):
                continue
            if not _contiguous_frames(window):
                continue
            left = updated[index - 1]
            right = updated[right_index]
            first = updated[index]
            last = updated[end]
            if _speed(left, right) > max_jump_px:
                continue
            if _speed(left, first) <= max_jump_px or _speed(last, right) <= max_jump_px:
                continue
            if not _run_deviates_from_bridge(window[1:-1], left, right, max_jump_px):
                continue
            for remove_index in range(index, end + 1):
                updated[remove_index] = _mark_outlier_removed(updated[remove_index], "short_excursion")
            index = right_index
            removed = True
            break
        if not removed:
            index += 1
    return updated


def _apply_motion_gates(samples: list[ShuttleSample], config: dict[str, Any]) -> list[ShuttleSample]:
    speed_gated = _remove_speed_gate_spikes(
        samples,
        config["max_single_frame_speed_px"],
        config["max_outlier_jump_px"],
    )
    return _remove_acceleration_gate_spikes(
        speed_gated,
        config["max_acceleration_px"],
        config["max_outlier_jump_px"],
    )


def _remove_speed_gate_spikes(
    samples: list[ShuttleSample],
    max_single_frame_speed_px: float,
    max_bridge_speed_px: float,
) -> list[ShuttleSample]:
    updated = list(samples)
    for index in range(1, len(updated) - 1):
        previous = updated[index - 1]
        current = updated[index]
        following = updated[index + 1]
        if not (previous.visible and current.visible and following.visible):
            continue
        if not _contiguous_frames([previous, current, following]):
            continue
        if _speed(previous, current) <= max_single_frame_speed_px:
            continue
        if _speed(previous, following) > max_bridge_speed_px:
            continue
        updated[index] = _mark_outlier_removed(current, "speed_gate")
    return updated


def _remove_acceleration_gate_spikes(
    samples: list[ShuttleSample],
    max_acceleration_px: float,
    max_bridge_speed_px: float,
) -> list[ShuttleSample]:
    updated = list(samples)
    for index in range(1, len(updated) - 1):
        previous = updated[index - 1]
        current = updated[index]
        following = updated[index + 1]
        if not (previous.visible and current.visible and following.visible):
            continue
        if not _contiguous_frames([previous, current, following]):
            continue
        if _acceleration(previous, current, following) <= max_acceleration_px:
            continue
        if _speed(previous, following) > max_bridge_speed_px:
            continue
        updated[index] = _mark_outlier_removed(current, "acceleration_gate")
    return updated


def _run_deviates_from_bridge(
    run: list[ShuttleSample],
    left: ShuttleSample,
    right: ShuttleSample,
    max_jump_px: float,
) -> bool:
    min_deviation_px = max_jump_px * 0.5
    for sample in run:
        expected = _interpolated_xy(left, right, sample.frame_index)
        if expected is None or _distance_to_xy(sample, expected) <= min_deviation_px:
            return False
    return True


def _mark_outlier_removed(sample: ShuttleSample, reason: str) -> ShuttleSample:
    return replace(
        sample,
        x=None,
        y=None,
        visible=False,
        confidence=0.0,
        interpolated=False,
        outlier_removed=True,
        filter_reason=reason,
    )


def _annotate_edge_segments(samples: list[ShuttleSample], config: dict[str, Any]) -> list[ShuttleSample]:
    frame_size = _frame_size(samples, config)
    updated = list(samples)
    segment_id = 1
    break_next_reason: str | None = None
    index = 0
    while index < len(updated):
        sample = updated[index]
        if sample.visible:
            near_boundary = _near_boundary(sample, config["edge_margin_px"], frame_size)
            updated[index] = replace(
                sample,
                trajectory_segment_id=segment_id,
                near_boundary=near_boundary,
                offscreen_gap=False,
                segment_break_reason=break_next_reason,
            )
            break_next_reason = None
            index += 1
            continue

        gap_start = index
        while index < len(updated) and not updated[index].visible:
            index += 1
        gap_end = index - 1
        left_index = gap_start - 1
        right_index = index
        left = updated[left_index] if left_index >= 0 else None
        right = updated[right_index] if right_index < len(updated) else None
        offscreen_gap = _is_offscreen_gap(left, right, gap_start, gap_end, config, frame_size)
        for fill_index in range(gap_start, gap_end + 1):
            gap_sample = updated[fill_index]
            updated[fill_index] = replace(
                gap_sample,
                trajectory_segment_id=segment_id,
                near_boundary=False,
                offscreen_gap=offscreen_gap,
                segment_break_reason=None,
            )
        if offscreen_gap and right is not None and right.visible:
            segment_id += 1
            break_next_reason = "edge_offscreen_gap"
    return updated


def _is_offscreen_gap(
    left: ShuttleSample | None,
    right: ShuttleSample | None,
    gap_start: int,
    gap_end: int,
    config: dict[str, Any],
    frame_size: tuple[float | None, float | None],
) -> bool:
    left_near = left is not None and left.visible and _near_boundary(left, config["edge_margin_px"], frame_size)
    right_near = right is not None and right.visible and _near_boundary(right, config["edge_margin_px"], frame_size)
    if not (left_near and right_near):
        return False
    frame_gap = _gap_frame_count(left, right, gap_start, gap_end)
    return frame_gap <= config["max_edge_gap_frames"]


def _gap_frame_count(
    left: ShuttleSample | None,
    right: ShuttleSample | None,
    gap_start: int,
    gap_end: int,
) -> int:
    if left is not None and right is not None:
        return max(0, right.frame_index - left.frame_index - 1)
    return gap_end - gap_start + 1


def _interpolate_short_gaps(samples: list[ShuttleSample], config: dict[str, Any]) -> list[ShuttleSample]:
    updated = list(samples)
    index = 0
    while index < len(updated):
        if updated[index].visible:
            index += 1
            continue
        gap_start = index
        while index < len(updated) and not updated[index].visible:
            index += 1
        gap_end = index - 1
        left_index = gap_start - 1
        right_index = index
        if left_index < 0 or right_index >= len(updated):
            continue
        left = updated[left_index]
        right = updated[right_index]
        if not (
            left.visible
            and right.visible
            and left.x is not None
            and left.y is not None
            and right.x is not None
            and right.y is not None
        ):
            continue
        if left.trajectory_segment_id != right.trajectory_segment_id:
            continue
        if config["disable_edge_gap_interpolation"] and any(
            updated[fill_index].offscreen_gap for fill_index in range(gap_start, gap_end + 1)
        ):
            continue
        if right.frame_index - left.frame_index - 1 > config["max_interpolation_gap_frames"]:
            continue
        frame_span = right.frame_index - left.frame_index
        if frame_span <= 0:
            continue
        for fill_index in range(gap_start, gap_end + 1):
            sample = updated[fill_index]
            ratio = (sample.frame_index - left.frame_index) / frame_span
            x = left.x + (right.x - left.x) * ratio
            y = left.y + (right.y - left.y) * ratio
            updated[fill_index] = replace(
                sample,
                x=x,
                y=y,
                visible=True,
                confidence=min(left.confidence, right.confidence, 0.6),
                interpolated=True,
                near_boundary=_near_boundary(
                    replace(sample, x=x, y=y, visible=True),
                    config["edge_margin_px"],
                    _frame_size(updated, config),
                ),
            )
    return updated


def _detect_hit_candidates(samples: list[ShuttleSample], config: dict[str, Any]) -> list[EventProposal]:
    visible = [sample for sample in samples if sample.visible and sample.x is not None and sample.y is not None]
    if len(visible) < config["min_observations"]:
        return []

    events: list[EventProposal] = []
    last_hit_frame = -config["min_gap_between_hits_frames"] - 1
    window = config["turn_window_frames"]
    for index in range(window, len(visible) - window):
        sample = visible[index]
        previous = visible[index - window:index]
        following = visible[index + 1:index + 1 + window]
        window_samples = [*previous, sample, *following]
        if not _same_segment(window_samples):
            continue
        if not _mostly_contiguous(window_samples):
            continue

        before_velocity = _median(_dy_values([*previous, sample]))
        after_velocity = _median(_dy_values([sample, *following]))
        if before_velocity == 0 or after_velocity == 0 or before_velocity * after_velocity >= 0:
            continue
        if min(abs(before_velocity), abs(after_velocity)) < config["min_turn_velocity_px"]:
            continue

        prominence = _turn_prominence(sample, previous, following)
        if prominence < config["min_turn_prominence_px"]:
            continue
        if sample.frame_index - last_hit_frame < config["min_gap_between_hits_frames"]:
            continue

        event_number = len(events) + 1
        events.append(
            _make_event(
                event_number,
                sample,
                previous[0],
                following[-1],
                before_velocity,
                after_velocity,
                prominence,
                window,
            )
        )
        last_hit_frame = sample.frame_index
    return events


def _make_event(
    event_number: int,
    sample: ShuttleSample,
    window_start: ShuttleSample,
    window_end: ShuttleSample,
    before_velocity: float,
    after_velocity: float,
    prominence: float,
    window_frames: int,
) -> EventProposal:
    confidence = _clamp01(
        0.35
        + min(prominence / 50.0, 0.25)
        + min(abs(before_velocity - after_velocity) / 80.0, 0.35)
    )
    return EventProposal(
        event_id=f"hit_candidate_{METHOD_ID}_{event_number:04d}",
        event_type="hit_candidate",
        frame_index=sample.frame_index,
        timestamp_s=sample.timestamp_s,
        confidence=confidence,
        provenance=Provenance(
            producer="solo_trajectory_event_adapter",
            method_id=METHOD_ID,
            source=METHOD_ID,
            config={"turn_window_frames": window_frames},
        ),
        metadata={
            "source": METHOD_ID,
            "basis": "y_direction_turn",
            "trajectory_window": {
                "start_frame": window_start.frame_index,
                "end_frame": window_end.frame_index,
                "window_frames": window_frames,
            },
            "x": sample.x,
            "y": sample.y,
            "confidence": confidence,
            "before_velocity_y": before_velocity,
            "after_velocity_y": after_velocity,
            "prominence_y": prominence,
            "interpolated": sample.interpolated,
            "trajectory_segment_id": sample.trajectory_segment_id,
        },
    )


def _apply_denoised_shuttle(observations: list[FrameObservation], samples: list[ShuttleSample]) -> list[FrameObservation]:
    by_frame = {sample.frame_index: sample for sample in samples}
    updated: list[FrameObservation] = []
    for observation in observations:
        sample = by_frame.get(observation.frame_index)
        if sample is None:
            updated.append(observation)
            continue
        if observation.shuttle is None and not sample.visible:
            updated.append(observation)
            continue
        features = dict(observation.features)
        if observation.shuttle is not None:
            features.setdefault("shuttle_raw", observation.shuttle)
        trajectory_metadata = {
            "schema": "solo_trajectory_v0",
            "interpolated": sample.interpolated,
            "outlier_removed": sample.outlier_removed,
            "trajectory_segment_id": sample.trajectory_segment_id,
            "near_boundary": sample.near_boundary,
            "offscreen_gap": sample.offscreen_gap,
        }
        if sample.segment_break_reason is not None:
            trajectory_metadata["segment_break_reason"] = sample.segment_break_reason
        if sample.filter_reason is not None:
            trajectory_metadata["filter_reason"] = sample.filter_reason
        features["solo_trajectory_event"] = trajectory_metadata
        shuttle: dict[str, Any] = {
            "visible": sample.visible,
            "confidence": sample.confidence,
            "source": METHOD_ID,
            "trajectory_segment_id": sample.trajectory_segment_id,
            "near_boundary": sample.near_boundary,
            "offscreen_gap": sample.offscreen_gap,
            "metadata": dict(trajectory_metadata),
        }
        if sample.segment_break_reason is not None:
            shuttle["segment_break_reason"] = sample.segment_break_reason
        if sample.filter_reason is not None:
            shuttle["filter_reason"] = sample.filter_reason
        if sample.visible and sample.x is not None and sample.y is not None:
            shuttle["xy"] = [sample.x, sample.y]
        updated.append(
            observation.model_copy(
                update={
                    "shuttle": shuttle,
                    "features": features,
                    "confidence": max(observation.confidence, sample.confidence),
                }
            )
        )
    return updated


def _dy_values(samples: list[ShuttleSample]) -> list[float]:
    values: list[float] = []
    for left, right in zip(samples, samples[1:]):
        if left.y is None or right.y is None:
            continue
        frame_delta = right.frame_index - left.frame_index
        if frame_delta <= 0:
            continue
        values.append((right.y - left.y) / frame_delta)
    return values


def _turn_prominence(sample: ShuttleSample, previous: list[ShuttleSample], following: list[ShuttleSample]) -> float:
    if sample.y is None:
        return 0.0
    neighbors = [item.y for item in [*previous, *following] if item.y is not None]
    if not neighbors:
        return 0.0
    return min(abs(sample.y - min(neighbors)), abs(sample.y - max(neighbors)))


def _mostly_contiguous(samples: list[ShuttleSample]) -> bool:
    return all((right.frame_index - left.frame_index) <= 2 for left, right in zip(samples, samples[1:]))


def _same_segment(samples: list[ShuttleSample]) -> bool:
    segment_ids = {sample.trajectory_segment_id for sample in samples}
    return len(segment_ids) <= 1


def _contiguous_frames(samples: list[ShuttleSample]) -> bool:
    return all((right.frame_index - left.frame_index) == 1 for left, right in zip(samples, samples[1:]))


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _distance(left: ShuttleSample, right: ShuttleSample) -> float:
    if left.x is None or left.y is None or right.x is None or right.y is None:
        return 0.0
    return ((left.x - right.x) ** 2 + (left.y - right.y) ** 2) ** 0.5


def _speed(left: ShuttleSample, right: ShuttleSample) -> float:
    frame_delta = right.frame_index - left.frame_index
    if frame_delta <= 0:
        return float("inf")
    return _distance(left, right) / frame_delta


def _acceleration(previous: ShuttleSample, current: ShuttleSample, following: ShuttleSample) -> float:
    first = _velocity(previous, current)
    second = _velocity(current, following)
    if first is None or second is None:
        return 0.0
    return ((second[0] - first[0]) ** 2 + (second[1] - first[1]) ** 2) ** 0.5


def _velocity(left: ShuttleSample, right: ShuttleSample) -> tuple[float, float] | None:
    if left.x is None or left.y is None or right.x is None or right.y is None:
        return None
    frame_delta = right.frame_index - left.frame_index
    if frame_delta <= 0:
        return None
    return ((right.x - left.x) / frame_delta, (right.y - left.y) / frame_delta)


def _interpolated_xy(
    left: ShuttleSample,
    right: ShuttleSample,
    frame_index: int,
) -> tuple[float, float] | None:
    if left.x is None or left.y is None or right.x is None or right.y is None:
        return None
    frame_span = right.frame_index - left.frame_index
    if frame_span <= 0:
        return None
    ratio = (frame_index - left.frame_index) / frame_span
    return (
        left.x + (right.x - left.x) * ratio,
        left.y + (right.y - left.y) * ratio,
    )


def _distance_to_xy(sample: ShuttleSample, xy: tuple[float, float]) -> float:
    if sample.x is None or sample.y is None:
        return 0.0
    return ((sample.x - xy[0]) ** 2 + (sample.y - xy[1]) ** 2) ** 0.5


def _frame_size(samples: list[ShuttleSample], config: dict[str, Any]) -> tuple[float | None, float | None]:
    width = config.get("frame_width")
    height = config.get("frame_height")
    for sample in samples:
        width = width if width is not None else sample.image_width
        height = height if height is not None else sample.image_height
        if width is not None and height is not None:
            return float(width), float(height)
    return (
        float(width) if width is not None else None,
        float(height) if height is not None else None,
    )


def _near_boundary(
    sample: ShuttleSample,
    edge_margin_px: float,
    frame_size: tuple[float | None, float | None],
) -> bool:
    if not sample.visible or sample.x is None or sample.y is None:
        return False
    width, height = frame_size
    near_left_or_top = sample.x <= edge_margin_px or sample.y <= edge_margin_px
    near_right = width is not None and sample.x >= width - edge_margin_px
    near_bottom = height is not None and sample.y >= height - edge_margin_px
    return near_left_or_top or near_right or near_bottom


def _image_size_from_observation(observation: FrameObservation) -> tuple[float | None, float | None]:
    for payload in (observation.shuttle, observation.court, observation.features.get("court")):
        width, height = _image_size_from_payload(payload)
        if width is not None or height is not None:
            return width, height
    return None, None


def _image_size_from_payload(payload: Any) -> tuple[float | None, float | None]:
    if not isinstance(payload, dict):
        return None, None
    width = _float_or_none(payload.get("width"))
    height = _float_or_none(payload.get("height"))
    if width is not None or height is not None:
        return width, height
    shape = payload.get("image_shape")
    if isinstance(shape, (list, tuple)) and len(shape) >= 2:
        return _float_or_none(shape[1]), _float_or_none(shape[0])
    return None, None


def _filter_reason_counts(samples: list[ShuttleSample]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for sample in samples:
        if sample.filter_reason is None:
            continue
        counts[sample.filter_reason] = counts.get(sample.filter_reason, 0) + 1
    return counts


def _float_or_none(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"solo_trajectory_event.{name} must be a positive integer")
    return value


def _positive_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"solo_trajectory_event.{name} must be a positive number")
    return float(value)


def _non_negative_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ValueError(f"solo_trajectory_event.{name} must be a non-negative number")
    return float(value)


def _optional_positive_float(value: Any, name: str) -> float | None:
    if value is None:
        return None
    return _positive_float(value, name)


def _bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"solo_trajectory_event.{name} must be a boolean")
    return value


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
