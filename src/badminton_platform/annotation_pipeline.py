from __future__ import annotations

import json
import math
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from badminton_platform.adapters.bwf_annotations import AnnotatedRally, load_annotated_rallies
from badminton_platform.adapters.tracknet_v2 import load_clip_manifest
from badminton_platform.contracts import (
    ActionCandidate,
    ActionPrediction,
    EventProposal,
    FrameObservation,
    Provenance,
    QualityCheck,
    QualityReport,
    RunManifest,
    ShotRecord,
    VideoManifest,
)
from badminton_platform.fake_pipeline import _pipeline_config, load_config, validate_video_path
from badminton_platform.storage import RunStorage


STAGE_NAMES = [
    "video_manifest",
    "frame_observation",
    "event_proposal",
    "shot_builder",
    "action_prediction",
    "quality_report",
]


DEFAULT_OBSERVATION_SUMMARY = {
    "visual_observations": "skipped",
    "shuttle_observations": 0,
    "shuttle_visible_count": 0,
    "tracknet_skipped_tail_frames": 0,
    "tracknet_device": None,
    "pose_observations": 0,
    "pose_instances": 0,
    "pose_device": None,
}

DEFAULT_ACTION_SUMMARY = {
    "action_recognizer": "bwf_annotation_gold_v1",
    "action_failed_count": 0,
    "action_device": None,
}


def run_annotation_pipeline(
    video_path: Path | str,
    annotation_path: Path | str,
    config_path: Path | str,
    runs_dir: Path | str,
) -> Path:
    video_path = Path(video_path)
    annotation_path = Path(annotation_path)
    config_path = Path(config_path)
    runs_dir = Path(runs_dir)
    config = load_config(config_path)
    storage = RunStorage(runs_dir)
    storage.create()
    started_at = datetime.now(timezone.utc)
    run_manifest = RunManifest(
        run_id=storage.run_id,
        status="pending",
        confidence=0.0,
        provenance=Provenance(producer="bwf_annotation_pipeline", source=str(config_path)),
        video_path=str(video_path),
        config_path=str(config_path),
        runs_dir=str(runs_dir),
        started_at=started_at,
        stages=_stage_rows("pending"),
    )
    storage.write_run_manifest(run_manifest)

    try:
        validate_video_path(video_path)
        if not annotation_path.exists() or not annotation_path.is_file():
            raise FileNotFoundError(f"annotation does not exist: {annotation_path}")

        pipeline = _pipeline_config(config)
        annotation = _load_annotation_json(annotation_path)
        video_info = _video_info(annotation)
        fps = float(video_info["fps"])
        rallies = _load_pipeline_rallies(annotation_path, fps, pipeline)
        video_manifest = _make_video_manifest(video_path, annotation_path, video_info)
        observations, observation_summary = _make_observations(config)
        observations, stability_summary = _apply_observation_stability(
            config,
            observations,
            video_info,
            video_path,
            rallies,
        )
        if stability_summary:
            observation_summary.update(stability_summary)
        events = _make_events(rallies, fps)
        observations, trajectory_events, trajectory_summary = _make_trajectory_events(config, observations)
        if trajectory_summary:
            observation_summary.update(trajectory_summary)
        if trajectory_events:
            events = _sort_events([*events, *trajectory_events])
        shots = _make_shots(rallies, fps, pipeline)
        actions, action_summary = _make_action_predictions(config, rallies, shots, observations)
        court_reference = _court_reference_from_observations(observations)
        shots = _attach_landing_proxies(
            shots,
            observations,
            rally_end_frames={rally.rally_id: rally.end_frame for rally in rallies},
            court_reference=court_reference,
        )
        quality = _make_quality_report(
            storage.run_id,
            len(rallies),
            len(observations),
            len(events),
            len(shots),
            len(actions),
            observation_summary=observation_summary,
            action_summary=action_summary,
        )

        storage.write_video_manifest(video_manifest)
        counts = {
            "video_manifest": None,
            "frame_observations": storage.write_observations(observations),
            "event_proposals": storage.write_events(events),
            "shot_records": storage.write_shots(shots),
            "action_predictions": storage.write_actions(actions),
            "quality_report": None,
            "cache_index": None,
        }
        if court_reference is not None:
            storage.write_court_reference(court_reference)
            counts["court_reference"] = None
        storage.write_quality_report(quality)
        artifacts = storage.artifact_refs(counts)
        storage.write_cache_index(artifacts)
        run_manifest.status = "ok"
        run_manifest.confidence = quality.confidence
        run_manifest.completed_at = datetime.now(timezone.utc)
        run_manifest.stages = _stage_rows(
            "ok",
            frame_observation_status="ok" if observation_summary["visual_observations"] != "skipped" else "skipped",
        )
        run_manifest.artifacts = artifacts
        storage.write_run_manifest(run_manifest)
        return storage.run_dir
    except Exception as exc:
        quality = _make_quality_report(storage.run_id, 0, 0, 0, 0, 0, error=str(exc))
        storage.write_quality_report(quality)
        artifacts = storage.artifact_refs({"quality_report": None, "cache_index": None})
        storage.write_cache_index(artifacts)
        run_manifest.status = "failed"
        run_manifest.confidence = 0.0
        run_manifest.completed_at = datetime.now(timezone.utc)
        run_manifest.stages = _stage_rows("failed", error=str(exc))
        run_manifest.artifacts = artifacts
        run_manifest.error = str(exc)
        storage.write_run_manifest(run_manifest)
        raise RuntimeError(f"pipeline failed; run_dir={storage.run_dir}: {exc}") from exc


def _load_annotation_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("annotation JSON must be an object")
    return data


def _video_info(annotation: dict[str, Any]) -> dict[str, Any]:
    video_info = annotation.get("video_info")
    if not isinstance(video_info, dict):
        raise ValueError("annotation JSON must contain video_info")
    fps = video_info.get("fps")
    frame_count = video_info.get("frame_count", video_info.get("total_frames"))
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or fps <= 0:
        raise ValueError("video_info.fps must be a positive number")
    if isinstance(frame_count, bool) or not isinstance(frame_count, int) or frame_count < 0:
        raise ValueError("video_info.frame_count or video_info.total_frames must be a non-negative integer")
    width, height = _resolution(video_info.get("resolution"))
    return {"fps": float(fps), "frame_count": frame_count, "width": width, "height": height, "raw": video_info}


def _resolution(value: Any) -> tuple[int, int]:
    if isinstance(value, dict):
        width = value.get("width")
        height = value.get("height")
    elif isinstance(value, list) and len(value) == 2:
        width, height = value
    else:
        raise ValueError("video_info.resolution must be [width, height] or an object")
    if isinstance(width, bool) or not isinstance(width, int) or width < 0:
        raise ValueError("video_info.resolution.width must be a non-negative integer")
    if isinstance(height, bool) or not isinstance(height, int) or height < 0:
        raise ValueError("video_info.resolution.height must be a non-negative integer")
    return width, height


def _make_video_manifest(video_path: Path, annotation_path: Path, video_info: dict[str, Any]) -> VideoManifest:
    fps = float(video_info["fps"])
    frame_count = int(video_info["frame_count"])
    return VideoManifest(
        video_id=video_path.stem,
        path=str(video_path),
        confidence=1.0,
        provenance=Provenance(
            producer="bwf_annotation_video_manifest",
            method_id="bwf_annotation_gold_v1",
            source=str(annotation_path),
        ),
        fps=fps,
        frame_count=frame_count,
        duration_s=frame_count / fps,
        width=int(video_info["width"]),
        height=int(video_info["height"]),
        metadata={"annotation_video_info": video_info["raw"]},
    )


def _load_pipeline_rallies(annotation_path: Path, fps: float, pipeline: dict[str, Any]) -> list[AnnotatedRally]:
    limit = int(pipeline.get("rally_limit", 3))
    if limit <= 0:
        return []
    include_serves = bool(pipeline.get("include_serves", True))
    selector = pipeline.get("annotation_rally_selector")
    if selector in (None, "", "first"):
        return load_annotated_rallies(
            annotation_path,
            fps=fps,
            limit=limit,
            include_serves=include_serves,
        )
    if selector != "clip_manifest":
        raise ValueError(f"unsupported pipeline.annotation_rally_selector: {selector}")

    manifest_path = Path(_required_pipeline_value(pipeline, "clip_manifest"))
    clips = load_clip_manifest(manifest_path)[:limit]
    selected_pairs = [
        (clip.metadata.get("rally_id_start"), clip.metadata.get("rally_id_end"))
        for clip in clips
    ]
    if any(not start or not end for start, end in selected_pairs):
        raise ValueError("clip_manifest rally selector requires rally_id_start and rally_id_end for each clip")

    all_rallies = load_annotated_rallies(
        annotation_path,
        fps=fps,
        limit=None,
        include_serves=include_serves,
    )
    by_pair = {(rally.start_event_id, rally.end_event_id): rally for rally in all_rallies}
    selected: list[AnnotatedRally] = []
    for index, pair in enumerate(selected_pairs, start=1):
        rally = by_pair.get(pair)
        if rally is None:
            raise ValueError(f"annotation rally not found for clip selector: {pair[0]} -> {pair[1]}")
        selected.append(replace(rally, index=index, rally_id=f"rally_{index:04d}"))
    return selected


def _make_events(rallies: list[AnnotatedRally], fps: float) -> list[EventProposal]:
    events: list[EventProposal] = []
    for rally in rallies:
        events.append(_event(rally.start_event_id, "rally_start", rally.start_frame, fps, {"rally_id": rally.rally_id}))
        for shot in rally.shots:
            events.append(
                _event(
                    shot.source_event_id,
                    "shot_annotation",
                    shot.frame,
                    fps,
                    {
                        "rally_id": rally.rally_id,
                        "shot_index": shot.index,
                        "is_serve": shot.is_serve,
                        "player": shot.player,
                        "major": shot.major,
                        "minor": shot.minor,
                        "hand": shot.hand,
                        "source_details": shot.source_details,
                    },
                )
            )
        events.append(
            _event(
                rally.end_event_id,
                "rally_end",
                rally.end_frame,
                fps,
                {"rally_id": rally.rally_id, "winner": rally.metadata.get("winner", {})},
            )
        )
    return events


def _event(source_event_id: str, event_type: str, frame: int, fps: float, metadata: dict[str, Any]) -> EventProposal:
    return EventProposal(
        event_id=f"{event_type}_{source_event_id}",
        event_type=event_type,
        frame_index=frame,
        timestamp_s=frame / fps,
        confidence=1.0,
        provenance=Provenance(
            producer="bwf_annotation_event_adapter",
            method_id="bwf_annotation_gold_v1",
            source=source_event_id,
        ),
        metadata={"source_event_id": source_event_id, **metadata},
    )


def _make_shots(rallies: list[AnnotatedRally], fps: float, pipeline: dict[str, Any]) -> list[ShotRecord]:
    before = int(pipeline.get("shot_window_before_frames", 12))
    after = int(pipeline.get("shot_window_after_frames", 12))
    if before < 0 or after < 0:
        raise ValueError("shot window config must be non-negative")

    records: list[ShotRecord] = []
    shot_number = 1
    for rally in rallies:
        for shot in rally.shots:
            start_frame = max(rally.start_frame, shot.frame - before)
            end_frame = min(rally.end_frame, shot.frame + after)
            records.append(
                ShotRecord(
                    shot_id=f"shot_{shot_number:04d}",
                    rally_id=rally.rally_id,
                    start_frame=start_frame,
                    hit_frame=shot.frame,
                    end_frame=end_frame,
                    start_time_s=start_frame / fps,
                    hit_time_s=shot.frame / fps,
                    end_time_s=end_frame / fps,
                    confidence=1.0,
                    provenance=Provenance(
                        producer="bwf_annotation_shot_builder",
                        method_id="bwf_annotation_gold_v1",
                        source=shot.source_event_id,
                        config={"window_before_frames": before, "window_after_frames": after},
                    ),
                    window={"start_frame": start_frame, "end_frame": end_frame},
                    hitter={"player_name": shot.player, "role_hint": shot.player, "confidence": 1.0},
                    event_ids=[shot.source_event_id],
                    summary={"major": shot.major, "minor": shot.minor, "hand": shot.hand, "is_serve": shot.is_serve},
                )
            )
            shot_number += 1
    return records


def _attach_landing_proxies(
    shots: list[ShotRecord],
    observations: list[FrameObservation],
    *,
    rally_end_frames: dict[str, int],
    court_reference: dict[str, Any] | None,
) -> list[ShotRecord]:
    from badminton_platform.landing_proxy import build_landing_proxies

    proxies = build_landing_proxies(
        shots,
        observations,
        rally_end_frames=rally_end_frames,
        court_payload=court_reference,
    )
    updated: list[ShotRecord] = []
    for shot in shots:
        summary = dict(shot.summary)
        summary["landing_proxy"] = _ensure_landing_proxy_court_mapping(proxies[shot.shot_id], court_reference)
        updated.append(shot.model_copy(update={"summary": summary}))
    return updated


def _ensure_landing_proxy_court_mapping(
    proxy: dict[str, Any],
    court_reference: dict[str, Any] | None,
) -> dict[str, Any]:
    if court_reference is None or proxy.get("status") != "ok" or isinstance(proxy.get("court"), dict):
        return proxy
    projected = _project_court_payload_point(proxy.get("pixel"), court_reference)
    if projected is None:
        return proxy

    from badminton_platform.adapters.haoge_court_zones import classify_normalized_point

    enriched = dict(proxy)
    enriched.pop("court_status", None)
    enriched["court"] = {
        "x": round(projected["x"], 6),
        "y": round(projected["y"], 6),
        "unit": "normalized",
    }
    zone = classify_normalized_point(projected["x"], projected["y"])
    if zone is not None:
        enriched["zone"] = zone
    return enriched


def _project_court_payload_point(point: Any, court_reference: dict[str, Any]) -> dict[str, float] | None:
    if not isinstance(point, dict):
        return None
    x = _finite_float(point.get("x"))
    y = _finite_float(point.get("y"))
    if x is None or y is None:
        return None

    from badminton_platform.adapters.haoge_court_zones import build_court_geometry_from_payload

    geometry = build_court_geometry_from_payload(court_reference)
    if geometry is None:
        return None
    matrix = geometry.homography
    denominator = matrix[2][0] * x + matrix[2][1] * y + matrix[2][2]
    if abs(denominator) < 1e-12:
        return None
    projected_x = (matrix[0][0] * x + matrix[0][1] * y + matrix[0][2]) / denominator
    projected_y = (matrix[1][0] * x + matrix[1][1] * y + matrix[1][2]) / denominator
    if not math.isfinite(projected_x) or not math.isfinite(projected_y):
        return None
    return {"x": _clamp01(projected_x), "y": _clamp01(projected_y)}


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _clamp01(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def _court_reference_from_observations(observations: list[FrameObservation]) -> dict[str, Any] | None:
    candidates: dict[str, tuple[int, int, dict[str, Any]]] = {}
    for index, observation in enumerate(observations):
        court = observation.court
        if not isinstance(court, dict):
            continue
        key = _court_reference_key(court, index)
        count, first_index, _payload = candidates.get(key, (0, index, court))
        candidates[key] = (count + 1, first_index, court)
    if not candidates:
        return None
    _key, (_count, _first_index, payload) = max(
        candidates.items(),
        key=lambda item: (
            item[1][0],
            _court_reference_confidence(item[1][2]),
            -item[1][1],
        ),
    )
    return dict(payload)


def _court_reference_key(court: dict[str, Any], index: int) -> str:
    reference_id = court.get("court_reference_id")
    if reference_id not in (None, ""):
        return str(reference_id)
    try:
        return json.dumps(court, sort_keys=True, ensure_ascii=False)
    except TypeError:
        return f"court_index_{index}"


def _court_reference_confidence(court: dict[str, Any]) -> float:
    value = court.get("confidence")
    if isinstance(value, bool):
        return 0.0
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return 0.0
    return confidence if 0.0 <= confidence <= 1.0 else 0.0


def _make_actions(rallies: list[AnnotatedRally], shots: list[ShotRecord]) -> list[ActionPrediction]:
    annotated = [shot for rally in rallies for shot in rally.shots]
    actions: list[ActionPrediction] = []
    if len(shots) != len(annotated):
        raise ValueError("annotation and shot counts must match")
    for shot_record, annotation in zip(shots, annotated):
        actions.append(
            ActionPrediction(
                shot_id=shot_record.shot_id,
                confidence=1.0,
                provenance=Provenance(
                    producer="bwf_annotation_action_adapter",
                    method_id="bwf_annotation_gold_v1",
                    source=annotation.source_event_id,
                ),
                top_k=[ActionCandidate(label=annotation.minor, confidence=1.0)],
                metadata={
                    "major": annotation.major,
                    "minor": annotation.minor,
                    "hand": annotation.hand,
                    "source_event_id": annotation.source_event_id,
                },
            )
        )
    return actions


def _make_action_predictions(
    config: dict[str, Any],
    rallies: list[AnnotatedRally],
    shots: list[ShotRecord],
    observations: list[FrameObservation],
) -> tuple[list[ActionPrediction], dict[str, Any]]:
    pipeline = _pipeline_config(config)
    recognizer = pipeline.get("action_recognizer")
    if recognizer in (None, "", "bwf_annotation_gold_v1"):
        return _make_actions(rallies, shots), dict(DEFAULT_ACTION_SUMMARY)
    if recognizer == "ctrgcn_coco17_v1":
        from badminton_platform.adapters.ctrgcn_coco17 import run_ctrgcn_coco17

        result = run_ctrgcn_coco17(config, observations, shots)
    elif recognizer == "action_24class_v1":
        from badminton_platform.adapters.action_24class import run_action_24class

        result = run_action_24class(config, observations, shots)
    else:
        raise ValueError(f"unsupported pipeline.action_recognizer: {recognizer}")
    return result.actions, {
        "action_recognizer": str(recognizer),
        "action_failed_count": result.failed_count,
        "action_device": result.device,
        **result.summary,
    }


def _make_trajectory_events(
    config: dict[str, Any],
    observations: list[FrameObservation],
) -> tuple[list[FrameObservation], list[EventProposal], dict[str, Any]]:
    pipeline = _pipeline_config(config)
    detector = pipeline.get("trajectory_event_detector")
    if detector in (None, "", "none"):
        return observations, [], {}
    if detector != "solo_trajectory_v0":
        raise ValueError(f"unsupported pipeline.trajectory_event_detector: {detector}")

    detector_config = pipeline.get("solo_trajectory_event", {})
    if not isinstance(detector_config, dict):
        raise ValueError("pipeline.solo_trajectory_event must be an object")

    from badminton_platform.adapters.solo_trajectory_event import run_solo_trajectory_event

    result = run_solo_trajectory_event(observations, detector_config)
    return result.observations, result.events, result.summary


def _apply_observation_stability(
    config: dict[str, Any],
    observations: list[FrameObservation],
    video_info: dict[str, Any],
    video_path: Path | str | None = None,
    rallies: list[AnnotatedRally] | None = None,
) -> tuple[list[FrameObservation], dict[str, Any]]:
    observations, court_summary = _apply_court_reference(config, observations, video_info)
    observations, court_detector_summary = _apply_court_detector(config, observations, video_info, video_path, rallies)
    observations, pose_summary = _apply_pose_temporal_smoother(config, observations)
    return observations, {**court_summary, **court_detector_summary, **pose_summary}


def _apply_court_reference(
    config: dict[str, Any],
    observations: list[FrameObservation],
    video_info: dict[str, Any],
) -> tuple[list[FrameObservation], dict[str, Any]]:
    pipeline = _pipeline_config(config)
    reference = pipeline.get("court_reference")
    if reference in (None, "", "none"):
        return observations, {}
    if reference != "solo_reference_v0":
        raise ValueError(f"unsupported pipeline.court_reference: {reference}")

    reference_file = _required_pipeline_value(pipeline, "court_reference_file")
    reference_config = dict(_optional_mapping(pipeline, "court_reference_config"))
    reference_config.setdefault("image_shape", [int(video_info["height"]), int(video_info["width"])])

    from badminton_platform.adapters.court_reference import run_court_reference

    result = run_court_reference(observations, reference_file, reference_config)
    return result.observations, result.summary


def _apply_court_detector(
    config: dict[str, Any],
    observations: list[FrameObservation],
    video_info: dict[str, Any],
    video_path: Path | str | None,
    rallies: list[AnnotatedRally] | None = None,
) -> tuple[list[FrameObservation], dict[str, Any]]:
    pipeline = _pipeline_config(config)
    detector = pipeline.get("court_detector")
    if detector in (None, "", "none"):
        return observations, {}
    if detector != "solo_court_net_v0":
        raise ValueError(f"unsupported pipeline.court_detector: {detector}")
    if video_path is None:
        raise ValueError("pipeline.court_detector requires a video_path")

    detector_config = dict(_optional_mapping(pipeline, "solo_court_net"))

    from badminton_platform.adapters.solo_court_net import run_solo_court_net

    result = run_solo_court_net(video_path, observations, video_info, detector_config, rallies)
    return result.observations, result.summary


def _apply_pose_temporal_smoother(
    config: dict[str, Any],
    observations: list[FrameObservation],
) -> tuple[list[FrameObservation], dict[str, Any]]:
    pipeline = _pipeline_config(config)
    smoother = pipeline.get("pose_temporal_smoother")
    if smoother in (None, "", "none"):
        return observations, {}
    if smoother != "temporal_ema_v0":
        raise ValueError(f"unsupported pipeline.pose_temporal_smoother: {smoother}")

    smoother_config = _optional_mapping(pipeline, "pose_temporal_smoother_config")

    from badminton_platform.adapters.pose_temporal_smoother import run_pose_temporal_smoother

    result = run_pose_temporal_smoother(observations, smoother_config)
    return result.observations, result.summary


def _make_observations(config: dict[str, Any]) -> tuple[list[FrameObservation], dict[str, Any]]:
    pipeline = _pipeline_config(config)
    tracker = pipeline.get("shuttle_tracker")
    pose_estimator = pipeline.get("pose_estimator")
    observation_groups: list[list[FrameObservation]] = []
    summary = dict(DEFAULT_OBSERVATION_SUMMARY)
    visual_methods: list[str] = []

    if tracker not in (None, "", "none", "tracknet_v2", "tracknet_v3"):
        raise ValueError(f"unsupported pipeline.shuttle_tracker: {tracker}")
    if pose_estimator not in (None, "", "none", "rtmpose_coco17_v1"):
        raise ValueError(f"unsupported pipeline.pose_estimator: {pose_estimator}")

    if tracker == "tracknet_v2":
        from badminton_platform.adapters.tracknet_v2 import run_tracknet_probe

        result = run_tracknet_probe(config)
        observation_groups.append(result.observations)
        visual_methods.append("tracknet_v2")
        summary["shuttle_observations"] = sum(1 for observation in result.observations if observation.shuttle is not None)
        summary["shuttle_visible_count"] = sum(
            1
            for observation in result.observations
            if observation.shuttle is not None and observation.shuttle.get("visible") is True
        )
        summary["tracknet_skipped_tail_frames"] = result.skipped_tail_frames
        summary["tracknet_device"] = result.device

    if tracker == "tracknet_v3":
        from badminton_platform.adapters.tracknet_v3 import run_tracknet_v3_probe

        result = run_tracknet_v3_probe(config)
        observation_groups.append(result.observations)
        visual_methods.append("tracknet_v3")
        summary["shuttle_observations"] = sum(1 for observation in result.observations if observation.shuttle is not None)
        summary["shuttle_visible_count"] = sum(
            1
            for observation in result.observations
            if observation.shuttle is not None and observation.shuttle.get("visible") is True
        )
        summary["tracknet_skipped_tail_frames"] = result.skipped_tail_frames
        summary["tracknet_device"] = result.device

    if pose_estimator == "rtmpose_coco17_v1":
        from badminton_platform.adapters.rtmpose_coco17 import run_rtmpose_coco17

        result = run_rtmpose_coco17(config)
        observation_groups.append(result.observations)
        visual_methods.append("rtmpose_coco17_v1")
        summary["pose_observations"] = result.frame_count
        summary["pose_instances"] = result.instance_count
        summary["pose_device"] = result.device

    if not observation_groups:
        return [], summary
    observations = _merge_observations(observation_groups)
    summary["visual_observations"] = "+".join(visual_methods)
    return observations, summary


def _merge_observations(observation_groups: list[list[FrameObservation]]) -> list[FrameObservation]:
    by_frame: dict[int, FrameObservation] = {}
    for group in observation_groups:
        for observation in group:
            current = by_frame.get(observation.frame_index)
            by_frame[observation.frame_index] = observation if current is None else _merge_observation(current, observation)
    return [by_frame[index] for index in sorted(by_frame)]


def _merge_observation(left: FrameObservation, right: FrameObservation) -> FrameObservation:
    features = dict(left.features)
    features.update(right.features)
    return FrameObservation(
        frame_index=left.frame_index,
        timestamp_s=left.timestamp_s,
        status=_merged_status(left.status, right.status),
        confidence=max(left.confidence, right.confidence),
        provenance=Provenance(
            producer="visual_observation_fusion",
            method_id="visual_observation_fusion_v1",
            source=f"{left.provenance.producer}+{right.provenance.producer}",
        ),
        player_boxes=right.player_boxes or left.player_boxes,
        shuttle=left.shuttle if left.shuttle is not None else right.shuttle,
        court=left.court if left.court is not None else right.court,
        features=features,
    )


def _merged_status(left: str, right: str) -> str:
    if "failed" in (left, right):
        return "failed"
    if "warning" in (left, right):
        return "warning"
    return "ok"


def _sort_events(events: list[EventProposal]) -> list[EventProposal]:
    return sorted(
        events,
        key=lambda event: (event.frame_index, event.timestamp_s, event.event_type, event.event_id),
    )


def _make_quality_report(
    run_id: str,
    rally_count: int,
    observations_count: int,
    events_count: int,
    shots_count: int,
    actions_count: int,
    *,
    observation_summary: dict[str, Any] | None = None,
    action_summary: dict[str, Any] | None = None,
    error: str | None = None,
) -> QualityReport:
    provenance = Provenance(
        producer="bwf_annotation_qa",
        method_id="bwf_annotation_gold_v1",
        source=run_id,
    )
    status = "failed" if error else "ok"
    observation_summary = observation_summary or dict(DEFAULT_OBSERVATION_SUMMARY)
    action_summary = action_summary or dict(DEFAULT_ACTION_SUMMARY)
    visual_status = "ok" if observation_summary["visual_observations"] != "skipped" else "skipped"
    visual_message = (
        f"{observations_count} visual frame observations via {observation_summary['visual_observations']}"
        if visual_status == "ok"
        else "frame observations skipped for annotation-backed pipeline"
    )
    action_failed_count = int(action_summary.get("action_failed_count", 0))
    return QualityReport(
        run_id=run_id,
        status=status,
        confidence=1.0 if not error else 0.0,
        provenance=provenance,
        checks=[
            QualityCheck(
                name="visual_observations",
                status=visual_status,
                confidence=1.0,
                message=visual_message,
                provenance=provenance,
            ),
            QualityCheck(
                name="shots_have_actions",
                status="ok" if shots_count == actions_count and shots_count > 0 and action_failed_count == 0 else "warning",
                confidence=1.0,
                message=f"{shots_count} shots, {actions_count} action predictions, {action_failed_count} failed",
                provenance=provenance,
            ),
        ],
        summary={
            "rally_count": rally_count,
            "frame_observations": observations_count,
            **observation_summary,
            "event_proposals": events_count,
            "shot_records": shots_count,
            "action_predictions": actions_count,
            **action_summary,
        },
        errors=[error] if error else [],
    )


def _stage_rows(status: str, *, frame_observation_status: str = "skipped", error: str | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in STAGE_NAMES:
        row: dict[str, Any] = {"name": name, "status": status}
        if name == "frame_observation" and status == "ok":
            row["status"] = frame_observation_status
        if error:
            row["error"] = error
        rows.append(row)
    return rows


def _required_pipeline_value(config: dict[str, Any], key: str) -> Any:
    value = config.get(key)
    if value in (None, ""):
        raise ValueError(f"pipeline.{key} is required")
    return value


def _optional_mapping(config: dict[str, Any], key: str) -> dict[str, Any]:
    value = config.get(key, {})
    if not isinstance(value, dict):
        raise ValueError(f"pipeline.{key} must be an object")
    return value
