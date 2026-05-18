from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from badminton_platform.contracts import (
    ActionCandidate,
    ActionPrediction,
    EventProposal,
    FrameObservation,
    Provenance,
    QualityCheck,
    QualityReport,
    RunManifest,
    VideoManifest,
)
from badminton_platform.shot_builder import build_shots_from_hits
from badminton_platform.storage import RunStorage


STAGE_NAMES = [
    "video_manifest",
    "frame_observation",
    "event_proposal",
    "shot_builder",
    "action_prediction",
    "quality_report",
]


def load_config(path: Path | str) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _pipeline_config(config: dict[str, Any]) -> dict[str, Any]:
    return config.get("pipeline", config)


def validate_video_path(video_path: Path) -> None:
    if not video_path.exists():
        raise FileNotFoundError(f"video does not exist: {video_path}")
    if not video_path.is_file():
        raise ValueError(f"video path is not a file: {video_path}")
    if video_path.suffix.lower() != ".mp4":
        raise ValueError(f"fake baseline expects an .mp4 file: {video_path}")


def make_video_manifest(video_path: Path, config: dict[str, Any]) -> VideoManifest:
    pipeline = _pipeline_config(config)
    fps = float(pipeline.get("fps", 30.0))
    frame_count = int(pipeline.get("frame_count", 20))
    return VideoManifest(
        video_id=video_path.stem,
        path=str(video_path),
        confidence=0.5,
        provenance=Provenance(
            producer="baseline_fake_video_probe",
            source=str(video_path),
            config={"mode": "synthetic_probe"},
        ),
        fps=fps,
        frame_count=frame_count,
        duration_s=frame_count / fps,
        width=1280,
        height=720,
        metadata={"file_size_bytes": video_path.stat().st_size},
    )


def make_observations(video: VideoManifest, config: dict[str, Any]) -> list[FrameObservation]:
    pipeline = _pipeline_config(config)
    frame_count = int(pipeline.get("frame_count", video.frame_count))
    step = int(pipeline.get("frame_step", 3))
    observations: list[FrameObservation] = []
    for frame_index in range(frame_count):
        side = "near" if frame_index < frame_count / 2 else "far"
        confidence = round(0.62 + (frame_index % 5) * 0.04, 3)
        observations.append(
            FrameObservation(
                frame_index=frame_index,
                timestamp_s=frame_index / video.fps,
                confidence=confidence,
                provenance=Provenance(
                    producer="baseline_fake_observer",
                    source=video.video_id,
                    config={"frame_step": step},
                ),
                player_boxes=[
                    {"player_id": "near", "bbox": [180 + frame_index, 360, 120, 250], "confidence": 0.7},
                    {"player_id": "far", "bbox": [880 - frame_index, 120, 110, 230], "confidence": 0.66},
                ],
                shuttle={"xy": [640 + frame_index * 2, 260 + (frame_index % 4) * 12], "confidence": confidence},
                court={"homography": "identity_fake", "confidence": 0.55},
                features={"motion_bucket": frame_index // max(1, step), "dominant_side": side},
            )
        )
    return observations


def make_events(video: VideoManifest, config: dict[str, Any]) -> list[EventProposal]:
    pipeline = _pipeline_config(config)
    hit_frames = [int(frame) for frame in pipeline.get("hit_frames", [6, 14])]
    selected = set(int(frame) for frame in pipeline.get("selected_hit_frames", hit_frames[:2]))
    events: list[EventProposal] = []
    for index, frame_index in enumerate(hit_frames, start=1):
        events.append(
            EventProposal(
                event_id=f"hit_{index:04d}",
                event_type="hit_candidate",
                frame_index=frame_index,
                timestamp_s=frame_index / video.fps,
                confidence=0.84 if frame_index in selected else 0.58,
                provenance=Provenance(
                    producer="baseline_fake_event_proposer",
                    source=video.video_id,
                    config={"hit_frames": hit_frames},
                ),
                metadata={"selected": frame_index in selected, "side": "near" if index % 2 else "far"},
            )
        )
    return [event for event in events if event.metadata["selected"]]


def make_actions(shots, config: dict[str, Any]) -> list[ActionPrediction]:
    pipeline = _pipeline_config(config)
    labels = list(pipeline.get("action_labels", ["clear", "drop", "smash", "drive"]))
    actions: list[ActionPrediction] = []
    for index, shot in enumerate(shots):
        rotated = labels[index:] + labels[:index]
        top_k = [
            ActionCandidate(label=rotated[0], confidence=0.61),
            ActionCandidate(label=rotated[1], confidence=0.24),
            ActionCandidate(label=rotated[2], confidence=0.10),
        ]
        actions.append(
            ActionPrediction(
                shot_id=shot.shot_id,
                confidence=top_k[0].confidence,
                provenance=Provenance(
                    producer="baseline_fake_action_classifier",
                    source=shot.shot_id,
                    config={"top_k": 3},
                ),
                top_k=top_k,
                metadata={"adapter_boundary": "replace with Solo/Action classifier"},
            )
        )
    return actions


def make_quality_report(
    run_id: str,
    observations_count: int,
    events_count: int,
    shots_count: int,
    actions_count: int,
    *,
    error: str | None = None,
) -> QualityReport:
    provenance = Provenance(producer="baseline_fake_qa", source=run_id)
    status = "failed" if error else "ok"
    checks = [
        QualityCheck(
            name="observations_present",
            status="ok" if observations_count > 0 else "failed",
            confidence=1.0,
            message=f"{observations_count} frame observations",
            provenance=provenance,
        ),
        QualityCheck(
            name="shots_have_actions",
            status="ok" if shots_count == actions_count and shots_count > 0 else "warning",
            confidence=0.9,
            message=f"{shots_count} shots, {actions_count} action predictions",
            provenance=provenance,
        ),
    ]
    if error:
        checks.append(
            QualityCheck(
                name="pipeline_exception",
                status="failed",
                confidence=1.0,
                message=error,
                provenance=provenance,
            )
        )
    return QualityReport(
        run_id=run_id,
        status=status,
        confidence=0.75 if not error else 0.0,
        provenance=provenance,
        checks=checks,
        summary={
            "frame_observations": observations_count,
            "event_proposals": events_count,
            "shot_records": shots_count,
            "action_predictions": actions_count,
        },
        errors=[error] if error else [],
    )


def _stage_rows(status: str, *, error: str | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in STAGE_NAMES:
        row: dict[str, Any] = {"name": name, "status": status}
        if error:
            row["error"] = error
        rows.append(row)
    return rows


def run_fake_pipeline(video_path: Path | str, config_path: Path | str, runs_dir: Path | str) -> Path:
    video_path = Path(video_path)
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
        provenance=Provenance(producer="baseline_fake_pipeline", source=str(config_path)),
        video_path=str(video_path),
        config_path=str(config_path),
        runs_dir=str(runs_dir),
        started_at=started_at,
        stages=_stage_rows("pending"),
    )
    storage.write_run_manifest(run_manifest)

    try:
        validate_video_path(video_path)
        video_manifest = make_video_manifest(video_path, config)
        observations = make_observations(video_manifest, config)
        events = make_events(video_manifest, config)
        shots = build_shots_from_hits(events, fps=video_manifest.fps)
        actions = make_actions(shots, config)
        quality = make_quality_report(storage.run_id, len(observations), len(events), len(shots), len(actions))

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
        storage.write_quality_report(quality)
        artifacts = storage.artifact_refs(counts)
        storage.write_cache_index(artifacts)
        run_manifest.status = "ok"
        run_manifest.confidence = quality.confidence
        run_manifest.completed_at = datetime.now(timezone.utc)
        run_manifest.stages = _stage_rows("ok")
        run_manifest.artifacts = artifacts
        storage.write_run_manifest(run_manifest)
        return storage.run_dir
    except Exception as exc:
        quality = make_quality_report(storage.run_id, 0, 0, 0, 0, error=str(exc))
        storage.write_quality_report(quality)
        counts = {
            "quality_report": None,
            "cache_index": None,
        }
        artifacts = storage.artifact_refs(counts)
        storage.write_cache_index(artifacts)
        run_manifest.status = "failed"
        run_manifest.confidence = 0.0
        run_manifest.completed_at = datetime.now(timezone.utc)
        run_manifest.stages = _stage_rows("failed", error=str(exc))
        run_manifest.artifacts = artifacts
        run_manifest.error = str(exc)
        storage.write_run_manifest(run_manifest)
        raise RuntimeError(f"pipeline failed; run_dir={storage.run_dir}: {exc}") from exc
