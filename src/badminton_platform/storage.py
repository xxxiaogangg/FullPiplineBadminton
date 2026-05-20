from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from badminton_platform.contracts import (
    ActionPrediction,
    ArtifactRef,
    EventProposal,
    FrameObservation,
    QualityReport,
    RunManifest,
    ShotRecord,
    VideoManifest,
)
from badminton_platform.io import write_json, write_jsonl


ARTIFACT_PATHS = {
    "run_manifest": "run_manifest.json",
    "video_manifest": "video_manifest.json",
    "cache_index": "cache_index.json",
    "frame_observations": "observations/frame_observations.jsonl",
    "event_proposals": "events/event_proposals.jsonl",
    "shot_records": "shots/shot_records.jsonl",
    "action_predictions": "shots/action_predictions.jsonl",
    "court_reference": "analysis/court_reference.json",
    "quality_report": "qa/quality_report.json",
}


def new_run_id(prefix: str = "run") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}_{stamp}_{uuid4().hex[:8]}"


class RunStorage:
    def __init__(self, runs_dir: Path | str, run_id: str | None = None):
        self.runs_dir = Path(runs_dir)
        self.run_id = run_id or new_run_id()
        self.run_dir = self.runs_dir / self.run_id

    def create(self) -> None:
        for relative in ARTIFACT_PATHS.values():
            (self.run_dir / relative).parent.mkdir(parents=True, exist_ok=True)

    def path(self, artifact_key: str) -> Path:
        return self.run_dir / ARTIFACT_PATHS[artifact_key]

    def write_run_manifest(self, manifest: RunManifest) -> None:
        write_json(self.path("run_manifest"), manifest)

    def write_video_manifest(self, manifest: VideoManifest) -> None:
        write_json(self.path("video_manifest"), manifest)

    def write_observations(self, observations: list[FrameObservation]) -> int:
        return write_jsonl(self.path("frame_observations"), observations)

    def write_events(self, events: list[EventProposal]) -> int:
        return write_jsonl(self.path("event_proposals"), events)

    def write_shots(self, shots: list[ShotRecord]) -> int:
        return write_jsonl(self.path("shot_records"), shots)

    def write_actions(self, actions: list[ActionPrediction]) -> int:
        return write_jsonl(self.path("action_predictions"), actions)

    def write_court_reference(self, reference: dict) -> None:
        write_json(self.path("court_reference"), reference)

    def write_quality_report(self, report: QualityReport) -> None:
        write_json(self.path("quality_report"), report)

    def write_cache_index(self, artifacts: dict[str, ArtifactRef]) -> None:
        write_json(
            self.path("cache_index"),
            {
                "run_id": self.run_id,
                "status": "ok",
                "artifacts": {key: ref.model_dump(mode="json") for key, ref in artifacts.items()},
            },
        )

    def artifact_refs(self, counts: dict[str, int | None]) -> dict[str, ArtifactRef]:
        refs: dict[str, ArtifactRef] = {}
        for key in counts:
            if key == "run_manifest":
                continue
            relative = ARTIFACT_PATHS[key]
            kind = "jsonl" if relative.endswith(".jsonl") else "json"
            refs[key] = ArtifactRef(path=relative, kind=kind, records=counts.get(key))
        return refs
