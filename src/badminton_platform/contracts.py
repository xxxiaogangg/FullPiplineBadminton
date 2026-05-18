from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


Status = Literal["pending", "ok", "warning", "failed", "skipped"]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Provenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    producer: str
    method_id: str
    version: str = "0.1.0"
    created_at: datetime = Field(default_factory=utc_now)
    source: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def default_method_id(cls, data: Any) -> Any:
        if isinstance(data, dict) and "method_id" not in data and "producer" in data:
            data = dict(data)
            data["method_id"] = data["producer"]
        return data


class ArtifactRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    kind: str
    records: int | None = None
    status: Status = "ok"


class VideoManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    video_id: str
    path: str
    status: Status = "ok"
    confidence: float = Field(ge=0.0, le=1.0)
    provenance: Provenance
    fps: float = Field(gt=0)
    frame_count: int = Field(ge=0)
    duration_s: float = Field(ge=0)
    width: int | None = Field(default=None, ge=0)
    height: int | None = Field(default=None, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RunManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    status: Status
    confidence: float = Field(ge=0.0, le=1.0)
    provenance: Provenance
    video_path: str
    config_path: str
    runs_dir: str
    started_at: datetime
    completed_at: datetime | None = None
    stages: list[dict[str, Any]] = Field(default_factory=list)
    artifacts: dict[str, ArtifactRef] = Field(default_factory=dict)
    error: str | None = None


class FrameObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frame_index: int = Field(ge=0)
    timestamp_s: float = Field(ge=0)
    status: Status = "ok"
    confidence: float = Field(ge=0.0, le=1.0)
    provenance: Provenance
    player_boxes: list[dict[str, Any]] = Field(default_factory=list)
    shuttle: dict[str, Any] | None = None
    court: dict[str, Any] | None = None
    features: dict[str, Any] = Field(default_factory=dict)


class EventProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str
    event_type: str
    frame_index: int = Field(ge=0)
    timestamp_s: float = Field(ge=0)
    status: Status = "ok"
    confidence: float = Field(ge=0.0, le=1.0)
    provenance: Provenance
    metadata: dict[str, Any] = Field(default_factory=dict)


class ShotRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shot_id: str
    rally_id: str
    start_frame: int = Field(ge=0)
    hit_frame: int = Field(ge=0)
    end_frame: int = Field(ge=0)
    start_time_s: float = Field(ge=0)
    hit_time_s: float = Field(ge=0)
    end_time_s: float = Field(ge=0)
    status: Status = "ok"
    confidence: float = Field(ge=0.0, le=1.0)
    provenance: Provenance
    window: dict[str, int] = Field(default_factory=dict)
    hitter: dict[str, Any] = Field(default_factory=dict)
    event_ids: list[str] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)


class ActionCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    confidence: float = Field(ge=0.0, le=1.0)


class ActionPrediction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shot_id: str
    status: Status = "ok"
    confidence: float = Field(ge=0.0, le=1.0)
    provenance: Provenance
    top_k: list[ActionCandidate]
    metadata: dict[str, Any] = Field(default_factory=dict)


class QualityCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    status: Status
    confidence: float = Field(ge=0.0, le=1.0)
    message: str
    provenance: Provenance


class QualityReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    status: Status
    confidence: float = Field(ge=0.0, le=1.0)
    provenance: Provenance
    checks: list[QualityCheck] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
