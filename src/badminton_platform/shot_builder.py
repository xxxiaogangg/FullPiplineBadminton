from __future__ import annotations

from badminton_platform.contracts import EventProposal, Provenance, ShotRecord


def build_shots_from_hits(
    events: list[EventProposal],
    *,
    fps: float,
    producer: str = "fake_shot_builder",
) -> list[ShotRecord]:
    hit_events = [event for event in events if event.event_type == "hit_candidate" and event.status == "ok"]
    shots: list[ShotRecord] = []
    for index, event in enumerate(hit_events, start=1):
        start_frame = max(0, event.frame_index - 3)
        end_frame = event.frame_index + 5
        provenance = Provenance(
            producer=producer,
            source=event.event_id,
            config={"window_before_frames": 3, "window_after_frames": 5},
        )
        shots.append(
            ShotRecord(
                shot_id=f"shot_{index:04d}",
                rally_id="rally_0001",
                start_frame=start_frame,
                hit_frame=event.frame_index,
                end_frame=end_frame,
                start_time_s=start_frame / fps,
                hit_time_s=event.frame_index / fps,
                end_time_s=end_frame / fps,
                confidence=round(min(0.99, event.confidence * 0.95), 3),
                provenance=provenance,
                window={"start_frame": start_frame, "end_frame": end_frame},
                hitter={
                    "role_hint": event.metadata.get("side", "unknown"),
                    "track_id": event.metadata.get("side", "unknown"),
                    "confidence": round(min(0.99, event.confidence * 0.9), 3),
                },
                event_ids=[event.event_id],
                summary={
                    "side": event.metadata.get("side", "unknown"),
                    "source_event_type": event.event_type,
                },
            )
        )
    return shots
