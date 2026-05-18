#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare trajectory hit candidates with BWF annotation JSON shots.")
    parser.add_argument("--run-dir", required=True, help="Path to a completed run directory.")
    parser.add_argument("--annotation-json", help="Override annotation JSON path; defaults to video_manifest provenance.source.")
    parser.add_argument("--max-error-frames", type=int, default=6)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = evaluate_hit_alignment(
        Path(args.run_dir),
        annotation_json=Path(args.annotation_json) if args.annotation_json else None,
        max_error_frames=args.max_error_frames,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def evaluate_hit_alignment(
    run_dir: Path,
    *,
    annotation_json: Path | None = None,
    max_error_frames: int = 6,
) -> dict[str, Any]:
    if max_error_frames < 0:
        raise ValueError("max_error_frames must be non-negative")
    events = _read_jsonl(run_dir / "events" / "event_proposals.jsonl")
    video_manifest = _read_json(run_dir / "video_manifest.json")
    fps = _float_or_none(video_manifest.get("fps")) or 30.0
    annotation_path = annotation_json or _annotation_path_from_manifest(video_manifest)
    annotation = _read_json(annotation_path)
    annotation_events = _annotation_events_by_id(annotation)
    gold = _gold_shots(events, annotation_events)
    hits = _hit_candidates(events)
    matches, unmatched_gold, unmatched_hits = _match_hits(gold, hits, max_error_frames)
    errors = [abs(match["error_frames"]) for match in matches]
    return {
        "run_dir": str(run_dir),
        "annotation_json": str(annotation_path),
        "fps": fps,
        "max_error_frames": max_error_frames,
        "gold_count": len(gold),
        "hit_candidate_count": len(hits),
        "matched_count": len(matches),
        "unmatched_gold_count": len(unmatched_gold),
        "unmatched_hit_count": len(unmatched_hits),
        "json_frame_mismatch_count": sum(1 for item in gold if item.get("json_frame_mismatch")),
        "mean_abs_error_frames": _mean(errors),
        "median_abs_error_frames": _median(errors),
        "max_abs_error_frames": max(errors) if errors else None,
        "mean_abs_error_s": _seconds(_mean(errors), fps),
        "median_abs_error_s": _seconds(_median(errors), fps),
        "max_abs_error_s": _seconds(max(errors), fps) if errors else None,
        "matches": matches,
        "unmatched_gold": unmatched_gold,
        "unmatched_hits": unmatched_hits,
    }


def _annotation_path_from_manifest(video_manifest: dict[str, Any]) -> Path:
    provenance = video_manifest.get("provenance")
    source = provenance.get("source") if isinstance(provenance, dict) else None
    if not isinstance(source, str) or not source:
        raise ValueError("video_manifest.provenance.source does not point to an annotation JSON")
    return Path(source)


def _gold_shots(events: list[dict[str, Any]], annotation_events: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    gold = []
    for event in events:
        if event.get("event_type") != "shot_annotation":
            continue
        metadata = event.get("metadata") if isinstance(event.get("metadata"), dict) else {}
        source_event_id = str(metadata.get("source_event_id", ""))
        annotation_event = annotation_events.get(source_event_id, {})
        json_frame = _int_or_none(annotation_event.get("frame"))
        event_frame = _int_or_none(event.get("frame_index"))
        frame = json_frame if json_frame is not None else event_frame
        if frame is None:
            continue
        details = annotation_event.get("details") if isinstance(annotation_event.get("details"), dict) else {}
        gold.append(
            {
                "source_event_id": source_event_id,
                "frame": frame,
                "event_frame": event_frame,
                "json_frame": json_frame,
                "json_frame_mismatch": json_frame is not None and event_frame is not None and json_frame != event_frame,
                "player": metadata.get("player") or details.get("player") or details.get("serving_player"),
                "major": metadata.get("major") or details.get("major"),
                "minor": metadata.get("minor") or details.get("minor"),
                "is_serve": bool(metadata.get("is_serve")),
            }
        )
    return sorted(gold, key=lambda item: item["frame"])


def _hit_candidates(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    hits = []
    for event in events:
        if event.get("event_type") != "hit_candidate":
            continue
        frame = _int_or_none(event.get("frame_index"))
        if frame is None:
            continue
        metadata = event.get("metadata") if isinstance(event.get("metadata"), dict) else {}
        hits.append(
            {
                "event_id": event.get("event_id"),
                "frame": frame,
                "confidence": event.get("confidence"),
                "trajectory_segment_id": metadata.get("trajectory_segment_id"),
                "x": metadata.get("x"),
                "y": metadata.get("y"),
            }
        )
    return sorted(hits, key=lambda item: item["frame"])


def _match_hits(
    gold: list[dict[str, Any]],
    hits: list[dict[str, Any]],
    max_error_frames: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    available = set(range(len(hits)))
    matches: list[dict[str, Any]] = []
    unmatched_gold: list[dict[str, Any]] = []
    for shot in gold:
        nearest_index = _nearest_hit_index(shot["frame"], hits, available)
        if nearest_index is None:
            unmatched_gold.append(shot)
            continue
        hit = hits[nearest_index]
        error = hit["frame"] - shot["frame"]
        if abs(error) > max_error_frames:
            unmatched_gold.append({**shot, "nearest_hit_frame": hit["frame"], "nearest_error_frames": error})
            continue
        available.remove(nearest_index)
        matches.append(
            {
                "source_event_id": shot["source_event_id"],
                "gold_frame": shot["frame"],
                "hit_frame": hit["frame"],
                "error_frames": error,
                "player": shot.get("player"),
                "major": shot.get("major"),
                "minor": shot.get("minor"),
                "hit_event_id": hit.get("event_id"),
                "hit_confidence": hit.get("confidence"),
                "trajectory_segment_id": hit.get("trajectory_segment_id"),
            }
        )
    unmatched_hits = [hits[index] for index in sorted(available)]
    return matches, unmatched_gold, unmatched_hits


def _nearest_hit_index(frame: int, hits: list[dict[str, Any]], available: set[int]) -> int | None:
    if not available:
        return None
    return min(available, key=lambda index: (abs(hits[index]["frame"] - frame), hits[index]["frame"]))


def _annotation_events_by_id(annotation: dict[str, Any]) -> dict[str, dict[str, Any]]:
    events = annotation.get("events")
    if not isinstance(events, list):
        raise ValueError("annotation JSON must contain events list")
    return {
        str(event.get("event_id")): event
        for event in events
        if isinstance(event, dict) and event.get("event_id") is not None
    }


def _read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"JSON must be an object: {path}")
    return data


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _mean(values: list[int]) -> float | None:
    return float(statistics.mean(values)) if values else None


def _median(values: list[int]) -> float | None:
    return float(statistics.median(values)) if values else None


def _seconds(value: float | None, fps: float) -> float | None:
    if value is None or fps <= 0:
        return None
    return value / fps


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _float_or_none(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


if __name__ == "__main__":
    raise SystemExit(main())
