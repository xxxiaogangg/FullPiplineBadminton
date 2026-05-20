from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Iterable

from badminton_platform.training.tracknet_data import TrackNetFrameLabel, TrackNetWindow


DEFAULT_TOLERANCES = (5.0, 10.0, 20.0)
DEFAULT_THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)


def stable_json(data: Any) -> str:
    return json.dumps(_jsonable(data), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def stable_hash(data: Any) -> str:
    return hashlib.sha256(stable_json(data).encode("utf-8")).hexdigest()


def build_dataset_manifest(
    *,
    data_root: Path,
    train_windows: list[TrackNetWindow],
    eval_windows: list[TrackNetWindow],
    config: dict[str, Any],
) -> dict[str, Any]:
    train_summary = summarize_windows(train_windows)
    eval_summary = summarize_windows(eval_windows)
    rows = [_window_row("train", window) for window in train_windows]
    rows.extend(_window_row("eval", window) for window in eval_windows)
    return {
        "schema": "tracknet_manifest_v1",
        "data_root": str(data_root),
        "config": _jsonable(config),
        "config_hash": stable_hash(config),
        "train": train_summary,
        "eval": eval_summary,
        "window_count": len(rows),
        "window_hash": stable_hash(rows),
    }


def summarize_windows(windows: list[TrackNetWindow]) -> dict[str, Any]:
    split_stats: dict[str, dict[str, Any]] = defaultdict(_empty_stats)
    match_stats: dict[str, dict[str, Any]] = defaultdict(_empty_stats)
    for window in windows:
        match = _match_key(window)
        for stats in (split_stats[window.split], match_stats[match]):
            stats["windows"] += 1
            stats["frames"] += len(window.labels)
            stats["visible"] += sum(1 for label in window.labels if label.visible and label.x is not None and label.y is not None)
            stats["csv_files"].add(str(window.csv_path))
            stats["video_files"].add(str(window.video_path))
    return {
        "total_windows": len(windows),
        "splits": _finalize_stats(split_stats),
        "matches": _finalize_stats(match_stats),
    }


def compute_protocol_metrics(
    records: list[dict[str, Any]],
    *,
    thresholds: Iterable[float] = DEFAULT_THRESHOLDS,
    tolerances: Iterable[float] = DEFAULT_TOLERANCES,
    requested_threshold: float = 0.5,
    requested_tolerance: float = 10.0,
    guard_threshold: float = 0.5,
    guard_tolerance: float = 10.0,
) -> dict[str, Any]:
    thresholds = _with_required_values(tuple(float(value) for value in thresholds), (requested_threshold, guard_threshold))
    tolerances = _with_required_values(tuple(float(value) for value in tolerances), (requested_tolerance, guard_tolerance))
    by_threshold: dict[str, Any] = {}
    best: dict[str, Any] | None = None
    for threshold in thresholds:
        threshold_rows: dict[str, Any] = {}
        for tolerance in tolerances:
            metrics = _metrics_for(records, threshold=threshold, tolerance=tolerance, include_per_match=True)
            threshold_rows[_number_key(tolerance)] = metrics
            if best is None or _is_better(metrics, best):
                best = {"threshold": threshold, "tolerance": tolerance, **metrics}
        by_threshold[_number_key(threshold)] = threshold_rows
    requested_threshold = _nearest(thresholds, requested_threshold)
    requested_tolerance = _nearest(tolerances, requested_tolerance)
    guard_threshold = _nearest(thresholds, guard_threshold)
    guard_tolerance = _nearest(tolerances, guard_tolerance)
    return {
        "best": best or {},
        "default": by_threshold[_number_key(requested_threshold)][_number_key(requested_tolerance)],
        "guard": by_threshold[_number_key(guard_threshold)][_number_key(guard_tolerance)],
        "requested_threshold": requested_threshold,
        "requested_tolerance": requested_tolerance,
        "guard_threshold": guard_threshold,
        "guard_tolerance": guard_tolerance,
        "threshold_sweep": by_threshold,
        "thresholds": list(thresholds),
        "tolerances": list(tolerances),
    }


def postprocess_records_identity(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    return [dict(record) for record in records], {"method": "identity_v1"}


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(data), indent=2, sort_keys=True), encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(stable_json(row) + "\n" for row in rows), encoding="utf-8")


def write_history_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({key for row in rows for key in row})
    lines = [",".join(keys)]
    for row in rows:
        lines.append(",".join(_csv_cell(row.get(key)) for key in keys))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _metrics_for(records: list[dict[str, Any]], *, threshold: float, tolerance: float, include_per_match: bool) -> dict[str, Any]:
    total = visible_count = tp = tn = fp1 = fp2 = fn = 0
    distances: list[float] = []
    per_match_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        total += 1
        match = str(record.get("match", "unknown"))
        per_match_records[match].append(record)
        label_visible = bool(record["label_visible"])
        pred_visible = float(record["confidence"]) >= threshold
        if label_visible:
            visible_count += 1
        if label_visible and pred_visible:
            distance = math.dist((float(record["pred_x"]), float(record["pred_y"])), (float(record["label_x"]), float(record["label_y"])))
            distances.append(distance)
            if distance <= tolerance:
                tp += 1
            else:
                fp2 += 1
                fn += 1
        elif label_visible:
            fn += 1
        elif pred_visible:
            fp1 += 1
        else:
            tn += 1
    precision = tp / max(1, tp + fp1 + fp2)
    recall = tp / max(1, tp + fn)
    f1 = 2.0 * precision * recall / max(1e-12, precision + recall)
    mae = sum(distances) / len(distances) if distances else 0.0
    rmse = math.sqrt(sum(value * value for value in distances) / len(distances)) if distances else 0.0
    result = {
        "threshold": threshold,
        "tolerance_px": tolerance,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mae_px": mae,
        "rmse_px": rmse,
        "tp": tp,
        "tn": tn,
        "fp1": fp1,
        "fp2": fp2,
        "fn": fn,
        "visible_count": visible_count,
        "total_count": total,
    }
    if include_per_match:
        result["per_match"] = {
            match: _metrics_for(match_records, threshold=threshold, tolerance=tolerance, include_per_match=False)
            for match, match_records in sorted(per_match_records.items())
        }
    return result


def _is_better(candidate: dict[str, Any], current: dict[str, Any]) -> bool:
    return (candidate.get("f1", 0.0), -candidate.get("rmse_px", 0.0)) > (current.get("f1", 0.0), -current.get("rmse_px", 0.0))


def _window_row(kind: str, window: TrackNetWindow) -> dict[str, Any]:
    return {
        "kind": kind,
        "split": window.split,
        "match": _match_key(window),
        "csv": str(window.csv_path),
        "video": str(window.video_path),
        "frame_indices": list(window.frame_indices),
        "labels": [
            {"frame_index": label.frame_index, "visible": label.visible, "x": label.x, "y": label.y}
            for label in window.labels
        ],
    }


def _match_key(window: TrackNetWindow) -> str:
    try:
        rel = window.csv_path.parts[-4:-2]
        if len(rel) == 2:
            return f"{rel[0]}/{rel[1]}"
    except IndexError:
        pass
    return f"{window.split}/{window.csv_path.parent.parent.name}"


def _empty_stats() -> dict[str, Any]:
    return {"windows": 0, "frames": 0, "visible": 0, "csv_files": set(), "video_files": set()}


def _finalize_stats(stats_by_key: dict[str, dict[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, stats in sorted(stats_by_key.items()):
        frames = int(stats["frames"])
        visible = int(stats["visible"])
        result[key] = {
            "windows": int(stats["windows"]),
            "frames": frames,
            "visible": visible,
            "visible_rate": visible / max(1, frames),
            "csv_count": len(stats["csv_files"]),
            "video_count": len(stats["video_files"]),
        }
    return result


def _nearest(values: tuple[float, ...], target: float) -> float:
    return min(values, key=lambda value: abs(value - target))


def _with_required_values(values: tuple[float, ...], required: tuple[float, ...]) -> tuple[float, ...]:
    merged = {float(value) for value in values}
    merged.update(float(value) for value in required)
    return tuple(sorted(merged))


def _number_key(value: float) -> str:
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return text or "0"


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, set):
        return sorted(_jsonable(item) for item in value)
    return value


def _csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        text = stable_json(value)
        return '"' + text.replace('"', '""') + '"'
    text = str(value)
    if "," in text or "\n" in text or '"' in text:
        return '"' + text.replace('"', '""') + '"'
    return text
