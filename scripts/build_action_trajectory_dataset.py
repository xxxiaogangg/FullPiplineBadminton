from __future__ import annotations

import argparse
import json
import pickle
import re
import shutil
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from badminton_platform.adapters.tracknet_v3 import (  # noqa: E402
    TrackNetV3RuntimeConfig,
    _load_models,
    _predict_tracknet_detections,
    _resolve_device,
)


DEFAULT_SOURCE = Path("/home/gang/gang_study/Python_code_manage/Badmintion/2DActionRecognition/badminton_dataset_coco17_group24_holdout_v1")
DEFAULT_OUTPUT = Path("models/experiments/action_24class_scale/20260520_round03_traj_fusion/data_full")
DEFAULT_CHECKPOINT = Path("models/experiments/tracknet_full_20260519/v3/phase2_medium_20260519_232158/TrackNet_best.pt")


@dataclass(frozen=True)
class TrackNetRuntime:
    torch: Any
    cv2: Any
    model: Any
    config: TrackNetV3RuntimeConfig


class PhaseLogger:
    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.log_path = output_dir / "run.log"
        output_dir.mkdir(parents=True, exist_ok=True)
        self._handle = self.log_path.open("a", encoding="utf-8", buffering=1)

    def close(self) -> None:
        self._handle.close()

    def log(self, phase: str, **payload: Any) -> None:
        row = {"phase": phase, **payload}
        line = json.dumps(row, ensure_ascii=False, sort_keys=True, default=_json_default)
        print(line, flush=True)
        self._handle.write(line + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build action COCO17 pkl enriched with TrackNet V3 shuttle trajectories.")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--source-ready", type=Path, default=None, help="Optional source ACTION_DATA_READY.json with train_pkl/val_pkl paths.")
    parser.add_argument("--train-pkl", type=Path, default=None)
    parser.add_argument("--val-pkl", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="auto", help='auto, cpu, cuda, or cuda:N.')
    parser.add_argument("--limit-shots", type=int, default=None, help="Gate mode: process at most this many train+val shots, e.g. 512.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--input-size", default="512x288")
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--bg-mode", default="subtract", choices=["", "subtract", "subtract_concat", "concat"])
    parser.add_argument("--eval-mode", default="weight", choices=["nonoverlap", "average", "weight"])
    parser.add_argument("--median-strategy", default="window", choices=["window", "clip_video"])
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--nms-radius", type=int, default=8)
    parser.add_argument("--frame-cache-ready", type=Path, default=None, help="Optional ACTION_FRAME_CACHE_READY.json for resized frame cache.")
    parser.add_argument("--frame-cache-dir", type=Path, default=None, help="Optional frame cache directory containing frame_cache_manifest.jsonl.")
    parser.add_argument("--copy-metadata", action="store_true", help="Copy label/split metadata files from source-dir when present.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    logger = PhaseLogger(args.output_dir)
    try:
        return _main(args, logger, started)
    except Exception as exc:  # noqa: BLE001 - preserve run log with failure details.
        logger.log("FAILED", error=repr(exc), elapsed_s=round(time.perf_counter() - started, 3), output_dir=str(args.output_dir))
        raise
    finally:
        logger.close()


def _main(args: argparse.Namespace, logger: PhaseLogger, started: float) -> int:
    logger.log(
        "START",
        script="build_action_trajectory_dataset.py",
        output_dir=str(args.output_dir),
        log_path=str(logger.log_path),
        limit_shots=args.limit_shots,
    )
    ready_paths = _paths_from_source_ready(args.source_ready) if args.source_ready else {}
    train_pkl = args.train_pkl or ready_paths.get("train") or args.source_dir / "badminton_train.pkl"
    val_pkl = args.val_pkl or ready_paths.get("val") or args.source_dir / "badminton_val.pkl"
    logger.log("DATASET_SCAN", source_dir=str(args.source_dir), train_pkl=str(train_pkl), val_pkl=str(val_pkl))
    train_rows = _load_pickle(train_pkl, split="train")
    val_rows = _load_pickle(val_pkl, split="val")
    train_rows, val_rows = _limit_rows(train_rows, val_rows, args.limit_shots)
    frame_cache = _load_frame_cache(args)
    logger.log(
        "MANIFEST_READY",
        train_shots=len(train_rows),
        val_shots=len(val_rows),
        total_shots=len(train_rows) + len(val_rows),
        frame_cache_ready=bool(frame_cache),
        frame_cache_manifest=str(frame_cache["manifest_path"]) if frame_cache else None,
    )

    logger.log("CHECKPOINT_LOAD", checkpoint=str(args.checkpoint), device=args.device)
    runtime = _load_tracknet_runtime(args)
    logger.log(
        "EVAL_START",
        task="enrich_action_rows",
        shots=len(train_rows) + len(val_rows),
        device=runtime.config.device,
        checkpoint=str(runtime.config.checkpoint),
        batch_size=runtime.config.batch_size,
    )

    failures: list[dict[str, Any]] = []
    train_enriched, train_stats = _enrich_split("train", train_rows, runtime, logger, failures, started=started, frame_cache=frame_cache)
    val_enriched, val_stats = _enrich_split("val", val_rows, runtime, logger, failures, started=started, frame_cache=frame_cache)

    out_train = args.output_dir / "badminton_train.pkl"
    out_val = args.output_dir / "badminton_val.pkl"
    _write_pickle(out_train, train_enriched)
    _write_pickle(out_val, val_enriched)
    if args.copy_metadata:
        _copy_metadata_files(args.source_dir, args.output_dir)
    if failures:
        _write_jsonl(args.output_dir / "failed_shots.jsonl", failures)

    stats = _feature_stats(train_enriched, val_enriched, failures=failures)
    stats["splits"]["train"]["runtime"] = train_stats
    stats["splits"]["val"]["runtime"] = val_stats
    manifest = _manifest(args, runtime, out_train, out_val, stats)
    ready = {
        "ready": True,
        "source_name": "tracknet_v3_enriched_coco17_action",
        "schema": "mmaction_pose_coco17_group24_with_frames_shuttle",
        "train_pkl": str(out_train),
        "val_pkl": str(out_val),
        "feature_manifest": str(args.output_dir / "feature_manifest.json"),
        "feature_stats": str(args.output_dir / "feature_stats.json"),
        "shot_count": stats["shot_count"],
        "failed_shots": len(failures),
        "limit_shots": args.limit_shots,
        "created_at": manifest["created_at"],
    }
    _write_json(args.output_dir / "feature_stats.json", stats)
    _write_json(args.output_dir / "feature_manifest.json", manifest)
    _write_json(args.output_dir / "ACTION_DATA_READY.json", ready)
    logger.log("EVAL_END", shots=stats["shot_count"], failed=len(failures), frame_count=stats["frame_count"])
    logger.log(
        "ARTIFACTS_WRITTEN",
        train_pkl=str(out_train),
        val_pkl=str(out_val),
        feature_stats=str(args.output_dir / "feature_stats.json"),
        manifest=str(args.output_dir / "feature_manifest.json"),
        ready=str(args.output_dir / "ACTION_DATA_READY.json"),
    )
    logger.log("ACTION_DATA_READY", ready=str(args.output_dir / "ACTION_DATA_READY.json"), shot_count=stats["shot_count"])
    logger.log("DONE", status="ready", elapsed_s=round(time.perf_counter() - started, 3), output_dir=str(args.output_dir))
    return 0


def _load_tracknet_runtime(args: argparse.Namespace) -> TrackNetRuntime:
    import importlib

    torch = importlib.import_module("torch")
    cv2 = importlib.import_module("cv2")
    device = _resolve_device(torch, str(args.device))
    config = TrackNetV3RuntimeConfig(
        root=None,
        checkpoint=args.checkpoint,
        inpaintnet_checkpoint=None,
        device=device,
        threshold=float(args.threshold),
        input_size=_parse_input_size(args.input_size),
        seq_len=int(args.seq_len),
        bg_mode=str(args.bg_mode),
        eval_mode=str(args.eval_mode),
        batch_size=int(args.batch_size),
        clip_limit=0,
        model_source="internal",
        median_strategy=str(args.median_strategy),
        top_k=int(args.top_k),
        nms_radius=int(args.nms_radius),
    )
    models = _load_models(torch, config)
    return TrackNetRuntime(torch=torch, cv2=cv2, model=models["tracknet"], config=config)


def _enrich_split(
    split: str,
    rows: list[dict[str, Any]],
    runtime: TrackNetRuntime,
    logger: PhaseLogger,
    failures: list[dict[str, Any]],
    *,
    started: float,
    frame_cache: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    logger.log("SPLIT_START", split=split, shots=len(rows))
    enriched: list[dict[str, Any]] = []
    frame_count = 0
    visible_count = 0
    evaluated_count = 0
    visible_evaluated_count = 0
    for index, row in enumerate(rows, start=1):
        shot_started = time.perf_counter()
        try:
            converted, stats = _enrich_one(row, runtime=runtime, frame_cache=frame_cache)
            enriched.append(converted)
            frame_count += int(stats["frames"])
            visible_count += int(stats["visible_frames"])
            evaluated_count += int(stats["evaluated_frames"])
            visible_evaluated_count += int(stats["visible_evaluated_frames"])
        except Exception as exc:  # noqa: BLE001 - continue gate/full extraction and preserve failed shot.
            failures.append(
                {
                    "split": split,
                    "index": index,
                    "label": int(row.get("label", -1)),
                    "video_path": str(row.get("video_path", "")),
                    "error": repr(exc),
                }
            )
        if index == 1 or index % 10 == 0 or index == len(rows):
            logger.log(
                "EVAL_PROGRESS",
                split=split,
                shot=index,
                shots=len(rows),
                ok=len(enriched),
                failed=sum(1 for item in failures if item["split"] == split),
                frames=frame_count,
                visible_frames=visible_count,
                evaluated_frames=evaluated_count,
                visible_evaluated_frames=visible_evaluated_count,
                elapsed_s=round(time.perf_counter() - started, 3),
                sec_per_shot_recent=round(time.perf_counter() - shot_started, 3),
            )
    logger.log("SPLIT_END", split=split, shots=len(rows), ok=len(enriched), failed=sum(1 for item in failures if item["split"] == split))
    return enriched, {
        "frames": frame_count,
        "visible_frames": visible_count,
        "evaluated_frames": evaluated_count,
        "visible_evaluated_frames": visible_evaluated_count,
    }


def _enrich_one(row: dict[str, Any], *, runtime: TrackNetRuntime, frame_cache: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, int]]:
    shot_dir = Path(str(row["video_path"]))
    original_frame_paths = _frame_paths(shot_dir)
    frame_paths = original_frame_paths
    cache_entry = _frame_cache_entry(frame_cache, shot_dir) if frame_cache else None
    selected_indices: list[int] | None = None
    if cache_entry is not None:
        frame_paths = _cached_frame_paths(cache_entry)
        selected_indices = _selected_frame_indices_from_cache(cache_entry, len(frame_paths))
    detections = _predict_shuttle_for_frame_paths(runtime, frame_paths)
    if cache_entry is not None and selected_indices is not None:
        frames = _merge_cached_detections(original_frame_paths, frame_paths, detections, selected_indices, cache_entry)
    else:
        frames = [_frame_payload(path, index, detection) for index, (path, detection) in enumerate(zip(frame_paths, detections))]
    enriched = dict(row)
    enriched.pop("_split_file", None)
    enriched["frames"] = frames
    enriched["total_frames"] = int(len(frames))
    enriched["trajectory_source"] = "tracknet_v3"
    enriched["trajectory_source_detail"] = {
        "checkpoint": str(runtime.config.checkpoint),
        "device": runtime.config.device,
        "threshold": runtime.config.threshold,
        "input_size": list(runtime.config.input_size),
        "seq_len": runtime.config.seq_len,
        "bg_mode": runtime.config.bg_mode,
        "eval_mode": runtime.config.eval_mode,
        "median_strategy": runtime.config.median_strategy,
        "frame_dir": str(shot_dir / "frames"),
        "frame_cache_ready": cache_entry is not None,
        "cache_size": cache_entry.get("cache_size") if cache_entry is not None else None,
        "cache_manifest": str(frame_cache["manifest_path"]) if frame_cache else None,
        "hit_window_radius": cache_entry.get("hit_window_radius") if cache_entry is not None else None,
        "selected_frame_count": len(selected_indices) if selected_indices is not None else None,
    }
    if cache_entry is not None:
        enriched["trajectory_source_detail"]["cache_shot_dir"] = str(cache_entry["cache_shot_dir"])
    return enriched, {
        "frames": len(frames),
        "visible_frames": sum(1 for frame in frames if frame["shuttle"]["visible"]),
        "evaluated_frames": sum(1 for frame in frames if frame["shuttle"].get("evaluated", True)),
        "visible_evaluated_frames": sum(1 for frame in frames if frame["shuttle"].get("evaluated", True) and frame["shuttle"]["visible"]),
    }


def _predict_shuttle_for_frame_paths(runtime: TrackNetRuntime, frame_paths: list[Path]) -> list[dict[str, Any]]:
    bgr_frames = []
    for path in frame_paths:
        frame = runtime.cv2.imread(str(path), runtime.cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"could not read frame image: {path}")
        bgr_frames.append(frame)
    height, width = bgr_frames[0].shape[:2]
    with runtime.torch.no_grad():
        detections, _skipped = _predict_tracknet_detections(
            torch=runtime.torch,
            cv2=runtime.cv2,
            model=runtime.model,
            frames=bgr_frames,
            frame_size=(width, height),
            config=runtime.config,
        )
    return [
        {
            "visible": bool(detection.visible),
            "xy": [float(detection.x), float(detection.y)] if detection.visible and detection.x is not None and detection.y is not None else None,
            "confidence": float(detection.confidence),
            "image_shape": [int(height), int(width)],
        }
        for detection in detections
    ]


def _frame_payload(path: Path, frame_index: int, detection: dict[str, Any], *, original_path: Path | None = None) -> dict[str, Any]:
    shuttle = dict(detection)
    shuttle["source"] = "tracknet_v3"
    shuttle["evaluated"] = bool(shuttle.get("evaluated", True))
    if shuttle.get("xy") is not None and shuttle.get("image_shape"):
        height, width = shuttle["image_shape"]
        x, y = shuttle["xy"]
        shuttle["court_xy"] = [float(x) / float(width), float(y) / float(height)] if width and height else None
    else:
        shuttle["court_xy"] = None
    payload = {"frame_index": frame_index, "frame_path": str(path), "shuttle": shuttle}
    if original_path is not None:
        payload["original_frame_path"] = str(original_path)
    return payload


def _empty_frame_payload(path: Path, frame_index: int) -> dict[str, Any]:
    return _frame_payload(
        path,
        frame_index,
        {
            "visible": False,
            "xy": None,
            "confidence": 0.0,
            "image_shape": None,
            "evaluated": False,
        },
    )


def _merge_cached_detections(
    original_frame_paths: list[Path],
    cached_frame_paths: list[Path],
    detections: list[dict[str, Any]],
    selected_indices: list[int],
    cache_entry: dict[str, Any],
) -> list[dict[str, Any]]:
    source_frame_count = int(cache_entry.get("source_frame_count", len(original_frame_paths)))
    if source_frame_count != len(original_frame_paths):
        raise ValueError(
            f"source frame count mismatch for {cache_entry.get('source_video_path')}: "
            f"manifest={source_frame_count}, original={len(original_frame_paths)}"
        )
    if len(cached_frame_paths) != len(selected_indices):
        raise ValueError(f"selected frame count mismatch: cached={len(cached_frame_paths)}, selected={len(selected_indices)}")
    if len(detections) != len(selected_indices):
        raise ValueError(f"detection count mismatch: detections={len(detections)}, selected={len(selected_indices)}")

    frames = [_empty_frame_payload(path, index) for index, path in enumerate(original_frame_paths)]
    for cached_path, original_index, detection in zip(cached_frame_paths, selected_indices, detections):
        if original_index < 0 or original_index >= source_frame_count:
            raise ValueError(f"selected frame index out of range: {original_index}")
        frames[original_index] = _frame_payload(cached_path, original_index, detection, original_path=original_frame_paths[original_index])
    return frames


def _frame_paths(shot_dir: Path) -> list[Path]:
    frame_dir = shot_dir / "frames"
    paths = sorted(frame_dir.glob("*.jpg"), key=_natural_key)
    if not paths:
        raise FileNotFoundError(f"no frames found: {frame_dir}")
    return paths


def _load_frame_cache(args: argparse.Namespace) -> dict[str, Any] | None:
    if not args.frame_cache_ready and not args.frame_cache_dir:
        return None
    if args.frame_cache_ready:
        ready = json.loads(args.frame_cache_ready.read_text(encoding="utf-8"))
        if not ready.get("ready"):
            raise ValueError(f"frame cache ready file is not ready: {args.frame_cache_ready}")
        manifest_path = _resolve_ready_path(args.frame_cache_ready.parent, ready.get("cache_manifest", "frame_cache_manifest.jsonl"))
        cache_size = ready.get("cache_size")
    else:
        manifest_path = args.frame_cache_dir / "frame_cache_manifest.jsonl"
        cache_size = None
    entries = _read_frame_cache_manifest(manifest_path)
    return {"manifest_path": manifest_path, "entries": entries, "cache_size": cache_size}


def _read_frame_cache_manifest(path: Path) -> dict[str, dict[str, Any]]:
    entries: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            source_video_path = str(row["source_video_path"])
            entries[source_video_path] = row
    return entries


def _frame_cache_entry(frame_cache: dict[str, Any] | None, shot_dir: Path) -> dict[str, Any] | None:
    if not frame_cache:
        return None
    return frame_cache["entries"].get(str(shot_dir))


def _cached_frame_paths(cache_entry: dict[str, Any]) -> list[Path]:
    cache_shot_dir = Path(str(cache_entry["cache_shot_dir"]))
    paths = sorted(cache_shot_dir.glob("*.jpg"), key=_natural_key)
    if not paths:
        raise FileNotFoundError(f"no cached frames found: {cache_shot_dir}")
    expected = int(cache_entry.get("cached_frame_count", cache_entry.get("source_frame_count", len(paths))))
    if len(paths) != expected:
        raise ValueError(f"cached frame count mismatch for {cache_shot_dir}: expected {expected}, found {len(paths)}")
    return paths


def _selected_frame_indices_from_cache(cache_entry: dict[str, Any], cached_frame_count: int) -> list[int]:
    raw_indices = cache_entry.get("selected_frame_indices")
    if raw_indices is None:
        return list(range(cached_frame_count))
    indices = [int(value) for value in raw_indices]
    if len(indices) != cached_frame_count:
        raise ValueError(f"selected frame count mismatch: manifest={len(indices)}, cached={cached_frame_count}")
    return indices


def _limit_rows(train_rows: list[dict[str, Any]], val_rows: list[dict[str, Any]], limit: int | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if limit is None:
        return train_rows, val_rows
    if limit < 0:
        raise ValueError("--limit-shots must be non-negative")
    total = len(train_rows) + len(val_rows)
    if limit >= total:
        return train_rows, val_rows
    if limit == 0:
        return [], []
    train_target = int(round(limit * len(train_rows) / max(1, total)))
    val_target = limit - train_target
    if train_rows and train_target == 0:
        train_target = 1
        val_target = max(0, limit - train_target)
    if val_rows and limit >= 2 and val_target == 0:
        val_target = 1
        train_target = max(0, limit - val_target)
    train_target = min(train_target, len(train_rows))
    val_target = min(val_target, len(val_rows))
    remaining = limit - train_target - val_target
    if remaining > 0:
        add_train = min(remaining, len(train_rows) - train_target)
        train_target += add_train
        remaining -= add_train
    if remaining > 0:
        val_target += min(remaining, len(val_rows) - val_target)
    return train_rows[:train_target], val_rows[:val_target]


def _feature_stats(train_rows: list[dict[str, Any]], val_rows: list[dict[str, Any]], *, failures: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [*train_rows, *val_rows]
    confidence_values: list[float] = []
    visible_values: list[int] = []
    evaluated_values: list[int] = []
    visible_evaluated_values: list[int] = []
    visible_per_shot: list[int] = []
    visible_evaluated_per_shot: list[int] = []
    frame_counts: list[int] = []
    split_counts = Counter()
    labels = Counter()
    for row in rows:
        split_counts[str(row.get("holdout_split", row.get("_split_file", "unknown")))] += 1
        labels[int(row.get("label", -1))] += 1
        frames = row.get("frames") if isinstance(row.get("frames"), list) else []
        frame_counts.append(len(frames))
        shot_visible = 0
        shot_visible_evaluated = 0
        for frame in frames:
            shuttle = frame.get("shuttle") if isinstance(frame, dict) else None
            if not isinstance(shuttle, dict):
                continue
            visible = 1 if bool(shuttle.get("visible")) else 0
            evaluated = 1 if bool(shuttle.get("evaluated", True)) else 0
            visible_evaluated = 1 if visible and evaluated else 0
            shot_visible += visible
            shot_visible_evaluated += visible_evaluated
            visible_values.append(visible)
            evaluated_values.append(evaluated)
            visible_evaluated_values.append(visible_evaluated)
            if visible_evaluated:
                confidence_values.append(float(shuttle.get("confidence", 0.0)))
        visible_per_shot.append(shot_visible)
        visible_evaluated_per_shot.append(shot_visible_evaluated)
    visible_ge10 = sum(1 for value in visible_per_shot if value >= 10)
    visible_evaluated_ge8 = sum(1 for value in visible_evaluated_per_shot if value >= 8)
    return {
        "status": "ready",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "shot_count": len(rows),
        "failed_shots": len(failures),
        "frame_count": int(sum(frame_counts)),
        "visible_frame_count": int(sum(visible_values)),
        "visibility_ratio": float(sum(visible_values) / len(visible_values)) if visible_values else 0.0,
        "evaluated_frames": int(sum(evaluated_values)),
        "visible_evaluated_frames": int(sum(visible_evaluated_values)),
        "evaluated_visibility_ratio": float(sum(visible_evaluated_values) / sum(evaluated_values)) if sum(evaluated_values) else 0.0,
        "visible_frames_per_shot": _summary(visible_per_shot),
        "visible_evaluated_frames_per_shot": _summary(visible_evaluated_per_shot),
        "shots_with_ge10_visible_frames": int(visible_ge10),
        "shots_with_ge10_visible_frames_ratio": float(visible_ge10 / len(visible_per_shot)) if visible_per_shot else 0.0,
        "shots_with_ge8_visible_evaluated_frames": int(visible_evaluated_ge8),
        "shots_with_ge8_visible_evaluated_frames_ratio": float(visible_evaluated_ge8 / len(visible_evaluated_per_shot)) if visible_evaluated_per_shot else 0.0,
        "label_distribution": {str(k): v for k, v in sorted(labels.items())},
        "split_counts": dict(sorted(split_counts.items())),
        "frames_per_shot": _summary(frame_counts),
        "shuttle_confidence": _summary(confidence_values),
        "splits": {
            "train": _split_stats(train_rows),
            "val": _split_stats(val_rows),
        },
    }


def _split_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    frames = [len(row.get("frames", [])) for row in rows]
    visible = 0
    evaluated = 0
    visible_evaluated = 0
    total = 0
    for row in rows:
        for frame in row.get("frames", []):
            shuttle = frame.get("shuttle") if isinstance(frame, dict) else None
            if isinstance(shuttle, dict):
                total += 1
                is_visible = bool(shuttle.get("visible"))
                is_evaluated = bool(shuttle.get("evaluated", True))
                visible += 1 if is_visible else 0
                evaluated += 1 if is_evaluated else 0
                visible_evaluated += 1 if is_visible and is_evaluated else 0
    return {
        "shots": len(rows),
        "frames": int(sum(frames)),
        "visible_frames": visible,
        "visibility_ratio": visible / total if total else 0.0,
        "evaluated_frames": evaluated,
        "visible_evaluated_frames": visible_evaluated,
        "evaluated_visibility_ratio": visible_evaluated / evaluated if evaluated else 0.0,
    }


def _manifest(args: argparse.Namespace, runtime: TrackNetRuntime, train_pkl: Path, val_pkl: Path, stats: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_name": "tracknet_v3_enriched_coco17_action",
        "status": "ready",
        "schema": "mmaction_pose_coco17_group24_with_frames_shuttle",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_dir": str(args.source_dir),
        "dataset_dir": str(args.output_dir),
        "train_pkl": str(train_pkl),
        "val_pkl": str(val_pkl),
        "shot_count": stats["shot_count"],
        "failed_shots": stats["failed_shots"],
        "limit_shots": args.limit_shots,
        "tracknet_v3": {
            "checkpoint": str(runtime.config.checkpoint),
            "device": runtime.config.device,
            "threshold": runtime.config.threshold,
            "input_size": list(runtime.config.input_size),
            "seq_len": runtime.config.seq_len,
            "bg_mode": runtime.config.bg_mode,
            "eval_mode": runtime.config.eval_mode,
            "median_strategy": runtime.config.median_strategy,
            "batch_size": runtime.config.batch_size,
            "top_k": runtime.config.top_k,
            "nms_radius": runtime.config.nms_radius,
        },
        "feature_stats": str(args.output_dir / "feature_stats.json"),
    }


def _load_pickle(path: Path, *, split: str) -> list[dict[str, Any]]:
    with path.open("rb") as handle:
        data = pickle.load(handle)
    rows = data.get("annotations", data.get("samples", data)) if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise ValueError(f"expected list pkl: {path}")
    result = []
    for row in rows:
        copied = dict(row)
        copied["_split_file"] = split
        copied.setdefault("holdout_split", split)
        result.append(copied)
    return result


def _paths_from_source_ready(path: Path) -> dict[str, Path]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"source ready file must be a JSON object: {path}")
    return {
        split: _resolve_ready_path(path.parent, payload[key])
        for split, key in (("train", "train_pkl"), ("val", "val_pkl"))
        if payload.get(key)
    }


def _resolve_ready_path(base_dir: Path, value: Any) -> Path:
    candidate = Path(str(value))
    if candidate.is_absolute() or candidate.exists():
        return candidate
    cwd_candidate = Path.cwd() / candidate
    if cwd_candidate.exists():
        return cwd_candidate
    return base_dir / candidate


def _copy_metadata_files(source_dir: Path, output_dir: Path) -> None:
    for name in ("label_map_minor.txt", "label_map_major.txt", "split_manifest.json", "split_class_counts.tsv"):
        src = source_dir / name
        if src.exists():
            shutil.copy2(src, output_dir / name)


def _parse_input_size(value: str | list[int] | tuple[int, int]) -> tuple[int, int]:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return int(value[0]), int(value[1])
    text = str(value).lower().replace(",", "x")
    parts = [part for part in text.split("x") if part]
    if len(parts) != 2:
        raise ValueError(f"input size must be WIDTHxHEIGHT, got: {value}")
    width, height = int(parts[0]), int(parts[1])
    if width <= 0 or height <= 0:
        raise ValueError("input size dimensions must be positive")
    return width, height


def _summary(values: list[float] | list[int]) -> dict[str, float | int]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"count": 0, "mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def _natural_key(path: Path) -> list[Any]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path.name)]


def _write_pickle(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(rows, handle, protocol=pickle.HIGHEST_PROTOCOL)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, default=_json_default) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True, default=_json_default) for row in rows) + "\n", encoding="utf-8")


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


if __name__ == "__main__":
    raise SystemExit(main())
