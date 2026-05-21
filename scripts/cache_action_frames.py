from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import pickle
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_OUTPUT_DIR = Path("models/experiments/action_24class_scale/20260520_round03_traj_fusion/frame_cache_512x288")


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
    parser = argparse.ArgumentParser(description="Build a resized JPG frame cache for action trajectory enrichment.")
    parser.add_argument("--source-ready", type=Path, default=None, help="ACTION_DATA_READY.json containing train_pkl/val_pkl.")
    parser.add_argument("--train-pkl", type=Path, default=None)
    parser.add_argument("--val-pkl", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--size", default="512x288", help="Cache frame size as WIDTHxHEIGHT.")
    parser.add_argument("--limit-shots", type=int, default=None)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--quality", type=int, default=90)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--progress-interval", type=int, default=25)
    parser.add_argument("--hit-window-radius", type=int, default=None, help="Only cache frames within +/- radius of the shot hit index.")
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
    cache_size = _parse_size(args.size)
    if args.limit_shots is not None and args.limit_shots < 0:
        raise ValueError("--limit-shots must be non-negative")
    if args.jobs < 1:
        raise ValueError("--jobs must be >= 1")
    if not 1 <= args.quality <= 100:
        raise ValueError("--quality must be between 1 and 100")
    if args.hit_window_radius is not None and args.hit_window_radius < 0:
        raise ValueError("--hit-window-radius must be non-negative")

    logger.log(
        "START",
        script="cache_action_frames.py",
        output_dir=str(args.output_dir),
        log_path=str(logger.log_path),
        cache_size=list(cache_size),
        limit_shots=args.limit_shots,
        jobs=args.jobs,
        quality=args.quality,
        overwrite=args.overwrite,
        hit_window_radius=args.hit_window_radius,
    )

    train_pkl, val_pkl = _source_pickles(args)
    logger.log("DATASET_SCAN", train_pkl=str(train_pkl) if train_pkl else None, val_pkl=str(val_pkl) if val_pkl else None)
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    if train_pkl:
        train_rows = _load_pickle(train_pkl, split="train")
    if val_pkl:
        val_rows = _load_pickle(val_pkl, split="val")
    train_rows, val_rows = _limit_rows(train_rows, val_rows, args.limit_shots)
    rows = [*train_rows, *val_rows]
    shots = _unique_shots(rows)

    manifest_path = args.output_dir / "frame_cache_manifest.jsonl"
    ready_path = args.output_dir / "ACTION_FRAME_CACHE_READY.json"
    logger.log("MANIFEST_READY", train_rows=len(train_rows), val_rows=len(val_rows), source_rows=len(rows), unique_shots=len(shots), manifest=str(manifest_path))
    logger.log("CACHE_START", shots=len(shots), cache_size=list(cache_size))

    results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    progress_interval = max(1, int(args.progress_interval))
    with concurrent.futures.ThreadPoolExecutor(max_workers=int(args.jobs)) as executor:
        futures = [
            executor.submit(
                _cache_one_shot,
                shot,
                cache_root=args.output_dir,
                cache_size=cache_size,
                quality=int(args.quality),
                overwrite=bool(args.overwrite),
                hit_window_radius=args.hit_window_radius,
            )
            for shot in shots
        ]
        for index, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            try:
                results.append(future.result())
            except Exception as exc:  # noqa: BLE001 - continue and report all bad shots.
                failures.append({"error": repr(exc)})
            if index == 1 or index % progress_interval == 0 or index == len(futures):
                logger.log(
                    "CACHE_PROGRESS",
                    processed=index,
                    shots=len(futures),
                    ok=len(results),
                    failed=len(failures),
                    elapsed_s=round(time.perf_counter() - started, 3),
                )

    results.sort(key=lambda row: str(row["source_video_path"]))
    _write_jsonl(manifest_path, results)
    if failures:
        _write_jsonl(args.output_dir / "failed_frame_cache_shots.jsonl", failures)
    total_source_bytes = sum(int(row["total_source_bytes"]) for row in results)
    total_cached_bytes = sum(int(row["total_cached_bytes"]) for row in results)
    ready = {
        "ready": not failures,
        "source_name": "action_frame_cache",
        "schema": "action_frame_cache_manifest_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "cache_dir": str(args.output_dir),
        "cache_manifest": str(manifest_path),
        "cache_size": list(cache_size),
        "shot_count": len(results),
        "failed_shots": len(failures),
        "limit_shots": args.limit_shots,
        "hit_window_radius": args.hit_window_radius,
        "total_source_bytes": int(total_source_bytes),
        "total_cached_bytes": int(total_cached_bytes),
        "run_log": str(logger.log_path),
    }
    _write_json(ready_path, ready)
    logger.log(
        "CACHE_END",
        shots=len(shots),
        ok=len(results),
        failed=len(failures),
        total_source_bytes=int(total_source_bytes),
        total_cached_bytes=int(total_cached_bytes),
    )
    logger.log("ARTIFACTS_WRITTEN", ready=str(ready_path), manifest=str(manifest_path), log_path=str(logger.log_path))
    logger.log("DONE", status="ready" if not failures else "partial", elapsed_s=round(time.perf_counter() - started, 3))
    return 0 if not failures else 1


def _source_pickles(args: argparse.Namespace) -> tuple[Path | None, Path | None]:
    ready_paths = _paths_from_source_ready(args.source_ready) if args.source_ready else {}
    train_pkl = args.train_pkl or ready_paths.get("train")
    val_pkl = args.val_pkl or ready_paths.get("val")
    if not train_pkl and not val_pkl:
        raise ValueError("provide --source-ready or at least one of --train-pkl/--val-pkl")
    return train_pkl, val_pkl


def _cache_one_shot(
    shot: dict[str, Any],
    *,
    cache_root: Path,
    cache_size: tuple[int, int],
    quality: int,
    overwrite: bool,
    hit_window_radius: int | None,
) -> dict[str, Any]:
    cv2 = _cv2()
    source_video_path = Path(str(shot["video_path"]))
    source_frame_paths = _frame_paths(source_video_path)
    source_frame_count = len(source_frame_paths)
    hit_index = _hit_index(shot, source_frame_count)
    selected_indices = _selected_frame_indices(source_frame_count, hit_index, hit_window_radius)
    selected_index_set = set(selected_indices)
    cache_shot_dir = cache_root / _stable_cache_shot_dir(source_video_path)
    cache_shot_dir.mkdir(parents=True, exist_ok=True)
    if hit_window_radius is not None:
        selected_names = {source_frame_paths[index].name for index in selected_indices}
        for existing in cache_shot_dir.glob("*.jpg"):
            if existing.name not in selected_names:
                existing.unlink()

    source_size: tuple[int, int] | None = None
    total_source_bytes = 0
    for index, source_path in enumerate(source_frame_paths):
        total_source_bytes += source_path.stat().st_size
        if index not in selected_index_set:
            continue
        cache_path = cache_shot_dir / source_path.name
        if cache_path.exists() and not overwrite:
            if source_size is None:
                source_size = _read_size(cv2, source_path)
            continue
        image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"could not read frame image: {source_path}")
        height, width = image.shape[:2]
        if source_size is None:
            source_size = (int(width), int(height))
        resized = cv2.resize(image, cache_size, interpolation=getattr(cv2, "INTER_AREA", 3))
        ok = cv2.imwrite(str(cache_path), resized, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            raise ValueError(f"could not write cached frame: {cache_path}")
        if index == 0 and source_size is None:
            source_size = (int(width), int(height))

    cached_frame_paths = sorted(cache_shot_dir.glob("*.jpg"), key=_natural_key)
    if len(cached_frame_paths) != len(selected_indices):
        raise ValueError(f"cached frame count mismatch for {cache_shot_dir}: expected {len(selected_indices)}, found {len(cached_frame_paths)}")
    total_cached_bytes = sum(path.stat().st_size for path in cached_frame_paths)
    if source_size is None:
        source_size = _read_size(cv2, source_frame_paths[0])
    return {
        "source_video_path": str(source_video_path),
        "cache_shot_dir": str(cache_shot_dir),
        "hit_index": int(hit_index),
        "hit_window_radius": hit_window_radius,
        "selected_frame_indices": selected_indices,
        "source_frame_count": source_frame_count,
        "cached_frame_count": len(cached_frame_paths),
        "source_size": list(source_size),
        "cache_size": list(cache_size),
        "total_source_bytes": int(total_source_bytes),
        "total_cached_bytes": int(total_cached_bytes),
    }


def _hit_index(shot: dict[str, Any], source_frame_count: int) -> int:
    value = shot.get("hit_index", shot.get("hit_frame_offset"))
    if value is None:
        value = source_frame_count // 2
    hit_index = int(value)
    return min(max(hit_index, 0), max(0, source_frame_count - 1))


def _selected_frame_indices(source_frame_count: int, hit_index: int, radius: int | None) -> list[int]:
    if source_frame_count <= 0:
        return []
    if radius is None:
        return list(range(source_frame_count))
    start = max(0, int(hit_index) - int(radius))
    end = min(source_frame_count - 1, int(hit_index) + int(radius))
    return list(range(start, end + 1))


def _stable_cache_shot_dir(source_video_path: Path) -> Path:
    digest = hashlib.sha1(str(source_video_path).encode("utf-8")).hexdigest()
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", source_video_path.name).strip("._") or "shot"
    return Path(digest[:2]) / f"{digest[:12]}_{name[:32]}"


def _frame_paths(shot_dir: Path) -> list[Path]:
    frame_dir = shot_dir / "frames"
    paths = sorted(frame_dir.glob("*.jpg"), key=_natural_key)
    if not paths:
        raise FileNotFoundError(f"no frames found: {frame_dir}")
    return paths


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
        result.append(copied)
    return result


def _unique_shots(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    shots = []
    for row in rows:
        video_path = str(row.get("video_path", ""))
        if not video_path or video_path in seen:
            continue
        seen.add(video_path)
        shots.append(row)
    return shots


def _limit_rows(train_rows: list[dict[str, Any]], val_rows: list[dict[str, Any]], limit: int | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if limit is None:
        return train_rows, val_rows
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


def _read_size(cv2: Any, path: Path) -> tuple[int, int]:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"could not read frame image: {path}")
    height, width = image.shape[:2]
    return int(width), int(height)


def _parse_size(value: str | list[int] | tuple[int, int]) -> tuple[int, int]:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return int(value[0]), int(value[1])
    text = str(value).lower().replace(",", "x")
    parts = [part for part in text.split("x") if part]
    if len(parts) != 2:
        raise ValueError(f"size must be WIDTHxHEIGHT, got: {value}")
    width, height = int(parts[0]), int(parts[1])
    if width <= 0 or height <= 0:
        raise ValueError("size dimensions must be positive")
    return width, height


def _natural_key(path: Path) -> list[Any]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path.name)]


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, default=_json_default) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True, default=_json_default) for row in rows) + "\n", encoding="utf-8")


def _cv2() -> Any:
    import importlib

    return importlib.import_module("cv2")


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
