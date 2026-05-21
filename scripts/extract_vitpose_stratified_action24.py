from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from badminton_platform.adapters.vitpose_coco17 import (  # noqa: E402
    SPORT_HPS_ROOT,
    VitPoseConfig,
    coco17_pose_to_action_keypoint,
    ensure_local_checkpoint,
    load_sporthps_vitpose,
    make_full_frame_bboxes,
)


DEFAULT_SOURCE = Path("/home/gang/gang_study/Python_code_manage/Badmintion/2DActionRecognition/badminton_dataset_coco17_group24_holdout_v1")
DEFAULT_OUTPUT = Path("models/experiments/action_24class_scale/20260520_round02_pose_sources/vitpose_h_coco17_stratified")
EXISTING_QUALITY = Path("models/experiments/action_24class_scale/20260520_scale_01/pose_sources/existing_coco17_dataset/quality_stats.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract a stratified 24-class action COCO17 pkl using SportHPS ViTPose-H.")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--per-class", type=int, default=10, help="Target shots per class. Rare classes use all available shots.")
    parser.add_argument("--min-val-per-class", type=int, default=2)
    parser.add_argument("--max-frames", type=int, default=30)
    parser.add_argument("--img-ds", type=float, default=1.0)
    parser.add_argument("--device", default="cuda", help="Recorded in manifest; SportHPS extractor currently uses cuda internally.")
    parser.add_argument("--existing-quality", type=Path, default=EXISTING_QUALITY)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    print({"phase": "START", "script": "extract_vitpose_stratified_action24.py", "output_dir": str(args.output_dir)}, flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print({"phase": "DATASET_SCAN", "source_dir": str(args.source_dir)}, flush=True)
    source_rows = _load_source_rows(args.source_dir)
    selected = _select_stratified(source_rows, per_class=args.per_class, min_val_per_class=args.min_val_per_class)
    selected_counts = _counts(selected)
    print({"phase": "MANIFEST_READY", "selected_shots": len(selected), "label_count": len(selected_counts["label_distribution"])}, flush=True)

    checkpoint = ensure_local_checkpoint()
    print({"phase": "CHECKPOINT_LOAD", "sport_hps_root": str(SPORT_HPS_ROOT), "checkpoint": str(checkpoint)}, flush=True)
    extractor = load_sporthps_vitpose(VitPoseConfig(img_ds=args.img_ds, device=args.device))

    output_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    frame_count = 0
    infer_seconds = 0.0
    print({"phase": "EXTRACT_START", "shots": len(selected), "max_frames": args.max_frames}, flush=True)
    for index, row in enumerate(selected, start=1):
        shot_started = time.perf_counter()
        try:
            converted, frames = _extract_one(row, extractor=extractor, max_frames=args.max_frames)
            output_rows.append(converted)
            frame_count += frames
        except Exception as exc:  # noqa: BLE001 - preserve failed shot and continue.
            failures.append(
                {
                    "index": index,
                    "label": int(row.get("label", -1)),
                    "split": str(row.get("holdout_split", "unknown")),
                    "video_path": str(row.get("video_path")),
                    "error": repr(exc),
                }
            )
        shot_seconds = time.perf_counter() - shot_started
        infer_seconds += shot_seconds
        if index == 1 or index % 10 == 0 or index == len(selected):
            print(
                {
                    "phase": "EXTRACT_PROGRESS",
                    "shot": index,
                    "shots": len(selected),
                    "ok": len(output_rows),
                    "failed": len(failures),
                    "frames": frame_count,
                    "elapsed_s": round(time.perf_counter() - started, 3),
                    "sec_per_shot_recent": round(shot_seconds, 3),
                },
                flush=True,
            )

    rows_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    for row in output_rows:
        split = str(row.get("holdout_split", "train"))
        rows_by_split.setdefault(split, []).append(row)
    train_rows = rows_by_split.get("train", [])
    val_rows = rows_by_split.get("val", [])
    _write_pickle(args.output_dir / "badminton_train.pkl", train_rows)
    _write_pickle(args.output_dir / "badminton_val.pkl", val_rows)
    _copy_metadata_files(args.source_dir, args.output_dir)
    if failures:
        _write_jsonl(args.output_dir / "failed_shots.jsonl", failures)

    quality = _quality_stats(output_rows)
    quality["source_name"] = "vitpose_h_coco17_stratified"
    quality["failed_shots"] = len(failures)
    quality["inference"] = {
        "total_seconds": infer_seconds,
        "frames": frame_count,
        "shots": len(output_rows),
        "seconds_per_frame": infer_seconds / frame_count if frame_count else None,
        "seconds_per_shot": infer_seconds / len(output_rows) if output_rows else None,
    }
    full_estimate = _estimate_full(source_rows, sample_quality=quality, sample_pkl_bytes=_pkl_bytes(args.output_dir / "badminton_train.pkl", args.output_dir / "badminton_val.pkl"))
    comparison = _comparison(args.existing_quality, quality)
    manifest = {
        "source_name": "vitpose_h_coco17_stratified",
        "status": "ready" if output_rows else "failed",
        "schema": "mmaction_pose_coco17_group24",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_dir": str(args.source_dir),
        "dataset_dir": str(args.output_dir),
        "train_pkl": str(args.output_dir / "badminton_train.pkl"),
        "val_pkl": str(args.output_dir / "badminton_val.pkl"),
        "shot_count": len(output_rows),
        "requested_shots": len(selected),
        "failed_shots": len(failures),
        "split_counts": _split_counts(output_rows),
        "label_distribution": _label_distribution(output_rows),
        "selection": {
            "per_class": args.per_class,
            "min_val_per_class": args.min_val_per_class,
            "max_frames": args.max_frames,
        },
        "checkpoint": str(checkpoint),
        "quality": quality,
        "existing_comparison": comparison,
        "full_extraction_estimate": full_estimate,
        "notes": [
            "This pkl is stratified for pose-source validation, not a full replacement for action training.",
            "Schedule full extraction before comparing final action-model accuracy against existing_coco17_dataset.",
        ],
    }
    _write_json(args.output_dir / "feature_manifest.json", manifest)
    _write_json(args.output_dir / "quality_stats.json", quality)
    ready = {
        "ready": True,
        "source_name": "vitpose_h_coco17_stratified",
        "usage": "quality_validation_stratified_subset",
        "train_pkl": str(args.output_dir / "badminton_train.pkl"),
        "val_pkl": str(args.output_dir / "badminton_val.pkl"),
        "feature_manifest": str(args.output_dir / "feature_manifest.json"),
        "quality_stats": str(args.output_dir / "quality_stats.json"),
        "shot_count": len(output_rows),
        "num_classes": len(_label_distribution(output_rows)),
        "recommendation": "Use for pose-source quality comparison. Do not use as the primary 24-class training source because this is a stratified subset.",
    }
    _write_json(args.output_dir / "ACTION_DATA_READY.json", ready)
    print({"phase": "ARTIFACTS_WRITTEN", "manifest": str(args.output_dir / "feature_manifest.json"), "shots": len(output_rows)}, flush=True)
    print({"phase": "DONE", "status": manifest["status"], "elapsed_s": round(time.perf_counter() - started, 3)}, flush=True)
    return 0


def _extract_one(row: dict[str, Any], *, extractor: Any, max_frames: int) -> tuple[dict[str, Any], int]:
    shot_dir = Path(row["video_path"])
    frame_paths = sorted((shot_dir / "frames").glob("*.jpg"))[:max_frames]
    if not frame_paths:
        raise FileNotFoundError(f"no frames found: {shot_dir / 'frames'}")
    images = [_read_rgb(path) for path in frame_paths]
    height, width = images[0].shape[:2]
    image_stack = np.stack(images)
    bboxes = make_full_frame_bboxes(len(images), width=width, height=height)
    imgs, bboxes = _preprocess_np_images(image_stack, bboxes)
    vitpose = extractor.extract(imgs, bboxes, img_ds=1.0)
    keypoint = coco17_pose_to_action_keypoint(vitpose, width=width, height=height)
    converted = dict(row)
    converted.pop("_split_file", None)
    converted["keypoint"] = keypoint.astype(np.float32, copy=False)
    converted["total_frames"] = int(keypoint.shape[1])
    converted["num_keypoints"] = 17
    converted["pose_layout"] = "coco17"
    converted["pose_source"] = "vitpose_h_coco17"
    converted["pose_source_detail"] = {
        "schema": "coco17",
        "frame_count": len(frame_paths),
        "width": width,
        "height": height,
        "frame_start": frame_paths[0].name,
        "frame_end": frame_paths[-1].name,
    }
    return converted, len(frame_paths)


def _load_source_rows(source_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for split, filename in [("train", "badminton_train.pkl"), ("val", "badminton_val.pkl")]:
        with (source_dir / filename).open("rb") as handle:
            split_rows = pickle.load(handle)
        for row in split_rows:
            copied = dict(row)
            copied["_split_file"] = split
            copied.setdefault("holdout_split", split)
            rows.append(copied)
    return rows


def _select_stratified(rows: list[dict[str, Any]], *, per_class: int, min_val_per_class: int) -> list[dict[str, Any]]:
    by_label_split: dict[int, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_label_split[int(row["label"])][str(row.get("holdout_split", row.get("_split_file", "train")))].append(row)
    selected: list[dict[str, Any]] = []
    seen: set[int] = set()
    for label in sorted(by_label_split):
        train_rows = by_label_split[label].get("train", [])
        val_rows = by_label_split[label].get("val", [])
        rare_total = len(train_rows) + len(val_rows)
        target = min(per_class, rare_total)
        val_target = min(min_val_per_class, len(val_rows), target)
        train_target = min(max(target - val_target, 0), len(train_rows))
        extra_target = target - val_target - train_target
        label_rows = [*val_rows[:val_target], *train_rows[:train_target]]
        if extra_target > 0:
            remaining = [*val_rows[val_target:], *train_rows[train_target:]]
            label_rows.extend(remaining[:extra_target])
        for row in label_rows:
            row_id = id(row)
            if row_id not in seen:
                selected.append(row)
                seen.add(row_id)
    return selected


def _read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"failed to read frame: {path}")
    return image[..., ::-1]


def _preprocess_np_images(images: np.ndarray, bbx_xys: Any) -> tuple[Any, Any]:
    import torch

    mean = torch.tensor([0.485, 0.456, 0.406])
    std = torch.tensor([0.229, 0.224, 0.225])
    bbx_np = bbx_xys.detach().cpu().numpy() if hasattr(bbx_xys, "detach") else np.asarray(bbx_xys)
    crops = []
    final_bboxes = []
    for image, bbox in zip(images, bbx_np):
        crop, final_bbox = _crop_and_resize(image, bbox[:2], float(bbox[2]), dst_size=256)
        crops.append(crop)
        final_bboxes.append(final_bbox)
    imgs = torch.from_numpy(np.stack(crops)).float()
    imgs = ((imgs / 255.0 - mean) / std).permute(0, 3, 1, 2)
    return imgs, torch.from_numpy(np.stack(final_bboxes)).float()


def _crop_and_resize(image: np.ndarray, center_xy: np.ndarray, side: float, *, dst_size: int) -> tuple[np.ndarray, np.ndarray]:
    half_side = side / 2.0
    source = np.stack([center_xy - half_side, center_xy + np.array([half_side, -half_side]), center_xy]).astype(np.float32)
    destination = np.array([[0, 0], [dst_size - 1, 0], [dst_size / 2 - 0.5, dst_size / 2 - 0.5]], dtype=np.float32)
    transform = cv2.getAffineTransform(source, destination)
    crop = cv2.warpAffine(image, transform, (dst_size, dst_size), flags=cv2.INTER_LINEAR)
    return crop, np.array([center_xy[0], center_xy[1], side], dtype=np.float32)


def _quality_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    labels = Counter()
    splits = Counter()
    score_values = []
    wrist_scores = []
    coverage_values = []
    missing_values = []
    effective_frames = []
    jitters = []
    for row in rows:
        labels[int(row.get("label", -1))] += 1
        splits[str(row.get("holdout_split", "unknown"))] += 1
        keypoint = np.asarray(row["keypoint"], dtype=np.float32)
        scores = keypoint[..., 2]
        coords = keypoint[..., :2]
        valid = scores > 0.0
        coverage_values.append(float(valid.mean()))
        missing_values.append(float(1.0 - valid.mean()))
        score_values.extend(scores[valid].astype(float).tolist())
        wrist = scores[..., [9, 10]]
        wrist_valid = wrist[wrist > 0.0]
        wrist_scores.extend(wrist_valid.astype(float).tolist())
        frame_valid = (scores[0] > 0.0).mean(axis=1) >= 0.5 if scores.ndim == 3 else np.asarray([])
        effective_frames.append(int(frame_valid.sum()) if frame_valid.size else 0)
        person_coords = coords[0] if coords.ndim == 4 else coords
        person_scores = scores[0] if scores.ndim == 3 else scores
        if person_coords.shape[0] > 1:
            pair_valid = (person_scores[1:] > 0.0) & (person_scores[:-1] > 0.0)
            diffs = np.linalg.norm(person_coords[1:] - person_coords[:-1], axis=-1)
            if pair_valid.any():
                jitters.append(float(diffs[pair_valid].mean()))
    return {
        "status": "ready",
        "shot_count": len(rows),
        "label_distribution": {str(k): v for k, v in sorted(labels.items())},
        "split_counts": dict(sorted(splits.items())),
        "pose_coverage": _summary(coverage_values),
        "hit_window_effective_frames": _summary(effective_frames),
        "mean_keypoint_score": _summary(score_values),
        "wrist_score": _summary(wrist_scores),
        "temporal_jitter": _summary(jitters),
        "missing_ratio": _summary(missing_values),
    }


def _comparison(existing_quality_path: Path, vitpose_quality: dict[str, Any]) -> dict[str, Any]:
    if not existing_quality_path.exists():
        return {"status": "missing_existing_quality", "path": str(existing_quality_path)}
    existing = json.loads(existing_quality_path.read_text(encoding="utf-8"))
    result: dict[str, Any] = {"status": "ready", "existing_quality": str(existing_quality_path), "metrics": {}}
    for metric in ["pose_coverage", "missing_ratio", "mean_keypoint_score", "wrist_score", "temporal_jitter"]:
        existing_mean = (existing.get(metric) or {}).get("mean")
        vitpose_mean = (vitpose_quality.get(metric) or {}).get("mean")
        result["metrics"][metric] = {
            "existing_mean": existing_mean,
            "vitpose_stratified_mean": vitpose_mean,
            "delta": vitpose_mean - existing_mean if existing_mean is not None and vitpose_mean is not None else None,
        }
    return result


def _estimate_full(rows: list[dict[str, Any]], *, sample_quality: dict[str, Any], sample_pkl_bytes: int) -> dict[str, Any]:
    sample_shots = max(int(sample_quality.get("shot_count", 0)), 1)
    full_shots = len(rows)
    seconds_per_shot = (sample_quality.get("inference") or {}).get("seconds_per_shot")
    seconds_per_frame = (sample_quality.get("inference") or {}).get("seconds_per_frame")
    sample_frames = int((sample_quality.get("inference") or {}).get("frames") or 0)
    mean_frames_per_shot = sample_frames / sample_shots if sample_shots else 0
    estimated_seconds = seconds_per_shot * full_shots if seconds_per_shot else None
    return {
        "full_shots": full_shots,
        "sample_shots": sample_shots,
        "sample_frames": sample_frames,
        "mean_frames_per_shot": mean_frames_per_shot,
        "seconds_per_shot": seconds_per_shot,
        "seconds_per_frame": seconds_per_frame,
        "estimated_seconds": estimated_seconds,
        "estimated_hours": estimated_seconds / 3600 if estimated_seconds else None,
        "sample_pkl_bytes": sample_pkl_bytes,
        "estimated_pkl_bytes": int(sample_pkl_bytes / sample_shots * full_shots) if sample_shots else None,
    }


def _counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {"split_counts": _split_counts(rows), "label_distribution": _label_distribution(rows)}


def _split_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter(str(row.get("holdout_split", "unknown")) for row in rows).items()))


def _label_distribution(rows: list[dict[str, Any]]) -> dict[str, int]:
    return {str(k): v for k, v in sorted(Counter(int(row.get("label", -1)) for row in rows).items())}


def _summary(values: list[float] | list[int]) -> dict[str, float | int]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"count": 0, "mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
    return {"count": int(arr.size), "mean": float(arr.mean()), "median": float(np.median(arr)), "min": float(arr.min()), "max": float(arr.max())}


def _copy_metadata_files(source_dir: Path, output_dir: Path) -> None:
    for name in ["label_map_minor.txt", "label_map_major.txt", "split_manifest.json", "split_class_counts.tsv"]:
        src = source_dir / name
        if src.exists():
            shutil.copy2(src, output_dir / name)


def _pkl_bytes(*paths: Path) -> int:
    return sum(path.stat().st_size for path in paths if path.exists())


def _write_pickle(path: Path, data: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
