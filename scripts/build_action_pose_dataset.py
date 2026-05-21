from __future__ import annotations

import argparse
import json
import pickle
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_SOURCE = Path("/home/gang/gang_study/Python_code_manage/Badmintion/2DActionRecognition/badminton_dataset_coco17_group24_holdout_v1")
DEFAULT_OUTPUT = Path("models/experiments/action_24class_scale/20260520_scale_01/pose_sources")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Localize 24-class action pose datasets and build pose-source quality report.")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--copy", action="store_true", help="Copy pkl/label files instead of symlinking.")
    parser.add_argument("--vitpose-checkpoint", type=Path, default=Path("models/vitpose/vitpose-h-multi-coco.pth"))
    parser.add_argument("--rtmpose-manifest", type=Path, default=None)
    parser.add_argument("--vitpose-manifest", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print({"phase": "START", "script": "build_action_pose_dataset.py", "output_dir": str(args.output_dir)}, flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print({"phase": "DATASET_SCAN", "source_dir": str(args.source_dir)}, flush=True)
    existing_dir = args.output_dir / "existing_coco17_dataset"
    existing_dir.mkdir(parents=True, exist_ok=True)
    localized = _localize_existing_dataset(args.source_dir, existing_dir, copy=args.copy)
    train_rows = _load_pickle(localized["train_pkl"])
    val_rows = _load_pickle(localized["val_pkl"])
    all_rows = [*train_rows, *val_rows]
    print({"phase": "MANIFEST_READY", "source": "existing_coco17_dataset", "shots": len(all_rows)}, flush=True)

    existing_manifest = _build_source_manifest(
        source_name="existing_coco17_dataset",
        status="ready",
        dataset_dir=existing_dir,
        train_pkl=localized["train_pkl"],
        val_pkl=localized["val_pkl"],
        rows=all_rows,
        extra={"localization": localized},
    )
    _write_json(existing_dir / "feature_manifest.json", existing_manifest)
    existing_stats = _quality_stats(all_rows)
    _write_json(existing_dir / "quality_stats.json", existing_stats)

    rtmpose_manifest = _external_source_manifest(
        source_name="rtmpose_l_coco17",
        configured_manifest=args.rtmpose_manifest,
        output_dir=args.output_dir,
        reason="RTMPose full 24-class holdout features not generated in this run.",
    )
    vitpose_manifest = _external_source_manifest(
        source_name="vitpose_h_coco17",
        configured_manifest=args.vitpose_manifest,
        output_dir=args.output_dir,
        reason="ViTPose smoke/runtime is configured; full 24-class holdout features not generated in this run.",
        extra={"checkpoint": str(args.vitpose_checkpoint), "schema": "coco17"},
    )

    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "num_classes": 24,
        "label_map": _read_label_map(localized["label_map_minor"]),
        "sources": {
            "existing_coco17_dataset": {
                "manifest": str(existing_dir / "feature_manifest.json"),
                "quality": existing_stats,
            },
            "rtmpose_l_coco17": rtmpose_manifest,
            "vitpose_h_coco17": vitpose_manifest,
        },
        "recommendation": {
            "preferred_source_for_action_model_agent": "existing_coco17_dataset",
            "reason": "Only source with complete localized 24-class train/val pkl and full quality statistics in this run.",
        },
    }
    _write_json(args.output_dir / "pose_source_report.json", report)
    ready = {
        "ready": True,
        "created_at": report["created_at"],
        "num_classes": 24,
        "preferred_pose_source": "existing_coco17_dataset",
        "train_pkl": str(localized["train_pkl"]),
        "val_pkl": str(localized["val_pkl"]),
        "pose_source_report": str(args.output_dir / "pose_source_report.json"),
        "sources": {
            name: value.get("status", "ready") if isinstance(value, dict) else "unknown"
            for name, value in {
                "existing_coco17_dataset": {"status": "ready"},
                "rtmpose_l_coco17": rtmpose_manifest,
                "vitpose_h_coco17": vitpose_manifest,
            }.items()
        },
    }
    _write_json(args.output_dir / "ACTION_DATA_READY.json", ready)
    print({"phase": "ARTIFACTS_WRITTEN", "path": str(args.output_dir / "pose_source_report.json")}, flush=True)
    print({"phase": "DONE", "output_dir": str(args.output_dir)}, flush=True)
    return 0


def _localize_existing_dataset(source_dir: Path, output_dir: Path, *, copy: bool) -> dict[str, Path | str]:
    required = ["badminton_train.pkl", "badminton_val.pkl", "label_map_minor.txt", "label_map_major.txt", "split_manifest.json", "split_class_counts.tsv"]
    result: dict[str, Path | str] = {"source_dir": str(source_dir), "mode": "copy" if copy else "symlink"}
    for name in required:
        src = source_dir / name
        if not src.exists():
            raise FileNotFoundError(f"missing action dataset file: {src}")
        dst = output_dir / name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if copy:
            shutil.copy2(src, dst)
        else:
            dst.symlink_to(src)
        key = name.replace("badminton_", "").replace(".pkl", "_pkl").replace(".txt", "").replace(".json", "").replace(".tsv", "")
        result[key] = dst
    result["train_pkl"] = output_dir / "badminton_train.pkl"
    result["val_pkl"] = output_dir / "badminton_val.pkl"
    result["label_map_minor"] = output_dir / "label_map_minor.txt"
    return result


def _build_source_manifest(
    *,
    source_name: str,
    status: str,
    dataset_dir: Path,
    train_pkl: Path,
    val_pkl: Path,
    rows: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    split_counts = Counter(str(row.get("holdout_split", "unknown")) for row in rows)
    labels = Counter(int(row.get("label", -1)) for row in rows)
    return {
        "source_name": source_name,
        "status": status,
        "schema": "mmaction_pose_coco17_group24",
        "dataset_dir": str(dataset_dir),
        "train_pkl": str(train_pkl),
        "val_pkl": str(val_pkl),
        "shot_count": len(rows),
        "split_counts": dict(sorted(split_counts.items())),
        "label_distribution": {str(k): v for k, v in sorted(labels.items())},
        "extra": extra or {},
    }


def _external_source_manifest(
    *,
    source_name: str,
    configured_manifest: Path | None,
    output_dir: Path,
    reason: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    source_dir = output_dir / source_name
    source_dir.mkdir(parents=True, exist_ok=True)
    if configured_manifest is not None and configured_manifest.exists():
        payload = json.loads(configured_manifest.read_text(encoding="utf-8"))
        payload.setdefault("source_name", source_name)
        payload.setdefault("status", "ready")
    else:
        payload = {
            "source_name": source_name,
            "status": "not_generated",
            "schema": "coco17",
            "reason": reason,
            "shot_count": 0,
            "quality": _empty_quality(),
            "extra": extra or {},
        }
    _write_json(source_dir / "feature_manifest.json", payload)
    return {"manifest": str(source_dir / "feature_manifest.json"), **payload}


def _quality_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    labels = Counter()
    split_counts = Counter()
    score_values = []
    wrist_scores = []
    coverage_values = []
    missing_values = []
    effective_frames = []
    jitters = []
    for row in rows:
        labels[int(row.get("label", -1))] += 1
        split_counts[str(row.get("holdout_split", "unknown"))] += 1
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
        "split_counts": dict(sorted(split_counts.items())),
        "pose_coverage": _summary(coverage_values),
        "hit_window_effective_frames": _summary(effective_frames),
        "mean_keypoint_score": _summary(score_values),
        "wrist_score": _summary(wrist_scores),
        "temporal_jitter": _summary(jitters),
        "missing_ratio": _summary(missing_values),
    }


def _empty_quality() -> dict[str, Any]:
    return {
        "status": "not_generated",
        "shot_count": 0,
        "label_distribution": {},
        "pose_coverage": None,
        "hit_window_effective_frames": None,
        "mean_keypoint_score": None,
        "wrist_score": None,
        "temporal_jitter": None,
        "missing_ratio": None,
    }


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


def _load_pickle(path: Path) -> list[dict[str, Any]]:
    with path.open("rb") as handle:
        data = pickle.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"expected list pkl: {path}")
    return data


def _read_label_map(path: Path) -> dict[str, int]:
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        name, raw_id = line.rsplit(maxsplit=1)
        result[name] = int(raw_id)
    return result


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
