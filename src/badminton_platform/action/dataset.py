from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from badminton_platform.action.trajectory_feature_masks import apply_trajectory_feature_mask
from badminton_platform.action.trajectory_features import (
    build_pose_tensor,
    build_trajectory_feature_vector,
    trajectory_feature_names,
)


DEFAULT_LABEL_MAP = Path("configs/action/ctrgcn_coco17/label_map_minor_group24.txt")
DEFAULT_REMAP = Path("configs/action/ctrgcn_coco17/minor_label_remap_group24.json")


@dataclass(frozen=True)
class ActionMatrixData:
    train: list[dict[str, Any]]
    val: list[dict[str, Any]]
    test: list[dict[str, Any]]
    source: dict[str, Any]


def load_label_map(path: Path | str = DEFAULT_LABEL_MAP) -> dict[str, int]:
    rows = Path(path).read_text(encoding="utf-8").splitlines()
    label_map: dict[str, int] = {}
    for row in rows:
        stripped = row.strip()
        if not stripped:
            continue
        name, index = stripped.rsplit(maxsplit=1)
        label_map[name] = int(index)
    if len(label_map) != 24:
        raise ValueError(f"expected 24 labels, got {len(label_map)} from {path}")
    return label_map


def load_label_remap(path: Path | str = DEFAULT_REMAP) -> dict[str, str]:
    remap_path = Path(path)
    if not remap_path.exists():
        return {}
    value = json.loads(remap_path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"label remap must be a JSON object: {path}")
    return {str(key): str(item) for key, item in value.items()}


def resolve_label_id(row: dict[str, Any], label_map: dict[str, int], remap: dict[str, str] | None = None) -> int:
    remap = remap or {}
    value = row.get("label", row.get("action", row.get("class_name", row.get("label_name"))))
    if isinstance(value, (int, np.integer)):
        label_id = int(value)
        if 0 <= label_id < len(label_map):
            return label_id
    if value is None and "label_id" in row:
        label_id = int(row["label_id"])
        if 0 <= label_id < len(label_map):
            return label_id
    label = remap.get(str(value), str(value))
    if label not in label_map:
        raise ValueError(f"unknown 24-class action label: {value!r}")
    return int(label_map[label])


def load_action_matrix_data(
    *,
    data_ready: Path | str | None = None,
    train_manifest: Path | str | None = None,
    val_manifest: Path | str | None = None,
    test_manifest: Path | str | None = None,
    split_name: str = "holdout_v1",
) -> ActionMatrixData:
    source: dict[str, Any] = {"split_name": split_name}
    if data_ready is not None:
        ready_path = Path(data_ready)
        if ready_path.exists():
            ready = json.loads(ready_path.read_text(encoding="utf-8"))
            if not isinstance(ready, dict):
                raise ValueError(f"ACTION_DATA_READY must be a JSON object: {ready_path}")
            source["data_ready"] = str(ready_path)
            source["data_ready_payload"] = ready
            manifests = _manifests_from_ready(ready, ready_path.parent, split_name=split_name)
            train_manifest = train_manifest or manifests.get("train")
            val_manifest = val_manifest or manifests.get("val")
            test_manifest = test_manifest or manifests.get("test")
        else:
            source["data_ready_missing"] = str(ready_path)

    if train_manifest is None or val_manifest is None:
        raise FileNotFoundError("train/val manifests are required once ACTION_DATA_READY is available")
    train = read_action_rows(train_manifest)
    val = read_action_rows(val_manifest)
    test = read_action_rows(test_manifest) if test_manifest is not None and Path(test_manifest).exists() else []
    source.update(
        {
            "train_manifest": str(train_manifest),
            "val_manifest": str(val_manifest),
            "test_manifest": str(test_manifest) if test_manifest else None,
            "train_count": len(train),
            "val_count": len(val),
            "test_count": len(test),
        }
    )
    return ActionMatrixData(train=train, val=val, test=test, source=source)


def read_action_rows(path: Path | str) -> list[dict[str, Any]]:
    manifest = Path(path)
    if not manifest.exists():
        raise FileNotFoundError(f"action manifest does not exist: {manifest}")
    suffix = manifest.suffix.lower()
    if suffix == ".jsonl":
        rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    elif suffix == ".json":
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        rows = payload.get("samples", payload.get("data", payload)) if isinstance(payload, dict) else payload
    elif suffix in {".pkl", ".pickle"}:
        with manifest.open("rb") as handle:
            payload = pickle.load(handle)
        rows = payload.get("annotations", payload.get("samples", payload)) if isinstance(payload, dict) else payload
    elif suffix == ".npz":
        npz = np.load(manifest, allow_pickle=True)
        if "samples" in npz:
            rows = list(npz["samples"])
        else:
            rows = _rows_from_npz(npz)
    else:
        raise ValueError(f"unsupported action manifest format: {manifest}")
    if not isinstance(rows, list):
        raise ValueError(f"action manifest must resolve to a list: {manifest}")
    return [_row_from_any(row) for row in rows]


def build_numpy_arrays(
    rows: Iterable[dict[str, Any]],
    *,
    label_map: dict[str, int],
    remap: dict[str, str] | None = None,
    clip_len: int = 30,
    num_joints: int = 17,
    trajectory_feature_mask: Any = None,
) -> dict[str, np.ndarray]:
    samples = list(rows)
    pose = np.stack([build_pose_tensor(row, clip_len=clip_len, num_joints=num_joints) for row in samples], axis=0).astype(np.float32)
    traj = np.stack([build_trajectory_feature_vector(row, clip_len=clip_len) for row in samples], axis=0).astype(np.float32)
    traj_names = trajectory_feature_names(clip_len)
    traj, mask_metadata = apply_trajectory_feature_mask(traj, traj_names, trajectory_feature_mask)
    labels = np.asarray([resolve_label_id(row, label_map, remap=remap) for row in samples], dtype=np.int64)
    base_logits = np.stack([_base_logits(row, num_classes=len(label_map)) for row in samples], axis=0).astype(np.float32)
    return {
        "pose": pose,
        "trajectory": traj,
        "labels": labels,
        "base_logits": base_logits,
        "trajectory_feature_names": np.asarray(traj_names, dtype=object),
        "trajectory_feature_mask": mask_metadata,
    }


def synthetic_action_rows(count: int = 48, *, clip_len: int = 30) -> list[dict[str, Any]]:
    labels = list(load_label_map().keys())
    rows = []
    for index in range(count):
        label = labels[index % len(labels)]
        phase = (index % len(labels)) / max(1, len(labels) - 1)
        frames = []
        for frame_index in range(clip_len):
            t = frame_index / max(1, clip_len - 1)
            x = 0.1 + 0.8 * t
            y = 0.2 + 0.3 * math_like_sin((t + phase) * 3.14159)
            frames.append(
                {
                    "shuttle": {
                        "xy": [x, y],
                        "confidence": 0.9,
                        "visible": True,
                        "court_xy": [x, y],
                        "image_shape": [1, 1],
                    }
                }
            )
        pose = np.zeros((clip_len, 17, 3), dtype=np.float32)
        pose[:, :, 0] = 0.4 + phase * 0.2
        pose[:, :, 1] = np.linspace(0.2, 0.8, clip_len).reshape(-1, 1)
        pose[:, :, 2] = 1.0
        rows.append(
            {
                "sample_id": f"synthetic_{index:04d}",
                "label": label,
                "split": "train" if index % 5 else "val",
                "frames": frames,
                "pose": pose.tolist(),
                "hit_index": clip_len // 2,
                "hitter_role": "top",
                "rally_shot_index": 1 if index % 6 == 0 else 2,
                "landing_proxy": {"confidence": 0.75, "court": {"x": x, "y": y}},
            }
        )
    return rows


def classification_metrics(
    y_true: np.ndarray,
    logits_or_probs: np.ndarray,
    *,
    num_classes: int = 24,
    class_names: list[str] | None = None,
) -> dict[str, Any]:
    if y_true.size == 0:
        return _empty_metrics(num_classes, class_names=class_names)
    scores = np.asarray(logits_or_probs, dtype=np.float64)
    if scores.ndim != 2:
        raise ValueError(f"scores must be NxC, got {scores.shape}")
    pred = scores.argmax(axis=1)
    top1 = float((pred == y_true).mean())
    order = np.argsort(scores, axis=1)[:, ::-1]
    top5 = float(np.mean([int(y_true[index] in order[index, : min(5, scores.shape[1])]) for index in range(y_true.shape[0])]))
    confusion = np.zeros((num_classes, num_classes), dtype=int)
    for truth, guess in zip(y_true, pred):
        if 0 <= int(truth) < num_classes and 0 <= int(guess) < num_classes:
            confusion[int(truth), int(guess)] += 1
    per_class = []
    for cls in range(num_classes):
        tp = float(confusion[cls, cls])
        fp = float(confusion[:, cls].sum() - confusion[cls, cls])
        fn = float(confusion[cls, :].sum() - confusion[cls, cls])
        precision = tp / max(tp + fp, 1.0)
        recall = tp / max(tp + fn, 1.0)
        f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
        per_class.append(f1)
    counts = np.bincount(pred, minlength=num_classes)
    return {
        "top1": top1,
        "top5": top5,
        "macro_f1": float(np.mean(per_class)),
        "per_class_f1": {
            (class_names[index] if class_names and index < len(class_names) else str(index)): float(value)
            for index, value in enumerate(per_class)
        },
        "collapse_ratio": float(counts.max() / max(1, counts.sum())),
        "confusion_matrix": confusion.tolist(),
        "support": int(y_true.shape[0]),
    }


def _manifests_from_ready(payload: dict[str, Any], base_dir: Path, *, split_name: str) -> dict[str, Path]:
    candidates = []
    if isinstance(payload.get("splits"), dict):
        split = payload["splits"].get(split_name, payload["splits"].get("holdout_v1"))
        if isinstance(split, dict):
            candidates.append(split)
    if isinstance(payload.get("manifests"), dict):
        candidates.append(payload["manifests"])
    candidates.append(payload)
    result: dict[str, Path] = {}
    for item in candidates:
        for split_key, names in {
            "train": ("train", "train_manifest", "train_pkl"),
            "val": ("val", "val_manifest", "val_pkl", "valid"),
            "test": ("test", "test_manifest", "test_pkl"),
        }.items():
            for name in names:
                value = item.get(name)
                if value:
                    result.setdefault(split_key, _resolve_path(base_dir, value))
    return result


def _resolve_path(base_dir: Path, value: Any) -> Path:
    path = Path(str(value))
    if path.is_absolute() or path.exists():
        return path
    cwd_path = Path.cwd() / path
    if cwd_path.exists():
        return cwd_path
    return base_dir / path


def _row_from_any(row: Any) -> dict[str, Any]:
    if isinstance(row, dict):
        return dict(row)
    if hasattr(row, "item"):
        value = row.item()
        if isinstance(value, dict):
            return dict(value)
    raise ValueError(f"unsupported action row type: {type(row).__name__}")


def _rows_from_npz(npz: Any) -> list[dict[str, Any]]:
    labels = npz["labels"] if "labels" in npz else npz["y"]
    pose = npz["pose"] if "pose" in npz else npz["keypoint"]
    rows = []
    for index in range(len(labels)):
        rows.append({"label_id": int(labels[index]), "pose": pose[index].tolist(), "sample_id": f"npz_{index:06d}"})
    return rows


def _base_logits(row: dict[str, Any], *, num_classes: int) -> np.ndarray:
    value = row.get("base_logits", row.get("ctrgcn_logits", row.get("logits")))
    if value is None:
        return np.zeros((num_classes,), dtype=np.float32)
    array = np.asarray(value, dtype=np.float32).reshape(-1)
    output = np.zeros((num_classes,), dtype=np.float32)
    output[: min(num_classes, array.shape[0])] = array[:num_classes]
    return output


def _empty_metrics(num_classes: int, *, class_names: list[str] | None) -> dict[str, Any]:
    return {
        "top1": 0.0,
        "top5": 0.0,
        "macro_f1": 0.0,
        "per_class_f1": {class_names[index] if class_names else str(index): 0.0 for index in range(num_classes)},
        "collapse_ratio": 0.0,
        "confusion_matrix": np.zeros((num_classes, num_classes), dtype=int).tolist(),
        "support": 0,
    }


def math_like_sin(value: float) -> float:
    # Keeps synthetic data generation independent from optional scipy/sklearn.
    import math

    return math.sin(value)
