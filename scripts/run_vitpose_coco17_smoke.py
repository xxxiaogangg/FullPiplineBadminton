from __future__ import annotations

import argparse
import json
import pickle
import sys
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
    write_coco17_json,
)


DEFAULT_SOURCE = Path("/home/gang/gang_study/Python_code_manage/Badmintion/2DActionRecognition/badminton_dataset_coco17_group24_holdout_v1")
DEFAULT_OUTPUT = Path("models/experiments/action_24class_scale/20260520_scale_01/pose_sources/vitpose_h_coco17")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a small SportHPS ViTPose-H COCO17 smoke extraction.")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--shot-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-frames", type=int, default=10)
    parser.add_argument("--img-ds", type=float, default=1.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print({"phase": "START", "script": "run_vitpose_coco17_smoke.py", "output_dir": str(args.output_dir)}, flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = ensure_local_checkpoint()
    shot_dir = args.shot_dir or _first_shot_dir(args.source_dir)
    frame_paths = sorted((shot_dir / "frames").glob("*.jpg"))[: args.max_frames]
    if not frame_paths:
        raise FileNotFoundError(f"no jpg frames found under {shot_dir / 'frames'}")
    print({"phase": "FRAMES_READY", "shot_dir": str(shot_dir), "frames": len(frame_paths)}, flush=True)

    images = [_read_rgb(path) for path in frame_paths]
    height, width = images[0].shape[:2]
    image_stack = np.stack(images)
    bbx_xys = make_full_frame_bboxes(len(images), width=width, height=height)

    print({"phase": "MODEL_LOAD", "sport_hps_root": str(SPORT_HPS_ROOT), "checkpoint": str(checkpoint)}, flush=True)
    extractor = load_sporthps_vitpose(VitPoseConfig(img_ds=args.img_ds))

    print({"phase": "VITPOSE_INFER", "frames": len(images), "width": width, "height": height}, flush=True)
    imgs, bbx_xys = _preprocess_np_images(image_stack, bbx_xys)
    vitpose = extractor.extract(imgs, bbx_xys, img_ds=args.img_ds)
    keypoint = coco17_pose_to_action_keypoint(vitpose, width=width, height=height)

    pose_json = args.output_dir / "vitpose_h_coco17_smoke.json"
    write_coco17_json(
        pose_json,
        keypoint,
        source="vitpose_h_coco17",
        metadata={
            "shot_dir": str(shot_dir),
            "frame_paths": [str(path) for path in frame_paths],
            "width": width,
            "height": height,
            "checkpoint": str(checkpoint),
        },
    )
    quality = _quality_stats(keypoint)
    manifest = {
        "source_name": "vitpose_h_coco17",
        "status": "smoke_ready",
        "schema": "coco17",
        "shot_count": 1,
        "frame_count": len(images),
        "pose_json": str(pose_json),
        "quality": quality,
        "extra": {
            "full_holdout_status": "not_generated",
            "shot_dir": str(shot_dir),
            "checkpoint": str(checkpoint),
        },
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    _write_json(args.output_dir / "feature_manifest.json", manifest)
    _write_json(args.output_dir / "quality_stats.json", quality)
    print({"phase": "ARTIFACTS_WRITTEN", "pose_json": str(pose_json)}, flush=True)
    print({"phase": "DONE", "status": "smoke_ready"}, flush=True)
    return 0


def _first_shot_dir(source_dir: Path) -> Path:
    train_pkl = source_dir / "badminton_train.pkl"
    with train_pkl.open("rb") as handle:
        rows = pickle.load(handle)
    for row in rows:
        path = Path(row["video_path"])
        if (path / "frames").is_dir():
            return path
    raise FileNotFoundError(f"no usable shot frames found from {train_pkl}")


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
    source = np.stack(
        [
            center_xy - half_side,
            center_xy + np.array([half_side, -half_side]),
            center_xy,
        ]
    ).astype(np.float32)
    destination = np.array(
        [[0, 0], [dst_size - 1, 0], [dst_size / 2 - 0.5, dst_size / 2 - 0.5]],
        dtype=np.float32,
    )
    transform = cv2.getAffineTransform(source, destination)
    crop = cv2.warpAffine(image, transform, (dst_size, dst_size), flags=cv2.INTER_LINEAR)
    return crop, np.array([center_xy[0], center_xy[1], side], dtype=np.float32)


def _quality_stats(keypoint: np.ndarray) -> dict[str, Any]:
    scores = keypoint[..., 2]
    coords = keypoint[..., :2]
    valid = scores > 0.0
    wrists = scores[..., [9, 10]]
    wrist_valid = wrists[wrists > 0.0]
    person_coords = coords[0]
    person_scores = scores[0]
    jitters: list[float] = []
    if person_coords.shape[0] > 1:
        pair_valid = (person_scores[1:] > 0.0) & (person_scores[:-1] > 0.0)
        diffs = np.linalg.norm(person_coords[1:] - person_coords[:-1], axis=-1)
        if pair_valid.any():
            jitters.append(float(diffs[pair_valid].mean()))
    frame_valid = (scores[0] > 0.0).mean(axis=1) >= 0.5
    return {
        "status": "smoke_ready",
        "shot_count": 1,
        "pose_coverage": _summary([float(valid.mean())]),
        "hit_window_effective_frames": _summary([int(frame_valid.sum())]),
        "mean_keypoint_score": _summary(scores[valid].astype(float).tolist()),
        "wrist_score": _summary(wrist_valid.astype(float).tolist()),
        "temporal_jitter": _summary(jitters),
        "missing_ratio": _summary([float(1.0 - valid.mean())]),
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


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
