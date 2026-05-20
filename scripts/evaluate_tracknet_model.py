from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import numpy as np

from badminton_platform.models.tracknet_v2 import TrackNetV2, load_tracknet_v2_state_dict
from badminton_platform.training.tracknet_data import TrackNetV2WindowDataset, collate_tracknet_windows, parse_input_size
from badminton_platform.training.tracknet_train import TrackNetTrainConfig, evaluate_checkpoint


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate TrackNetV2 checkpoint on CSV-labeled TrackNetV2 data.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit-windows", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--input-size", default=None, help="Defaults to checkpoint param_dict input_size or 128x72.")
    parser.add_argument("--sigma", type=float, default=2.5)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--thresholds", default="0.2,0.3,0.4,0.5,0.6,0.7")
    parser.add_argument("--tolerance", type=float, default=5.0, help="Pixel tolerance in original video coordinates.")
    parser.add_argument("--tolerances", default="5,10,20")
    parser.add_argument("--sliding-step", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--legacy-single", action="store_true", help="Use legacy single threshold/tolerance evaluator.")
    args = parser.parse_args()

    import torch

    checkpoint_data = torch.load(args.checkpoint, map_location="cpu")
    checkpoint_params = checkpoint_data.get("param_dict", {}) if isinstance(checkpoint_data, dict) else {}
    input_size_arg = args.input_size or checkpoint_params.get("input_size", "128x72")
    input_size = parse_input_size(input_size_arg)
    limit_windows = None if args.limit_windows <= 0 else args.limit_windows
    device = resolve_device(args.device)
    if not args.legacy_single:
        output_dir = _resolve_output_dir(args.output_dir, args.overwrite)
        config = TrackNetTrainConfig(
            route="tracknet_v2",
            data_root=args.data_root,
            output_dir=output_dir,
            train_splits=(),
            eval_splits=_split_names(args.split),
            epochs=0,
            batch_size=args.batch_size,
            lr=0.0,
            device=device,
            input_size=input_size,
            sigma=args.sigma,
            threshold=args.threshold,
            tolerance_px=args.tolerance,
            limit_train_windows=None,
            limit_eval_windows=limit_windows,
            seq_len=args.seq_len,
            bg_mode="",
            motion_channels=16,
            eval_sliding_step=args.sliding_step,
            thresholds=_float_csv(args.thresholds),
            tolerances=_float_csv(args.tolerances),
            run_command=tuple(sys.argv),
            guard_threshold=0.5,
            guard_tolerance_px=10.0,
        )
        metrics = evaluate_checkpoint(config, args.checkpoint)
        print(json.dumps(metrics, indent=2, sort_keys=True))
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
        return 0

    from torch.utils.data import DataLoader

    dataset = TrackNetV2WindowDataset(
        args.data_root,
        split=args.split,
        input_size=input_size,
        sigma=args.sigma,
        limit_windows=limit_windows,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_tracknet_windows,
    )

    model = TrackNetV2().to(device)
    load_tracknet_v2_state_dict(model, checkpoint_data)
    model.eval()

    counts = {"tp": 0, "fp": 0, "fn": 0, "visible_count": 0, "total_count": 0}
    distances: list[float] = []
    with torch.no_grad():
        for frames, _targets, metas in loader:
            outputs = model(frames.to(device=device, dtype=torch.float32)).detach().cpu().numpy()
            update_metrics(outputs, metas, input_size=input_size, threshold=args.threshold, tolerance=args.tolerance, counts=counts, distances=distances)

    metrics = finalize_metrics(counts, distances)
    print(json.dumps(metrics, indent=2, sort_keys=True))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    return 0


def update_metrics(
    outputs: np.ndarray,
    metas: list[dict[str, Any]],
    *,
    input_size: tuple[int, int],
    threshold: float,
    tolerance: float,
    counts: dict[str, int],
    distances: list[float],
) -> None:
    batch_size = outputs.shape[0]
    for batch_index in range(batch_size):
        frame_size = tuple(metas[batch_index]["frame_size"])
        labels = metas[batch_index]["labels"]
        for offset in range(3):
            counts["total_count"] += 1
            label = labels[offset]
            gt_visible = bool(label["visible"])
            if gt_visible:
                counts["visible_count"] += 1
            pred = decode_heatmap(outputs[batch_index, offset], frame_size=frame_size, input_size=input_size, threshold=threshold)
            if not gt_visible:
                if pred["visible"]:
                    counts["fp"] += 1
                continue
            if not pred["visible"]:
                counts["fn"] += 1
                continue
            distance = math.hypot(float(pred["x"]) - float(label["x"]), float(pred["y"]) - float(label["y"]))
            if distance <= tolerance:
                counts["tp"] += 1
                distances.append(distance)
            else:
                counts["fp"] += 1
                counts["fn"] += 1


def decode_heatmap(
    heatmap: np.ndarray,
    *,
    frame_size: tuple[int, int],
    input_size: tuple[int, int],
    threshold: float,
) -> dict[str, float | bool]:
    input_width, input_height = input_size
    frame_width, frame_height = frame_size
    flat_index = int(np.argmax(heatmap))
    heatmap_y, heatmap_x = np.unravel_index(flat_index, heatmap.shape)
    confidence = float(heatmap[heatmap_y, heatmap_x])
    return {
        "visible": confidence >= threshold,
        "x": (float(heatmap_x) + 0.5) * frame_width / input_width,
        "y": (float(heatmap_y) + 0.5) * frame_height / input_height,
        "confidence": confidence,
    }


def finalize_metrics(counts: dict[str, int], distances: list[float]) -> dict[str, float | int]:
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    distance_array = np.asarray(distances, dtype=np.float64)
    mae = float(distance_array.mean()) if distance_array.size else 0.0
    rmse = float(np.sqrt(np.mean(distance_array**2))) if distance_array.size else 0.0
    return {
        **counts,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mae": mae,
        "rmse": rmse,
    }


def resolve_device(configured: str) -> str:
    import torch

    if configured == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if configured.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError(f"requested device is unavailable: {configured}")
    return configured


def _float_csv(value: str) -> tuple[float, ...]:
    return tuple(float(part.strip()) for part in value.split(",") if part.strip())


def _split_names(value: str) -> tuple[str, ...]:
    names = []
    for part in value.split(","):
        stripped = part.strip()
        if stripped.lower() in {"test", "val", "valid", "validation"}:
            names.append("Test")
        elif stripped.lower() == "train":
            names.extend(["Professional", "Amateur"])
        elif stripped:
            names.append(stripped)
    return tuple(names) or ("Test",)


def _resolve_output_dir(configured: Path | None, overwrite: bool) -> Path:
    if configured is None:
        base = PROJECT_ROOT / "models" / "experiments" / "tracknet_v2_eval"
        for _attempt in range(100):
            run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{uuid4().hex[:8]}"
            candidate = base / run_id
            if not candidate.exists():
                return candidate
        raise RuntimeError(f"could not allocate a unique output directory under {base}")
    if configured.exists() and any(configured.iterdir()) and not overwrite:
        raise FileExistsError(f"output directory is non-empty; pass --overwrite to reuse it: {configured}")
    return configured


if __name__ == "__main__":
    raise SystemExit(main())
