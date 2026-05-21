#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from badminton_platform.action.dataset import (  # noqa: E402
    build_numpy_arrays,
    classification_metrics,
    load_action_matrix_data,
    load_label_map,
    load_label_remap,
)
from badminton_platform.action.models import build_action_model  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate 24-class badminton action recognition checkpoints or logits.")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--predictions", type=Path, default=None, help="Optional JSON/JSONL rows with logits/probs and label ids.")
    parser.add_argument("--data-ready", type=Path, default=None)
    parser.add_argument("--val-manifest", type=Path, default=None)
    parser.add_argument("--test-manifest", type=Path, default=None)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--label-map", type=Path, default=PROJECT_ROOT / "configs/action/ctrgcn_coco17/label_map_minor_group24.txt")
    parser.add_argument("--label-remap", type=Path, default=PROJECT_ROOT / "configs/action/ctrgcn_coco17/minor_label_remap_group24.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    labels = load_label_map(args.label_map)
    class_names = [name for name, _ in sorted(labels.items(), key=lambda item: item[1])]
    remap = load_label_remap(args.label_remap)
    if args.predictions is not None:
        metrics = _evaluate_prediction_file(args.predictions, class_names=class_names)
    else:
        metrics = _evaluate_checkpoint(args, labels=labels, remap=remap, class_names=class_names)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _evaluate_prediction_file(path: Path, *, class_names: list[str]) -> dict[str, Any]:
    rows = _read_rows(path)
    y_true = []
    scores = []
    for row in rows:
        label_id = row.get("label_id", row.get("target"))
        logits = row.get("logits", row.get("probs", row.get("scores")))
        if label_id is None or logits is None:
            continue
        y_true.append(int(label_id))
        scores.append(logits)
    import numpy as np

    metrics = classification_metrics(np.asarray(y_true, dtype=np.int64), np.asarray(scores, dtype=np.float32), class_names=class_names)
    metrics["source"] = str(path)
    return metrics


def _evaluate_checkpoint(args: argparse.Namespace, *, labels: dict[str, int], remap: dict[str, str], class_names: list[str]) -> dict[str, Any]:
    if args.checkpoint is None:
        raise ValueError("--checkpoint or --predictions is required")
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise RuntimeError("PyTorch is required for checkpoint evaluation") from exc

    checkpoint = torch.load(str(args.checkpoint), map_location="cpu")
    config = checkpoint.get("config", {}) if isinstance(checkpoint, dict) else {}
    data = load_action_matrix_data(
        data_ready=args.data_ready,
        train_manifest=None,
        val_manifest=args.val_manifest,
        test_manifest=args.test_manifest,
    )
    rows = data.test if args.split == "test" else data.val
    arrays = build_numpy_arrays(
        rows,
        label_map=labels,
        remap=remap,
        clip_len=int(config.get("clip_len", 30)),
        num_joints=int(config.get("num_joints", 17)),
    )
    device = _resolve_device(torch, args.device)
    model = build_action_model(
        str(config.get("model_candidate", config.get("candidate"))),
        num_classes=len(labels),
        num_joints=int(config.get("num_joints", 17)),
        trajectory_dim=int(arrays["trajectory"].shape[1]),
        clip_len=int(config.get("clip_len", 30)),
        hidden_dim=int(config.get("hidden_dim", 128)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    logits = []
    with torch.no_grad():
        for start in range(0, arrays["labels"].shape[0], int(config.get("eval_batch_size", 32))):
            end = start + int(config.get("eval_batch_size", 32))
            batch = {
                "pose": torch.from_numpy(arrays["pose"][start:end]).to(device),
                "trajectory": torch.from_numpy(arrays["trajectory"][start:end]).to(device),
                "base_logits": torch.from_numpy(arrays["base_logits"][start:end]).to(device),
            }
            logits.append(model(batch).detach().cpu().numpy())
    import numpy as np

    scores = np.concatenate(logits, axis=0) if logits else np.zeros((0, len(labels)), dtype=np.float32)
    metrics = classification_metrics(arrays["labels"], scores, class_names=class_names)
    metrics["checkpoint"] = str(args.checkpoint)
    metrics["split"] = args.split
    return metrics


def _read_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("predictions", payload) if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise ValueError(f"prediction file must contain a list: {path}")
    return [row for row in rows if isinstance(row, dict)]


def _resolve_device(torch: Any, configured: str) -> str:
    if configured == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if configured.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError(f"requested device is unavailable: {configured}")
    return configured


if __name__ == "__main__":
    raise SystemExit(main())
