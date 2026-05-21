#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from badminton_platform.action.trajectory_fusion import (
    TrajectoryFusionConfig,
    fuse_action_rows,
    summarize_fusion_changes,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare run action predictions with annotation JSON shot labels.")
    parser.add_argument("--run-dir", required=True, help="Path to a completed run directory.")
    parser.add_argument("--annotation-json", help="Override annotation JSON path; defaults to video_manifest provenance.source.")
    parser.add_argument("--label-remap", help="Optional JSON label remap; defaults to group24 remap when present.")
    parser.add_argument("--top-confusions", type=int, default=10)
    parser.add_argument("--trajectory-fusion", action="store_true", help="Rerank action top-k with shuttle trajectory/court features.")
    parser.add_argument("--frame-observations-jsonl", help="Frame observations JSONL; defaults to run-dir/observations/frame_observations.jsonl.")
    parser.add_argument("--fused-actions-jsonl", help="Output path for fused action predictions JSONL.")
    parser.add_argument("--report-json", help="Optional clean JSON report output path.")
    parser.add_argument("--progress", action="store_true", help="Print AGENTS.md phase nodes to stderr.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    _phase(args.progress, "START")
    _phase(args.progress, "DATASET_SCAN")
    label_remap = Path(args.label_remap) if args.label_remap else _default_group24_remap_path()
    _phase(args.progress, "EVAL_START")
    report = evaluate_action_predictions(
        Path(args.run_dir),
        annotation_json=Path(args.annotation_json) if args.annotation_json else None,
        label_remap=label_remap,
        top_confusions=args.top_confusions,
        trajectory_fusion=args.trajectory_fusion,
        frame_observations_jsonl=Path(args.frame_observations_jsonl) if args.frame_observations_jsonl else None,
        fused_actions_jsonl=Path(args.fused_actions_jsonl) if args.fused_actions_jsonl else None,
    )
    _phase(args.progress, "EVAL_END")
    if args.report_json:
        report_path = Path(args.report_json)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _phase(args.progress, "ARTIFACTS_WRITTEN")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    _phase(args.progress, "DONE")
    return 0


def evaluate_action_predictions(
    run_dir: Path,
    *,
    annotation_json: Path | None = None,
    label_remap: Path | None = None,
    top_confusions: int = 10,
    actions_jsonl: Path | None = None,
    trajectory_fusion: bool | dict[str, Any] = False,
    frame_observations_jsonl: Path | None = None,
    fused_actions_jsonl: Path | None = None,
) -> dict[str, Any]:
    shots = _read_jsonl(run_dir / "shots" / "shot_records.jsonl")
    actions = _read_jsonl(actions_jsonl or run_dir / "shots" / "action_predictions.jsonl")
    video_manifest = _read_json(run_dir / "video_manifest.json")
    annotation_path = annotation_json or _annotation_path_from_manifest(video_manifest)
    annotation = _read_json(annotation_path)
    fusion_report = None
    if trajectory_fusion:
        observations_path = frame_observations_jsonl or run_dir / "observations" / "frame_observations.jsonl"
        observations = _read_jsonl(observations_path)
        fusion_config = TrajectoryFusionConfig.from_dict(
            trajectory_fusion if isinstance(trajectory_fusion, dict) else {"enabled": True}
        )
        fused_actions, fusion_report = fuse_action_rows(shots, actions, observations, fusion_config)
        fusion_report.update(summarize_fusion_changes(actions, fused_actions))
        output_path = fused_actions_jsonl or run_dir / "shots" / "action_predictions_trajectory_fused.jsonl"
        _write_jsonl(output_path, fused_actions)
        actions = fused_actions
        actions_jsonl = output_path
        fusion_report["frame_observations_jsonl"] = str(observations_path)
        fusion_report["fused_actions_jsonl"] = str(output_path)
    report = evaluate_action_rows(
        shots,
        actions,
        annotation,
        run_dir=run_dir,
        annotation_path=annotation_path,
        label_remap=label_remap,
        top_confusions=top_confusions,
    )
    if actions_jsonl is not None:
        report["actions_jsonl"] = str(actions_jsonl)
    if fusion_report is not None:
        report["trajectory_fusion"] = fusion_report
    return report


def evaluate_action_rows(
    shots: list[dict[str, Any]],
    actions: list[dict[str, Any]],
    annotation: dict[str, Any],
    *,
    run_dir: Path | None = None,
    annotation_path: Path | None = None,
    label_remap: Path | dict[str, str] | None = None,
    top_confusions: int = 10,
) -> dict[str, Any]:
    if top_confusions <= 0:
        raise ValueError("top_confusions must be positive")
    annotation_events = _annotation_events_by_id(annotation)
    remap = _coerce_label_remap(label_remap)
    actions_by_shot = {str(action.get("shot_id")): action for action in actions if action.get("shot_id") is not None}

    evaluated: list[dict[str, Any]] = []
    missing_prediction = 0
    failed_prediction = 0
    empty_prediction = 0
    missing_gold = 0
    gold_count = 0
    for shot in shots:
        shot_id = str(shot.get("shot_id", ""))
        gold_raw = _gold_minor(shot, annotation_events)
        if not gold_raw:
            missing_gold += 1
            continue
        gold_count += 1
        action = actions_by_shot.get(shot_id)
        if action is None:
            missing_prediction += 1
            continue
        if action.get("status") == "failed":
            failed_prediction += 1
            continue
        top_k = _top_k(action, remap)
        if not top_k:
            empty_prediction += 1
            continue
        gold = _remap_label(gold_raw, remap)
        evaluated.append(
            {
                "shot_id": shot_id,
                "gold": gold,
                "gold_raw": gold_raw,
                "top1": top_k[0]["label"],
                "top1_raw": top_k[0]["raw_label"],
                "top1_confidence": top_k[0]["confidence"],
                "top5": [candidate["label"] for candidate in top_k[:5]],
                "top5_raw": [candidate["raw_label"] for candidate in top_k[:5]],
            }
        )

    top1_hits = sum(1 for row in evaluated if row["top1"] == row["gold"])
    top5_hits = sum(1 for row in evaluated if row["gold"] in row["top5"])
    gold_distribution = Counter(row["gold"] for row in evaluated)
    top1_distribution = Counter(row["top1"] for row in evaluated)
    top5_distribution = Counter(
        label
        for row in evaluated
        for label in dict.fromkeys(row["top5"])
    )
    confusion_all = Counter((row["gold"], row["top1"]) for row in evaluated)
    confusion_errors = Counter((row["gold"], row["top1"]) for row in evaluated if row["gold"] != row["top1"])
    macro = _macro_metrics(evaluated)
    dominant = top1_distribution.most_common(1)[0] if top1_distribution else (None, 0)
    confidences = [float(row["top1_confidence"]) for row in evaluated]
    evaluated_count = len(evaluated)
    top1_accuracy_on_evaluated = top1_hits / evaluated_count if evaluated_count else None
    top5_accuracy_on_evaluated = top5_hits / evaluated_count if evaluated_count else None
    return {
        "run_dir": str(run_dir) if run_dir is not None else None,
        "annotation_json": str(annotation_path) if annotation_path is not None else None,
        "label_remap": _label_remap_description(label_remap),
        "shot_count": len(shots),
        "gold_count": gold_count,
        "action_count": len(actions),
        "evaluated_count": evaluated_count,
        "missing_prediction_count": missing_prediction,
        "failed_prediction_count": failed_prediction,
        "empty_prediction_count": empty_prediction,
        "missing_gold_count": missing_gold,
        "top1_accuracy": top1_hits / gold_count if gold_count else None,
        "top5_accuracy": top5_hits / gold_count if gold_count else None,
        "top1_accuracy_on_evaluated": top1_accuracy_on_evaluated,
        "top5_accuracy_on_evaluated": top5_accuracy_on_evaluated,
        "gold_label_distribution": dict(sorted(gold_distribution.items())),
        "top1_label_distribution": dict(sorted(top1_distribution.items())),
        "top5_label_distribution": dict(sorted(top5_distribution.items())),
        "top1_dominant_label": dominant[0],
        "top1_collapse_ratio": dominant[1] / evaluated_count if evaluated_count else 0.0,
        "mean_top1_confidence": float(statistics.mean(confidences)) if confidences else None,
        "macro_precision": macro["macro_precision"],
        "macro_recall": macro["macro_recall"],
        "macro_f1": macro["macro_f1"],
        "per_label_metrics": macro["per_label_metrics"],
        "confusion_matrix": _confusion_matrix(confusion_all),
        "confusion_top_pairs": [
            {"gold": gold, "pred": pred, "count": count}
            for (gold, pred), count in confusion_errors.most_common(top_confusions)
        ],
        "per_shot": evaluated,
    }


def _gold_minor(shot: dict[str, Any], annotation_events: dict[str, dict[str, Any]]) -> str | None:
    source_event_id = _source_event_id(shot)
    annotation_event = annotation_events.get(source_event_id, {}) if source_event_id else {}
    details = annotation_event.get("details") if isinstance(annotation_event.get("details"), dict) else {}
    minor = details.get("minor")
    if isinstance(minor, str) and minor:
        return minor
    summary = shot.get("summary") if isinstance(shot.get("summary"), dict) else {}
    minor = summary.get("minor")
    return minor if isinstance(minor, str) and minor else None


def _source_event_id(shot: dict[str, Any]) -> str | None:
    event_ids = shot.get("event_ids")
    if isinstance(event_ids, list) and event_ids:
        first = event_ids[0]
        if isinstance(first, str) and first:
            return first
    provenance = shot.get("provenance") if isinstance(shot.get("provenance"), dict) else {}
    source = provenance.get("source")
    return source if isinstance(source, str) and source else None


def _top_k(action: dict[str, Any], remap: dict[str, str]) -> list[dict[str, Any]]:
    candidates = action.get("top_k", action.get("topk"))
    if not isinstance(candidates, list):
        return []
    top_k = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        raw_label = candidate.get("label")
        if not isinstance(raw_label, str) or not raw_label:
            continue
        top_k.append(
            {
                "raw_label": raw_label,
                "label": _remap_label(raw_label, remap),
                "confidence": _float_or_zero(candidate.get("confidence", candidate.get("score"))),
            }
        )
    return top_k


def _remap_label(label: str, remap: dict[str, str]) -> str:
    return remap.get(label, label)


def _read_label_remap(path: Path | None) -> dict[str, str]:
    if path is None or not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"label remap JSON must be an object: {path}")
    return {str(key): str(value) for key, value in data.items()}


def _coerce_label_remap(value: Path | dict[str, str] | None) -> dict[str, str]:
    if isinstance(value, dict):
        return {str(key): str(item) for key, item in value.items()}
    return _read_label_remap(value)


def _label_remap_description(value: Path | dict[str, str] | None) -> str | None:
    if isinstance(value, Path):
        return str(value) if value.exists() else None
    if isinstance(value, dict):
        return "in_memory"
    return None


def _confusion_matrix(confusion: Counter[tuple[str, str]]) -> dict[str, dict[str, int]]:
    matrix: dict[str, dict[str, int]] = {}
    for (gold, pred), count in sorted(confusion.items()):
        matrix.setdefault(gold, {})[pred] = count
    return matrix


def _macro_metrics(evaluated: list[dict[str, Any]]) -> dict[str, Any]:
    labels = sorted({row["gold"] for row in evaluated})
    per_label = {}
    precisions = []
    recalls = []
    f1s = []
    for label in labels:
        tp = sum(1 for row in evaluated if row["gold"] == label and row["top1"] == label)
        fp = sum(1 for row in evaluated if row["gold"] != label and row["top1"] == label)
        fn = sum(1 for row in evaluated if row["gold"] == label and row["top1"] != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        per_label[label] = {
            "support": tp + fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    return {
        "macro_precision": statistics.mean(precisions) if precisions else None,
        "macro_recall": statistics.mean(recalls) if recalls else None,
        "macro_f1": statistics.mean(f1s) if f1s else None,
        "per_label_metrics": per_label,
    }


def _default_group24_remap_path() -> Path:
    root = Path(__file__).resolve().parents[1]
    return (root / "configs" / "action" / "ctrgcn_coco17" / "minor_label_remap_group24.json").resolve()


def _annotation_path_from_manifest(video_manifest: dict[str, Any]) -> Path:
    provenance = video_manifest.get("provenance")
    source = provenance.get("source") if isinstance(provenance, dict) else None
    if not isinstance(source, str) or not source:
        raise ValueError("video_manifest.provenance.source does not point to an annotation JSON")
    return Path(source)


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


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")


def _phase(enabled: bool, name: str) -> None:
    if enabled:
        print(name, file=sys.stderr, flush=True)


def _float_or_zero(value: Any) -> float:
    if isinstance(value, bool):
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


if __name__ == "__main__":
    raise SystemExit(main())
