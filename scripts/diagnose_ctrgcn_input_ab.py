#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPT_DIR = Path(__file__).resolve().parent
for candidate in (SRC, SCRIPT_DIR):
    candidate_str = str(candidate)
    if candidate_str not in sys.path:
        sys.path.insert(0, candidate_str)

from badminton_platform.adapters.ctrgcn_coco17 import run_ctrgcn_coco17
from badminton_platform.contracts import FrameObservation, ShotRecord
from badminton_platform.fake_pipeline import load_config
from evaluate_action_predictions import _default_group24_remap_path, evaluate_action_rows


COORDINATE_MODES = ("normalized", "raw_pixel")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run normalized vs raw-pixel CTR-GCN inference on an existing run without overwriting actions."
    )
    parser.add_argument("--run-dir", required=True, help="Path to a completed run directory.")
    parser.add_argument("--config", help="Override pipeline YAML path; defaults to run_manifest.config_path.")
    parser.add_argument("--annotation-json", help="Override annotation JSON path; defaults to video_manifest provenance.source.")
    parser.add_argument("--label-remap", help="Optional JSON label remap; defaults to group24 remap when present.")
    parser.add_argument("--output", help="Output JSON path; defaults to run_dir/analysis/ctrgcn_input_ab_report.json.")
    parser.add_argument("--top-confusions", type=int, default=10)
    parser.add_argument("--modes", default="normalized,raw_pixel", help="Comma-separated coordinate modes to compare.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = run_ab_diagnosis(
        Path(args.run_dir),
        config_path=Path(args.config) if args.config else None,
        annotation_json=Path(args.annotation_json) if args.annotation_json else None,
        label_remap=Path(args.label_remap) if args.label_remap else _default_group24_remap_path(),
        output_path=Path(args.output) if args.output else None,
        top_confusions=args.top_confusions,
        modes=_parse_modes(args.modes),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def run_ab_diagnosis(
    run_dir: Path,
    *,
    config_path: Path | None = None,
    annotation_json: Path | None = None,
    label_remap: Path | dict[str, str] | None = None,
    output_path: Path | None = None,
    top_confusions: int = 10,
    modes: list[str] | tuple[str, ...] = COORDINATE_MODES,
) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    config_path = _resolve_config_path(run_dir, config_path)
    config = load_config(config_path)
    observations = [
        FrameObservation.model_validate(row)
        for row in _read_jsonl(run_dir / "observations" / "frame_observations.jsonl")
    ]
    shots = [
        ShotRecord.model_validate(row)
        for row in _read_jsonl(run_dir / "shots" / "shot_records.jsonl")
    ]
    video_manifest = _read_json(run_dir / "video_manifest.json")
    annotation_path = annotation_json or _annotation_path_from_manifest(video_manifest)
    annotation = _read_json(annotation_path)
    selected_modes = _validate_modes(modes)

    mode_reports: dict[str, Any] = {}
    mode_actions: dict[str, list[dict[str, Any]]] = {}
    for mode in selected_modes:
        mode_config = _config_with_coordinate_mode(config, mode)
        result = run_ctrgcn_coco17(mode_config, observations, shots)
        actions = [action.model_dump(mode="json") for action in result.actions]
        mode_actions[mode] = actions
        evaluation = evaluate_action_rows(
            [shot.model_dump(mode="json") for shot in shots],
            actions,
            annotation,
            run_dir=run_dir,
            annotation_path=annotation_path,
            label_remap=label_remap,
            top_confusions=top_confusions,
        )
        mode_reports[mode] = {
            "coordinate_mode": mode,
            "device": result.device,
            "failed_count": result.failed_count,
            "summary": result.summary,
            "diagnostics_summary": _diagnostics_summary(actions),
            "evaluation": evaluation,
            "predictions": _prediction_rows(actions),
        }

    output_path = output_path or run_dir / "analysis" / "ctrgcn_input_ab_report.json"
    report = {
        "run_dir": str(run_dir),
        "config_path": str(config_path),
        "annotation_json": str(annotation_path),
        "label_remap": _label_remap_description(label_remap),
        "output_path": str(output_path),
        "modes": mode_reports,
        "comparison": _comparison(mode_actions, mode_reports, selected_modes),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def _parse_modes(raw_value: str) -> list[str]:
    return [item.strip() for item in raw_value.split(",") if item.strip()]


def _validate_modes(modes: list[str] | tuple[str, ...]) -> list[str]:
    selected = list(modes)
    invalid = sorted(set(selected) - set(COORDINATE_MODES))
    if invalid:
        raise ValueError(f"unsupported coordinate modes: {invalid}")
    if not selected:
        raise ValueError("at least one coordinate mode is required")
    return selected


def _resolve_config_path(run_dir: Path, override: Path | None) -> Path:
    if override is not None:
        return _resolve_existing_path(override)
    manifest = _read_json(run_dir / "run_manifest.json")
    raw_path = manifest.get("config_path")
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError("run_manifest.config_path is required unless --config is provided")
    return _resolve_existing_path(Path(raw_path))


def _resolve_existing_path(path: Path) -> Path:
    candidates = [path]
    if not path.is_absolute():
        candidates.append(ROOT / path)
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f"config path does not exist: {path}")


def _config_with_coordinate_mode(config: dict[str, Any], mode: str) -> dict[str, Any]:
    copied = copy.deepcopy(config)
    pipeline = copied.setdefault("pipeline", {})
    if not isinstance(pipeline, dict):
        raise ValueError("pipeline config must be an object")
    action_config = pipeline.setdefault("ctrgcn_coco17", {})
    if not isinstance(action_config, dict):
        raise ValueError("pipeline.ctrgcn_coco17 must be an object")
    action_config["coordinate_mode"] = mode
    return copied


def _diagnostics_summary(actions: list[dict[str, Any]]) -> dict[str, Any]:
    diagnostics = [
        action.get("metadata", {}).get("diagnostics", {})
        for action in actions
        if isinstance(action.get("metadata"), dict)
    ]
    diagnostics = [row for row in diagnostics if isinstance(row, dict)]
    pose_ratios = [_float(row.get("effective_pose_ratio")) for row in diagnostics]
    entropies = [_float(row.get("entropy")) for row in diagnostics]
    margins = [_float(row.get("top1_top2_margin")) for row in diagnostics]
    pose_ratios = [value for value in pose_ratios if value is not None]
    entropies = [value for value in entropies if value is not None]
    margins = [value for value in margins if value is not None]
    return {
        "action_count": len(actions),
        "diagnostic_count": len(diagnostics),
        "mean_effective_pose_ratio": _mean_or_none(pose_ratios),
        "mean_entropy": _mean_or_none(entropies),
        "mean_top1_top2_margin": _mean_or_none(margins),
        "low_margin_count": sum(1 for value in margins if value < 0.1),
    }


def _prediction_rows(actions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for action in actions:
        top_k = action.get("top_k")
        top_k = top_k if isinstance(top_k, list) else []
        metadata = action.get("metadata") if isinstance(action.get("metadata"), dict) else {}
        diagnostics = metadata.get("diagnostics") if isinstance(metadata.get("diagnostics"), dict) else {}
        rows.append(
            {
                "shot_id": action.get("shot_id", ""),
                "status": action.get("status", ""),
                "top1": top_k[0].get("label") if top_k and isinstance(top_k[0], dict) else None,
                "top5": [row.get("label") for row in top_k[:5] if isinstance(row, dict)],
                "confidence": action.get("confidence"),
                "diagnostics": diagnostics,
            }
        )
    return rows


def _comparison(
    mode_actions: dict[str, list[dict[str, Any]]],
    mode_reports: dict[str, Any],
    modes: list[str],
) -> dict[str, Any]:
    if len(modes) < 2:
        return {}
    baseline = modes[0]
    candidate = modes[1]
    baseline_top1 = _top1_by_shot(mode_actions[baseline])
    candidate_top1 = _top1_by_shot(mode_actions[candidate])
    common_shots = sorted(set(baseline_top1) & set(candidate_top1))
    changed = [
        {
            "shot_id": shot_id,
            baseline: baseline_top1[shot_id],
            candidate: candidate_top1[shot_id],
        }
        for shot_id in common_shots
        if baseline_top1[shot_id] != candidate_top1[shot_id]
    ]
    baseline_eval = mode_reports[baseline]["evaluation"]
    candidate_eval = mode_reports[candidate]["evaluation"]
    return {
        "baseline_mode": baseline,
        "candidate_mode": candidate,
        "compared_shot_count": len(common_shots),
        "top1_changed_count": len(changed),
        "top1_changed_shots": changed,
        "top1_accuracy_delta": _delta(candidate_eval.get("top1_accuracy"), baseline_eval.get("top1_accuracy")),
        "top5_accuracy_delta": _delta(candidate_eval.get("top5_accuracy"), baseline_eval.get("top5_accuracy")),
    }


def _top1_by_shot(actions: list[dict[str, Any]]) -> dict[str, str | None]:
    rows: dict[str, str | None] = {}
    for action in actions:
        shot_id = action.get("shot_id")
        if shot_id is None:
            continue
        top_k = action.get("top_k")
        top_k = top_k if isinstance(top_k, list) else []
        rows[str(shot_id)] = top_k[0].get("label") if top_k and isinstance(top_k[0], dict) else None
    return rows


def _annotation_path_from_manifest(video_manifest: dict[str, Any]) -> Path:
    provenance = video_manifest.get("provenance")
    source = provenance.get("source") if isinstance(provenance, dict) else None
    if not isinstance(source, str) or not source:
        raise ValueError("video_manifest.provenance.source does not point to an annotation JSON")
    return Path(source)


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


def _label_remap_description(value: Path | dict[str, str] | None) -> str | None:
    if isinstance(value, Path):
        return str(value) if value.exists() else None
    if isinstance(value, dict):
        return "in_memory"
    return None


def _float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _mean_or_none(values: list[float]) -> float | None:
    return float(statistics.mean(values)) if values else None


def _delta(left: Any, right: Any) -> float | None:
    left_value = _float(left)
    right_value = _float(right)
    if left_value is None or right_value is None:
        return None
    return left_value - right_value


if __name__ == "__main__":
    raise SystemExit(main())
