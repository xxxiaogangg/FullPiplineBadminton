#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from badminton_platform.action.models import MODEL_CANDIDATES  # noqa: E402


DEFAULT_ROOT = PROJECT_ROOT / "models/experiments/action_24class_scale/20260520_scale_01"
GPU_LOCK = "/tmp/fullpipelinebadminton_gpu.lock"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the fixed 5-candidate 24-class action model matrix.")
    parser.add_argument("--experiment-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--configs-dir", type=Path, default=PROJECT_ROOT / "configs/action/experiments")
    parser.add_argument("--matrix-config", type=Path, default=None)
    parser.add_argument("--data-ready", type=Path, default=DEFAULT_ROOT / "pose_sources/ACTION_DATA_READY.json")
    parser.add_argument("--schedule", choices=("short", "long"), default="short")
    parser.add_argument("--wait-seconds", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--synthetic-smoke", action="store_true", help="Run tiny synthetic checks instead of ACTION_DATA_READY data.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    matrix_config_path = args.matrix_config or args.configs_dir / f"matrix_{args.schedule}.yaml"
    matrix_config = _load_matrix_config(matrix_config_path)
    candidates = [str(item) for item in matrix_config.get("candidates", MODEL_CANDIDATES)]
    root = args.experiment_root
    (root / "models").mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(parents=True, exist_ok=True)
    (root / "phase_nodes").mkdir(parents=True, exist_ok=True)
    summary = {
        "experiment_root": str(root),
        "schedule": args.schedule,
        "candidate_order": candidates,
        "started_at": _now(),
        "data_ready": str(args.data_ready),
        "matrix_config": str(matrix_config_path) if matrix_config_path.exists() else None,
        "results": {},
    }
    _phase(root, "matrix_started", summary)

    if args.dry_run:
        for candidate in candidates:
            candidate_dir = root / "models" / candidate
            config = _candidate_config(args.configs_dir, candidate, args.schedule)
            summary["results"][candidate] = {
                "status": "dry_run",
                "command": _training_command(
                    candidate,
                    candidate_dir=candidate_dir,
                    config=config,
                    schedule=args.schedule,
                    device=args.device,
                    synthetic_smoke=args.synthetic_smoke,
                    data_ready=args.data_ready,
                ),
            }
        summary.update({"status": "dry_run", "completed_at": _now()})
        _write_summary(root, summary)
        _phase(root, "matrix_dry_run", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
        return 0

    ready = _wait_for_data(args.data_ready, wait_seconds=args.wait_seconds) if not args.synthetic_smoke else True
    torch_available = _module_available("torch")
    if not ready:
        summary.update(
            {
                "status": "blocked",
                "blocked_reason": "ACTION_DATA_READY missing",
                "torch_available": torch_available,
                "completed_at": _now(),
            }
        )
        for candidate in candidates:
            summary["results"][candidate] = {"status": "blocked", "blocked_reason": "ACTION_DATA_READY missing"}
        _write_summary(root, summary)
        _phase(root, "blocked_data_ready", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
        return 2
    if not torch_available:
        summary.update(
            {
                "status": "blocked",
                "blocked_reason": "PyTorch is not installed in this environment",
                "torch_available": False,
                "completed_at": _now(),
            }
        )
        for candidate in candidates:
            summary["results"][candidate] = {"status": "blocked", "blocked_reason": "PyTorch is not installed"}
        _write_summary(root, summary)
        _phase(root, "blocked_torch", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
        return 2

    for candidate in candidates:
        candidate_dir = root / "models" / candidate
        candidate_dir.mkdir(parents=True, exist_ok=True)
        config = _candidate_config(args.configs_dir, candidate, args.schedule)
        command = _training_command(
            candidate,
            candidate_dir=candidate_dir,
            config=config,
            schedule=args.schedule,
            device=args.device,
            synthetic_smoke=args.synthetic_smoke,
            data_ready=args.data_ready,
        )
        rc = _run_with_gpu_lock(command, log_path=root / "logs" / f"{candidate}_{args.schedule}.log")
        metrics_path = candidate_dir / "metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        summary["results"][candidate] = {"status": "ok" if rc == 0 else "failed", "returncode": rc, "metrics": metrics}
        _write_summary(root, summary)

    summary.update({"status": "ok", "completed_at": _now(), "recommendations": _recommend(summary["results"])})
    _write_summary(root, summary)
    _phase(root, "matrix_completed", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _run_with_gpu_lock(command: list[str], *, log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    inner = "FULLPIPELINE_GPU_LOCK_HELD=1 PYTHONPATH=src " + " ".join(shlex.quote(part) for part in command)
    locked = ["flock", GPU_LOCK, "-c", inner]
    with log_path.open("w", encoding="utf-8") as handle:
        handle.write("$ " + " ".join(shlex.quote(part) for part in locked) + "\n")
        handle.flush()
        return subprocess.run(locked, cwd=PROJECT_ROOT, stdout=handle, stderr=subprocess.STDOUT, check=False).returncode


def _candidate_config(configs_dir: Path, candidate: str, schedule: str) -> Path:
    config = configs_dir / f"{candidate}_{schedule}.yaml"
    if not config.exists():
        config = configs_dir / f"{candidate}.yaml"
    return config


def _training_command(
    candidate: str,
    *,
    candidate_dir: Path,
    config: Path,
    schedule: str,
    device: str,
    synthetic_smoke: bool,
    data_ready: Path,
) -> list[str]:
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts/train_action_24class.py"),
        "--candidate",
        candidate,
        "--output-dir",
        str(candidate_dir),
        "--schedule",
        schedule,
        "--device",
        device,
    ]
    if config.exists():
        command.extend(["--config", str(config)])
    if synthetic_smoke:
        command.append("--synthetic-smoke")
    else:
        command.extend(["--data-ready", str(data_ready)])
    return command


def _wait_for_data(path: Path, *, wait_seconds: int) -> bool:
    deadline = time.time() + max(0, wait_seconds)
    while True:
        if path.exists():
            return True
        if time.time() >= deadline:
            return False
        time.sleep(min(30, max(1, deadline - time.time())))


def _recommend(results: dict[str, Any]) -> list[str]:
    scored = []
    for candidate, payload in results.items():
        metrics = payload.get("metrics", {}) if isinstance(payload, dict) else {}
        scored.append((float(metrics.get("macro_f1", -1.0)), float(metrics.get("top1", -1.0)), candidate))
    return [candidate for _macro, _top1, candidate in sorted(scored, reverse=True)[:3] if _macro >= 0]


def _module_available(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None


def _load_matrix_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    import yaml

    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"matrix config must be a YAML object: {path}")
    return payload


def _phase(root: Path, phase: str, payload: dict[str, Any]) -> None:
    path = root / "phase_nodes" / f"{phase}.json"
    path.write_text(json.dumps({"phase": phase, "time": _now(), **payload}, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def _write_summary(root: Path, payload: dict[str, Any]) -> None:
    (root / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


if __name__ == "__main__":
    raise SystemExit(main())
