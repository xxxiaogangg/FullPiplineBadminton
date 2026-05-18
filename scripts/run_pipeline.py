#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from badminton_platform.annotation_pipeline import run_annotation_pipeline
from badminton_platform.fake_pipeline import load_config, run_fake_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the minimal badminton pipeline.")
    parser.add_argument("--video", required=True, help="Local .mp4 path")
    parser.add_argument("--config", required=True, help="Pipeline YAML config")
    parser.add_argument("--runs-dir", default="runs", help="Directory for run artifacts")
    parser.add_argument("--annotation", help="BWF annotation JSON path for bwf_annotation mode")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        config = load_config(args.config)
        mode = config.get("pipeline", config).get("mode", "fake")
        if mode == "fake":
            run_dir = run_fake_pipeline(args.video, args.config, args.runs_dir)
        elif mode == "bwf_annotation":
            if not args.annotation:
                raise ValueError("--annotation is required when pipeline.mode is bwf_annotation")
            run_dir = run_annotation_pipeline(args.video, args.annotation, args.config, args.runs_dir)
        else:
            raise ValueError(f"unsupported pipeline.mode: {mode}")
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
