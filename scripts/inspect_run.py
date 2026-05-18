#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from badminton_platform.io import read_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect a badminton pipeline run directory.")
    parser.add_argument("run_dir", help="Path to runs/<run_id>")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = Path(args.run_dir)
    manifest = read_json(run_dir / "run_manifest.json")
    quality = read_json(run_dir / "qa" / "quality_report.json")
    summary = quality.get("summary", {})
    print(f"run_id: {manifest.get('run_id')}")
    print(f"status: {manifest.get('status')}")
    print(f"video: {manifest.get('video_path')}")
    print(
        "records: "
        f"observations={summary.get('frame_observations', 0)}, "
        f"events={summary.get('event_proposals', 0)}, "
        f"shots={summary.get('shot_records', 0)}, "
        f"actions={summary.get('action_predictions', 0)}"
    )
    if manifest.get("error"):
        print(f"error: {manifest['error']}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
