#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from badminton_platform.adapters.bwf_annotations import load_rally_segments


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="List rally segments from a BWF annotation JSON.")
    parser.add_argument("--annotation", required=True, help="Path to the annotation JSON")
    parser.add_argument("--fps", type=float, default=None, help="Override annotation video_info.fps")
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of rallies to print")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        segments = load_rally_segments(args.annotation, fps=args.fps, limit=args.limit)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(json.dumps({"rallies": [segment.to_dict() for segment in segments]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

