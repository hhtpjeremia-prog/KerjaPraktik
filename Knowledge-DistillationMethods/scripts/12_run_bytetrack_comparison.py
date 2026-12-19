#!/usr/bin/env python3
"""Run offline ByteTrack + counting line + overlay/timeline comparison across models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import DEFAULT_SPLIT_BY_CAMERA  # noqa: E402
from src.infer.bytetrack_compare import (  # noqa: E402
    DEFAULT_THRESHOLDS,
    MODEL_SPECS,
    run_bytetrack_comparison,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(MODEL_SPECS.keys()),
        choices=list(MODEL_SPECS.keys()),
        help="Model keys to run (default: all 3).",
    )
    parser.add_argument(
        "--cameras",
        nargs="+",
        default=list(DEFAULT_SPLIT_BY_CAMERA.keys()),
        help="Camera IDs to process (default: all 5).",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="Maximum seconds per video (default: None / 0 = full video).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=2,
        help="Frame sampling stride (default: 2).",
    )
    parser.add_argument(
        "--standar-thresh",
        type=float,
        default=DEFAULT_THRESHOLDS["Standar"],
        help="Confidence threshold for Standar (default: 0.25).",
    )
    parser.add_argument(
        "--tidak-standar-thresh",
        type=float,
        default=DEFAULT_THRESHOLDS["TidakStandar"],
        help="Confidence threshold for TidakStandar (default: 0.25).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing per-model outputs.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    max_seconds = None if (args.max_seconds is None or args.max_seconds <= 0) else args.max_seconds
    summary = run_bytetrack_comparison(
        models=args.models,
        cameras=args.cameras,
        max_seconds=max_seconds,
        stride=args.stride,
        thresholds={
            "Standar": float(args.standar_thresh),
            "TidakStandar": float(args.tidak_standar_thresh),
        },
        force=args.force,
        project_root=ROOT,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
