#!/usr/bin/env python3
"""Tahap 1: Export dataset gold 2-kelas (Standar, TidakStandar) dan sampling pool unlabeled train (D_U)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ProjectPaths
from src.data.gold_dataset import export_gold_yolo_dataset, load_all_gold_frames
from src.data.unlabeled_sampler import sample_unlabeled_train_frames


def main() -> None:
    parser = argparse.ArgumentParser(description="Siapkan dataset Gold 5-kelas dan pool Unlabeled train.")
    parser.add_argument("--unlabeled-frames", type=int, default=600, help="Target frame unlabeled train (D_U).")
    parser.add_argument("--min-frame-gap", type=int, default=30, help="Jarak minimum antar frame (default 30).")
    parser.add_argument("--skip-unlabeled", action="store_true", help="Hanya export dataset gold YOLO.")
    args = parser.parse_args()

    paths = ProjectPaths()
    gold_by_split = load_all_gold_frames(paths)
    gold_manifest = export_gold_yolo_dataset(gold_by_split, paths.gold_yolo_dir, project_root=paths.root)
    print("=== Gold 2-Class YOLO Dataset (Standar, TidakStandar; Pantulan = Background) ===")
    print(json.dumps(gold_manifest["splits"], indent=2, ensure_ascii=False))

    if not args.skip_unlabeled:
        unlabeled_manifest = sample_unlabeled_train_frames(
            paths,
            gold_by_split["train"],
            target_frames=args.unlabeled_frames,
            min_frame_gap=args.min_frame_gap,
        )
        print("\n=== Unlabeled Train Pool (D_U) ===")
        print(
            json.dumps(
                {
                    "total_frames": unlabeled_manifest["total_frames"],
                    "frames_by_camera": unlabeled_manifest["frames_by_camera"],
                    "skipped_near_duplicates": unlabeled_manifest["skipped_near_duplicates"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
