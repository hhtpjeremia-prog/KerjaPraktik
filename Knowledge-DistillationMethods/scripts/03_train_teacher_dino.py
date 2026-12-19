#!/usr/bin/env python3
"""Tahap 3: Fine-tune Teacher Grounding DINO-tiny + Validation Gate mAP@50 per kelas."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ProjectPaths
from src.data.gold_dataset import load_all_gold_frames
from src.teacher.grounding_dino import DinoTrainConfig, train_grounding_dino_teacher


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Teacher Grounding DINO-tiny dengan Validation Gate.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--min-class-ap50-gate", type=float, default=0.15)
    args = parser.parse_args()

    paths = ProjectPaths()
    gold = load_all_gold_frames(paths)
    cfg = DinoTrainConfig(
        epochs=args.epochs,
        learning_rate=args.lr,
        grad_accum_steps=args.grad_accum,
        eval_every=args.eval_every,
        min_class_ap50_gate=args.min_class_ap50_gate,
    )
    summary = train_grounding_dino_teacher(
        gold["train"],
        gold["val"],
        paths.teacher_dir,
        config=cfg,
    )
    print("=== Teacher Grounding DINO-tiny Selesai ===")
    print(json.dumps(summary["val_metrics"], indent=2, ensure_ascii=False))
    print("\n=== Validation Gate ===")
    print(json.dumps(summary["validation_gate"], indent=2, ensure_ascii=False))
    if not summary["validation_gate"]["passed"]:
        print(
            "\nPERINGATAN: Ada kelas Teacher di bawah gate AP@50! "
            "Jangan lanjutkan pseudo-labeling sebelum kelas kolaps diperbaiki.",
            file=sys.stderr,
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
