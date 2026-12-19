#!/usr/bin/env python3
"""Tahap 2: Latih Student Baseline (YOLO11n HANYA pada data Gold D_L) sebagai kontrol ablasi."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ProjectPaths
from src.student.yolo_trainer import YoloTrainConfig, train_yolo_student


def main() -> None:
    parser = argparse.ArgumentParser(description="Latih Baseline Student YOLO11n (Gold-only).")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--weights", type=str, default="yolo11n.pt")
    args = parser.parse_args()

    paths = ProjectPaths()
    data_yaml = paths.gold_yolo_dir / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"{data_yaml} belum ada. Jalankan `python scripts/01_prepare_data.py` terlebih dahulu."
        )

    cfg = YoloTrainConfig(
        weights=args.weights,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
    )
    summary = train_yolo_student(
        data_yaml,
        paths.baseline_student_dir,
        run_name="baseline_gold_only",
        config=cfg,
    )
    print("=== Baseline Student (Gold-Only) Selesai ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
