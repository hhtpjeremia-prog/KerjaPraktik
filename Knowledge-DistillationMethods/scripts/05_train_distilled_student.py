#!/usr/bin/env python3
"""Tahap 5: Bangun dataset distilled (Gold + Filtered Pseudo) dan latih Student YOLO11n."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ProjectPaths
from src.data.gold_dataset import load_all_gold_frames
from src.student.yolo_trainer import (
    YoloTrainConfig,
    build_distilled_yolo_dataset,
    train_yolo_student,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Latih Distilled Student YOLO11n (Gold + Filtered Pseudo).")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--gold-repeat", type=int, default=2, help="Pengulangan frame gold agar bobot gold > pseudo.")
    parser.add_argument("--weights", type=str, default="yolo11n.pt")
    args = parser.parse_args()

    paths = ProjectPaths()
    pseudo_manifest_path = paths.pseudo_dir / "pseudo_manifest.json"
    if not pseudo_manifest_path.exists():
        raise FileNotFoundError(
            f"{pseudo_manifest_path} belum ada. Jalankan `python scripts/04_generate_pseudo_labels.py` terlebih dahulu."
        )

    gold_by_split = load_all_gold_frames(paths)
    pseudo_manifest = json.loads(pseudo_manifest_path.read_text(encoding="utf-8"))

    ds_manifest = build_distilled_yolo_dataset(
        gold_by_split,
        pseudo_manifest,
        paths.distilled_yolo_dir,
        gold_repeat_factor=args.gold_repeat,
        project_root=paths.root,
    )
    print("=== Distilled YOLO Dataset ===")
    print(json.dumps(ds_manifest, indent=2, ensure_ascii=False))

    cfg = YoloTrainConfig(
        weights=args.weights,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        gold_repeat_factor=args.gold_repeat,
    )
    summary = train_yolo_student(
        paths.distilled_yolo_dir / "data.yaml",
        paths.distilled_student_dir,
        run_name="distilled_gold_plus_pseudo",
        config=cfg,
    )
    print("\n=== Distilled Student Selesai ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
