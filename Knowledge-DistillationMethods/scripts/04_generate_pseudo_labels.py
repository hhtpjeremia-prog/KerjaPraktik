#!/usr/bin/env python3
"""Tahap 4: Kalibrasi threshold presisi tinggi di `val` lalu generate pseudo-label terfilter pada `D_U`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ProjectPaths
from src.data.gold_dataset import load_all_gold_frames
from src.distill.pseudo_label import (
    filter_and_balance_pseudo_detections,
    gold_class_counts,
    render_audit_preview_grid,
    save_pseudo_label_manifest,
)
from src.eval.metrics import calibrate_high_precision_thresholds
from src.teacher.grounding_dino import predict_dino_on_frames


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate pseudo-label presisi tinggi & seimbang dari Teacher.")
    parser.add_argument("--target-precision", type=float, default=0.80, help="Target presisi minimal di val.")
    parser.add_argument("--min-threshold", type=float, default=0.30, help="Batas bawah threshold pseudo-label.")
    parser.add_argument("--max-ratio", type=float, default=3.0, help="Batas maksimal rasio pseudo:gold per kelas.")
    parser.add_argument("--allow-failed-gate", action="store_true", help="Izinkan lanjut meski validation gate gagal.")
    args = parser.parse_args()

    paths = ProjectPaths()
    checkpoint_dir = paths.teacher_dir / "best_checkpoint"
    teacher_summary_path = paths.teacher_dir / "teacher_summary.json"
    unlabeled_manifest_path = paths.unlabeled_dir / "unlabeled_manifest.json"

    for required in (checkpoint_dir, teacher_summary_path, unlabeled_manifest_path):
        if not required.exists():
            raise FileNotFoundError(f"Prasyarat belum ada: {required}")

    teacher_summary = json.loads(teacher_summary_path.read_text(encoding="utf-8"))
    if not teacher_summary.get("validation_gate", {}).get("passed") and not args.allow_failed_gate:
        raise RuntimeError(
            "Validation gate Teacher tidak lolos "
            f"(collapsed={teacher_summary['validation_gate']['collapsed_classes']}). "
            "Perbaiki Teacher dulu atau gunakan --allow-failed-gate hanya untuk eksperimen diagnostik."
        )

    gold = load_all_gold_frames(paths)
    unlabeled_manifest = json.loads(unlabeled_manifest_path.read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    processor = AutoProcessor.from_pretrained(checkpoint_dir)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(checkpoint_dir).to(device).eval()

    print("1/3 Kalibrasi threshold high-precision pada split val...")
    val_preds = predict_dino_on_frames(model, processor, gold["val"], device=device, score_threshold=0.05)
    val_targets = {f.frame_stem: [(b.class_id, b.box_xyxy) for b in f.boxes] for f in gold["val"]}
    calibration = calibrate_high_precision_thresholds(
        val_preds,
        val_targets,
        target_precision=args.target_precision,
        min_threshold=args.min_threshold,
    )
    print(json.dumps(calibration["selected_thresholds"], indent=2, ensure_ascii=False))

    print("2/3 Inferensi Teacher pada pool unlabeled train (D_U)...")
    raw_unlabeled_preds = predict_dino_on_frames(
        model,
        processor,
        unlabeled_manifest["frames"],
        device=device,
        score_threshold=min(calibration["selected_thresholds"].values()),
        root_dir=paths.root,
    )

    print("3/3 Filtering presisi tinggi, class-cap balancing, dan pembuatan grid audit visual...")
    filtered, stats = filter_and_balance_pseudo_detections(
        raw_unlabeled_preds,
        per_class_thresholds=calibration["selected_thresholds"],
        gold_train_class_counts=gold_class_counts(gold["train"]),
        max_pseudo_to_gold_ratio=args.max_ratio,
    )
    grid_path = render_audit_preview_grid(
        unlabeled_manifest["frames"],
        filtered,
        paths.pseudo_dir / "audit_preview_grid.png",
        root_dir=paths.root,
    )
    manifest_path = save_pseudo_label_manifest(
        paths, unlabeled_manifest, filtered, calibration, stats, grid_path
    )

    print("\n=== Ringkasan Pseudo-Label Terfilter ===")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"\nManifest: {manifest_path}")
    if grid_path:
        print(f"Audit visual (cek 24 sampel sebelum training Student): {grid_path}")


if __name__ == "__main__":
    main()
