#!/usr/bin/env python3
"""Tahap 6: Evaluasi Ablasi Final pada Holdout Test Set (254 frame) — Baseline vs Teacher vs Distilled."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ProjectPaths
from src.data.gold_dataset import load_all_gold_frames
from src.eval.compare_ablation import (
    calibrate_best_f1_thresholds,
    predict_dino_with_benchmark,
    predict_yolo_on_frames,
    write_ablation_outputs,
)
from src.eval.metrics import audit_reflection_false_positives, evaluate_detections


def main() -> None:
    paths = ProjectPaths()
    gold = load_all_gold_frames(paths)
    val_frames = gold["val"]
    test_frames = gold["test"]

    val_targets = {f.frame_stem: [(b.class_id, b.box_xyxy) for b in f.boxes] for f in val_frames}
    test_targets = {f.frame_stem: [(b.class_id, b.box_xyxy) for b in f.boxes] for f in test_frames}
    test_reflections = {f.frame_stem: list(f.reflection_boxes) for f in test_frames}

    results: list[dict] = []

    # 1. Baseline Student (YOLO11n Gold-only)
    baseline_weights = paths.baseline_student_dir / "best.pt"
    if baseline_weights.exists():
        print("Evaluasi [1/3] Baseline Student (YOLO11n, Gold-only)...")
        val_preds, _ = predict_yolo_on_frames(baseline_weights, val_frames)
        thresholds = calibrate_best_f1_thresholds(val_preds, val_targets)
        test_preds, perf = predict_yolo_on_frames(baseline_weights, test_frames)
        test_metrics = evaluate_detections(test_preds, test_targets, score_thresholds=thresholds)
        refl_audit = audit_reflection_false_positives(
            test_preds, test_targets, test_reflections, score_thresholds=thresholds
        )
        results.append(
            {
                "model_name": "Baseline Student (YOLO11n)",
                "train_data": "Gold only (D_L)",
                "val_thresholds": thresholds,
                "test_metrics": test_metrics,
                "reflection_audit": refl_audit,
                "benchmark": perf,
            }
        )

    # 2. Teacher (Grounding DINO-tiny Fine-tuned)
    teacher_ckpt = paths.teacher_dir / "best_checkpoint"
    if teacher_ckpt.exists():
        print("Evaluasi [2/3] Teacher (Grounding DINO-tiny Fine-tuned)...")
        val_preds, _ = predict_dino_with_benchmark(teacher_ckpt, val_frames)
        thresholds = calibrate_best_f1_thresholds(val_preds, val_targets)
        test_preds, perf = predict_dino_with_benchmark(teacher_ckpt, test_frames)
        test_metrics = evaluate_detections(test_preds, test_targets, score_thresholds=thresholds)
        refl_audit = audit_reflection_false_positives(
            test_preds, test_targets, test_reflections, score_thresholds=thresholds
        )
        results.append(
            {
                "model_name": "Teacher (Grounding DINO-tiny)",
                "train_data": "Gold only (D_L)",
                "val_thresholds": thresholds,
                "test_metrics": test_metrics,
                "reflection_audit": refl_audit,
                "benchmark": perf,
            }
        )

    # 3. Distilled Student (YOLO11n Gold + Filtered Pseudo)
    distilled_weights = paths.distilled_student_dir / "best.pt"
    if distilled_weights.exists():
        print("Evaluasi [3/3] Distilled Student (YOLO11n, Gold + Filtered Pseudo)...")
        val_preds, _ = predict_yolo_on_frames(distilled_weights, val_frames)
        thresholds = calibrate_best_f1_thresholds(val_preds, val_targets)
        test_preds, perf = predict_yolo_on_frames(distilled_weights, test_frames)
        test_metrics = evaluate_detections(test_preds, test_targets, score_thresholds=thresholds)
        refl_audit = audit_reflection_false_positives(
            test_preds, test_targets, test_reflections, score_thresholds=thresholds
        )
        results.append(
            {
                "model_name": "Distilled Student (YOLO11n)",
                "train_data": "Gold + Filtered Pseudo (D_L + D_U)",
                "val_thresholds": thresholds,
                "test_metrics": test_metrics,
                "reflection_audit": refl_audit,
                "benchmark": perf,
            }
        )

    if not results:
        raise RuntimeError(
            "Belum ada bobot model yang ditemukan untuk dievaluasi. "
            "Jalankan tahap 02, 03, dan/atau 05 terlebih dahulu."
        )

    report_path = write_ablation_outputs(results, paths.ablation_dir)
    print(f"\nLaporan ablasi tersimpan di: {report_path}\n")
    print(report_path.read_text(encoding="utf-8"))
    print("Ringkasan JSON:", paths.ablation_dir / "ablation_summary.json")


if __name__ == "__main__":
    main()
