"""/0.5 (tab Validasi One-Shot): metrik YOLO11n holdout dan klasifier atribut 5 kelas."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from config import ONE_SHOT_CLASS_LABELS
from services.kd_data import format_count
from services.one_shot_data import CLASS_NAMES, CountingSnapshot as OneShotSnapshot, resolve_nb06_root
from ui.theme import show_table


def render_one_shot_validation(snapshot: OneShotSnapshot) -> None:
    """Tampilkan evaluasi holdout detektor YOLO11n & klasifier atribut ResNet-18 + SAM2 + e-means."""
    del snapshot
    st.subheader("Performa model dan batas interpretasi")
    nb06_root = resolve_nb06_root()
    nb04_root = nb06_root.parent / "nb04"
    nb05_root = nb06_root.parent / "nb05"
    ground_truth_root = nb06_root.parent / "ground_truth"
    results_paths = list((nb04_root / "runs").glob("*/results.csv")) if (nb04_root / "runs").exists() else []
    metrics_path = nb04_root / "val_metrics.json"
    if not results_paths and not metrics_path.exists():
        st.info("Artefak metrik detektor belum tersedia.")
        return

    st.markdown("#### Detektor objek (YOLO11n) — split validasi")
    if results_paths:
        results_frame = pd.read_csv(sorted(results_paths)[-1])
        results_frame.columns = [c.strip() for c in results_frame.columns]
        preferred = [
            c for c in (
                "epoch", "train/box_loss", "train/cls_loss", "val/box_loss", "val/cls_loss",
                "metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)",
            ) if c in results_frame.columns
        ]
        if "epoch" in results_frame.columns and len(preferred) > 1:
            st.caption("Kurva train dan validation per epoch. Ini bukan kurva akurasi test.")
            st.line_chart(results_frame[preferred].set_index("epoch"), height=300)
    if metrics_path.exists():
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        overall = payload.get("overall", {})
        metric_df = pd.DataFrame([{"Metrik validation": k, "Nilai": round(float(v), 4)} for k, v in overall.items()])
        per_class = payload.get("per_class", [])
        val_cols = st.columns([1, 1.8], gap="medium")
        with val_cols[0]:
            if not metric_df.empty:
                show_table(metric_df, hide_index=True, width="stretch")
        with val_cols[1]:
            if per_class:
                show_table(pd.DataFrame(per_class), hide_index=True, width="stretch")

    gt_summary_path = ground_truth_root / "annotation_summary.json"
    detector_test_path = nb05_root / "test_metrics.json"
    gt_summary = None
    if gt_summary_path.exists():
        try:
            gt_summary = json.loads(gt_summary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            st.warning(f"Ringkasan GT holdout tidak bisa dibaca: {error}")
    detector_test = None
    if detector_test_path.exists():
        try:
            detector_test = json.loads(detector_test_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            st.warning(f"Metrik test detektor tidak bisa dibaca: {error}")

    st.markdown("#### Evaluasi holdout test (2 kamera uji terpisah)")
    if gt_summary:
        reviewed_frames = int(gt_summary.get("reviewed_frames", 0))
        vehicle_boxes = int(gt_summary.get("gold_boxes", 0))
        reflection_boxes = int(
            gt_summary.get(
                "detector_gt_reflection_target_boxes",
                gt_summary.get("gold_boxes_by_class", {}).get("PantulanCahaya", 0),
            )
        )
        st.caption(
            f"GT holdout direview: {reviewed_frames:,} frame · {vehicle_boxes:,} objek berlabel "
            f"(termasuk {reflection_boxes:,} PantulanCahaya). Pada inferensi video, pantulan disaring "
            "sebelum ByteTrack, overlay, dan counting kendaraan."
        )
        exported_gt_classes = set(gt_summary.get("gold_boxes_by_class", {}).keys())
        if exported_gt_classes and exported_gt_classes != set(CLASS_NAMES):
            st.info(
                "Pada arsitektur inferensi akhir, YOLO11n berperan sebagai lokalisator objek kendaraan, "
                "sedangkan penetapan akhir 5 kelas kondisi lampu dikerjakan oleh klasifier atribut "
                "ResNet-18 + SAM2 + e-means. Evaluasi holdout 5-kelas penuh direpresentasikan oleh metrik di bawah."
            )
        elif detector_test and detector_test.get("status") == "computed":
            overall = detector_test.get("overall", {})
            st.markdown(
                f"**YOLO test** · {int(detector_test.get('frames', 0)):,} frame berlabel "
                f"· sumber: {detector_test.get('label_source', 'ground truth')}"
            )
            labels = {
                "precision": "Precision",
                "recall": "Recall",
                "mAP50": "mAP@50",
                "mAP50-95": "mAP@50:95",
                "bbox_coordinate_mse_normalized": "Koordinat bbox MSE (normalisasi)",
                "bbox_coordinate_rmse_normalized": "Koordinat bbox RMSE (normalisasi)",
                "bbox_size_mae_normalized": "Ukuran bbox MAE (normalisasi)",
                "bbox_iou_error_mean": "Rata-rata error IoU (1 − IoU)",
                "bbox_matched_count": "Pasangan prediksi–GT",
            }
            rows = [{"Metrik test YOLO": lbl, "Nilai": overall[k]} for k, lbl in labels.items() if k in overall]
            if rows:
                show_table(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.info("Ringkasan Ground Truth belum tersedia.")

    attr_root = nb06_root.parent / "attribute_classifier"
    hist_path = attr_root / "training_history.csv"
    attr_metrics_path = attr_root / "metrics.json"
    if hist_path.exists():
        st.markdown("#### Klasifier kondisi lampu (ResNet-18 + SAM2 + e-means)")
        hist_df = pd.read_csv(hist_path)
        cols = [
            c for c in (
                "epoch", "train_loss", "val_loss", "train_f1_macro", "val_f1_macro",
                "train_f1", "val_f1", "train_accuracy", "val_accuracy",
            ) if c in hist_df.columns
        ]
        if "epoch" in hist_df.columns and len(cols) > 1:
            st.line_chart(hist_df[cols].set_index("epoch"), height=280)
        if attr_metrics_path.exists():
            attr_metrics = json.loads(attr_metrics_path.read_text(encoding="utf-8"))
            test_m = attr_metrics.get("test_metrics")
            if test_m is None:
                st.info("Metrik test klasifier belum tercatat.")
            else:
                st.markdown("**Klasifier kondisi lampu — evaluasi test holdout (5 kelas)**")
                overall_rows = [
                    ("Accuracy", f"{float(test_m.get('accuracy', 0.0)) * 100:.2f}%"),
                    ("Macro Precision", f"{float(test_m.get('precision_macro', 0.0)) * 100:.2f}%"),
                    ("Macro Recall", f"{float(test_m.get('recall_macro', 0.0)) * 100:.2f}%"),
                    ("Macro F1-Score", f"{float(test_m.get('f1_macro', 0.0)) * 100:.2f}%"),
                    ("Brier MSE", f"{float(test_m.get('brier_mse', 0.0)):.4f}"),
                    ("Brier RMSE", f"{float(test_m.get('brier_rmse', 0.0)):.4f}"),
                    ("Total objek uji", format_count(test_m.get("support"))),
                ]
                per_cls_rows = []
                for cls in CLASS_NAMES:
                    p = float(test_m.get(f"precision_{cls}", 0.0))
                    r = float(test_m.get(f"recall_{cls}", 0.0))
                    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
                    per_cls_rows.append(
                        {
                            "Kelas": ONE_SHOT_CLASS_LABELS.get(cls, cls),
                            "Precision": f"{p * 100:.1f}%",
                            "Recall": f"{r * 100:.1f}%",
                            "F1-Score": f"{f1 * 100:.1f}%",
                            "Support": format_count(test_m.get(f"support_{cls}", 0)),
                        }
                    )
                c1, c2 = st.columns([1, 1.6], gap="medium")
                with c1:
                    show_table(pd.DataFrame(overall_rows, columns=["Metrik holdout", "Nilai"]), hide_index=True, width="stretch")
                with c2:
                    show_table(pd.DataFrame(per_cls_rows), hide_index=True, width="stretch")
    if gt_summary:
        st.caption(
            "Metrik di atas membandingkan prediksi model dengan label holdout yang direview. "
            "Counting video tetap merupakan keluaran inferensi pipeline."
        )


def render_one_shot_quality(summary: dict) -> None:
    """Expander ringkas alur penyaringan angka One-Shot dan ambang per kelas."""
    with st.expander("Cara angka ini dihasilkan"):
        quality_rows = [
            ("Frame diproses", format_count(summary.get("frames_processed"))),
            ("Deteksi mentah", format_count(summary.get("raw_detections"))),
            ("Deteksi tanpa track", format_count(summary.get("untracked_detections"))),
            ("Deteksi lolos ambang", format_count(summary.get("thresholded_detections"))),
            ("Track mentah ByteTrack", format_count(summary.get("tracks_total"))),
            ("Fragmen disambung", format_count(summary.get("fragments_stitched"))),
            ("Kendaraan setelah penyambungan", format_count(summary.get("vehicles_total"))),
            ("Crossing line utama", format_count(summary.get("line_crossings_counted"))),
            ("BBox event per frame (audit)", format_count(summary.get("bbox_per_frame_nonstandard_detections"))),
            ("Video ditemukan", format_count(summary.get("videos_found"))),
        ]
        show_table(pd.DataFrame(quality_rows, columns=["Tahap", "Nilai"]), hide_index=True, width="stretch")
        selected_thresholds = summary.get("selected_thresholds", {})
        if selected_thresholds:
            show_table(
                pd.DataFrame(
                    [
                        {"Kelas": ONE_SHOT_CLASS_LABELS.get(cls, cls), "Ambang": thr}
                        for cls, thr in selected_thresholds.items()
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
