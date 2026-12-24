"""/0.5 (tab Performa & Kompresi Model KD): ringkasan perbandingan, kurva latih, kompresi, & bukti CV."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from config import KD_MODEL_PALETTE, KD_SHORT_LABELS
from services.formatters import finite_float_or_none, format_decimal, format_int_id, safe_float
from services.kd_data import (
    DEFAULT_REVISI_KP_ARTIFACTS,
    DEFAULT_SPLIT_BY_CAMERA,
    MODEL_LABELS,
    MODEL_ORDER,
    NOT_AVAILABLE_LABEL,
    STATE_READY,
    TRAINING_CURVE_SUBPATHS,
    CountingSnapshot,
    DashboardBundle,
    build_bytetrack_comparison_numeric_table,
    build_bytetrack_comparison_table,
    build_camera_comparison_table,
    build_fps_speedup_rows,
    format_camera_label,
    format_count,
    format_fps,
    format_signed_delta,
)
from services.video_urls import resolve_kd_artifact
from ui.charts import clean_finite_chart_df, finite_domain, render_vega_chart
from ui.theme import show_table

COMPARE_COMMAND = "python scripts/12_run_bytetrack_comparison.py"


def _model_crossing_test(snapshot: CountingSnapshot | None) -> int | None:
    if snapshot is None or not snapshot.summary:
        return None
    raw = snapshot.summary.get("line_crossings_counted")
    return int(raw) if raw is not None else None


def _stat_item(stats: dict[str, Any] | None, key: str) -> Any:
    return stats.get(key) if isinstance(stats, dict) else None

def render_comparison_overview(bundle: DashboardBundle) -> None:
    st.subheader("Ringkasan perbandingan model (ByteTrack)")
    teacher_val = _model_crossing_test(bundle, "teacher_v3")
    short_metric_labels: dict[str, str] = {
        "teacher_v3": "Teacher v3",
        "student_baseline": "Student Baseline",
        "student_distilled": "Response-Only KD",
        "student_distilled_feature_only": "Feature-Only KD",
        "student_distilled_hybrid": "Hybrid KD",
    }
    cols = st.columns(len(MODEL_ORDER))
    for col, model_key in zip(cols, MODEL_ORDER):
        val = _model_crossing_test(bundle, model_key)
        delta_val = (
            int(val) - int(teacher_val)
            if model_key != "teacher_v3" and val is not None and teacher_val is not None
            else None
        )
        col.metric(
            f"{short_metric_labels.get(model_key, MODEL_LABELS.get(model_key, model_key))} (Test)",
            format_count(val),
            delta=f"{format_signed_delta(delta_val)} vs Teacher" if delta_val is not None else None,
            delta_color="off",
            border=True,
        )

    st.markdown("#### Panel Perbandingan 3 Aspek Utama")
    fps_rows = build_fps_speedup_rows(bundle)
    with st.container(border=True):
        st.markdown("**(a) Perbandingan FPS Inferensi & Kesiapan Real-Time (Target ≥ 25 FPS)**")
        chart_rows = []
        table_rows = []
        for item in fps_rows:
            fps_val = finite_float_or_none(item["inference_fps"])
            ms_val = finite_float_or_none(item["ms_per_frame"])
            if ms_val is None and fps_val is not None and fps_val > 0.0:
                ms_val = 1000.0 / fps_val
            speedup_val = finite_float_or_none(item["speedup"])
            if fps_val is not None:
                chart_rows.append({"Model": item["Model"], "FPS Inferensi": fps_val})
                rt_status = "Real-time OK" if fps_val >= 25.0 else "Offline only"
            else:
                rt_status = NOT_AVAILABLE_LABEL
            table_rows.append(
                {
                    "Model": item["Model"],
                    "FPS Inferensi": format_fps(fps_val),
                    "Latensi (ms/frame)": f"{ms_val:.2f}" if ms_val is not None else NOT_AVAILABLE_LABEL,
                    "Speedup vs Teacher": (
                        "1.0× (acuan)"
                        if item["model_key"] == "teacher_v3" and speedup_val is not None
                        else (f"{speedup_val:.1f}×" if speedup_val is not None else NOT_AVAILABLE_LABEL)
                    ),
                    "Status Real-Time (≥ 25 FPS)": rt_status,
                }
            )
        fps_chart_df = clean_finite_chart_df(pd.DataFrame(chart_rows), ["FPS Inferensi"])
        if not fps_chart_df.empty:
            render_vega_chart(
                fps_chart_df,
                {
                    "height": 210,
                    "mark": {"type": "bar", "cornerRadiusEnd": 0, "color": "#2B5945"},
                    "encoding": {
                        "x": {
                            "field": "Model",
                            "type": "nominal",
                            "sort": [r["Model"] for r in chart_rows],
                            "title": None,
                            "axis": {"labelAngle": -15, "labelLimit": 180},
                        },
                        "y": {
                            "field": "FPS Inferensi",
                            "type": "quantitative",
                            "title": "FPS Inferensi",
                            "scale": {
                                "domain": finite_domain(
                                    fps_chart_df,
                                    ["FPS Inferensi"],
                                    zero_floor=True,
                                    min_upper=25.0,
                                )
                            },
                        },
                        "tooltip": [
                            {"field": "Model", "type": "nominal"},
                            {"field": "FPS Inferensi", "type": "quantitative", "format": ".2f"},
                        ],
                    },
                },
                width="stretch",
            )
        else:
            st.info("Data FPS inferensi belum tersedia untuk grafik.")
        show_table(pd.DataFrame(table_rows), hide_index=True, width="stretch")

    with st.container(border=True):
        st.markdown("**(b) Total Objek & Crossing per Model**")
        numeric_df = build_bytetrack_comparison_numeric_table(bundle)
        raw_by_key = {item["model_key"]: item["raw_detections"] for item in fps_rows}
        row_records = list(numeric_df.iterrows())
        for start in range(0, len(row_records), 3):
            chunk = row_records[start : start + 3]
            obj_cols = st.columns(3)
            for col, (_, row) in zip(obj_cols, chunk):
                m_key = str(row["model_key"])
                std_cnt = row["Deteksi Standar"]
                nonstd_cnt = row["Deteksi TidakStandar"]
                total_cls = (
                    int(std_cnt) + int(nonstd_cnt)
                    if pd.notna(std_cnt) and pd.notna(nonstd_cnt)
                    else None
                )
                col.metric(
                    str(row["Model"]),
                    f"{format_count(row['Crossing Semua Kamera'])} crossing (5 CCTV)",
                    delta=(
                        f"Track: {format_count(row['Track Total'])} · "
                        f"Objek terklasifikasi: {format_count(total_cls)} · "
                        f"Mentah: {format_count(raw_by_key.get(m_key))}"
                    ),
                    border=True,
                )
        show_table(build_bytetrack_comparison_table(bundle), hide_index=True, width="stretch")

    with st.container(border=True):
        st.markdown("**(c) Fidelity / Kesepakatan Waktu Student vs Teacher v3**")
        st.caption(
            "Fidelity / Kesepakatan Waktu vs Teacher v3 (bukan akurasi GT) · Konfigurasi tracking: `25 fps full-frame`."
        )
        mimicry = (
            bundle.comparison_summary.get("student_vs_teacher_mimicry", {})
            if isinstance(bundle.comparison_summary, dict)
            else {}
        )
        per_cam_comp = (
            bundle.comparison_summary.get("per_camera_crossings", {})
            if isinstance(bundle.comparison_summary, dict)
            else {}
        )
        if not isinstance(mimicry, dict) or not mimicry:
            st.info("Data kesepakatan waktu Student vs Teacher v3 belum tersedia.")
        else:
            student_keys = [k for k in MODEL_ORDER if k != "teacher_v3"]
            mimicry_rows = []
            for s_key in student_keys:
                entry = mimicry.get(s_key, {})
                ta = entry.get("temporal_agreement", {}) if isinstance(entry, dict) else {}
                mae = entry.get("count_mae_vs_teacher") if isinstance(entry, dict) else None
                matched = ta.get("matched_events")
                teacher_ev = ta.get("teacher_events")
                mimicry_rows.append(
                    {
                        "Model Student": MODEL_LABELS.get(s_key, s_key),
                        "Count MAE": f"{float(mae):.1f}" if mae is not None else NOT_AVAILABLE_LABEL,
                        "Matched Events": (
                            f"{int(matched)}/{int(teacher_ev)}"
                            if matched is not None and teacher_ev is not None
                            else NOT_AVAILABLE_LABEL
                        ),
                        "Temporal Precision": (
                            f"{float(ta['temporal_precision']) * 100:.1f}%"
                            if ta.get("temporal_precision") is not None
                            else NOT_AVAILABLE_LABEL
                        ),
                        "Temporal Recall": (
                            f"{float(ta['temporal_recall']) * 100:.1f}%"
                            if ta.get("temporal_recall") is not None
                            else NOT_AVAILABLE_LABEL
                        ),
                        "Temporal F1": (
                            f"{float(ta['temporal_f1']) * 100:.1f}%"
                            if ta.get("temporal_f1") is not None
                            else NOT_AVAILABLE_LABEL
                        ),
                    }
                )
            show_table(pd.DataFrame(mimicry_rows), hide_index=True, width="stretch")
            tol_val = next(
                (
                    mimicry.get(k, {}).get("temporal_agreement", {}).get("tolerance_seconds")
                    for k in student_keys
                    if isinstance(mimicry.get(k), dict)
                    and isinstance(mimicry.get(k, {}).get("temporal_agreement"), dict)
                    and mimicry.get(k, {}).get("temporal_agreement", {}).get("tolerance_seconds") is not None
                ),
                2.0,
            )
            st.caption(
                f"Temporal agreement dihitung dengan toleransi ±{float(tol_val):.1f} detik terhadap event crossing Teacher v3."
            )

            short_delta_cols: dict[str, str] = {
                "student_baseline": "Δ Baseline",
                "student_distilled": "Δ Response-Only",
                "student_distilled_feature_only": "Δ Feature-Only",
                "student_distilled_hybrid": "Δ Hybrid",
            }
            cam_delta_rows = []
            for cam_id in sorted(DEFAULT_SPLIT_BY_CAMERA):
                t_count = (
                    per_cam_comp.get(cam_id, {}).get("teacher_v3")
                    if isinstance(per_cam_comp.get(cam_id), dict)
                    else None
                )
                row_entry: dict[str, Any] = {
                    "Titik CCTV": format_camera_label(cam_id),
                    "Teacher v3": format_count(t_count),
                }
                for s_key in student_keys:
                    s_entry = mimicry.get(s_key, {})
                    s_deltas = (
                        s_entry.get("signed_delta_by_camera", {})
                        if isinstance(s_entry, dict)
                        else {}
                    )
                    d_val = s_deltas.get(cam_id) if isinstance(s_deltas, dict) else None
                    col_name = short_delta_cols.get(s_key, f"Δ {MODEL_LABELS.get(s_key, s_key)}")
                    row_entry[col_name] = (
                        format_signed_delta(int(d_val)) if d_val is not None else NOT_AVAILABLE_LABEL
                    )
                cam_delta_rows.append(row_entry)
            show_table(pd.DataFrame(cam_delta_rows), hide_index=True, width="stretch")

def _all_training_curves(bundle: DashboardBundle) -> dict[str, pd.DataFrame]:
    curves = dict(bundle.training_curves or {})
    if "student_distilled_feature_only" not in curves and bundle.feature_only_results_df is not None:
        curves["student_distilled_feature_only"] = bundle.feature_only_results_df
    if "student_distilled_hybrid" not in curves and bundle.hybrid_results_df is not None:
        curves["student_distilled_hybrid"] = bundle.hybrid_results_df
    return curves


def _render_training_curve(model_key: str, curve_df: pd.DataFrame) -> None:
    st.markdown(f"**{MODEL_LABELS.get(model_key, model_key)}**")
    if "epoch" not in curve_df.columns or curve_df.empty:
        st.caption("Data epoch tidak tersedia.")
        return

    if model_key == "teacher_v3":
        val_cols = [c for c in ("val_mAP50", "val_f1_macro") if c in curve_df.columns]
        if val_cols:
            val_df = clean_finite_chart_df(curve_df[["epoch", *val_cols]], ["epoch"])
            val_df = val_df.dropna(subset=val_cols, how="all").set_index("epoch")
            if not val_df.empty:
                st.line_chart(val_df, height=200)
        if "train_loss" in curve_df.columns:
            loss_df = clean_finite_chart_df(curve_df[["epoch", "train_loss"]], ["epoch", "train_loss"]).set_index("epoch")
            if not loss_df.empty:
                st.line_chart(loss_df, height=165)
        return

    yolo_metric_cols = [
        c
        for c in (
            "metrics/mAP50(B)",
            "metrics/mAP50-95(B)",
            "metrics/precision(B)",
            "metrics/recall(B)",
        )
        if c in curve_df.columns
    ]
    yolo_loss_cols = [
        c
        for c in ("train/box_loss", "train/cls_loss", "val/box_loss", "val/cls_loss")
        if c in curve_df.columns
    ]
    if yolo_metric_cols:
        metric_df = clean_finite_chart_df(curve_df[["epoch", *yolo_metric_cols]], ["epoch", *yolo_metric_cols])
        if not metric_df.empty:
            st.line_chart(metric_df.set_index("epoch"), height=200)
    if yolo_loss_cols:
        loss_df = clean_finite_chart_df(curve_df[["epoch", *yolo_loss_cols]], ["epoch", *yolo_loss_cols])
        if not loss_df.empty:
            st.line_chart(loss_df.set_index("epoch"), height=165)


def render_perf_efficiency_tab(bundle: DashboardBundle) -> None:
    """Render Tab 2 Performa & Efisiensi Model dengan switcher 1-layar fokus."""
    perf_view = st.radio(
        "Tampilan Performa & Efisiensi",
        options=[
            "Ringkasan & Kompresi",
            "Kurva Training 5 Model",
            "Perbandingan 3 Aspek ByteTrack",
        ],
        horizontal=True,
        label_visibility="collapsed",
        key="rk_perf_view",
    )
    if perf_view == "Ringkasan & Kompresi":
        render_compression_summary(bundle)
        st.divider()
        render_kd_ablation_5model(bundle)
    elif perf_view == "Kurva Training 5 Model":
        render_training_curves_5model(bundle)
    else:
        render_comparison_overview(bundle)
        render_quality_section(bundle)


def render_compression_summary(bundle: DashboardBundle) -> None:
    st.subheader("Ringkasan Efisiensi & Kompresi Model")
    fp = bundle.model_footprint if isinstance(bundle.model_footprint, dict) else None
    summary = fp.get("summary_comparison", {}) if fp else {}
    teacher = fp.get("teacher", {}) if fp else {}
    students = fp.get("students", {}) if fp else {}
    pkg = fp.get("inference_package_footprint", {}) if fp else {}

    t_params_m = safe_float(teacher.get("params_total"), 172_250_626.0) / 1e6
    s_params_m = safe_float(summary.get("student_params"), 2_605_126.0) / 1e6
    param_red = safe_float(summary.get("param_reduction_factor"), 66.12)
    param_pct = safe_float(summary.get("param_reduction_pct"), 98.49)
    t_mb = safe_float(teacher.get("dir_size_mb_decimal"), 689.85)
    s_mb_range = summary.get("student_disk_mb_decimal_range") or [5.5, 5.5]
    s_mb = safe_float(s_mb_range[0] if isinstance(s_mb_range, list) and s_mb_range else 5.5, 5.5)
    disk_red = safe_float(summary.get("disk_reduction_factor_avg"), 125.39)

    hybrid_map50: float | None = None
    if bundle.kd_ablation_5model is not None and not bundle.kd_ablation_5model.empty:
        matched = bundle.kd_ablation_5model[
            bundle.kd_ablation_5model["model"] == "Hybrid Feature+Response KD"
        ]
        if not matched.empty:
            hybrid_map50 = finite_float_or_none(matched.iloc[0].get("mAP50"))

    cloud_info = pkg.get("cloud_streamlit_dashboard", {}) if isinstance(pkg, dict) else {}
    raw_reqs = cloud_info.get("requirements_txt") or ["streamlit", "pandas", "pillow"]
    cloud_pkg_label = " + ".join(str(r).split(">=")[0].split("==")[0].strip() for r in raw_reqs[:3])

    kpi_cols = st.columns(4, gap="medium")
    kpi_cols[0].metric(
        "Reduksi Parameter",
        f"{t_params_m:.2f}M → {s_params_m:.2f}M".replace(".", ","),
        delta=f"{param_red:.1f}× lebih ringkas (-{param_pct:.2f}%)".replace(".", ","),
        delta_color="off",
        border=True,
    )
    kpi_cols[1].metric(
        "Reduksi Bobot Model",
        f"{t_mb:.2f} MB → {s_mb:.2f} MB".replace(".", ","),
        delta=f"{disk_red:.1f}× lebih kecil".replace(".", ","),
        delta_color="off",
        border=True,
    )
    kpi_cols[2].metric(
        "Hybrid KD mAP@50 (Test)",
        f"{hybrid_map50:.4f}".replace(".", ",") if hybrid_map50 is not None else NOT_AVAILABLE_LABEL,
        delta="Terbaik di antara 4 Student",
        delta_color="off",
        border=True,
    )
    kpi_cols[3].metric(
        "Cloud Runtime Package",
        cloud_pkg_label,
        delta="Tanpa PyTorch / CUDA di Cloud",
        delta_color="off",
        border=True,
    )

    if not fp:
        st.info("Menampilkan ringkasan ukuran model standar.")
        return

    teacher_stack = pkg.get("teacher_inference_stack", {}) if isinstance(pkg, dict) else {}
    student_stack = pkg.get("student_edge_stack", {}) if isinstance(pkg, dict) else {}
    footprint_rows: list[dict[str, str]] = [
        {
            "Komponen / Model": str(teacher.get("label", "Teacher v3 (Grounding DINO-tiny)")),
            "Arsitektur / Stack": str(teacher.get("architecture", "Swin-T + BERT + DETR")),
            "Parameter": format_int_id(teacher.get("params_total")),
            "Ukuran Bobot": f"{t_mb:.2f} MB".replace(".", ","),
            "Kompresi": "1,0× (acuan)",
            "Runtime": str(teacher_stack.get("runtime", "PyTorch + CUDA + Transformers")),
        }
    ]
    for s_key in ("student_baseline", "student_distilled", "student_distilled_feature_only", "student_distilled_hybrid"):
        s_info = students.get(s_key, {})
        if not isinstance(s_info, dict) or not s_info:
            continue
        p_comp = safe_float(s_info.get("param_compression_vs_teacher"), param_red)
        d_comp = safe_float(s_info.get("disk_compression_vs_teacher"), disk_red)
        s_size = safe_float(s_info.get("size_mb_decimal"), s_mb)
        footprint_rows.append(
            {
                "Komponen / Model": str(s_info.get("label", MODEL_LABELS.get(s_key, s_key))),
                "Arsitektur / Stack": str(s_info.get("architecture", "YOLO11n")),
                "Parameter": format_int_id(s_info.get("params_total")),
                "Ukuran Bobot": f"{s_size:.2f} MB".replace(".", ","),
                "Kompresi": f"{p_comp:.1f}× param · {d_comp:.1f}× disk".replace(".", ","),
                "Runtime": str(student_stack.get("runtime", "Ultralytics / ONNX Runtime")),
            }
        )
    footprint_rows.append(
        {
            "Komponen / Model": "Cloud Runtime (Streamlit)",
            "Arsitektur / Stack": "Artefak JSON/CSV/JPG precomputed",
            "Parameter": "0 (tanpa bobot DL)",
            "Ukuran Bobot": "—",
            "Kompresi": "Tanpa GPU/CUDA",
            "Runtime": cloud_pkg_label,
        }
    )
    show_table(pd.DataFrame(footprint_rows), hide_index=True, width="stretch")


def render_training_curves_5model(bundle: DashboardBundle) -> None:
    st.subheader("Kurva Pelatihan & Validasi 5 Model (Per Epoch)")
    curves_by_model = _all_training_curves(bundle)
    present_keys = [k for k in MODEL_ORDER if k in curves_by_model and not curves_by_model[k].empty]
    if not present_keys:
        st.info("Kurva pelatihan belum tersedia.")
        return

    combined_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, str]] = []
    for model_key in present_keys:
        df = curves_by_model[model_key]
        short_name = KD_SHORT_LABELS.get(model_key, MODEL_LABELS.get(model_key, model_key))
        map_col = "val_mAP50" if model_key == "teacher_v3" else "metrics/mAP50(B)"
        if "epoch" in df.columns and map_col in df.columns:
            valid = df[["epoch", map_col]].dropna()
            for _, row in valid.iterrows():
                combined_rows.append(
                    {
                        "Epoch": int(row["epoch"]),
                        "Model": short_name,
                        "Val mAP@50": float(row[map_col]),
                    }
                )
            best_idx = valid[map_col].idxmax() if not valid.empty else None
            best_map = float(valid.loc[best_idx, map_col]) if best_idx is not None else None
            best_ep = int(valid.loc[best_idx, "epoch"]) if best_idx is not None else None
            final_map = float(valid.iloc[-1][map_col]) if not valid.empty else None
        else:
            best_map = best_ep = final_map = None

        if model_key == "teacher_v3":
            loss_col = "train_loss"
            final_loss = (
                finite_float_or_none(df[loss_col].dropna().iloc[-1])
                if loss_col in df.columns and not df[loss_col].dropna().empty
                else None
            )
            loss_label = f"{final_loss:.4f} (train_loss)" if final_loss is not None else NOT_AVAILABLE_LABEL
        else:
            box_val = (
                finite_float_or_none(df["train/box_loss"].dropna().iloc[-1])
                if "train/box_loss" in df.columns and not df["train/box_loss"].dropna().empty
                else None
            )
            cls_val = (
                finite_float_or_none(df["train/cls_loss"].dropna().iloc[-1])
                if "train/cls_loss" in df.columns and not df["train/cls_loss"].dropna().empty
                else None
            )
            loss_label = (
                f"box {box_val:.3f} · cls {cls_val:.3f}"
                if box_val is not None and cls_val is not None
                else NOT_AVAILABLE_LABEL
            )

        summary_rows.append(
            {
                "Model": short_name,
                "Total Epoch": str(int(df["epoch"].max())) if "epoch" in df.columns else str(len(df)),
                "Best Val mAP@50": (
                    f"{best_map:.4f} (ep {best_ep})" if best_map is not None and best_ep is not None else NOT_AVAILABLE_LABEL
                ),
                "Final Val mAP@50": format_decimal(final_map, 4),
                "Final Train Loss": loss_label,
            }
        )

    left_col, right_col = st.columns([1.25, 1.0], gap="medium")
    with left_col:
        combined_df = clean_finite_chart_df(pd.DataFrame(combined_rows), ["Epoch", "Val mAP@50"])
        if not combined_df.empty:
            epoch_domain = finite_domain(combined_df, ["Epoch"], zero_floor=False, min_span=1.0, pad_ratio=0.02)
            map_domain = finite_domain(combined_df, ["Val mAP@50"], zero_floor=False, min_span=0.02, pad_ratio=0.08)
            render_vega_chart(
                combined_df,
                {
                    "height": 240,
                    "mark": {"type": "line", "point": True, "strokeWidth": 2.2},
                    "encoding": {
                        "x": {
                            "field": "Epoch",
                            "type": "quantitative",
                            "title": "Epoch",
                            "scale": {"domain": epoch_domain},
                        },
                        "y": {
                            "field": "Val mAP@50",
                            "type": "quantitative",
                            "title": "Validation mAP@50",
                            "scale": {"domain": map_domain},
                        },
                        "color": {
                            "field": "Model",
                            "type": "nominal",
                            "scale": {
                                "domain": list(KD_MODEL_PALETTE.keys()),
                                "range": list(KD_MODEL_PALETTE.values()),
                            },
                        },
                        "tooltip": [
                            {"field": "Model", "type": "nominal"},
                            {"field": "Epoch", "type": "quantitative"},
                            {"field": "Val mAP@50", "type": "quantitative", "format": ".4f"},
                        ],
                    },
                },
                width="stretch",
            )
        else:
            st.info("Data kurva validasi per epoch belum tersedia untuk grafik.")
    with right_col:
        show_table(pd.DataFrame(summary_rows), hide_index=True, width="stretch")

    st.caption(
        "Kurva diambil langsung dari `train_progress.jsonl` (Teacher v3, 20 epoch) dan `results.csv` "
        "(4 model Student YOLO11n, 60 epoch) pada split validasi selama pelatihan; konsisten dengan evaluasi Split Test pada tab Ringkasan."
    )
    for start in range(0, len(present_keys), 2):
        chunk = present_keys[start : start + 2]
        cols = st.columns(2, gap="medium")
        for col, model_key in zip(cols, chunk):
            with col:
                with st.container(border=True):
                    _render_training_curve(model_key, curves_by_model[model_key])

def render_visual_panels_explorer(bundle: DashboardBundle) -> None:
    st.subheader("Perbandingan Visual Inferensi 5 Model vs Ground Truth")
    manifest = bundle.cv_panels_manifest if isinstance(bundle.cv_panels_manifest, dict) else None
    panels = manifest.get("panels") if manifest else None
    if not isinstance(panels, list) or not panels:
        st.info("Panel perbandingan visual Ground Truth belum tersedia.")
        return

    cameras = manifest.get("cameras")
    if not isinstance(cameras, list) or not cameras:
        cameras = sorted({str(p.get("camera_id", "")) for p in panels if p.get("camera_id")})
    if not cameras:
        st.info("Tidak ada daftar kamera pada `panels_manifest.json`.")
        return

    sel_cols = st.columns([1.2, 1.0], gap="medium")
    selected_camera = sel_cols[0].selectbox(
        "Titik CCTV",
        options=cameras,
        index=0,
        format_func=format_camera_label,
        key="rk_panel_camera",
    )
    cam_panels = [p for p in panels if str(p.get("camera_id")) == str(selected_camera)]
    cam_panels.sort(key=lambda p: int(p.get("sample_index", 0)))
    sample_options = [int(p.get("sample_index", idx + 1)) for idx, p in enumerate(cam_panels)]
    if not sample_options:
        st.info("Belum ada sampel citra untuk titik CCTV ini.")
        return

    selected_sample = sel_cols[1].selectbox(
        "Sampel Citra (1–5)",
        options=sample_options,
        index=0,
        format_func=lambda idx: f"Sampel {idx}",
        key="rk_panel_sample",
    )
    panel = next(
        (p for p in cam_panels if int(p.get("sample_index", -1)) == int(selected_sample)),
        cam_panels[0],
    )
    conf_thresh = safe_float(manifest.get("conf_threshold"), 0.25)
    st.caption(
        f"Frame: `{panel.get('frame_stem', NOT_AVAILABLE_LABEL)}` | "
        f"Split: `{panel.get('split', NOT_AVAILABLE_LABEL)}` | "
        f"Resolusi asli: {panel.get('source_width', '?')}×{panel.get('source_height', '?')} | "
        f"Ambang visualisasi: conf ≥ {conf_thresh:.2f}"
    )

    panel_path = resolve_kd_artifact(str(panel.get("panel_relpath", "")))
    if panel_path is not None:
        st.image(
            str(panel_path),
            caption=f"{format_camera_label(str(selected_camera))} — Sampel {selected_sample} (2×3 Grid: GT + 5 Model)",
            width="stretch",
        )
    else:
        st.warning(f"Gambar panel belum ditemukan: `{panel.get('panel_relpath', NOT_AVAILABLE_LABEL)}`.")

    counts = panel.get("counts") if isinstance(panel.get("counts"), dict) else {}
    gt_total = counts.get("ground_truth", {}).get("total") if isinstance(counts.get("ground_truth"), dict) else None
    order_pairs = (
        ("ground_truth", "Ground Truth (HITL)"),
        ("teacher_v3", "Teacher v3"),
        ("student_baseline", "Student Baseline"),
        ("student_distilled", "Response-Only KD"),
        ("student_distilled_feature_only", "Feature-Only KD"),
        ("student_distilled_hybrid", "Hybrid Feature+Response KD"),
    )
    rows: list[dict[str, str]] = []
    for key, label in order_pairs:
        entry = counts.get(key) if isinstance(counts.get(key), dict) else {}
        tot = entry.get("total")
        delta_gt = (
            "0 (acuan)"
            if key == "ground_truth" and tot is not None
            else (format_signed_delta(int(tot) - int(gt_total)) if tot is not None and gt_total is not None else NOT_AVAILABLE_LABEL)
        )
        mean_conf = finite_float_or_none(entry.get("mean_conf"))
        rows.append(
            {
                "Sumber / Model": label,
                "Standar": format_int_id(entry.get("Standar")),
                "TidakStandar": format_int_id(entry.get("TidakStandar")),
                "Total BBox": format_int_id(tot),
                "Selisih vs GT": delta_gt,
                "Mean Conf": f"{mean_conf:.3f}" if mean_conf is not None else NOT_AVAILABLE_LABEL,
            }
        )
    show_table(pd.DataFrame(rows), hide_index=True, width="stretch")


def render_reflection_and_cv_proof(bundle: DashboardBundle) -> None:
    st.subheader("Bukti CV: Audit Refleksi Cahaya, Pembagian ROI & Deduplikasi")
    proof = bundle.reflection_cv_proof if isinstance(bundle.reflection_cv_proof, dict) else None
    if not proof:
        st.info("Data audit refleksi cahaya belum tersedia.")
        return

    models_5 = proof.get("shared_split_5model_comparison") or []
    prog_3 = proof.get("teacher_v1_to_v3_progression") or []

    min_trigger_label = NOT_AVAILABLE_LABEL
    if models_5:
        best_refl = min(
            models_5,
            key=lambda m: safe_float((m.get("reflection_audit") or {}).get("reflection_trigger_rate"), 1.0),
        )
        min_rate = safe_float((best_refl.get("reflection_audit") or {}).get("reflection_trigger_rate"), 0.0) * 100.0
        min_trigger_label = f"{best_refl.get('model', '')}: {min_rate:.2f}%".replace(".", ",")

    kpi_cols = st.columns(4, gap="medium")
    kpi_cols[0].metric("Frame Uji Bersama", format_int_id(proof.get("test_frames")), delta="Bappenda 2 & PDAM 2", delta_color="off", border=True)
    kpi_cols[1].metric("GT Kotak Refleksi", format_int_id(proof.get("reflection_gt_boxes")), delta="Pantulan cahaya di jalan basah", delta_color="off", border=True)
    kpi_cols[2].metric("Trigger Refleksi Terendah", min_trigger_label, delta="Dari 829 kotak refleksi GT", delta_color="off", border=True)
    if len(prog_3) >= 2:
        v1_map = safe_float(prog_3[0].get("mAP50"), 0.0)
        v3_map = safe_float(prog_3[-1].get("mAP50"), 0.0)
        kpi_cols[3].metric(
            "Progresi Teacher v1 → v3",
            f"{v1_map:.4f} → {v3_map:.4f}".replace(".", ","),
            delta=f"+{v3_map - v1_map:.4f} mAP@50 via HITL".replace(".", ","),
            delta_color="off",
            border=True,
        )

    if models_5:
        st.markdown("**1. Audit Refleksi Cahaya & False Positive — 5 Model (Split Test)**")
        refl_chart_rows: list[dict[str, Any]] = []
        refl_table_rows: list[dict[str, str]] = []
        for item in models_5:
            ra = item.get("reflection_audit") or {}
            trig_pct = safe_float(ra.get("reflection_trigger_rate"), 0.0) * 100.0
            fp_share_pct = safe_float(ra.get("reflection_share_of_fp"), 0.0) * 100.0
            model_name = str(item.get("model", ""))
            refl_chart_rows.append({"Model": model_name, "Metrik": "Trigger Rate Refleksi (%)", "Persen": round(trig_pct, 2)})
            refl_chart_rows.append({"Model": model_name, "Metrik": "Porsi FP dari Refleksi (%)", "Persen": round(fp_share_pct, 2)})
            refl_table_rows.append(
                {
                    "Model": model_name,
                    "mAP@50": format_decimal(item.get("mAP50"), 4),
                    "Total Prediksi": format_int_id(ra.get("total_predictions")),
                    "Total FP": format_int_id(ra.get("total_fp")),
                    "FP di Refleksi": format_int_id(ra.get("fp_on_reflection")),
                    "Porsi FP Refleksi": f"{fp_share_pct:.2f}%",
                    "Trigger Rate Refleksi": f"{trig_pct:.2f}%",
                    "FPS": format_fps(item.get("fps")),
                }
            )
        c_left, c_right = st.columns([1.0, 1.35], gap="medium")
        with c_left:
            refl_df = clean_finite_chart_df(pd.DataFrame(refl_chart_rows), ["Persen"])
            if not refl_df.empty:
                render_vega_chart(
                    refl_df,
                    {
                        "height": 230,
                        "mark": {"type": "bar", "cornerRadiusEnd": 0},
                        "encoding": {
                            "y": {"field": "Model", "type": "nominal", "sort": list(KD_MODEL_PALETTE.keys()), "title": None},
                            "yOffset": {"field": "Metrik"},
                            "x": {
                                "field": "Persen",
                                "type": "quantitative",
                                "title": "Persentase (%)",
                                "scale": {"domain": finite_domain(refl_df, ["Persen"], zero_floor=True, min_upper=10.0)},
                            },
                            "color": {
                                "field": "Metrik",
                                "type": "nominal",
                                "scale": {"range": ["#2B5945", "#9A7426"]},
                            },
                            "tooltip": [
                                {"field": "Model", "type": "nominal"},
                                {"field": "Metrik", "type": "nominal"},
                                {"field": "Persen", "type": "quantitative", "format": ".2f"},
                            ],
                        },
                    },
                    width="stretch",
                )
            else:
                st.info("Data audit refleksi belum tersedia untuk grafik.")
        with c_right:
            show_table(pd.DataFrame(refl_table_rows), hide_index=True, width="stretch")

    if prog_3:
        st.divider()
        st.markdown("**2. Progresi Teacher Grounding DINO (`v1 → v2 → v3`) via Human-in-the-Loop**")
        prog_chart_rows: list[dict[str, Any]] = []
        prog_table_rows: list[dict[str, str]] = []
        for item in prog_3:
            ra = item.get("reflection_audit") or {}
            model_name = str(item.get("model", ""))
            prog_chart_rows.append({"Tahap": model_name, "Metrik": "mAP@50", "Nilai": round(safe_float(item.get("mAP50"), 0.0), 4)})
            prog_chart_rows.append({"Tahap": model_name, "Metrik": "F1 Macro", "Nilai": round(safe_float(item.get("f1_macro"), 0.0), 4)})
            prog_table_rows.append(
                {
                    "Tahap Teacher": model_name,
                    "mAP@50": format_decimal(item.get("mAP50"), 4),
                    "Standar AP@50": format_decimal(item.get("Standar_ap50"), 4),
                    "TidakStandar AP@50": format_decimal(item.get("TidakStandar_ap50"), 4),
                    "F1 Macro": format_decimal(item.get("f1_macro"), 4),
                    "Total Class FP": format_int_id(item.get("total_class_fp")),
                    "FP Refleksi": format_int_id(ra.get("fp_on_reflection")),
                }
            )
        p_left, p_right = st.columns([0.95, 1.35], gap="medium")
        with p_left:
            prog_df = clean_finite_chart_df(pd.DataFrame(prog_chart_rows), ["Nilai"])
            if not prog_df.empty:
                render_vega_chart(
                    prog_df,
                    {
                        "height": 200,
                        "mark": {"type": "bar", "cornerRadiusEnd": 0},
                        "encoding": {
                            "x": {"field": "Tahap", "type": "nominal", "sort": None, "title": None},
                            "xOffset": {"field": "Metrik"},
                            "y": {
                                "field": "Nilai",
                                "type": "quantitative",
                                "scale": {"domain": finite_domain(prog_df, ["Nilai"], zero_floor=True, min_upper=0.7)},
                            },
                            "color": {"field": "Metrik", "type": "nominal", "scale": {"range": ["#1E2124", "#2B5945"]}},
                            "tooltip": [
                                {"field": "Tahap", "type": "nominal"},
                                {"field": "Metrik", "type": "nominal"},
                                {"field": "Nilai", "type": "quantitative", "format": ".4f"},
                            ],
                        },
                    },
                    width="stretch",
                )
            else:
                st.info("Data progresi Teacher belum tersedia untuk grafik.")
        with p_right:
            show_table(pd.DataFrame(prog_table_rows), hide_index=True, width="stretch")

    st.divider()
    st.markdown("**3. Bukti Pembagian ROI 5 Kamera & Deduplikasi Frame (`dHash + SSIM`)**")
    figs = proof.get("figures") or {}
    fig_cols = st.columns(2, gap="medium")
    fig_specs = (
        (fig_cols[0], figs.get("roi_split", {}).get("relpath", "cv_evidence/fig02_kamera_roi_split_v20.png"), "Pembagian Region of Interest (ROI) & Split 5 Titik CCTV"),
        (fig_cols[1], figs.get("dhash_ssim_dedup", {}).get("relpath", "cv_evidence/fig_dhash_ssim_mechanism.png"), "Mekanisme Deduplikasi Temporal dHash + SSIM pada Frame ATCS"),
    )
    for col, relpath, caption in fig_specs:
        with col:
            img_path = resolve_kd_artifact(str(relpath))
            if img_path is not None:
                st.image(str(img_path), caption=caption, width="stretch")
            else:
                st.info(f"Gambar bukti CV belum ditemukan: `{relpath}`.")


def render_kd_ablation_5model(bundle: DashboardBundle) -> None:
    st.subheader("Perbandingan 5 Model Ablasi KD pada Data Uji (Split Test)")
    df = bundle.kd_ablation_5model
    if df is None or df.empty:
        st.info(
            "Tabel perbandingan 5 model ablasi KD pada Split Test belum ditemukan di `artifacts/revisi_kp/ablation/`."
        )
        return

    chart_df = clean_finite_chart_df(df, ["mAP50"])
    if not chart_df.empty:
        chart_df["mAP50_label"] = chart_df["mAP50"].map(lambda v: f"{float(v):.4f}")

    table_rows: list[dict[str, str]] = []
    for _, row in df.iterrows():
        table_rows.append(
            {
                "Model": str(row["model"]),
                "mAP@50": format_decimal(row.get("mAP50"), 4),
                "mAP@50-95": format_decimal(row.get("mAP50_95"), 4),
                "Precision": format_decimal(row.get("precision"), 4),
                "Recall": format_decimal(row.get("recall"), 4),
                "F1": format_decimal(row.get("f1"), 4),
                "FPS": format_fps(row.get("fps")),
            }
        )

    left_col, right_col = st.columns([1.05, 1.35], gap="medium")
    with left_col:
        if not chart_df.empty:
            model_order = [str(m) for m in df["model"].tolist()]
            max_map50 = max(0.50, float(chart_df["mAP50"].max()) * 1.15)
            render_vega_chart(
                chart_df,
                {
                    "height": 240,
                    "encoding": {
                        "y": {
                            "field": "model",
                            "type": "nominal",
                            "sort": model_order,
                            "title": None,
                            "axis": {"labelLimit": 220},
                        }
                    },
                    "layer": [
                        {
                            "mark": {"type": "bar", "cornerRadiusEnd": 0},
                            "encoding": {
                                "x": {
                                    "field": "mAP50",
                                    "type": "quantitative",
                                    "title": "mAP@50 (Split Test)",
                                    "scale": {"domain": [0, round(max_map50, 2)]},
                                },
                                "color": {
                                    "field": "model",
                                    "type": "nominal",
                                    "legend": None,
                                    "scale": {
                                        "domain": [
                                            "Student Baseline",
                                            "Response-Only KD",
                                            "Feature-Only KD",
                                            "Hybrid Feature+Response KD",
                                            "Teacher v3",
                                        ],
                                        "range": [
                                            "#8C9298",
                                            "#5A7285",
                                            "#9A7426",
                                            "#2B5945",
                                            "#1E2124",
                                        ],
                                    },
                                },
                                "tooltip": [
                                    {"field": "model", "type": "nominal", "title": "Model"},
                                    {"field": "mAP50", "type": "quantitative", "title": "mAP@50", "format": ".4f"},
                                    {"field": "mAP50_95", "type": "quantitative", "title": "mAP@50-95", "format": ".4f"},
                                    {"field": "precision", "type": "quantitative", "title": "Precision", "format": ".4f"},
                                    {"field": "recall", "type": "quantitative", "title": "Recall", "format": ".4f"},
                                    {"field": "f1", "type": "quantitative", "title": "F1", "format": ".4f"},
                                    {"field": "fps", "type": "quantitative", "title": "FPS", "format": ".2f"},
                                ],
                            },
                        },
                        {
                            "mark": {
                                "type": "text",
                                "align": "left",
                                "baseline": "middle",
                                "dx": 6,
                                "fontSize": 11,
                                "fontWeight": "bold",
                            },
                            "encoding": {
                                "x": {"field": "mAP50", "type": "quantitative"},
                                "text": {"field": "mAP50_label", "type": "nominal"},
                            },
                        },
                    ],
                },
                width="stretch",
            )
        else:
            st.info("Nilai mAP@50 belum tersedia untuk grafik.")
    with right_col:
        show_table(pd.DataFrame(table_rows), hide_index=True, width="stretch")

    st.caption(
        "Evaluasi pada Split Test bersama (254 frame dari Bappenda 2 & PDAM 2). "
        "Kolom `mAP@50-95` untuk Teacher v3 bernilai `n/a` karena evaluator Grounding DINO menggunakan protokol IoU 0.50."
    )


def render_quality_section(bundle: DashboardBundle) -> None:
    with st.expander("Cara angka ini dihasilkan"):
        quality_rows: list[dict[str, Any]] = []
        threshold_rows: list[dict[str, Any]] = []
        for model_key in MODEL_ORDER:
            snap = bundle.models.get(model_key)
            summary = snap.summary if (snap is not None and snap.state == STATE_READY and snap.summary) else None
            quality_rows.append(
                {
                    "Model": MODEL_LABELS[model_key],
                    "frames_processed": format_count(summary.get("frames_processed") if summary else None),
                    "raw_detections": format_count(summary.get("raw_detections") if summary else None),
                    "tracks_total": format_count(summary.get("tracks_total") if summary else None),
                    "line_crossings_counted": format_count(
                        summary.get("line_crossings_counted") if summary else None
                    ),
                }
            )
            thresholds = summary.get("selected_thresholds") if summary else None
            if isinstance(thresholds, dict) and thresholds:
                for class_name, thresh_val in thresholds.items():
                    threshold_rows.append(
                        {
                            "Model": MODEL_LABELS[model_key],
                            "Kelas": class_name,
                            "Ambang": f"{float(thresh_val):.2f}",
                        }
                    )
            else:
                threshold_rows.append(
                    {
                        "Model": MODEL_LABELS[model_key],
                        "Kelas": NOT_AVAILABLE_LABEL,
                        "Ambang": NOT_AVAILABLE_LABEL,
                    }
                )

        show_table(pd.DataFrame(quality_rows), hide_index=True, width="stretch")
        st.caption("Ambang confidence terpilih (`selected_thresholds`):")
        show_table(pd.DataFrame(threshold_rows), hide_index=True, width="stretch")
