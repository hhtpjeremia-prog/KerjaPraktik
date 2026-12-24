"""/0.5 (tab Statistika & Prioritas Survei): uji inferensial, kuantifikasi lintas sumber, & rekomendasi."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import pandas as pd
import streamlit as st

from config import KD_SHORT_LABELS
from services.formatters import (
    finite_float_or_none,
    format_decimal,
    format_int_id,
    format_p_value,
    safe_float,
    short_camera_label,
)
from services.kd_data import (
    MODEL_ORDER,
    NOT_AVAILABLE_LABEL,
    DashboardBundle,
    format_camera_label,
    format_fps,
)
from services.video_urls import resolve_kd_artifact
from ui.charts import clean_finite_chart_df, finite_domain, render_vega_chart
from ui.theme import show_table

QUANT_COMMAND = "python scripts/run_quantitative_stats.py"
QUANT_POOLED_OPTION = "Semua Kamera (Pooled)"

def _select_quant_camera(
    per_camera: dict[str, Any], *, key: str, label: str
) -> tuple[str | None, str]:
    cam_by_label = {short_camera_label(cid): cid for cid in per_camera}
    options = [QUANT_POOLED_OPTION, *cam_by_label.keys()]
    selected = st.selectbox(label, options=options, index=0, key=key)
    return cam_by_label.get(selected), selected


def _render_mann_whitney_block(
    *,
    tracks_df: pd.DataFrame | None,
    camera_id: str | None,
    metric_col: str,
    axis_title: str,
    mw_stats: dict[str, Any] | None,
    digits: int = 2,
) -> None:
    if not isinstance(mw_stats, dict) or not mw_stats:
        st.info("Statistik Mann-Whitney U belum tersedia.")
        return

    ts_stats = mw_stats.get("TidakStandar") or {}
    std_stats = mw_stats.get("Standar") or {}
    u_stat = safe_float(mw_stats.get("u_statistic"), float("nan"))
    r_rb = safe_float(mw_stats.get("rank_biserial_r"), float("nan"))
    p_text = format_p_value(mw_stats.get("p_value"))

    m_cols = st.columns(4, gap="medium")
    m_cols[0].metric(
        "Mann-Whitney U",
        f"{u_stat:,.1f}".replace(",", "_").replace(".", ",").replace("_", ".") if math.isfinite(u_stat) else NOT_AVAILABLE_LABEL,
        border=True,
    )
    m_cols[1].metric("p-value", p_text, border=True)
    m_cols[2].metric(
        "Rank-Biserial r (r_rb)",
        format_decimal(r_rb, 4),
        border=True,
    )
    m_cols[3].metric(
        "Median (TS vs Standar)",
        f"{format_decimal(ts_stats.get('median'), digits)} vs {format_decimal(std_stats.get('median'), digits)}",
        border=True,
    )

    group_rows = []
    for class_name, stats_dict in (("TidakStandar", ts_stats), ("Standar", std_stats)):
        q25 = format_decimal(stats_dict.get("q25"), digits)
        q75 = format_decimal(stats_dict.get("q75"), digits)
        mean_txt = format_decimal(stats_dict.get("mean"), digits)
        std_txt = format_decimal(stats_dict.get("std"), digits)
        group_rows.append(
            {
                "Kelas": class_name,
                "n": format_int_id(stats_dict.get("n")),
                "Median": format_decimal(stats_dict.get("median"), digits),
                "IQR": format_decimal(stats_dict.get("iqr"), digits),
                "Q25–Q75": f"{q25}–{q75}",
                "Mean ± SD": f"{mean_txt} ± {std_txt}",
            }
        )

    left_col, right_col = st.columns([1.25, 1.0], gap="medium")
    with left_col:
        if (
            tracks_df is not None
            and not tracks_df.empty
            and metric_col in tracks_df.columns
            and "class_name" in tracks_df.columns
        ):
            filtered = tracks_df
            if camera_id is not None and "camera_id" in filtered.columns:
                filtered = filtered[filtered["camera_id"] == camera_id]
            plot_df = filtered[["class_name", metric_col]].copy()
            plot_df = plot_df[plot_df["class_name"].isin(["TidakStandar", "Standar"])]
            plot_df = plot_df.rename(columns={"class_name": "Kelas", metric_col: "Nilai"})
            plot_df = clean_finite_chart_df(plot_df, ["Nilai"])
            if not plot_df.empty:
                x_domain = finite_domain(plot_df, ["Nilai"], zero_floor=False, min_span=0.01, pad_ratio=0.06)
                render_vega_chart(
                    plot_df,
                    {
                        "height": 210,
                        "mark": {"type": "boxplot", "extent": 1.5, "size": 34},
                        "encoding": {
                            "y": {
                                "field": "Kelas",
                                "type": "nominal",
                                "title": None,
                                "sort": ["TidakStandar", "Standar"],
                            },
                            "x": {
                                "field": "Nilai",
                                "type": "quantitative",
                                "title": axis_title,
                                "scale": {"domain": x_domain},
                            },
                            "color": {
                                "field": "Kelas",
                                "type": "nominal",
                                "legend": None,
                                "scale": {
                                    "domain": ["TidakStandar", "Standar"],
                                    "range": ["#d95f02", "#2b8cbe"],
                                },
                            },
                        },
                    },
                    width="stretch",
                )
            else:
                st.info("Tidak ada track valid untuk filter kamera ini.")
        else:
            st.info("Detail distribusi per track (`tracks_summary.csv`) belum tersedia.")
    with right_col:
        show_table(pd.DataFrame(group_rows), hide_index=True, width="stretch")


def render_quantitative_survey_tab(bundle: DashboardBundle) -> None:
    """Render Tab 4 Analisis Kuantitatif & Survei dengan switcher 1-layar fokus."""
    quant_view = st.radio(
        "Tampilan Analisis Kuantitatif",
        options=[
            "Kuantifikasi Lintas Sumber",
            "Uji Statistika & Prioritas Survei",
        ],
        horizontal=True,
        label_visibility="collapsed",
        key="rk_quant_view",
    )
    if quant_view == "Kuantifikasi Lintas Sumber":
        render_quantification_all_sources(bundle)
    else:
        render_quantitative_stats_blocks(bundle)


def render_quantification_all_sources(bundle: DashboardBundle) -> None:
    st.subheader("Kuantifikasi Lintas Sumber: Ground Truth, One-Shot (5 Classes), Teacher v3 & 4 Student")
    q = bundle.quantification_all_sources if isinstance(bundle.quantification_all_sources, dict) else None
    if not q:
        st.info("Data kuantifikasi lintas sumber belum tersedia.")
        return

    gt = q.get("ground_truth_dataset") or {}
    nb06 = q.get("one_shot_pseudo_labeling_nb06") or {}
    nb09_models = (q.get("kd_bytetrack_models_nb09") or {}).get("models") or {}

    gt_std = int(gt.get("total_Standar", 0))
    gt_ts = int(gt.get("total_TidakStandar", 0))
    gt_tot = int(gt.get("total_boxes", gt_std + gt_ts))
    nb06_cc = nb06.get("class_counts") or {}
    nb06_std = int(nb06_cc.get("MobilStandar", 0)) + int(nb06_cc.get("MotorStandar", 0))
    nb06_ts = int(nb06_cc.get("MobilTidakStandar", 0)) + int(nb06_cc.get("MotorTidakStandar", 0))
    nb06_refl = int(nb06_cc.get("PantulanCahaya", 0))
    nb06_tot = nb06_std + nb06_ts + nb06_refl

    t_info = nb09_models.get("teacher_v3") or {}
    h_info = nb09_models.get("student_distilled_hybrid") or {}

    kpi_cols = st.columns(4, gap="medium")
    kpi_cols[0].metric(
        "Ground Truth (HITL)",
        f"{format_int_id(gt_tot)} bbox",
        delta=f"{format_int_id(gt.get('total_frames'))} frame · {format_int_id(gt_ts)} TS",
        delta_color="off",
        border=True,
    )
    kpi_cols[1].metric(
        "One-Shot Pseudo-Labeling (5 Classes)",
        f"{format_int_id(nb06.get('line_crossings_counted'))} crossing",
        delta=f"{format_int_id(nb06_refl)} PantulanCahaya (test)",
        delta_color="off",
        border=True,
    )
    kpi_cols[2].metric(
        "Teacher v3 (nb09)",
        f"{format_int_id(t_info.get('line_crossings_counted_test'))} crossing (test)",
        delta=f"{format_int_id(t_info.get('line_crossings_all_videos'))} semua kamera · {format_fps(t_info.get('inference_fps'))} FPS",
        delta_color="off",
        border=True,
    )
    kpi_cols[3].metric(
        "Hybrid KD Student (nb09)",
        f"{format_int_id(h_info.get('line_crossings_counted_test'))} crossing (test)",
        delta=f"{format_int_id(h_info.get('line_crossings_all_videos'))} semua kamera · {format_fps(h_info.get('inference_fps'))} FPS",
        delta_color="off",
        border=True,
    )

    source_rows: list[dict[str, Any]] = [
        {
            "Sumber": "Ground Truth (1.790 frame)",
            "Frames": int(gt.get("total_frames", 0)),
            "Standar": gt_std,
            "TidakStandar": gt_ts,
            "PantulanCahaya": 0,
            "Total": gt_tot,
            "Tracks": None,
            "CrossingTest": None,
            "CrossingAll": None,
            "FPS": None,
        },
        {
            "Sumber": "One-Shot Pseudo-Labeling (5 Classes)",
            "Frames": int(nb06.get("frames_processed", 0)),
            "Standar": nb06_std,
            "TidakStandar": nb06_ts,
            "PantulanCahaya": nb06_refl,
            "Total": nb06_tot,
            "Tracks": int(nb06.get("tracks_total", 0)),
            "CrossingTest": int(nb06.get("line_crossings_counted", 0)),
            "CrossingAll": None,
            "FPS": None,
        },
    ]
    for m_key in MODEL_ORDER:
        m_data = nb09_models.get(m_key) or {}
        cc = m_data.get("class_counts") or {}
        s_cnt = int(cc.get("Standar", 0))
        ts_cnt = int(cc.get("TidakStandar", 0))
        source_rows.append(
            {
                "Sumber": KD_SHORT_LABELS.get(m_key, m_key),
                "Frames": int(m_data.get("frames_processed", 0)),
                "Standar": s_cnt,
                "TidakStandar": ts_cnt,
                "PantulanCahaya": 0,
                "Total": s_cnt + ts_cnt,
                "Tracks": int(m_data.get("tracks_total", 0)),
                "CrossingTest": int(m_data.get("line_crossings_counted_test", 0)),
                "CrossingAll": int(m_data.get("line_crossings_all_videos", 0)),
                "FPS": finite_float_or_none(m_data.get("inference_fps")),
            }
        )

    crossing_chart_rows = [
        {"Sumber": r["Sumber"], "Crossing Test": r["CrossingTest"]}
        for r in source_rows
        if r["CrossingTest"] is not None
    ]
    share_chart_rows: list[dict[str, Any]] = []
    for r in source_rows:
        tot = max(1, int(r["Total"]))
        for cls_name in ("Standar", "TidakStandar", "PantulanCahaya"):
            share_chart_rows.append(
                {
                    "Sumber": r["Sumber"],
                    "Kelas": cls_name,
                    "Proporsi (%)": round(100.0 * int(r[cls_name]) / tot, 2),
                }
            )

    c_left, c_right = st.columns(2, gap="medium")
    with c_left:
        st.markdown("**Crossing TidakStandar (Split Test)**")
        crossing_df = clean_finite_chart_df(pd.DataFrame(crossing_chart_rows), ["Crossing Test"])
        if not crossing_df.empty:
            render_vega_chart(
                crossing_df,
                {
                    "height": 230,
                    "mark": {"type": "bar", "cornerRadiusEnd": 0, "color": "#2B5945"},
                    "encoding": {
                        "y": {"field": "Sumber", "type": "nominal", "sort": "-x", "title": None},
                        "x": {
                            "field": "Crossing Test",
                            "type": "quantitative",
                            "title": "Jumlah Crossing (Split Test)",
                            "scale": {
                                "domain": finite_domain(
                                    crossing_df,
                                    ["Crossing Test"],
                                    zero_floor=True,
                                    min_upper=10.0,
                                )
                            },
                        },
                        "tooltip": [
                            {"field": "Sumber", "type": "nominal"},
                            {"field": "Crossing Test", "type": "quantitative"},
                        ],
                    },
                },
                width="stretch",
            )
        else:
            st.info("Data crossing Split Test belum tersedia untuk grafik.")
    with c_right:
        st.markdown("**Komposisi Proporsi Kelas (%) Lintas 7 Sumber**")
        share_df = clean_finite_chart_df(pd.DataFrame(share_chart_rows), ["Proporsi (%)"])
        if not share_df.empty:
            render_vega_chart(
                share_df,
                {
                    "height": 230,
                    "mark": {"type": "bar"},
                    "encoding": {
                        "y": {
                            "field": "Sumber",
                            "type": "nominal",
                            "sort": [r["Sumber"] for r in source_rows],
                            "title": None,
                        },
                        "x": {"field": "Proporsi (%)", "type": "quantitative", "stack": "normalize", "title": "Proporsi Deteksi/BBox"},
                        "color": {
                            "field": "Kelas",
                            "type": "nominal",
                            "scale": {
                                "domain": ["Standar", "TidakStandar", "PantulanCahaya"],
                                "range": ["#2B5945", "#9A7426", "#8C9298"],
                            },
                        },
                        "tooltip": [
                            {"field": "Sumber", "type": "nominal"},
                            {"field": "Kelas", "type": "nominal"},
                            {"field": "Proporsi (%)", "type": "quantitative", "format": ".2f"},
                        ],
                    },
                },
                width="stretch",
            )
        else:
            st.info("Data proporsi kelas belum tersedia untuk grafik.")

    formatted_table = [
        {
            "Sumber / Model": r["Sumber"],
            "Frame": format_int_id(r["Frames"]),
            "Standar": format_int_id(r["Standar"]),
            "TidakStandar": format_int_id(r["TidakStandar"]),
            "PantulanCahaya": format_int_id(r["PantulanCahaya"]),
            "Total BBox/Deteksi": format_int_id(r["Total"]),
            "Track": format_int_id(r["Tracks"]) if r["Tracks"] is not None else "—",
            "Crossing Test": format_int_id(r["CrossingTest"]) if r["CrossingTest"] is not None else "—",
            "Crossing Semua": format_int_id(r["CrossingAll"]) if r["CrossingAll"] is not None else "—",
            "FPS": format_fps(r["FPS"]) if r["FPS"] is not None else "—",
        }
        for r in source_rows
    ]
    show_table(pd.DataFrame(formatted_table), hide_index=True, width="stretch")

    gt_cams = gt.get("per_camera") or []
    if gt_cams:
        with st.expander("Rincian Dataset Ground Truth HITL (1.790 Frame · 16.894 BBox per Kamera)"):
            gt_cam_rows = [
                {
                    "Titik CCTV": short_camera_label(str(c.get("camera_id", ""))),
                    "Split": str(c.get("split", "")),
                    "Frame": format_int_id(c.get("frames")),
                    "Standar": format_int_id(c.get("Standar")),
                    "TidakStandar": format_int_id(c.get("TidakStandar")),
                    "Total BBox": format_int_id(c.get("total_boxes")),
                }
                for c in gt_cams
            ]
            show_table(pd.DataFrame(gt_cam_rows), hide_index=True, width="stretch")


def render_quantitative_stats_blocks(bundle: DashboardBundle) -> None:
    stats = bundle.quantitative_stats
    if stats is None:
        st.info(
            "Artefak statistik kuantitatif 2-kelas (`artifacts/revisi_kp/nb10_quantitative_stats/summary_stats.json`) "
            "belum tersedia. Jalankan perintah berikut terlebih dahulu:\n\n"
            f"`{QUANT_COMMAND}`"
        )
        return

    meta = stats.get("metadata") or {}
    overall = stats.get("overall") or {}
    chi_sq = stats.get("chi_square_across_cameras") or {}
    per_camera = stats.get("per_camera") or {}
    ranking = stats.get("survey_priority_ranking") or []
    tracks_df = bundle.quantitative_tracks

    st.subheader("Analisis Kuantitatif & Prioritas Survei (ByteTrack 2-Kelas)")
    st.caption(
        f"{format_int_id(meta.get('n_videos'))} video ATCS (2 Okt 2026) | "
        f"{format_int_id(meta.get('total_tracks_valid'))} track valid "
        f"(dari {format_int_id(meta.get('total_tracks_raw'))} raw) | "
        f"Total durasi {format_decimal(meta.get('total_duration_minutes'), 2)} menit | "
        "Model: Student Distilled (YOLO11n)"
    )

    # Blok 1 — Ringkasan Track & Uji Chi-Square 5 Kamera
    tracks_total_val = overall.get("tracks_total")
    tracks_total_str = (
        f"{tracks_total_val:,}".replace(",", "_").replace(".", ",").replace("_", ".")
        if isinstance(tracks_total_val, (int, float))
        else str(tracks_total_val or "5.109")
    )
    st.markdown(f"**1. Ringkasan {tracks_total_str} Track & Uji Chi-Square 5 Kamera**")
    wilson_overall = overall.get("tidak_standar_wilson_ci95", {})
    share_pct = safe_float(overall.get("tidak_standar_share"), float("nan")) * 100.0
    ci_low_pct = safe_float(wilson_overall.get("ci_low"), float("nan")) * 100.0
    ci_high_pct = safe_float(wilson_overall.get("ci_high"), float("nan")) * 100.0
    top_rank = ranking[0] if ranking else {}
    top_cam_label = short_camera_label(str(top_rank.get("camera_id", "")))

    kpi_cols = st.columns(4, gap="medium")
    kpi_cols[0].metric(
        "Total Track Valid",
        format_int_id(overall.get("tracks_total")),
        delta=f"TS: {format_int_id(overall.get('TidakStandar'))} | Standar: {format_int_id(overall.get('Standar'))}",
        delta_color="off",
        border=True,
    )
    kpi_cols[1].metric(
        "Proporsi TidakStandar (95% Wilson CI)",
        f"{share_pct:.2f}%" if math.isfinite(share_pct) else NOT_AVAILABLE_LABEL,
        delta=(
            f"CI 95%: {ci_low_pct:.2f}%–{ci_high_pct:.2f}%"
            if math.isfinite(ci_low_pct) and math.isfinite(ci_high_pct)
            else None
        ),
        delta_color="off",
        border=True,
    )
    kpi_cols[2].metric(
        "Uji Chi-Square (5 Kamera)",
        f"χ² = {format_decimal(chi_sq.get('chi2'), 2)}",
        delta=f"df={chi_sq.get('dof', 4)}, p={format_p_value(chi_sq.get('p_value'))}, V={format_decimal(chi_sq.get('cramers_v'), 4)}",
        delta_color="off",
        border=True,
    )
    kpi_cols[3].metric(
        "Prioritas Survei #1",
        f"#{top_rank.get('priority_rank', 1)} {top_cam_label}" if top_rank else NOT_AVAILABLE_LABEL,
        delta=(
            f"Skor komposit {format_decimal(top_rank.get('composite_priority_score'), 4)}"
            if top_rank
            else None
        ),
        delta_color="off",
        border=True,
    )

    cam_chart_rows = []
    cam_table_rows = []
    for cam_id, cam_data in per_camera.items():
        cam_label = short_camera_label(cam_id)
        ci = cam_data.get("tidak_standar_wilson_ci95", {})
        c_share = safe_float(cam_data.get("tidak_standar_share"), 0.0) * 100.0
        c_low = safe_float(ci.get("ci_low"), c_share / 100.0) * 100.0
        c_high = safe_float(ci.get("ci_high"), c_share / 100.0) * 100.0
        rate_ts = safe_float(cam_data.get("arrival_rate_per_min", {}).get("TidakStandar"), float("nan"))
        cam_chart_rows.append(
            {
                "Kamera": cam_label,
                "Share (%)": round(c_share, 2),
                "CI Low (%)": round(c_low, 2),
                "CI High (%)": round(c_high, 2),
            }
        )
        cam_table_rows.append(
            {
                "Kamera": cam_label,
                "Split": str(cam_data.get("split", NOT_AVAILABLE_LABEL)),
                "Standar": format_int_id(cam_data.get("Standar")),
                "TidakStandar": format_int_id(cam_data.get("TidakStandar")),
                "Total": format_int_id(cam_data.get("tracks_valid")),
                "Share (%)": f"{c_share:.2f}%",
                "95% Wilson CI": f"{c_low:.2f}%–{c_high:.2f}%",
                "Rate TS/mnt": format_decimal(rate_ts, 2),
            }
        )

    cam_df = clean_finite_chart_df(pd.DataFrame(cam_chart_rows), ["Share (%)", "CI Low (%)", "CI High (%)"])
    if not cam_df.empty:
        x_domain = finite_domain(
            cam_df,
            ["Share (%)", "CI Low (%)", "CI High (%)"],
            zero_floor=True,
            min_upper=10.0,
        )
        b1_left, b1_right = st.columns([1.0, 1.35], gap="medium")
        with b1_left:
            render_vega_chart(
                cam_df,
                {
                    "height": 240,
                    "encoding": {
                        "y": {"field": "Kamera", "type": "nominal", "sort": "-x", "title": None},
                    },
                    "layer": [
                        {
                            "mark": {"type": "bar", "cornerRadiusEnd": 0, "opacity": 0.85, "color": "#d95f02"},
                            "encoding": {
                                "x": {
                                    "field": "Share (%)",
                                    "type": "quantitative",
                                    "title": "Proporsi TidakStandar (%) + 95% Wilson CI",
                                    "scale": {"domain": x_domain},
                                },
                                "tooltip": [
                                    {"field": "Kamera", "type": "nominal"},
                                    {"field": "Share (%)", "type": "quantitative", "format": ".2f"},
                                    {"field": "CI Low (%)", "type": "quantitative", "format": ".2f"},
                                    {"field": "CI High (%)", "type": "quantitative", "format": ".2f"},
                                ],
                            },
                        },
                        {
                            "mark": {"type": "rule", "strokeWidth": 2.5, "color": "#111827"},
                            "encoding": {
                                "x": {
                                    "field": "CI Low (%)",
                                    "type": "quantitative",
                                    "scale": {"domain": x_domain},
                                },
                                "x2": {"field": "CI High (%)"},
                            },
                        },
                    ],
                },
                width="stretch",
            )
        with b1_right:
            show_table(pd.DataFrame(cam_table_rows), hide_index=True, width="stretch")
    elif cam_table_rows:
        st.info("Data proporsi per kamera belum memiliki nilai numerik valid untuk grafik.")
        show_table(pd.DataFrame(cam_table_rows), hide_index=True, width="stretch")
    st.caption(
        f"Uji homogenitas proporsi 5 kamera: χ² = {format_decimal(chi_sq.get('chi2'), 4)}, "
        f"df = {chi_sq.get('dof', 4)}, p = {format_p_value(chi_sq.get('p_value'))}, "
        f"Cramér's V = {format_decimal(chi_sq.get('cramers_v'), 4)} "
        f"(min expected freq = {format_decimal(chi_sq.get('min_expected_freq'), 2)})."
    )

    st.divider()

    # Blok 2 — Kepadatan Paparan (Exposure Density) & Uji Mann-Whitney U
    st.markdown("**2. Kepadatan Paparan (*Exposure Density*) & Uji Mann-Whitney U**")
    exp_cam_id, _ = _select_quant_camera(
        per_camera,
        key="quant_exposure_camera",
        label="Filter Kamera (Kepadatan Paparan)",
    )
    exp_mw = (
        overall.get("exposure_mean_mann_whitney")
        if exp_cam_id is None
        else per_camera.get(exp_cam_id, {}).get("exposure_mean_mann_whitney")
    )
    _render_mann_whitney_block(
        tracks_df=tracks_df,
        camera_id=exp_cam_id,
        metric_col="exposure_mean",
        axis_title="Kepadatan Paparan (rata-rata objek simultan per frame)",
        mw_stats=exp_mw,
        digits=2,
    )

    st.divider()

    # Blok 3 — Kecepatan Relatif (ROI-H/s) & Laju Kemunculan (tracks/min)
    st.markdown("**3. Kecepatan Relatif (`ROI-H/s`) & Laju Kemunculan (`tracks/min`)**")
    spd_cam_id, _ = _select_quant_camera(
        per_camera,
        key="quant_speed_camera",
        label="Filter Kamera (Kecepatan Relatif Track Bergerak)",
    )
    spd_mw = (
        overall.get("speed_norm_per_s_mann_whitney")
        if spd_cam_id is None
        else per_camera.get(spd_cam_id, {}).get("speed_norm_per_s_mann_whitney")
    )
    _render_mann_whitney_block(
        tracks_df=tracks_df,
        camera_id=spd_cam_id,
        metric_col="speed_norm_per_s",
        axis_title="Kecepatan Relatif (ROI-H/s, hanya track bergerak)",
        mw_stats=spd_mw,
        digits=4,
    )

    st.markdown("**Laju Kemunculan Kendaraan per Menit (`tracks/min`) pada 5 Kamera**")
    rate_rows = []
    for cam_id, cam_data in per_camera.items():
        rates = cam_data.get("arrival_rate_per_min", {})
        rate_rows.append(
            {
                "Kamera": short_camera_label(cam_id),
                "Standar (tracks/mnt)": round(safe_float(rates.get("Standar"), 0.0), 2),
                "TidakStandar (tracks/mnt)": round(safe_float(rates.get("TidakStandar"), 0.0), 2),
                "Total (tracks/mnt)": round(safe_float(rates.get("total"), 0.0), 2),
                "Durasi (mnt)": round(safe_float(cam_data.get("duration_minutes"), 0.0), 2),
            }
        )
    if rate_rows:
        rate_df = pd.DataFrame(rate_rows)
        rate_long_rows = []
        for row in rate_rows:
            rate_long_rows.append(
                {
                    "Kamera": row["Kamera"],
                    "Kelas": "Standar",
                    "Laju (tracks/mnt)": row["Standar (tracks/mnt)"],
                }
            )
            rate_long_rows.append(
                {
                    "Kamera": row["Kamera"],
                    "Kelas": "TidakStandar",
                    "Laju (tracks/mnt)": row["TidakStandar (tracks/mnt)"],
                }
            )
        rate_long_df = clean_finite_chart_df(pd.DataFrame(rate_long_rows), ["Laju (tracks/mnt)"])
        r_left, r_right = st.columns([1.0, 1.15], gap="medium")
        with r_left:
            if not rate_long_df.empty:
                render_vega_chart(
                    rate_long_df,
                    {
                        "height": 220,
                        "mark": {"type": "bar", "cornerRadiusEnd": 0},
                        "encoding": {
                            "x": {
                                "field": "Kamera",
                                "type": "nominal",
                                "sort": [r["Kamera"] for r in rate_rows],
                                "title": None,
                                "axis": {"labelAngle": -15},
                            },
                            "xOffset": {"field": "Kelas"},
                            "y": {
                                "field": "Laju (tracks/mnt)",
                                "type": "quantitative",
                                "title": "Laju Kemunculan (tracks/mnt)",
                                "scale": {
                                    "domain": finite_domain(
                                        rate_long_df,
                                        ["Laju (tracks/mnt)"],
                                        zero_floor=True,
                                        min_upper=1.0,
                                    )
                                },
                            },
                            "color": {
                                "field": "Kelas",
                                "type": "nominal",
                                "scale": {
                                    "domain": ["Standar", "TidakStandar"],
                                    "range": ["#2B5945", "#9A7426"],
                                },
                            },
                            "tooltip": [
                                {"field": "Kamera", "type": "nominal"},
                                {"field": "Kelas", "type": "nominal"},
                                {"field": "Laju (tracks/mnt)", "type": "quantitative", "format": ".2f"},
                            ],
                        },
                    },
                    width="stretch",
                )
            else:
                st.info("Data laju kemunculan per kamera belum tersedia untuk grafik.")
        with r_right:
            show_table(rate_df, hide_index=True, width="stretch")

    st.divider()

    # Blok 4 — Matriks Prioritas Survei Pemkot/Diskominfo + Unduh CSV + Batas Metodologis
    st.markdown("**4. Matriks Prioritas Survei Pemkot/Diskominfo & Batas Metodologis**")
    priority_rows = []
    export_rows = []
    for item in ranking:
        cam_id = str(item.get("camera_id", ""))
        cam_label = short_camera_label(cam_id)
        rank = int(item.get("priority_rank", 0))
        cam_detail = per_camera.get(cam_id, {})
        ci = cam_detail.get("tidak_standar_wilson_ci95", {})
        share_pct_val = safe_float(item.get("tidak_standar_share"), 0.0) * 100.0
        rate_ts_val = safe_float(item.get("tidak_standar_per_min"), 0.0)
        exp_ts_mean = safe_float(item.get("tidak_standar_exposure_mean"), 0.0)
        exp_all_mean = safe_float(item.get("overall_exposure_mean"), 0.0)
        score_val = safe_float(item.get("composite_priority_score"), 0.0)

        priority_rows.append(
            {
                "Prioritas": f"{cam_label} #{rank}",
                "Split": str(item.get("split", NOT_AVAILABLE_LABEL)),
                "Skor Komposit": format_decimal(score_val, 4),
                "Share (%)": f"{share_pct_val:.2f}%",
                "Rate TS/mnt": format_decimal(rate_ts_val, 2),
                "Exposure TS Mean": format_decimal(exp_ts_mean, 2),
                "Exposure Mean": format_decimal(exp_all_mean, 2),
            }
        )
        export_rows.append(
            {
                "priority_rank": rank,
                "camera_id": cam_id,
                "camera_label": cam_label,
                "split": str(item.get("split", "")),
                "composite_priority_score": round(score_val, 4),
                "mean_rank": round(safe_float(item.get("mean_rank"), 0.0), 2),
                "tracks_valid": int(cam_detail.get("tracks_valid", 0)),
                "standar_tracks": int(cam_detail.get("Standar", 0)),
                "tidak_standar_tracks": int(cam_detail.get("TidakStandar", 0)),
                "tidak_standar_share_pct": round(share_pct_val, 4),
                "wilson_ci95_low_pct": round(safe_float(ci.get("ci_low"), 0.0) * 100.0, 4),
                "wilson_ci95_high_pct": round(safe_float(ci.get("ci_high"), 0.0) * 100.0, 4),
                "tidak_standar_per_min": round(rate_ts_val, 4),
                "tidak_standar_exposure_mean": round(exp_ts_mean, 4),
                "overall_exposure_mean": round(exp_all_mean, 4),
            }
        )

    if priority_rows:
        show_table(pd.DataFrame(priority_rows), hide_index=True, width="stretch")
        csv_bytes = pd.DataFrame(export_rows).to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Unduh Ringkasan Prioritas Survei (CSV)",
            data=csv_bytes,
            file_name="ringkasan_prioritas_survei_5cctv.csv",
            mime="text/csv",
            key="download_quant_priority_csv",
        )

    total_dur_val = meta.get("total_duration_minutes")
    total_dur_str = format_decimal(total_dur_val, 2) if total_dur_val is not None else "45,23"
    st.warning(
        f"**Batas Metodologis & Ruang Lingkup Interpretasi**\n\n"
        f"- **Rekaman satu malam tunggal (2 Okt 2026, total {total_dur_str} menit):** temuan menggambarkan kondisi "
        "pada jendela pengamatan malam tersebut lintas 5 kamera ATCS, **bukan** tren pertumbuhan multi-bulan.\n"
        "- **Penapisan awal (*early-warning screening*):** peringkat prioritas digunakan untuk membantu "
        "Pemkot/Diskominfo menentukan titik survei lapangan terlebih dahulu, **bukan** bukti kausalitas "
        "kecelakaan lalu lintas maupun penegakan hukum/tilang.\n"
        "- **Kecepatan relatif (`ROI-H/s`):** dihitung dari perpindahan piksel vertikal dinormalisasi terhadap "
        "tinggi ROI kamera per detik, bukan kecepatan absolut `km/jam` karena tidak tersedia kalibrasi homografi per titik."
    )
