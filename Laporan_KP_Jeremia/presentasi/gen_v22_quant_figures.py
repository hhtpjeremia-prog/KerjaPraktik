"""Generate 5 projector-ready quantitative figures (v22) for Slides 24-28.

Reads strictly from verified outputs:
- outputs/nb09_bytetrack/comparison_summary.json
- outputs/nb10_quantitative_stats/summary_stats.json
- outputs/nb10_quantitative_stats/tracks_summary.csv
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

PRESENTASI_DIR = Path(__file__).resolve().parent
BASE_DIR = PRESENTASI_DIR.parent
REPO_ROOT = BASE_DIR.parent

COMPARISON_JSON = REPO_ROOT / "outputs" / "nb09_bytetrack" / "comparison_summary.json"
SUMMARY_STATS_JSON = REPO_ROOT / "outputs" / "nb10_quantitative_stats" / "summary_stats.json"
TRACKS_CSV = REPO_ROOT / "outputs" / "nb10_quantitative_stats" / "tracks_summary.csv"

# Deck palette (Slide-Deck v22)
NAVY = "#0F233C"
BG_SLATE = "#F8FAFC"
PURE_WHITE = "#FFFFFF"
STEEL_BLUE = "#285D78"
AMBER = "#C86D1F"
PURPLE = "#5B3E7A"
EMERALD = "#1E5B45"
CRIMSON = "#B91C1C"

TEXT_BODY = "#1E293B"
TEXT_MUTED = "#475569"
BORDER_SLATE = "#CBD5E1"
GRID_SLATE = "#E2E8F0"

SOFT_NAVY = "#E2E8F0"
SOFT_BLUE = "#EAF1F6"
SOFT_AMBER = "#FDF3E8"
SOFT_PURPLE = "#F3EFF7"
SOFT_EMERALD = "#EAF4F0"
SOFT_CRIMSON = "#FDECEC"

FIG_W = 12.13
FIG_H = 5.25
DPI = 220

CAMERA_LABELS = {
    "bogor-kab-bappenda1": "Bappenda 1",
    "bogor-kab-bappenda2": "Bappenda 2",
    "bogor-kab-bappenda3": "Bappenda 3",
    "bogor-kab-pdam2": "PDAM 2",
    "bogor-kab-pemda2": "Pemda 2",
}

SPLIT_BADGES = {
    "train": "TRAIN",
    "val": "VAL",
    "test": "TEST",
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "axes.unicode_minus": False,
        "text.color": TEXT_BODY,
        "axes.labelcolor": TEXT_BODY,
        "xtick.color": TEXT_BODY,
        "ytick.color": TEXT_BODY,
    }
)


def fmt_id_int(value: int | float) -> str:
    """Format integer with Indonesian thousand separator (.)."""
    return f"{int(round(value)):,}".replace(",", ".")


def fmt_id_num(value: float, decimals: int = 2) -> str:
    """Format float with Indonesian decimal comma and dot thousands."""
    formatted = f"{value:,.{decimals}f}"
    return formatted.replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_id_p(p_val: float) -> str:
    """Format p-value cleanly in Indonesian notation."""
    if p_val < 1e-3:
        exp = int(math.floor(math.log10(p_val)))
        mant = p_val / (10**exp)
        return f"{fmt_id_num(mant, 2)} × 10$^{{{exp}}}$"
    return fmt_id_num(p_val, 4)


def p_to_stars(p_val: float) -> str:
    """Convert p-value to standard significance stars."""
    if p_val < 1e-3:
        return "***"
    if p_val < 1e-2:
        return "**"
    if p_val < 5e-2:
        return "*"
    return "ns"


def _add_card(
    fig: plt.Figure,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str = PURE_WHITE,
    edgecolor: str = BORDER_SLATE,
    lw: float = 1.1,
    radius: float = 0.015,
    zorder: int = 1,
) -> FancyBboxPatch:
    """Draw a rounded card in figure-fraction coordinates."""
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        transform=fig.transFigure,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=zorder,
    )
    fig.patches.append(patch)
    return patch


def _add_header(fig: plt.Figure, title: str, subtitle: str) -> None:
    """Add consistent top deck-aligned header strip inside the figure."""
    fig.text(
        0.025,
        0.955,
        title,
        fontsize=14.0,
        fontweight="bold",
        color=NAVY,
        va="top",
        ha="left",
    )
    fig.text(
        0.025,
        0.903,
        subtitle,
        fontsize=9.2,
        color=TEXT_MUTED,
        va="top",
        ha="left",
    )


def _style_axis_clean(ax: plt.Axes, grid_axis: str = "x") -> None:
    """Apply clean, projector-legible spine and grid styling."""
    ax.set_facecolor(PURE_WHITE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER_SLATE)
    ax.spines["bottom"].set_color(BORDER_SLATE)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.grid(axis=grid_axis, color=GRID_SLATE, linestyle="-", linewidth=0.75, zorder=0)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Figure 1 (Slide 24): Teacher-Student Speedup & ByteTrack Summary
# ---------------------------------------------------------------------------
def build_fig_quant_models_fps(comp: dict, stats: dict, out_path: Path) -> None:
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor=BG_SLATE)
    _add_header(
        fig,
        "Perbandingan Inferensi Teacher–Student & Ringkasan Pelacakan ByteTrack",
        "Evaluasi 5 video ATCS (33.895 frame, stride=2) · Percepatan ~19,2× oleh Student Distilled",
    )

    # Left Card: Inference FPS + Latency ms/frame
    _add_card(fig, 0.022, 0.045, 0.525, 0.805)
    fig.text(
        0.038,
        0.822,
        "Kecepatan Inferensi (FPS) & Latensi per Frame",
        fontsize=11.0,
        fontweight="bold",
        color=NAVY,
        va="top",
    )

    models_data = comp["models"]
    order = ["teacher_v3", "student_baseline", "student_distilled"]
    short_names = [
        "Teacher v3\n(Grounding DINO)",
        "Student Baseline\n(YOLO11n)",
        "Student Distilled\n(YOLO11n + KD)",
    ]
    colors = [PURPLE, STEEL_BLUE, EMERALD]
    fps_vals = [models_data[k]["inference_fps"] for k in order]
    ms_vals = [models_data[k]["ms_per_frame"] for k in order]
    speedup = fps_vals[2] / fps_vals[0]

    # Top-left highlight pill
    _add_card(
        fig,
        0.345,
        0.788,
        0.188,
        0.046,
        facecolor=SOFT_EMERALD,
        edgecolor=EMERALD,
        lw=1.0,
        radius=0.01,
        zorder=3,
    )
    fig.text(
        0.439,
        0.811,
        f"Speedup: ~{fmt_id_num(speedup, 1)}× vs Teacher",
        fontsize=8.6,
        fontweight="bold",
        color=EMERALD,
        ha="center",
        va="center",
        zorder=4,
    )

    y_pos = np.arange(len(order))

    # Subplot 1a: FPS (higher is better)
    ax_fps = fig.add_axes([0.165, 0.455, 0.355, 0.295])
    ax_fps.set_zorder(5)
    _style_axis_clean(ax_fps, grid_axis="x")
    bars_fps = ax_fps.barh(y_pos, fps_vals, height=0.56, color=colors, edgecolor="none", zorder=3)
    ax_fps.set_yticks(y_pos)
    ax_fps.set_yticklabels(short_names, fontsize=8.8, fontweight="bold", color=TEXT_BODY)
    ax_fps.invert_yaxis()
    ax_fps.set_xlim(0, 86)
    ax_fps.set_title(
        "Throughput Inferensi (FPS, lebih tinggi lebih baik)",
        fontsize=9.2,
        fontweight="bold",
        color=TEXT_MUTED,
        loc="left",
        pad=6,
    )
    ax_fps.tick_params(axis="x", labelsize=8.2)
    ax_fps.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_id_int(v)))
    for bar, val in zip(bars_fps, fps_vals):
        ax_fps.text(
            val + 1.4,
            bar.get_y() + bar.get_height() / 2,
            f"{fmt_id_num(val, 2)} FPS",
            va="center",
            ha="left",
            fontsize=8.9,
            fontweight="bold",
            color=NAVY,
        )

    # Subplot 1b: Latency ms/frame (lower is better)
    ax_ms = fig.add_axes([0.165, 0.095, 0.355, 0.275])
    ax_ms.set_zorder(5)
    _style_axis_clean(ax_ms, grid_axis="x")
    bars_ms = ax_ms.barh(y_pos, ms_vals, height=0.56, color=colors, edgecolor="none", zorder=3)
    ax_ms.set_yticks(y_pos)
    ax_ms.set_yticklabels(short_names, fontsize=8.8, fontweight="bold", color=TEXT_BODY)
    ax_ms.invert_yaxis()
    ax_ms.set_xlim(0, 355)
    ax_ms.set_title(
        "Latensi Inferensi (ms/frame, lebih rendah lebih baik)",
        fontsize=9.2,
        fontweight="bold",
        color=TEXT_MUTED,
        loc="left",
        pad=6,
    )
    ax_ms.tick_params(axis="x", labelsize=8.2)
    ax_ms.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_id_int(v)))
    for bar, val in zip(bars_ms, ms_vals):
        ax_ms.text(
            val + 5.0,
            bar.get_y() + bar.get_height() / 2,
            f"{fmt_id_num(val, 2)} ms",
            va="center",
            ha="left",
            fontsize=8.9,
            fontweight="bold",
            color=NAVY,
        )

    # Right Top Card: ByteTrack Counts & Temporal Agreement
    _add_card(fig, 0.565, 0.310, 0.413, 0.540)
    fig.text(
        0.582,
        0.822,
        "Metrik Pelacakan ByteTrack & Temporal Agreement",
        fontsize=11.0,
        fontweight="bold",
        color=NAVY,
        va="top",
    )

    # Mini comparison table inside right top card
    col_x = [0.582, 0.722, 0.818, 0.916]
    headers = ["Model", "Crossings", "Tracks Total", "Temporal F1"]
    for i, (cx, htxt) in enumerate(zip(col_x, headers)):
        ha = "left" if i == 0 else "center"
        fig.text(cx, 0.758, htxt, fontsize=8.5, fontweight="bold", color=TEXT_MUTED, ha=ha, va="center", zorder=6)

    fig.lines.append(
        plt.Line2D([0.580, 0.962], [0.735, 0.735], transform=fig.transFigure, color=NAVY, lw=1.1, zorder=6)
    )

    mimic = comp["student_vs_teacher_mimicry"]
    rows_info = [
        (
            "Teacher v3",
            PURPLE,
            fmt_id_int(models_data["teacher_v3"]["line_crossings_all_videos"]),
            fmt_id_int(models_data["teacher_v3"]["tracks_total"]),
            "Acuan",
        ),
        (
            "Student Baseline",
            STEEL_BLUE,
            fmt_id_int(models_data["student_baseline"]["line_crossings_all_videos"]),
            fmt_id_int(models_data["student_baseline"]["tracks_total"]),
            fmt_id_num(mimic["student_baseline"]["temporal_agreement"]["temporal_f1"], 4),
        ),
        (
            "Student Distilled",
            EMERALD,
            fmt_id_int(models_data["student_distilled"]["line_crossings_all_videos"]),
            fmt_id_int(models_data["student_distilled"]["tracks_total"]),
            fmt_id_num(mimic["student_distilled"]["temporal_agreement"]["temporal_f1"], 4),
        ),
    ]

    row_y = [0.692, 0.630, 0.568]
    for idx, ((name, col, cross, trk, tf1), ry) in enumerate(zip(rows_info, row_y)):
        if idx == 2:
            _add_card(
                fig,
                0.578,
                ry - 0.025,
                0.386,
                0.050,
                facecolor=SOFT_EMERALD,
                edgecolor=EMERALD,
                lw=0.8,
                radius=0.008,
                zorder=2,
            )
        fig.text(col_x[0], ry, f"● {name}", fontsize=8.8, fontweight="bold", color=col, ha="left", va="center", zorder=6)
        fig.text(col_x[1], ry, cross, fontsize=9.0, fontweight="bold", color=NAVY, ha="center", va="center", zorder=6)
        fig.text(col_x[2], ry, trk, fontsize=9.0, fontweight="bold", color=NAVY, ha="center", va="center", zorder=6)
        fig.text(col_x[3], ry, tf1, fontsize=9.0, fontweight="bold", color=col, ha="center", va="center", zorder=6)

    # Temporal Precision vs Recall mini horizontal comparison inside Right Top Card
    ax_pr = fig.add_axes([0.678, 0.348, 0.282, 0.155])
    ax_pr.set_zorder(5)
    _style_axis_clean(ax_pr, grid_axis="x")
    pr_labels = ["Temporal Precision", "Temporal Recall", "Temporal F1"]
    base_ta = mimic["student_baseline"]["temporal_agreement"]
    dist_ta = mimic["student_distilled"]["temporal_agreement"]
    base_vals = [base_ta["temporal_precision"], base_ta["temporal_recall"], base_ta["temporal_f1"]]
    dist_vals = [dist_ta["temporal_precision"], dist_ta["temporal_recall"], dist_ta["temporal_f1"]]

    y_pr = np.arange(len(pr_labels))
    h_pr = 0.34
    b1 = ax_pr.barh(y_pr - h_pr / 2, base_vals, height=h_pr, color=STEEL_BLUE, label="Baseline", zorder=3)
    b2 = ax_pr.barh(y_pr + h_pr / 2, dist_vals, height=h_pr, color=EMERALD, label="Distilled", zorder=3)
    ax_pr.set_yticks(y_pr)
    ax_pr.set_yticklabels(pr_labels, fontsize=8.0, fontweight="bold")
    ax_pr.invert_yaxis()
    ax_pr.set_xlim(0, 1.38)
    ax_pr.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_pr.tick_params(axis="x", labelsize=7.5)
    ax_pr.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_id_num(v, 2)))
    ax_pr.set_title(
        f"Kesepakatan Event ±{fmt_id_num(dist_ta['tolerance_seconds'], 1)} s vs Teacher (n=506)",
        fontsize=8.3,
        fontweight="bold",
        color=TEXT_MUTED,
        loc="left",
        pad=4,
    )
    ax_pr.legend(
        loc="lower right",
        fontsize=7.2,
        frameon=True,
        facecolor=PURE_WHITE,
        edgecolor=BORDER_SLATE,
        borderpad=0.35,
    )
    for bar, v in zip(b1, base_vals):
        ax_pr.text(v + 0.015, bar.get_y() + bar.get_height() / 2, fmt_id_num(v, 4), va="center", fontsize=7.3, color=STEEL_BLUE, fontweight="bold")
    for bar, v in zip(b2, dist_vals):
        ax_pr.text(v + 0.015, bar.get_y() + bar.get_height() / 2, fmt_id_num(v, 4), va="center", fontsize=7.3, color=EMERALD, fontweight="bold")

    # Right Bottom Dark Highlight Card: New 2-class full-track run
    meta = stats["metadata"]
    overall = stats["overall"]
    _add_card(
        fig,
        0.565,
        0.045,
        0.413,
        0.240,
        facecolor=NAVY,
        edgecolor=NAVY,
        lw=1.0,
        radius=0.014,
        zorder=2,
    )
    fig.text(
        0.583,
        0.256,
        "Run Lanjutan: Analisis Kuantitatif 2-Kelas Full-Track (Distilled)",
        fontsize=9.6,
        fontweight="bold",
        color="#F8FAFC",
        va="top",
        zorder=3,
    )
    fig.text(
        0.583,
        0.205,
        (
            f"{fmt_id_int(meta['total_tracks_valid'])} track valid "
            f"(dari {fmt_id_int(meta['total_tracks_raw'])} raw, ≥{meta['min_track_hits']} hit) "
            f"pada {fmt_id_int(meta['total_frames_processed'])} frame ({fmt_id_num(meta['total_duration_minutes'], 2)} mnt)."
        ),
        fontsize=8.6,
        color="#E2E8F0",
        va="top",
        zorder=3,
    )
    fig.text(
        0.583,
        0.130,
        (
            f"Komposisi: {fmt_id_int(overall['Standar'])} Standar "
            f"({fmt_id_num(100 * (1 - overall['tidak_standar_share']), 2)}%)  ·  "
            f"{fmt_id_int(overall['TidakStandar'])} TidakStandar "
            f"({fmt_id_num(100 * overall['tidak_standar_share'], 2)}%)"
        ),
        fontsize=8.8,
        fontweight="bold",
        color="#FBBF24",
        va="top",
        zorder=3,
    )
    fig.text(
        0.583,
        0.082,
        "Menjadi basis uji proporsi χ², kepadatan paparan, kecepatan, & prioritas survei.",
        fontsize=8.1,
        color="#CBD5E1",
        va="top",
        zorder=3,
    )

    fig.savefig(out_path, dpi=DPI, facecolor=BG_SLATE)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2 (Slide 25): Spatial Proportion & Chi-Square
# ---------------------------------------------------------------------------
def build_fig_quant_chisquare_prop(stats: dict, out_path: Path) -> None:
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor=BG_SLATE)
    _add_header(
        fig,
        "Heterogenitas Spasial Proporsi TidakStandar & Uji Independensi Chi-Square",
        "Persentase track TidakStandar per kamera dengan Interval Kepercayaan Wilson 95% (n = 5.109 track valid)",
    )

    per_cam = stats["per_camera"]
    overall = stats["overall"]
    chi = stats["chi_square_across_cameras"]

    # Sort descending by TidakStandar share
    cam_items = sorted(
        per_cam.items(),
        key=lambda kv: kv[1]["tidak_standar_share"],
        reverse=True,
    )

    labels = [
        f"{CAMERA_LABELS[cid]}\n[{SPLIT_BADGES[info['split']]} · n={fmt_id_int(info['tracks_valid'])}]"
        for cid, info in cam_items
    ]
    shares_pct = np.array([info["tidak_standar_share"] * 100.0 for _, info in cam_items])
    ci_low_pct = np.array([info["tidak_standar_wilson_ci95"]["ci_low"] * 100.0 for _, info in cam_items])
    ci_high_pct = np.array([info["tidak_standar_wilson_ci95"]["ci_high"] * 100.0 for _, info in cam_items])
    yerr = np.vstack([shares_pct - ci_low_pct, ci_high_pct - shares_pct])

    mean_pct = overall["tidak_standar_share"] * 100.0
    mean_lo = overall["tidak_standar_wilson_ci95"]["ci_low"] * 100.0
    mean_hi = overall["tidak_standar_wilson_ci95"]["ci_high"] * 100.0

    # Left Card: Bar chart with Wilson 95% CI
    _add_card(fig, 0.022, 0.045, 0.625, 0.805)
    ax = fig.add_axes([0.085, 0.145, 0.540, 0.650])
    ax.set_zorder(5)
    _style_axis_clean(ax, grid_axis="y")

    x = np.arange(len(cam_items))
    bar_colors = [
        CRIMSON if i == 0 else (AMBER if s > mean_pct else STEEL_BLUE)
        for i, s in enumerate(shares_pct)
    ]

    bars = ax.bar(
        x,
        shares_pct,
        width=0.54,
        color=bar_colors,
        edgecolor="none",
        zorder=3,
    )
    ax.errorbar(
        x,
        shares_pct,
        yerr=yerr,
        fmt="none",
        ecolor=NAVY,
        elinewidth=1.6,
        capsize=5,
        capthick=1.6,
        zorder=4,
    )

    # Shaded 95% CI band + dashed line for overall mean
    ax.axhspan(mean_lo, mean_hi, color=NAVY, alpha=0.08, zorder=1)
    ax.axhline(mean_pct, color=NAVY, linestyle="--", linewidth=1.5, zorder=2)
    ax.annotate(
        f"Rata-rata Pooled: {fmt_id_num(mean_pct, 2)}%",
        xy=(4.32, mean_pct),
        xytext=(4.42, 30.8),
        ha="right",
        va="bottom",
        fontsize=8.4,
        fontweight="bold",
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=PURE_WHITE, edgecolor=NAVY, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.2, shrinkA=0, shrinkB=2),
        zorder=6,
    )

    for idx, (bar, (_, info), s, hi) in enumerate(zip(bars, cam_items, shares_pct, ci_high_pct)):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            hi + 0.9,
            f"{fmt_id_num(s, 2)}%\n({fmt_id_int(info['TidakStandar'])}/{fmt_id_int(info['tracks_valid'])})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=bar_colors[idx],
            linespacing=1.15,
            bbox=dict(boxstyle="round,pad=0.10", facecolor=PURE_WHITE, edgecolor="none", alpha=0.88),
            zorder=5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.4, fontweight="bold")
    ax.set_ylim(0, 42.5)
    ax.set_ylabel("Proporsi Track TidakStandar (%)", fontsize=9.5, fontweight="bold")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{fmt_id_int(v)}%"))
    ax.tick_params(axis="y", labelsize=8.5)

    legend_handles = [
        Patch(facecolor=CRIMSON, label="Tertinggi (Bappenda 1)"),
        Patch(facecolor=AMBER, label="Di atas rata-rata pooled (> 25,93%)"),
        Patch(facecolor=STEEL_BLUE, label="Di bawah rata-rata pooled (< 25,93%)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper right",
        fontsize=7.9,
        frameon=True,
        facecolor=PURE_WHITE,
        edgecolor=BORDER_SLATE,
    )

    # Right Card: Chi-Square Contingency Summary
    _add_card(fig, 0.665, 0.045, 0.313, 0.805)
    _add_card(
        fig,
        0.665,
        0.745,
        0.313,
        0.105,
        facecolor=NAVY,
        edgecolor=NAVY,
        lw=1.0,
        radius=0.015,
        zorder=2,
    )
    fig.text(
        0.683,
        0.818,
        "Ringkasan Uji Independensi χ²",
        fontsize=10.8,
        fontweight="bold",
        color="#F8FAFC",
        va="top",
        zorder=3,
    )
    fig.text(
        0.683,
        0.777,
        "Tabel Kontingensi 5 Kamera × 2 Kelas",
        fontsize=8.5,
        color="#CBD5E1",
        va="top",
        zorder=3,
    )

    # Key Stat Rows
    stat_rows = [
        ("Total Track Valid", f"n = {fmt_id_int(overall['tracks_total'])}"),
        ("Standar / TidakStandar", f"{fmt_id_int(overall['Standar'])} / {fmt_id_int(overall['TidakStandar'])}"),
        ("Proporsi Pooled (95% CI)", f"{fmt_id_num(mean_pct, 2)}% ({fmt_id_num(mean_lo, 2)}–{fmt_id_num(mean_hi, 2)}%)"),
        ("Statistik χ² (df = " + str(chi["dof"]) + ")", fmt_id_num(chi["chi2"], 2)),
        ("Nilai-p (Asymptotic)", fmt_id_p(chi["p_value"])),
        ("Effect Size (Cramér's V)", fmt_id_num(chi["cramers_v"], 4)),
        ("Min. Expected Freq.", fmt_id_num(chi["min_expected_freq"], 2)),
    ]

    sy = 0.695
    for idx, (k, v) in enumerate(stat_rows):
        if idx % 2 == 0:
            _add_card(
                fig,
                0.678,
                sy - 0.022,
                0.287,
                0.048,
                facecolor=BG_SLATE,
                edgecolor="none",
                lw=0,
                radius=0.006,
                zorder=2,
            )
        fig.text(0.686, sy, k, fontsize=8.5, color=TEXT_MUTED, va="center", zorder=3)
        val_col = CRIMSON if "Nilai-p" in k or "χ²" in k else NAVY
        fig.text(0.956, sy, v, fontsize=8.8, fontweight="bold", color=val_col, ha="right", va="center", zorder=3)
        sy -= 0.056

    # Bottom Insight Box inside Right Card
    _add_card(
        fig,
        0.678,
        0.068,
        0.287,
        0.215,
        facecolor=SOFT_AMBER,
        edgecolor=AMBER,
        lw=1.0,
        radius=0.01,
        zorder=2,
    )
    fig.text(
        0.690,
        0.264,
        "Interpretasi Utama",
        fontsize=9.2,
        fontweight="bold",
        color=AMBER,
        va="top",
        zorder=3,
    )
    spread = round(float(shares_pct[0]), 2) - round(float(shares_pct[-1]), 2)
    fig.text(
        0.690,
        0.222,
        (
            f"• Proporsi TidakStandar tidak homogen\n"
            f"  antar lokasi (p < 0,001, V = {fmt_id_num(chi['cramers_v'], 4)}).\n"
            f"• Bappenda 1 ({fmt_id_num(shares_pct[0], 2)}%) dan Pemda 2\n"
            f"  ({fmt_id_num(shares_pct[1], 2)}%) melampaui PDAM 2\n"
            f"  ({fmt_id_num(shares_pct[-1], 2)}%) hingga {fmt_id_num(spread, 2)} poin %."
        ),
        fontsize=8.2,
        color=TEXT_BODY,
        va="top",
        linespacing=1.32,
        zorder=3,
    )

    fig.savefig(out_path, dpi=DPI, facecolor=BG_SLATE)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3 (Slide 26): Exposure Density & Mann-Whitney U
# ---------------------------------------------------------------------------
def build_fig_quant_exposure_mwu(stats: dict, df: pd.DataFrame, out_path: Path) -> None:
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor=BG_SLATE)
    _add_header(
        fig,
        "Kepadatan Paparan (Exposure Mean) per Track & Uji Mann-Whitney U",
        "Distribusi rata-rata jumlah kendaraan ko-hadir per frame (showfliers=False) · Standar vs TidakStandar",
    )

    _add_card(fig, 0.022, 0.045, 0.956, 0.805)
    ax = fig.add_axes([0.078, 0.215, 0.880, 0.565])
    ax.set_zorder(5)
    _style_axis_clean(ax, grid_axis="y")

    cam_order = [
        "bogor-kab-bappenda1",
        "bogor-kab-bappenda3",
        "bogor-kab-pemda2",
        "bogor-kab-bappenda2",
        "bogor-kab-pdam2",
    ]

    positions_s = []
    positions_ts = []
    data_s = []
    data_ts = []
    mwu_meta = []

    for i, cid in enumerate(cam_order):
        center = i * 1.45
        positions_s.append(center - 0.24)
        positions_ts.append(center + 0.24)
        sub = df[df["camera_id"] == cid]
        data_s.append(sub.loc[sub["class_name"] == "Standar", "exposure_mean"].dropna().to_numpy())
        data_ts.append(sub.loc[sub["class_name"] == "TidakStandar", "exposure_mean"].dropna().to_numpy())
        mwu_meta.append((CAMERA_LABELS[cid], stats["per_camera"][cid]["exposure_mean_mann_whitney"]))

    # Pooled at the end with gap
    pooled_center = len(cam_order) * 1.45 + 0.40
    positions_s.append(pooled_center - 0.24)
    positions_ts.append(pooled_center + 0.24)
    data_s.append(df.loc[df["class_name"] == "Standar", "exposure_mean"].dropna().to_numpy())
    data_ts.append(df.loc[df["class_name"] == "TidakStandar", "exposure_mean"].dropna().to_numpy())
    mwu_meta.append(("Pooled\n(5 Kamera)", stats["overall"]["exposure_mean_mann_whitney"]))

    bp_s = ax.boxplot(
        data_s,
        positions=positions_s,
        widths=0.38,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color=PURE_WHITE, linewidth=2.0),
        whiskerprops=dict(color=EMERALD, linewidth=1.3),
        capprops=dict(color=EMERALD, linewidth=1.3),
        boxprops=dict(facecolor=EMERALD, edgecolor=NAVY, linewidth=1.0, alpha=0.88),
        zorder=3,
    )
    bp_ts = ax.boxplot(
        data_ts,
        positions=positions_ts,
        widths=0.38,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color=PURE_WHITE, linewidth=2.0),
        whiskerprops=dict(color=CRIMSON, linewidth=1.3),
        capprops=dict(color=CRIMSON, linewidth=1.3),
        boxprops=dict(facecolor=CRIMSON, edgecolor=NAVY, linewidth=1.0, alpha=0.88),
        zorder=3,
    )

    # Vertical separator before Pooled
    sep_x = (positions_ts[-2] + positions_s[-1]) / 2.0
    ax.axvline(sep_x, color=BORDER_SLATE, linestyle="--", linewidth=1.3, zorder=1)

    centers = [0.5 * (a + b) for a, b in zip(positions_s, positions_ts)]

    # Annotate significance bracket & rank-biserial above top whisker of each pair
    for idx, (cx, x_s, x_ts, (_, mwu)) in enumerate(zip(centers, positions_s, positions_ts, mwu_meta)):
        # Compute exact top whisker height from matplotlib artists
        w_s_hi = bp_s["whiskers"][2 * idx + 1].get_ydata()[1]
        w_ts_hi = bp_ts["whiskers"][2 * idx + 1].get_ydata()[1]
        top_y = max(w_s_hi, w_ts_hi) + 1.3

        p_val = mwu["p_value"]
        stars = p_to_stars(p_val)
        rrb = mwu["rank_biserial_r"]
        is_sig = p_val < 0.05
        bracket_col = CRIMSON if is_sig else TEXT_MUTED

        ax.plot(
            [x_s, x_s, x_ts, x_ts],
            [top_y, top_y + 0.9, top_y + 0.9, top_y],
            color=bracket_col,
            linewidth=1.2,
            zorder=4,
        )
        p_str = fmt_id_p(p_val)
        r_sign = "+" if rrb >= 0 else ""
        label_txt = f"{stars} (p={p_str})\nr_rb = {r_sign}{fmt_id_num(rrb, 3)}"
        ax.text(
            cx,
            top_y + 1.35,
            label_txt,
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold" if is_sig else "normal",
            color=bracket_col,
            linespacing=1.15,
        )

    ax.set_xticks(centers)
    ax.set_xticklabels([m[0] for m in mwu_meta], fontsize=9.0, fontweight="bold")
    ax.set_ylim(-0.5, 44.5)
    ax.set_xlim(-0.75, pooled_center + 0.75)
    ax.set_ylabel("Exposure Mean (kendaraan / frame)", fontsize=9.5, fontweight="bold")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_id_int(v)))
    ax.tick_params(axis="y", labelsize=8.5)

    # Median & IQR strip directly beneath x-axis tick labels
    fig.text(0.030, 0.095, "Median (IQR):", fontsize=7.9, fontweight="bold", color=NAVY, va="center")
    fig.text(0.030, 0.064, "S vs TS", fontsize=7.8, color=TEXT_MUTED, va="center")

    # Convert data x centers to figure x coordinates for exact column alignment
    fig.canvas.draw()
    for cx, (_, mwu) in zip(centers, mwu_meta):
        disp_pt = ax.transData.transform((cx, 0))
        fig_x, _ = fig.transFigure.inverted().transform(disp_pt)
        med_s = mwu["Standar"]["median"]
        med_ts = mwu["TidakStandar"]["median"]
        iqr_s = mwu["Standar"]["iqr"]
        iqr_ts = mwu["TidakStandar"]["iqr"]
        fig.text(
            fig_x,
            0.095,
            f"{fmt_id_num(med_s, 2)} vs {fmt_id_num(med_ts, 2)}",
            fontsize=8.0,
            fontweight="bold",
            color=NAVY,
            ha="center",
            va="center",
        )
        fig.text(
            fig_x,
            0.064,
            f"IQR: {fmt_id_num(iqr_s, 1)} / {fmt_id_num(iqr_ts, 1)}",
            fontsize=7.5,
            color=TEXT_MUTED,
            ha="center",
            va="center",
        )

    legend_handles = [
        Patch(facecolor=EMERALD, edgecolor=NAVY, label="Standar (n = 3.784)"),
        Patch(facecolor=CRIMSON, edgecolor=NAVY, label="TidakStandar (n = 1.325)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.015),
        fontsize=8.6,
        frameon=True,
        facecolor=PURE_WHITE,
        edgecolor=BORDER_SLATE,
        ncol=2,
    )

    fig.savefig(out_path, dpi=DPI, facecolor=BG_SLATE)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4 (Slide 27): Speed Proxy & Arrival Rate
# ---------------------------------------------------------------------------
def build_fig_quant_speed_rate(stats: dict, out_path: Path) -> None:
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor=BG_SLATE)
    _add_header(
        fig,
        "Proksi Kecepatan Lintasan (Moving Tracks) & Laju Kedatangan per Kamera",
        "Kiri: Median & IQR speed_norm_per_s (3.047 track bergerak) · Kanan: Laju kedatangan (tracks/menit)",
    )

    # Left Card: Speed Proxy Median + IQR Dumbbell/Range Plot
    _add_card(fig, 0.022, 0.045, 0.515, 0.805)
    fig.text(
        0.038,
        0.822,
        "Kecepatan Ternormalisasi (ROI-H/s) — Median & IQR",
        fontsize=10.6,
        fontweight="bold",
        color=NAVY,
        va="top",
    )

    ax_spd = fig.add_axes([0.135, 0.168, 0.382, 0.562])
    ax_spd.set_zorder(5)
    _style_axis_clean(ax_spd, grid_axis="x")

    spd_order = [
        "bogor-kab-bappenda1",
        "bogor-kab-bappenda2",
        "bogor-kab-pdam2",
        "bogor-kab-pemda2",
        "bogor-kab-bappenda3",
    ]
    spd_entries = []
    for cid in spd_order:
        mwu = stats["per_camera"][cid]["speed_norm_per_s_mann_whitney"]
        spd_entries.append((CAMERA_LABELS[cid], mwu, cid))
    spd_entries.append(("Pooled\n(n=3.047)", stats["overall"]["speed_norm_per_s_mann_whitney"], "pooled"))

    y_base = np.arange(len(spd_entries), dtype=float)
    y_base[-1] += 0.30  # subtle gap before Pooled
    offset = 0.16

    for i, (lbl, mwu, cid) in enumerate(spd_entries):
        ys = y_base[i] - offset
        yts = y_base[i] + offset

        s_stat = mwu["Standar"]
        ts_stat = mwu["TidakStandar"]

        # IQR bars
        ax_spd.plot([s_stat["q25"], s_stat["q75"]], [ys, ys], color=EMERALD, lw=4.0, solid_capstyle="round", alpha=0.85, zorder=3)
        ax_spd.plot([ts_stat["q25"], ts_stat["q75"]], [yts, yts], color=CRIMSON, lw=4.0, solid_capstyle="round", alpha=0.85, zorder=3)
        # Median dots
        ax_spd.scatter([s_stat["median"]], [ys], color=PURE_WHITE, edgecolor=EMERALD, s=46, lw=2.2, zorder=4)
        ax_spd.scatter([ts_stat["median"]], [yts], color=PURE_WHITE, edgecolor=CRIMSON, s=46, lw=2.2, zorder=4)

        p_val = mwu["p_value"]
        stars = p_to_stars(p_val)
        x_right = max(s_stat["q75"], ts_stat["q75"]) + 0.010

        if cid == "bogor-kab-bappenda3":
            note = f"{stars} p={fmt_id_num(p_val, 4)}\n(TS lambat di antrean)"
            col_note = STEEL_BLUE
        elif p_val < 0.05:
            note = f"{stars} p={fmt_id_num(p_val, 4)}\n(TS lebih cepat)"
            col_note = CRIMSON
        else:
            note = f"ns (p={fmt_id_num(p_val, 2)})"
            col_note = TEXT_MUTED

        ax_spd.text(
            x_right,
            y_base[i],
            note,
            va="center",
            ha="left",
            fontsize=7.5,
            fontweight="bold" if p_val < 0.05 else "normal",
            color=col_note,
            linespacing=1.15,
        )

    ax_spd.axhline(y_base[-1] - 0.65, color=BORDER_SLATE, linestyle="--", linewidth=1.1, zorder=1)
    ax_spd.set_yticks(y_base)
    ax_spd.set_yticklabels([e[0] for e in spd_entries], fontsize=8.6, fontweight="bold")
    ax_spd.invert_yaxis()
    ax_spd.set_xlim(0.0, 0.435)
    ax_spd.set_xlabel("Kecepatan (ROI-H / detik)", fontsize=8.8, fontweight="bold", labelpad=3)
    ax_spd.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_id_num(v, 2)))
    ax_spd.tick_params(axis="x", labelsize=8.0)

    # Pooled median note cleanly placed at bottom of left card
    pool_mwu = stats["overall"]["speed_norm_per_s_mann_whitney"]
    fig.text(
        0.038,
        0.062,
        (
            f"Pooled Median: Standar {fmt_id_num(pool_mwu['Standar']['median'], 4)} vs "
            f"TidakStandar {fmt_id_num(pool_mwu['TidakStandar']['median'], 4)} ROI-H/s (p = 0,0080)"
        ),
        ha="left",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color=NAVY,
        zorder=6,
    )

    spd_handles = [
        Patch(facecolor=EMERALD, label="Standar (Med ± IQR)"),
        Patch(facecolor=CRIMSON, label="TidakStandar (Med ± IQR)"),
    ]
    ax_spd.legend(
        handles=spd_handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        fontsize=7.7,
        frameon=True,
        facecolor=PURE_WHITE,
        edgecolor=BORDER_SLATE,
        ncol=2,
    )

    # Right Card: Stacked Arrival Rate (tracks/min)
    _add_card(fig, 0.553, 0.045, 0.425, 0.805)
    fig.text(
        0.570,
        0.822,
        "Laju Kedatangan Kendaraan (tracks / menit)",
        fontsize=10.6,
        fontweight="bold",
        color=NAVY,
        va="top",
    )

    per_cam = stats["per_camera"]
    rate_items = sorted(
        per_cam.items(),
        key=lambda kv: kv[1]["arrival_rate_per_min"]["TidakStandar"],
        reverse=True,
    )

    ax_rate = fig.add_axes([0.650, 0.180, 0.312, 0.580])
    ax_rate.set_zorder(5)
    _style_axis_clean(ax_rate, grid_axis="x")

    y_r = np.arange(len(rate_items))
    ts_rates = np.array([info["arrival_rate_per_min"]["TidakStandar"] for _, info in rate_items])
    s_rates = np.array([info["arrival_rate_per_min"]["Standar"] for _, info in rate_items])
    tot_rates = np.array([info["arrival_rate_per_min"]["total"] for _, info in rate_items])

    ax_rate.barh(y_r, ts_rates, height=0.52, color=CRIMSON, label="TidakStandar / mnt", zorder=3)
    ax_rate.barh(y_r, s_rates, left=ts_rates, height=0.52, color=STEEL_BLUE, label="Standar / mnt", zorder=3)

    ax_rate.set_yticks(y_r)
    ax_rate.set_yticklabels(
        [f"{CAMERA_LABELS[cid]}\n[{SPLIT_BADGES[info['split']]}]" for cid, info in rate_items],
        fontsize=8.5,
        fontweight="bold",
    )
    ax_rate.invert_yaxis()
    ax_rate.set_xlim(0, 348)
    ax_rate.set_xlabel("Total Laju Kedatangan (tracks / menit)", fontsize=8.8, fontweight="bold")
    ax_rate.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_id_int(v)))
    ax_rate.tick_params(axis="x", labelsize=8.0)

    for idx, (ts_v, tot_v) in enumerate(zip(ts_rates, tot_rates)):
        ax_rate.text(
            tot_v + 5.0,
            y_r[idx],
            f"{fmt_id_num(tot_v, 2)}/mnt\n({fmt_id_num(ts_v, 2)} TS)",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold",
            color=CRIMSON if idx == 0 else NAVY,
            linespacing=1.15,
        )

    ax_rate.legend(
        loc="lower right",
        fontsize=7.8,
        frameon=True,
        facecolor=PURE_WHITE,
        edgecolor=BORDER_SLATE,
    )

    # Bottom highlight strip inside Right Card
    _add_card(
        fig,
        0.570,
        0.058,
        0.392,
        0.052,
        facecolor=SOFT_AMBER,
        edgecolor=AMBER,
        lw=0.9,
        radius=0.008,
        zorder=2,
    )
    fig.text(
        0.580,
        0.084,
        (
            f"Pemda 2 terpadat: {fmt_id_num(ts_rates[0], 2)} TS/mnt "
            f"({fmt_id_num(ts_rates[0] / ts_rates[1], 2)}× lebih tinggi dari #2 Bappenda 2)."
        ),
        fontsize=8.1,
        fontweight="bold",
        color=AMBER,
        va="center",
        zorder=3,
    )

    fig.savefig(out_path, dpi=DPI, facecolor=BG_SLATE)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5 (Slide 28): Survey Priority Matrix
# ---------------------------------------------------------------------------
def build_fig_quant_survey_priority(stats: dict, out_path: Path) -> None:
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor=BG_SLATE)
    _add_header(
        fig,
        "Matriks Prioritas Lokasi Survei Lapangan Diskominfo Kab. Bogor",
        "Skor komposit dari normalisasi min-max Share TidakStandar, Laju TS/menit, dan Exposure Mean TS",
    )

    ranking = sorted(stats["survey_priority_ranking"], key=lambda r: r["priority_rank"])

    # Left Card: Ranked Composite Score Bars
    _add_card(fig, 0.022, 0.095, 0.455, 0.755)
    fig.text(
        0.038,
        0.822,
        "Peringkat Skor Prioritas Komposit (0 – 1)",
        fontsize=10.6,
        fontweight="bold",
        color=NAVY,
        va="top",
    )

    ax = fig.add_axes([0.145, 0.170, 0.312, 0.585])
    ax.set_zorder(5)
    _style_axis_clean(ax, grid_axis="x")

    y_pos = np.arange(len(ranking))
    scores = [r["composite_priority_score"] for r in ranking]
    bar_cols = [AMBER if r["priority_rank"] == 1 else STEEL_BLUE for r in ranking]
    y_labels = [
        f"#{r['priority_rank']} {CAMERA_LABELS[r['camera_id']]}\n[{SPLIT_BADGES[r['split']]}]"
        for r in ranking
    ]

    bars = ax.barh(y_pos, scores, height=0.52, color=bar_cols, edgecolor="none", zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=8.8, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 1.24)
    ax.set_xlabel("Skor Komposit Prioritas", fontsize=8.8, fontweight="bold")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_id_num(v, 2)))
    ax.tick_params(axis="x", labelsize=8.0)

    for idx, (bar, r) in enumerate(zip(bars, ranking)):
        sc = r["composite_priority_score"]
        ax.text(
            sc + 0.022,
            bar.get_y() + bar.get_height() / 2,
            fmt_id_num(sc, 4),
            va="center",
            ha="left",
            fontsize=9.3,
            fontweight="bold",
            color=AMBER if idx == 0 else NAVY,
        )

    # Clear "PRIORITAS SURVEI #1" highlight badge in top-right of left card
    _add_card(
        fig,
        0.305,
        0.793,
        0.158,
        0.042,
        facecolor=CRIMSON,
        edgecolor=CRIMSON,
        lw=0.8,
        radius=0.009,
        zorder=4,
    )
    fig.text(
        0.384,
        0.814,
        "PRIORITAS SURVEI #1",
        fontsize=8.0,
        fontweight="bold",
        color="#FFFFFF",
        ha="center",
        va="center",
        zorder=6,
    )

    # Right Card: Integrated Metric Table aligned row-for-row
    _add_card(fig, 0.493, 0.095, 0.485, 0.755)
    fig.text(
        0.510,
        0.822,
        "Komponen Metrik Kuantitatif per Lokasi",
        fontsize=10.6,
        fontweight="bold",
        color=NAVY,
        va="top",
    )

    col_x = [0.510, 0.618, 0.718, 0.825, 0.922]
    col_headers = ["Kamera", "Share TS", "Laju TS/mnt", "Exp. Mean TS", "Mean Rank"]
    for i, (cx, ch) in enumerate(zip(col_x, col_headers)):
        ha = "left" if i == 0 else "center"
        fig.text(cx, 0.755, ch, fontsize=8.5, fontweight="bold", color=TEXT_MUTED, ha=ha, va="center")

    fig.lines.append(
        plt.Line2D([0.508, 0.963], [0.732, 0.732], transform=fig.transFigure, color=NAVY, lw=1.2)
    )

    # Compute exact figure-y centers matching ax bars!
    fig.canvas.draw()
    for idx, r in enumerate(ranking):
        disp_pt = ax.transData.transform((0, idx))
        _, fig_y = fig.transFigure.inverted().transform(disp_pt)

        is_top = r["priority_rank"] == 1
        if is_top:
            _add_card(
                fig,
                0.505,
                fig_y - 0.044,
                0.460,
                0.088,
                facecolor=SOFT_AMBER,
                edgecolor=AMBER,
                lw=1.2,
                radius=0.010,
                zorder=2,
            )
        elif idx % 2 == 0:
            _add_card(
                fig,
                0.505,
                fig_y - 0.044,
                0.460,
                0.088,
                facecolor=BG_SLATE,
                edgecolor="none",
                lw=0,
                radius=0.008,
                zorder=2,
            )

        cam_txt = f"#{r['priority_rank']} {CAMERA_LABELS[r['camera_id']]}"
        row_col = AMBER if is_top else NAVY
        fig.text(col_x[0], fig_y, cam_txt, fontsize=9.0, fontweight="bold", color=row_col, ha="left", va="center", zorder=3)
        fig.text(
            col_x[1],
            fig_y,
            f"{fmt_id_num(r['tidak_standar_share'] * 100, 2)}%",
            fontsize=8.9,
            fontweight="bold" if is_top else "normal",
            color=TEXT_BODY,
            ha="center",
            va="center",
            zorder=3,
        )
        fig.text(
            col_x[2],
            fig_y,
            f"{fmt_id_num(r['tidak_standar_per_min'], 2)}",
            fontsize=8.9,
            fontweight="bold" if is_top else "normal",
            color=CRIMSON if is_top else TEXT_BODY,
            ha="center",
            va="center",
            zorder=3,
        )
        fig.text(
            col_x[3],
            fig_y,
            f"{fmt_id_num(r['tidak_standar_exposure_mean'], 2)}",
            fontsize=8.9,
            fontweight="bold" if is_top else "normal",
            color=TEXT_BODY,
            ha="center",
            va="center",
            zorder=3,
        )
        fig.text(
            col_x[4],
            fig_y,
            f"{fmt_id_num(r['mean_rank'], 2)}",
            fontsize=8.9,
            fontweight="bold",
            color=row_col,
            ha="center",
            va="center",
            zorder=3,
        )

    # Bottom Footer Bar
    _add_card(
        fig,
        0.022,
        0.024,
        0.956,
        0.052,
        facecolor=NAVY,
        edgecolor=NAVY,
        lw=0.8,
        radius=0.010,
        zorder=2,
    )
    top = ranking[0]
    fig.text(
        0.036,
        0.050,
        (
            f"Rekomendasi Aksi: Fokuskan survei penertiban & audit penerangan pertama pada Pemda 2 "
            f"(skor {fmt_id_num(top['composite_priority_score'], 4)}, laju {fmt_id_num(top['tidak_standar_per_min'], 2)} TS/mnt, "
            f"paparan {fmt_id_num(top['tidak_standar_exposure_mean'], 2)} kend/frame), diikuti Bappenda 3 & Bappenda 2."
        ),
        fontsize=8.5,
        fontweight="bold",
        color="#F8FAFC",
        va="center",
        zorder=3,
    )

    fig.savefig(out_path, dpi=DPI, facecolor=BG_SLATE)
    plt.close(fig)


def main() -> None:
    with COMPARISON_JSON.open("r", encoding="utf-8") as f:
        comp = json.load(f)
    with SUMMARY_STATS_JSON.open("r", encoding="utf-8") as f:
        stats = json.load(f)
    df = pd.read_csv(TRACKS_CSV)

    outputs = [
        ("fig_quant_models_fps.png", lambda p: build_fig_quant_models_fps(comp, stats, p)),
        ("fig_quant_chisquare_prop.png", lambda p: build_fig_quant_chisquare_prop(stats, p)),
        ("fig_quant_exposure_mwu.png", lambda p: build_fig_quant_exposure_mwu(stats, df, p)),
        ("fig_quant_speed_rate.png", lambda p: build_fig_quant_speed_rate(stats, p)),
        ("fig_quant_survey_priority.png", lambda p: build_fig_quant_survey_priority(stats, p)),
    ]

    for filename, builder in outputs:
        out_path = PRESENTASI_DIR / filename
        builder(out_path)
        print(f"Generated: {out_path}")


if __name__ == "__main__":
    main()
