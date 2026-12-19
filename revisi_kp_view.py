"""Tampilan Streamlit Revisi-KP (Offline Distillation: Teacher v3 vs Student)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import base64
import html
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from media_server import LocalVideoServer
from revisi_kp_data import (
    APP_ROOT,
    COMPARISON_SUMMARY_FILENAME,
    COUNTING_BY_VIDEO_FILENAME,
    COUNTING_SUMMARY_FILENAME,
    COUNTING_TIMELINE_FILENAME,
    DEFAULT_QUANT_SUBDIR,
    DEFAULT_REVISI_KP_ARTIFACTS,
    DEFAULT_SPLIT_BY_CAMERA,
    EVENT_CLIP_MANIFEST_FILENAME,
    LOCAL_REVISI_KP_OUTPUTS,
    LOCAL_REVISI_KP_ROOT,
    MODEL_LABELS,
    MODEL_ORDER,
    NOT_AVAILABLE_LABEL,
    OVERLAY_MANIFEST_FILENAME,
    STATE_EMPTY,
    STATE_ERROR,
    STATE_PARTIAL,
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
    get_video_inference_stats,
    load_dashboard_bundle,
    resolve_bytetrack_root,
    resolve_revisi_kp_root,
)

PAGE_TITLE = "Perbandingan Model & Tracking CCTV — Kab. Bogor"
COMPARE_COMMAND = "python scripts/12_run_bytetrack_comparison.py"
QUANT_COMMAND = "python scripts/run_quantitative_stats.py"
QUANT_SUMMARY_FILENAME = "summary_stats.json"
QUANT_TRACKS_FILENAME = "tracks_summary.csv"
QUANT_POOLED_OPTION = "Semua Kamera (Pooled)"

CLASS_LABELS: dict[str, str] = {
    "Standar": "Standar",
    "TidakStandar": "TidakStandar",
}

FINGERPRINT_FILES: tuple[str, ...] = (
    COUNTING_SUMMARY_FILENAME,
    COUNTING_BY_VIDEO_FILENAME,
    COUNTING_TIMELINE_FILENAME,
    OVERLAY_MANIFEST_FILENAME,
    EVENT_CLIP_MANIFEST_FILENAME,
)

MAX_CROP_FILE_BYTES = 128 * 1024
MAX_TOTAL_CROP_BYTES = 4 * 1024 * 1024


SHORT_MODEL_LABELS: dict[str, str] = {
    "teacher_v3": "Teacher v3",
    "student_baseline": "Student Baseline",
    "student_distilled": "Response-Only KD",
    "student_distilled_feature_only": "Feature-Only KD",
    "student_distilled_hybrid": "Hybrid Feature+Response KD",
}

MODEL_PALETTE: dict[str, str] = {
    "Student Baseline": "#64748B",
    "Response-Only KD": "#3B82F6",
    "Feature-Only KD": "#F59E0B",
    "Hybrid Feature+Response KD": "#1F7A4D",
    "Teacher v3": "#0F172A",
}


def render_revisi_kp_dashboard(
    video_base_url: str | None,
    *,
    get_local_video_server: Callable[[], LocalVideoServer],
    build_remote_video_url: Callable[[str, object], str | None],
) -> None:
    """Render seluruh seksi dashboard Offline Distillation (2-Kelas Teacher v3 vs Student)."""
    bundle = load_cached_dashboard_bundle()
    render_header(bundle)
    if not render_state_notice(bundle):
        return
    tab_monitor, tab_perf, tab_evidence, tab_quant = st.tabs(
        [
            "Pemantauan Umum",
            "Performa & Efisiensi Model",
            "Bukti Visual & Ground Truth",
            "Analisis Kuantitatif & Survei",
        ]
    )
    with tab_monitor:
        render_general_monitoring_tab(
            bundle,
            video_base_url,
            get_local_video_server=get_local_video_server,
            build_remote_video_url=build_remote_video_url,
        )
    with tab_perf:
        render_perf_efficiency_tab(bundle)
    with tab_evidence:
        render_visual_evidence_tab(bundle)
    with tab_quant:
        render_quantitative_survey_tab(bundle)
    render_footer()


def render_general_monitoring_tab(
    bundle: DashboardBundle,
    video_base_url: str | None,
    *,
    get_local_video_server: Callable[[], LocalVideoServer],
    build_remote_video_url: Callable[[str, object], str | None],
) -> None:
    """Render Tab 1 Pemantauan Umum: Playback Video Overlay, Galeri Crop, dan Ringkasan Kamera."""
    render_playback(
        bundle,
        video_base_url,
        get_local_video_server=get_local_video_server,
        build_remote_video_url=build_remote_video_url,
    )
    st.divider()
    render_event_footage(bundle)
    st.divider()
    render_camera_section(bundle)


def _stat_item(key: str, path: Path) -> tuple[str, int | None, int | None]:
    try:
        stat = path.stat()
        return (key, stat.st_mtime_ns, stat.st_size)
    except OSError:
        return (key, None, None)


def bundle_fingerprint(
    root: Path,
    quant_root: Path | None = None,
) -> tuple[tuple[str, int | None, int | None], ...]:
    items: list[tuple[str, int | None, int | None]] = []
    for model_key in MODEL_ORDER:
        model_dir = root / model_key
        for filename in FINGERPRINT_FILES:
            items.append(_stat_item(f"{model_key}/{filename}", model_dir / filename))
    items.append(_stat_item(COMPARISON_SUMMARY_FILENAME, root / COMPARISON_SUMMARY_FILENAME))
    resolved_quant = (root.parent / DEFAULT_QUANT_SUBDIR) if quant_root is None else quant_root
    for quant_filename in (QUANT_SUMMARY_FILENAME, QUANT_TRACKS_FILENAME):
        items.append(_stat_item(f"{DEFAULT_QUANT_SUBDIR}/{quant_filename}", resolved_quant / quant_filename))
    outputs_root = root.parent
    ablation_root = outputs_root / "ablation"
    for abl_subpath in (
        "shared_split_hitl_v2_feature_only_kd/evaluation_table.csv",
        "shared_split_hitl_v2_hybrid_feature_kd/evaluation_summary.json",
    ):
        items.append(_stat_item(f"ablation/{abl_subpath}", ablation_root / abl_subpath))
    for extra_rel in (
        "model_footprint.json",
        "quantification_all_sources.json",
        "cv_evidence/panels_manifest.json",
        "cv_evidence/reflection_and_cv_proof.json",
    ):
        items.append(_stat_item(extra_rel, outputs_root / extra_rel))
    for curve_key, curve_rel in TRAINING_CURVE_SUBPATHS.items():
        items.append(_stat_item(f"curve/{curve_key}", outputs_root / curve_rel))
    return tuple(items)


@st.cache_data(ttl=30, show_spinner=False)
def _load_dashboard_bundle_cached(
    outputs_root_value: str,
    bytetrack_root_value: str,
    fingerprint: tuple,
) -> DashboardBundle:
    del fingerprint
    outputs_path = Path(outputs_root_value)
    return load_dashboard_bundle(
        bytetrack_root=Path(bytetrack_root_value),
        ablation_root=outputs_path / "ablation",
        outputs_root=outputs_path,
    )


def load_cached_dashboard_bundle() -> DashboardBundle:
    outputs_root = resolve_revisi_kp_root().resolve()
    bytetrack_root = resolve_bytetrack_root(outputs_root).resolve()
    return _load_dashboard_bundle_cached(
        str(outputs_root),
        str(bytetrack_root),
        bundle_fingerprint(bytetrack_root, outputs_root / DEFAULT_QUANT_SUBDIR),
    )


def render_header(bundle: DashboardBundle) -> None:
    del bundle
    st.title(PAGE_TITLE)
    st.caption(
        "1 track TidakStandar melintasi garis = 1 kendaraan unik; "
        "split resmi: test (Bappenda 2 — Lokasi Uji Model, PDAM 2 — Lokasi Uji Model)."
    )


def render_state_notice(bundle: DashboardBundle) -> bool:
    if bundle.state == STATE_EMPTY:
        st.warning(
            "Belum ada artefak perbandingan ByteTrack. Jalankan perintah berikut terlebih dahulu:\n\n"
            f"`{COMPARE_COMMAND}`"
        )
        return False
    if bundle.state == STATE_ERROR:
        st.error(f"Artefak ByteTrack ada tetapi gagal dibaca: {bundle.error_message}")
        return False
    if bundle.state == STATE_PARTIAL:
        missing_parts: list[str] = []
        for model_key in MODEL_ORDER:
            snap = bundle.models.get(model_key)
            if snap is None or snap.state == STATE_READY:
                continue
            label = MODEL_LABELS.get(model_key, model_key)
            if snap.missing_artifacts:
                missing_files = ", ".join(snap.missing_artifacts)
                missing_parts.append(f"{label} (hilang: {missing_files})")
            else:
                missing_parts.append(label)
        st.warning(
            "Artefak ByteTrack belum lengkap untuk semua model — belum siap: "
            + "; ".join(missing_parts)
            + f". Jalankan `{COMPARE_COMMAND}` untuk melengkapi."
        )
        return any(
            snap is not None and snap.state == STATE_READY
            for snap in bundle.models.values()
        )
    return True


def _model_crossing_test(bundle: DashboardBundle, model_key: str) -> int | None:
    snap = bundle.models.get(model_key)
    if snap is None or snap.state != STATE_READY or snap.summary is None:
        return None
    val = snap.summary.get("line_crossings_counted")
    return None if val is None else int(val)


def _safe_float(value: object, default: float) -> float:
    if value is None or pd.isna(value):
        return default
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    return numeric if math.isfinite(numeric) else default


def _finite_float_or_none(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _clean_finite_chart_df(df: pd.DataFrame | None, numeric_cols: Sequence[str]) -> pd.DataFrame:
    """Coerce numeric chart columns and drop rows with NaN/Inf so Vega-Lite never sees empty/infinite extents."""
    if df is None or df.empty:
        return pd.DataFrame()
    clean = df.copy()
    for col in numeric_cols:
        if col not in clean.columns:
            return pd.DataFrame()
        clean[col] = pd.to_numeric(clean[col], errors="coerce")
    mask = pd.Series(True, index=clean.index)
    for col in numeric_cols:
        vals = clean[col]
        mask &= vals.notna() & vals.map(lambda v: math.isfinite(float(v)))
    return clean.loc[mask].copy()


def _finite_domain(
    df: pd.DataFrame,
    cols: Sequence[str],
    *,
    zero_floor: bool = False,
    min_span: float = 1e-3,
    pad_ratio: float = 0.08,
    min_upper: float | None = None,
) -> list[float]:
    """Compute a finite [lo, hi] domain for quantitative Vega-Lite scales."""
    vals: list[float] = []
    for col in cols:
        if col in df.columns:
            vals.extend(float(v) for v in df[col].tolist() if v is not None and math.isfinite(float(v)))
    if not vals:
        return [0.0, max(1.0, float(min_upper or 1.0))]
    lo = min(vals)
    hi = max(vals)
    span = hi - lo
    if zero_floor:
        lo = 0.0 if lo >= 0.0 else lo - max(min_span, abs(span) * pad_ratio)
        hi = max(hi * (1.0 + pad_ratio), hi + min_span)
    else:
        pad = max(min_span, span * pad_ratio) if span > 0.0 else max(min_span, abs(lo) * 0.1, 0.1)
        lo = lo - pad if lo < 0.0 or lo > pad else max(0.0, lo - pad)
        hi = hi + pad
    if min_upper is not None:
        hi = max(hi, float(min_upper))
    if hi <= lo:
        hi = lo + max(min_span, 1.0)
    return [round(lo, 4), round(hi, 4)]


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
            fps_val = _finite_float_or_none(item["inference_fps"])
            ms_val = _finite_float_or_none(item["ms_per_frame"])
            if ms_val is None and fps_val is not None and fps_val > 0.0:
                ms_val = 1000.0 / fps_val
            speedup_val = _finite_float_or_none(item["speedup"])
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
        fps_chart_df = _clean_finite_chart_df(pd.DataFrame(chart_rows), ["FPS Inferensi"])
        if not fps_chart_df.empty:
            st.vega_lite_chart(
                fps_chart_df,
                {
                    "height": 210,
                    "mark": {"type": "bar", "cornerRadiusEnd": 4, "color": "#1F7A4D"},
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
                                "domain": _finite_domain(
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
        st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")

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
        st.dataframe(build_bytetrack_comparison_table(bundle), hide_index=True, width="stretch")

    with st.container(border=True):
        st.markdown("**(c) Mimicry Student vs Teacher v3**")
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
            st.info("Data mimicry Student vs Teacher v3 belum tersedia pada `comparison_summary.json`.")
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
            st.dataframe(pd.DataFrame(mimicry_rows), hide_index=True, width="stretch")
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
            st.dataframe(pd.DataFrame(cam_delta_rows), hide_index=True, width="stretch")


def _resolve_local_video_path(
    video_row: pd.Series, model_key: str, camera_id: str, *, with_standar: bool = False
) -> Path | None:
    rel_key = "video_relpath_with_standar" if with_standar else "video_relpath"
    path_key = "overlay_path_with_standar" if with_standar else "overlay_path"
    default_suffix = "_overlay_with_standar.mp4" if with_standar else "_overlay.mp4"

    raw_relpath = video_row.get(rel_key)
    relpath = (
        str(raw_relpath).strip().replace("\\", "/").lstrip("/")
        if pd.notna(raw_relpath) and str(raw_relpath).strip()
        else ""
    )
    raw_overlay = video_row.get(path_key)
    overlay_raw = (
        str(raw_overlay).strip().replace("\\", "/")
        if pd.notna(raw_overlay) and str(raw_overlay).strip()
        else ""
    )
    candidates: list[Path] = []
    if relpath and relpath.lower() != "nan":
        candidates.append(DEFAULT_REVISI_KP_ARTIFACTS / relpath)
        if relpath.startswith("revisi_kp/"):
            candidates.append(DEFAULT_REVISI_KP_ARTIFACTS / relpath[len("revisi_kp/") :])
    if overlay_raw and overlay_raw.lower() != "nan":
        p = Path(overlay_raw)
        if p.is_absolute():
            candidates.append(p)
        else:
            candidates.append(APP_ROOT / p)
            candidates.append(LOCAL_REVISI_KP_ROOT / p)
    candidates.append(
        LOCAL_REVISI_KP_OUTPUTS / "nb09_bytetrack" / model_key / "overlays" / f"{camera_id}{default_suffix}"
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _resolve_crop_path(raw_path: object) -> Path | None:
    text = str(raw_path or "").strip()
    if not text or text.lower() == "nan":
        return None
    normalized = text.replace("\\", "/")
    candidate = Path(normalized)
    if candidate.is_absolute():
        return candidate if candidate.is_file() else None
    check_paths: list[Path] = [APP_ROOT / normalized]
    if normalized.startswith("artifacts/revisi_kp/"):
        sub = normalized[len("artifacts/revisi_kp/") :]
        check_paths.append(LOCAL_REVISI_KP_OUTPUTS / sub)
        check_paths.append(resolve_revisi_kp_root() / sub)
    elif normalized.startswith("outputs/"):
        check_paths.append(LOCAL_REVISI_KP_ROOT / normalized)
        check_paths.append(DEFAULT_REVISI_KP_ARTIFACTS / normalized[len("outputs/") :])
    else:
        check_paths.append(resolve_revisi_kp_root() / normalized)
    for path in check_paths:
        if path.is_file():
            return path
    return check_paths[0]


def _first_ready_model_index(bundle: DashboardBundle) -> int:
    for idx, key in enumerate(MODEL_ORDER):
        snap = bundle.models.get(key)
        if snap is not None and snap.state == STATE_READY:
            return idx
    return 0


def _encode_crop_data_uri(
    path: Path | None,
    *,
    max_file_bytes: int = MAX_CROP_FILE_BYTES,
) -> tuple[str, int]:
    if path is None or not path.is_file():
        return "", 0
    suffix = path.suffix.lower()
    if suffix not in {".png", ".webp", ".jpg", ".jpeg"}:
        return "", 0
    mime = "image/png" if suffix == ".png" else ("image/webp" if suffix == ".webp" else "image/jpeg")
    try:
        file_size = path.stat().st_size
        if file_size <= 0 or file_size > max_file_bytes:
            return "", 0
        raw_bytes = path.read_bytes()
    except OSError:
        return "", 0
    encoded = base64.b64encode(raw_bytes).decode("ascii")
    return f"data:{mime};base64,{encoded}", len(raw_bytes)


def _serialize_timeline_events(
    video_timeline: pd.DataFrame,
    fps: float,
    *,
    event_clip_manifest: list[dict[str, Any]] | None = None,
    camera_id: str = "",
    video_stem: str = "",
) -> list[dict[str, Any]]:
    if video_timeline.empty:
        return []
    safe_fps = _safe_float(fps, 25.0)
    if safe_fps <= 0.0:
        safe_fps = 25.0
    crop_by_track: dict[int, str] = {}
    if event_clip_manifest:
        for item in event_clip_manifest:
            item_cam = str(item.get("camera_id", ""))
            item_stem = str(item.get("video_stem", ""))
            if video_stem and item_stem and item_stem != video_stem:
                continue
            if camera_id and item_cam and item_cam != camera_id:
                continue
            tid = item.get("track_id")
            raw_crop = item.get("crop_path")
            if tid is not None and raw_crop:
                crop_by_track[int(tid)] = str(raw_crop)

    frame_column = (
        "crossing_frame"
        if "crossing_frame" in video_timeline.columns
        else "frame_index"
    )
    sort_cols = [c for c in (frame_column, "track_id") if c in video_timeline.columns]
    ordered = video_timeline.sort_values(sort_cols) if sort_cols else video_timeline
    events: list[dict[str, Any]] = []
    total_crop_bytes = 0
    for _, row in ordered.iterrows():
        frame_index = int(row[frame_column]) if frame_column in row and pd.notna(row[frame_column]) else 0
        fallback_ts = frame_index / max(safe_fps, 1e-6)
        if "timestamp_seconds" in row and pd.notna(row["timestamp_seconds"]):
            ts_val = _safe_float(row["timestamp_seconds"], fallback_ts)
        elif "ts" in row and pd.notna(row["ts"]):
            ts_val = _safe_float(row["ts"], fallback_ts)
        else:
            ts_val = fallback_ts
        raw_class = row.get("class_name")
        class_name = str(raw_class) if pd.notna(raw_class) and str(raw_class).strip() else "TidakStandar"
        raw_dir = row.get("crossing_direction", row.get("direction"))
        direction = str(raw_dir) if pd.notna(raw_dir) and str(raw_dir).strip() else "down"
        score_val = _safe_float(row.get("score"), 0.0)
        track_id = int(row["track_id"]) if "track_id" in row and pd.notna(row["track_id"]) else 0
        crop_path = _resolve_crop_path(crop_by_track.get(track_id)) if track_id in crop_by_track else None
        crop_uri = ""
        if crop_path is not None and total_crop_bytes < MAX_TOTAL_CROP_BYTES:
            uri, byte_len = _encode_crop_data_uri(crop_path)
            if uri and total_crop_bytes + byte_len <= MAX_TOTAL_CROP_BYTES:
                crop_uri = uri
                total_crop_bytes += byte_len
        events.append(
            {
                "track_id": track_id,
                "class_name": class_name,
                "class_label": CLASS_LABELS.get(class_name, class_name),
                "frame": frame_index,
                "ts": round(ts_val, 3),
                "direction": direction,
                "score": round(score_val * 100.0, 1),
                "cropDataUri": crop_uri,
            }
        )
    return events


def build_realtime_playback_html(
    *,
    video_url: str,
    model_label: str,
    camera_id: str,
    camera_label: str = "",
    video_stem: str,
    fps: float,
    duration_seconds: float,
    events: list[dict[str, Any]],
    inference_fps: float | None = None,
    ms_per_frame: float | None = None,
    video_fps: float | None = None,
    show_standar_bbox: bool = False,
    initial_seek_seconds: float | None = None,
    pause_on_seek: bool = False,
) -> str:
    safe_fps = _safe_float(fps, 25.0)
    if safe_fps <= 0.0:
        safe_fps = 25.0
    safe_duration = _safe_float(duration_seconds, 0.0)
    display_cam = camera_label or camera_id
    display_video_fps = _safe_float(video_fps, safe_fps) if video_fps is not None else safe_fps
    inf_fps_val = _finite_float_or_none(inference_fps)
    ms_val = _finite_float_or_none(ms_per_frame)
    if ms_val is None and inf_fps_val is not None and inf_fps_val > 0.0:
        ms_val = 1000.0 / inf_fps_val
    inf_fps_text = f"{inf_fps_val:.1f}" if inf_fps_val is not None else NOT_AVAILABLE_LABEL
    ms_text = f"{ms_val:.1f}" if ms_val is not None else NOT_AVAILABLE_LABEL
    inf_badge_text = html.escape(f"Inferensi: {inf_fps_text} FPS ({ms_text} ms/frame)")
    vid_badge_text = html.escape(f"Video: {display_video_fps:.1f} fps (offline)")
    target_realtime_fps = 25.0
    if inf_fps_val is not None and inf_fps_val > 0.0:
        rt_ratio_text = f"{inf_fps_val:.1f} FPS ({inf_fps_val / target_realtime_fps:.2f}× real-time)"
        rt_status_text = (
            "Real-time OK (≥ 25 FPS)" if inf_fps_val >= target_realtime_fps else "Offline only (< 25 FPS)"
        )
        rt_status_cls = "realtime" if inf_fps_val >= target_realtime_fps else "offline"
    else:
        rt_ratio_text = f"{NOT_AVAILABLE_LABEL} (target 25.0 FPS)"
        rt_status_text = "FPS tidak tersedia"
        rt_status_cls = "offline"
    standar_legend = (
        '<span class="legend-item"><span class="swatch" style="background:#00A6D6;"></span>BBox biru = Standar (ditampilkan)</span>'
        if show_standar_bbox
        else '<span class="legend-item"><span class="swatch" style="background:transparent;border:1px solid #5A635E;"></span>BBox Standar disembunyikan (default)</span>'
    )
    seek_val = _finite_float_or_none(initial_seek_seconds)
    payload = {
        "videoUrl": video_url,
        "modelLabel": model_label,
        "cameraId": camera_id,
        "cameraLabel": display_cam,
        "videoStem": video_stem,
        "fps": safe_fps,
        "duration": safe_duration,
        "inferenceFpsNum": inf_fps_val,
        "targetRealtimeFps": target_realtime_fps,
        "initialSeekSeconds": seek_val,
        "pauseOnSeek": bool(pause_on_seek),
        "events": events,
    }
    payload_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    safe_title = html.escape(f"{model_label} — {display_cam}")
    return f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8" />
<style>
  :root {{
    --accent: #1F7A4D;
    --accent-soft: #E8F3ED;
    --bg: #FFFFFF;
    --surface: #F4F6F5;
    --border: #DCE2DF;
    --text: #1A1D1B;
    --muted: #5A635E;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: transparent;
    color: var(--text);
    line-height: 1.4;
  }}
  .layout {{
    display: grid;
    grid-template-columns: 1.55fr 1fr;
    gap: 16px;
    align-items: start;
  }}
  @media (max-width: 920px) {{
    .layout {{ grid-template-columns: 1fr; }}
  }}
  .panel {{
    background: var(--bg);
    border: 1px solid var(--border);
    padding: 16px;
  }}
  .toolbar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 12px;
  }}
  .title-block {{
    font-size: 14px;
    font-weight: 600;
    color: var(--text);
  }}
  .meta-line {{
    font-size: 12px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }}
  .badge-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 4px;
  }}
  .header-badge {{
    display: inline-block;
    font-size: 11px;
    font-variant-numeric: tabular-nums;
    padding: 2px 8px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--text);
    border-radius: 999px;
  }}
  .header-badge.accent {{
    border-color: var(--accent);
    background: var(--accent-soft);
    color: var(--accent);
    font-weight: 600;
  }}
  .speed-select {{
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--text);
    padding: 4px 8px;
    font-size: 12px;
    font-variant-numeric: tabular-nums;
  }}
  video {{
    width: 100%;
    max-height: 450px;
    background: #111312;
    display: block;
  }}
  .progress-wrap {{
    margin-top: 8px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    font-size: 12px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }}
  .fps-monitor {{
    margin-top: 10px;
    border: 1px solid var(--border);
    background: var(--surface);
    padding: 10px 12px;
    font-variant-numeric: tabular-nums;
  }}
  .fps-monitor-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 8px;
  }}
  .fps-monitor-title {{
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    color: var(--text);
  }}
  .fps-monitor-status {{
    font-size: 11px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
    border: 1px solid var(--border);
  }}
  .fps-monitor-status.realtime {{
    background: var(--accent-soft);
    border-color: var(--accent);
    color: var(--accent);
  }}
  .fps-monitor-status.offline {{
    background: #FDF2F2;
    border-color: #D93025;
    color: #B42318;
  }}
  .fps-monitor-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    margin-bottom: 8px;
  }}
  .fps-stat {{
    background: var(--bg);
    border: 1px solid var(--border);
    padding: 6px 8px;
  }}
  .fps-stat-label {{
    font-size: 10px;
    color: var(--muted);
    margin-bottom: 2px;
  }}
  .fps-stat-value {{
    font-size: 12px;
    font-weight: 700;
    color: var(--text);
  }}
  .fps-bar-track {{
    width: 100%;
    height: 6px;
    background: #E2E7E4;
    overflow: hidden;
    margin-bottom: 6px;
  }}
  .fps-bar-fill {{
    height: 100%;
    width: 0%;
    transition: width 120ms linear;
  }}
  .fps-bar-fill.realtime {{
    background: var(--accent);
  }}
  .fps-bar-fill.offline {{
    background: #D93025;
  }}
  .fps-monitor-note {{
    font-size: 11px;
    color: var(--muted);
  }}
  .legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    margin-top: 10px;
    padding-top: 10px;
    border-top: 1px solid var(--border);
    font-size: 12px;
    color: var(--muted);
  }}
  .legend-item {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }}
  .swatch {{
    width: 11px;
    height: 11px;
    display: inline-block;
  }}
  .metrics-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    margin-bottom: 12px;
  }}
  .metric-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    padding: 10px 12px;
  }}
  .metric-card.pulse {{
    border-color: var(--accent);
    background: var(--accent-soft);
  }}
  .metric-label {{
    font-size: 11px;
    color: var(--muted);
    margin-bottom: 4px;
  }}
  .metric-value {{
    font-size: 24px;
    font-weight: 700;
    color: var(--text);
    font-variant-numeric: tabular-nums;
    line-height: 1.15;
  }}
  .metric-sub {{
    font-size: 11px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
    margin-top: 2px;
  }}
  .status-strip {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12px;
    color: var(--muted);
    margin-bottom: 10px;
    font-variant-numeric: tabular-nums;
  }}
  .live-banner {{
    border: 1px solid var(--border);
    background: var(--surface);
    padding: 8px 10px;
    font-size: 12px;
    color: var(--muted);
    margin-bottom: 12px;
    min-height: 36px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    font-variant-numeric: tabular-nums;
  }}
  .live-banner.active {{
    border-color: var(--accent);
    background: var(--accent-soft);
    color: var(--text);
    font-weight: 500;
  }}
  .feed-header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 8px;
  }}
  .feed-title {{
    font-size: 13px;
    font-weight: 600;
  }}
  .feed-tabs {{
    display: inline-flex;
    border: 1px solid var(--border);
  }}
  .feed-tab {{
    border: none;
    background: var(--surface);
    color: var(--muted);
    padding: 4px 8px;
    font-size: 11px;
    cursor: pointer;
  }}
  .feed-tab.active {{
    background: var(--accent);
    color: #FFFFFF;
  }}
  .feed-wrap {{
    max-height: 295px;
    overflow-y: auto;
    border: 1px solid var(--border);
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
    font-variant-numeric: tabular-nums;
  }}
  thead th {{
    position: sticky;
    top: 0;
    background: var(--surface);
    color: var(--muted);
    font-weight: 600;
    text-align: left;
    padding: 7px 8px;
    border-bottom: 1px solid var(--border);
  }}
  tbody tr {{
    border-bottom: 1px solid var(--border);
    cursor: pointer;
  }}
  tbody tr:hover {{
    background: var(--surface);
  }}
  tbody tr.recent {{
    background: var(--accent-soft);
  }}
  tbody td {{
    padding: 6px 8px;
    white-space: nowrap;
  }}
  .empty-row {{
    text-align: center;
    color: var(--muted);
    padding: 18px 8px !important;
    cursor: default;
  }}
  .jump-hint {{
    font-size: 11px;
    color: var(--muted);
    margin-top: 8px;
  }}
  tbody tr.selected {{
    outline: 1.5px solid var(--accent);
    background: var(--accent-soft);
  }}
  .seg-toggle {{
    display: inline-flex;
    border: 1px solid var(--border);
    border-radius: 6px;
    overflow: hidden;
    background: var(--surface);
  }}
  .seg-btn {{
    border: none;
    background: transparent;
    color: var(--text);
    padding: 5px 10px;
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
  }}
  .seg-btn.active {{
    background: var(--accent);
    color: #FFFFFF;
  }}
  .crop-modal-backdrop {{
    position: fixed;
    inset: 0;
    background: rgba(15, 23, 20, 0.56);
    display: none;
    align-items: center;
    justify-content: center;
    padding: 16px;
    z-index: 50;
  }}
  .crop-modal-backdrop.open {{
    display: flex;
  }}
  .crop-modal {{
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 10px;
    width: min(560px, 100%);
    box-shadow: 0 18px 42px rgba(0, 0, 0, 0.24);
    overflow: hidden;
  }}
  .crop-modal-header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 12px 16px;
    background: var(--surface);
    border-bottom: 1px solid var(--border);
  }}
  .crop-modal-title {{
    font-size: 14px;
    font-weight: 600;
    color: var(--text);
  }}
  .crop-modal-close {{
    border: none;
    background: transparent;
    color: var(--muted);
    font-size: 20px;
    line-height: 1;
    cursor: pointer;
    padding: 2px 6px;
    border-radius: 4px;
  }}
  .crop-modal-close:hover {{
    background: #E2E7E4;
    color: var(--text);
  }}
  .crop-modal-body {{
    display: grid;
    grid-template-columns: 1.15fr 1fr;
    gap: 16px;
    padding: 16px;
    align-items: start;
  }}
  @media (max-width: 540px) {{
    .crop-modal-body {{ grid-template-columns: 1fr; }}
  }}
  .crop-img-box {{
    background: #141715;
    border-radius: 8px;
    min-height: 220px;
    max-height: 270px;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    padding: 8px;
  }}
  .crop-img-box img {{
    width: 100%;
    height: 240px;
    object-fit: contain;
    border-radius: 4px;
    image-rendering: auto;
  }}
  .crop-img-empty {{
    color: #CBD4CF;
    font-size: 12px;
    text-align: center;
    padding: 16px;
  }}
  .crop-meta {{
    display: flex;
    flex-direction: column;
    gap: 8px;
    font-size: 12.5px;
  }}
  .crop-meta-row {{
    display: flex;
    justify-content: space-between;
    gap: 8px;
    border-bottom: 1px solid #EEF2F0;
    padding-bottom: 5px;
  }}
  .crop-meta-label {{
    color: var(--muted);
  }}
  .crop-meta-val {{
    color: var(--text);
    font-weight: 600;
    text-align: right;
    font-variant-numeric: tabular-nums;
  }}
  .crop-modal-footer {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 10px 16px 14px;
    border-top: 1px solid var(--border);
    flex-wrap: wrap;
  }}
  .modal-actions {{
    display: flex;
    gap: 8px;
  }}
  .modal-btn {{
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--text);
    border-radius: 6px;
    padding: 6px 11px;
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
  }}
  .modal-btn.primary {{
    background: var(--accent);
    border-color: var(--accent);
    color: #FFFFFF;
  }}
  .modal-btn:hover {{
    filter: brightness(0.96);
  }}
  .video-fallback {{
    margin-top: 8px;
    padding: 10px 12px;
    border-radius: 6px;
    border: 1px solid #F5C2C7;
    background: #FFF5F5;
    color: #842029;
    font-size: 12px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }}
  .video-fallback.stalled {{
    border-color: #FDE68A;
    background: #FFFBEB;
    color: #92400E;
  }}
  .video-fallback-actions {{
    display: inline-flex;
    flex-wrap: wrap;
    gap: 6px;
  }}
  .video-fallback-btn {{
    display: inline-block;
    border: 1px solid currentColor;
    background: #FFFFFF;
    color: inherit;
    border-radius: 5px;
    padding: 4px 9px;
    font-size: 11px;
    font-weight: 600;
    text-decoration: none;
    cursor: pointer;
  }}
</style>
</head>
<body>
<div class="layout">
  <div class="panel">
    <div class="toolbar">
      <div>
        <div class="title-block">{safe_title}</div>
        <div class="meta-line" id="videoClock">Detik 0.0 / {safe_duration:.1f}</div>
        <div class="badge-row">
          <span class="header-badge accent">{inf_badge_text}</span>
          <span class="header-badge">{vid_badge_text}</span>
        </div>
      </div>
      <select id="speedSelect" class="speed-select" aria-label="Kecepatan putar">
        <option value="0.5">0.5x</option>
        <option value="1" selected>1.0x</option>
        <option value="1.5">1.5x</option>
        <option value="2">2.0x</option>
      </select>
    </div>
    <video id="overlayVideo" controls playsinline preload="metadata" crossorigin="anonymous"></video>
    <div id="videoFallback" class="video-fallback" style="display:none;" role="status">
      <span id="videoFallbackMsg"></span>
      <div class="video-fallback-actions">
        <button type="button" id="videoRetryBtn" class="video-fallback-btn">Muat ulang</button>
        <a id="videoFallbackLink" class="video-fallback-btn" target="_blank" rel="noopener noreferrer" style="display:none;">Buka / Unduh Video Langsung</a>
      </div>
    </div>
    <div class="progress-wrap">
      <span>Penghitung bertambah sinkron saat track TidakStandar melewati garis kuning.</span>
      <span>Total video: {len(events)} crossing</span>
    </div>
    <div class="fps-monitor" id="fpsMonitor">
      <div class="fps-monitor-head">
        <span class="fps-monitor-title">Live FPS Monitor · Target 25 FPS</span>
        <span class="fps-monitor-status {rt_status_cls}" id="fpsMonitorStatus">{html.escape(rt_status_text)}</span>
      </div>
      <div class="fps-monitor-grid">
        <div class="fps-stat">
          <div class="fps-stat-label">Inferensi vs Real-Time</div>
          <div class="fps-stat-value" id="fpsRatioVal">{html.escape(rt_ratio_text)}</div>
        </div>
        <div class="fps-stat">
          <div class="fps-stat-label">Frame Diproses (frameIdx)</div>
          <div class="fps-stat-value" id="fpsFrameVal">0 frame</div>
        </div>
        <div class="fps-stat">
          <div class="fps-stat-label">Waktu Inferensi vs Video</div>
          <div class="fps-stat-value" id="fpsElapsedVal">0.00 dtk vs 0.00 dtk</div>
        </div>
      </div>
      <div class="fps-bar-track">
        <div class="fps-bar-fill {rt_status_cls}" id="fpsBarFill"></div>
      </div>
      <div class="fps-monitor-note" id="fpsMonitorNote">Putar video untuk melihat simulasi kecepatan inferensi per frame.</div>
    </div>
    <div class="legend">
      <span class="legend-item"><span class="swatch" style="background:#FF3B30;"></span>BBox merah = TidakStandar (dihitung saat crossing)</span>
      {standar_legend}
      <span class="legend-item"><span class="swatch" style="background:#FFDC00;"></span>Garis kuning = garis hitung virtual</span>
    </div>
  </div>

  <div class="panel">
    <div class="metrics-grid">
      <div class="metric-card" id="cardTotal">
        <div class="metric-label">Crossing terhitung</div>
        <div class="metric-value" id="valTotal">0</div>
        <div class="metric-sub">dari {len(events)}</div>
      </div>
      <div class="metric-card" id="cardDown">
        <div class="metric-label">Arah turun</div>
        <div class="metric-value" id="valDown">0</div>
        <div class="metric-sub">crossing</div>
      </div>
      <div class="metric-card" id="cardUp">
        <div class="metric-label">Arah naik</div>
        <div class="metric-value" id="valUp">0</div>
        <div class="metric-sub">crossing</div>
      </div>
    </div>

    <div class="status-strip">
      <span id="nextEventHint">Event berikutnya: —</span>
      <span id="totalVideoHint">Video: {html.escape(video_stem)}</span>
    </div>

    <div class="live-banner" id="liveBanner">
      <span>Menunggu track TidakStandar melewati garis hitung...</span>
    </div>

    <div class="feed-header">
      <span class="feed-title">Log pelintasan garis</span>
      <div class="feed-tabs">
        <button type="button" id="tabPassed" class="feed-tab active">Sudah lewat</button>
        <button type="button" id="tabAll" class="feed-tab">Semua event</button>
      </div>
    </div>

    <div class="feed-wrap">
      <table>
        <thead>
          <tr>
            <th>#</th>
            <th>Detik</th>
            <th>Track</th>
            <th>Kelas</th>
            <th>Arah</th>
            <th>Skor</th>
          </tr>
        </thead>
        <tbody id="feedBody"></tbody>
      </table>
    </div>
    <div class="jump-hint">Klik baris log untuk menjeda video dan langsung melihat foto crop.</div>
  </div>
</div>

<div class="crop-modal-backdrop" id="cropModalBackdrop" role="dialog" aria-modal="true" aria-labelledby="cropModalTitle">
  <div class="crop-modal">
    <div class="crop-modal-header">
      <span class="crop-modal-title" id="cropModalTitle">Foto Kendaraan</span>
      <button type="button" class="crop-modal-close" id="cropModalClose" aria-label="Tutup">&times;</button>
    </div>
    <div class="crop-modal-body">
      <div class="crop-img-box" id="cropImgBox">
        <img id="cropModalImg" alt="Foto crop kendaraan" />
        <div class="crop-img-empty" id="cropImgEmpty" style="display:none;">Foto crop tidak tersedia untuk track ini.</div>
      </div>
      <div class="crop-meta">
        <div class="crop-meta-row"><span class="crop-meta-label">Track ID</span><span class="crop-meta-val" id="metaTrackId">—</span></div>
        <div class="crop-meta-row"><span class="crop-meta-label">Kelas</span><span class="crop-meta-val" id="metaClass">—</span></div>
        <div class="crop-meta-row"><span class="crop-meta-label">Lokasi CCTV</span><span class="crop-meta-val" id="metaCamera">{html.escape(display_cam)}</span></div>
        <div class="crop-meta-row"><span class="crop-meta-label">Waktu / Frame</span><span class="crop-meta-val" id="metaTimeFrame">—</span></div>
        <div class="crop-meta-row"><span class="crop-meta-label">Arah</span><span class="crop-meta-val" id="metaDir">—</span></div>
        <div class="crop-meta-row"><span class="crop-meta-label">Skor</span><span class="crop-meta-val" id="metaConf">—</span></div>
      </div>
    </div>
    <div class="crop-modal-footer">
      <div class="seg-toggle" id="modalMaskToggle" role="group" aria-label="Mode foto crop" style="display:none;">
        <button type="button" id="modalBtnMask" class="seg-btn active">Dengan highlight</button>
        <button type="button" id="modalBtnRaw" class="seg-btn">Foto asli</button>
      </div>
      <div class="modal-actions">
        <button type="button" class="modal-btn primary" id="modalJumpPlay">Lompat &amp; Putar</button>
        <button type="button" class="modal-btn" id="modalDismiss">Tutup (Tetap Jeda)</button>
      </div>
    </div>
  </div>
</div>

<script>
const DATA = {payload_json};
const video = document.getElementById("overlayVideo");
const videoClock = document.getElementById("videoClock");
const valTotal = document.getElementById("valTotal");
const valDown = document.getElementById("valDown");
const valUp = document.getElementById("valUp");
const cardTotal = document.getElementById("cardTotal");
const nextEventHint = document.getElementById("nextEventHint");
const liveBanner = document.getElementById("liveBanner");
const feedBody = document.getElementById("feedBody");
const speedSelect = document.getElementById("speedSelect");
const tabPassed = document.getElementById("tabPassed");
const tabAll = document.getElementById("tabAll");
const videoFallback = document.getElementById("videoFallback");
const videoFallbackMsg = document.getElementById("videoFallbackMsg");
const videoRetryBtn = document.getElementById("videoRetryBtn");
const videoFallbackLink = document.getElementById("videoFallbackLink");
const fpsMonitorStatus = document.getElementById("fpsMonitorStatus");
const fpsRatioVal = document.getElementById("fpsRatioVal");
const fpsFrameVal = document.getElementById("fpsFrameVal");
const fpsElapsedVal = document.getElementById("fpsElapsedVal");
const fpsBarFill = document.getElementById("fpsBarFill");
const fpsMonitorNote = document.getElementById("fpsMonitorNote");

const cropModalBackdrop = document.getElementById("cropModalBackdrop");
const cropModalTitle = document.getElementById("cropModalTitle");
const cropModalImg = document.getElementById("cropModalImg");
const cropImgEmpty = document.getElementById("cropImgEmpty");
const metaTrackId = document.getElementById("metaTrackId");
const metaClass = document.getElementById("metaClass");
const metaTimeFrame = document.getElementById("metaTimeFrame");
const metaDir = document.getElementById("metaDir");
const metaConf = document.getElementById("metaConf");
const modalMaskToggle = document.getElementById("modalMaskToggle");
const cropModalClose = document.getElementById("cropModalClose");
const modalDismiss = document.getElementById("modalDismiss");
const modalJumpPlay = document.getElementById("modalJumpPlay");

const events = DATA.events || [];
let feedMode = "passed";
let lastCountedIndex = -1;
let lastRenderedSignature = "";
let pulseTimeout = null;
let selectedSeq = null;
let activeModalEvent = null;
let stallTimer = null;

function clearStallTimer() {{
  if (stallTimer !== null) {{
    clearTimeout(stallTimer);
    stallTimer = null;
  }}
}}

function showVideoFallback(message, isError) {{
  if (!videoFallback || !videoFallbackMsg) return;
  videoFallbackMsg.textContent = message;
  videoFallback.classList.toggle("stalled", !isError);
  videoFallback.style.display = "flex";
  if (videoFallbackLink) {{
    const url = DATA.videoUrl || "";
    const lowerUrl = String(url).toLowerCase();
    const isRemote = lowerUrl.startsWith("http://") || lowerUrl.startsWith("https://");
    if (isRemote) {{
      videoFallbackLink.href = url;
      videoFallbackLink.style.display = "inline-block";
    }} else {{
      videoFallbackLink.removeAttribute("href");
      videoFallbackLink.style.display = "none";
    }}
  }}
}}

function hideVideoFallback() {{
  clearStallTimer();
  if (videoFallback) {{
    videoFallback.style.display = "none";
  }}
}}

function armStallTimer() {{
  clearStallTimer();
  stallTimer = setTimeout(() => {{
    if (video.readyState < 2 && !video.error) {{
      showVideoFallback("Koneksi ke server video lambat/tersendat. Menunggu buffer atau buka video langsung.", false);
    }}
  }}, 12000);
}}

function formatClock(sec) {{
  const total = Math.max(0, Math.floor(sec));
  const m = Math.floor(total / 60);
  const s = total % 60;
  return String(m).padStart(2, "0") + ":" + String(s).padStart(2, "0");
}}

function renderModalImage() {{
  if (!activeModalEvent) return;
  modalMaskToggle.style.display = "none";
  const src = activeModalEvent.cropDataUri || "";
  if (src) {{
    cropModalImg.src = src;
    cropModalImg.style.display = "block";
    cropImgEmpty.style.display = "none";
  }} else {{
    cropModalImg.removeAttribute("src");
    cropModalImg.style.display = "none";
    cropImgEmpty.style.display = "block";
  }}
}}

function openCropModal(ev) {{
  if (!ev) return;
  video.pause();
  activeModalEvent = ev;
  cropModalTitle.textContent = "Foto Kendaraan — T" + ev.track_id;
  metaTrackId.textContent = "T" + ev.track_id;
  metaClass.textContent = ev.class_label;
  metaTimeFrame.textContent = formatClock(ev.ts) + " (" + ev.ts.toFixed(1) + " dtk · Frame " + ev.frame + ")";
  metaDir.textContent = String(ev.direction);
  metaConf.textContent = ev.score.toFixed(1) + "%";
  renderModalImage();
  cropModalBackdrop.classList.add("open");
}}

function closeCropModal() {{
  cropModalBackdrop.classList.remove("open");
  activeModalEvent = null;
}}

cropModalClose.addEventListener("click", closeCropModal);
modalDismiss.addEventListener("click", closeCropModal);
cropModalBackdrop.addEventListener("click", (e) => {{
  if (e.target === cropModalBackdrop) closeCropModal();
}});
document.addEventListener("keydown", (e) => {{
  if (e.key === "Escape" && cropModalBackdrop.classList.contains("open")) {{
    closeCropModal();
  }}
}});
modalJumpPlay.addEventListener("click", () => {{
  if (!activeModalEvent) return;
  const targetTime = Math.max(0, activeModalEvent.ts - 0.6);
  closeCropModal();
  video.currentTime = targetTime;
  video.play().catch(() => {{}});
  updateDisplay(true);
}});

function applyInitialSeek() {{
  if (typeof DATA.initialSeekSeconds === "number" && Number.isFinite(DATA.initialSeekSeconds)) {{
    const maxTime = Number.isFinite(video.duration) ? Math.max(0, video.duration - 0.05) : DATA.initialSeekSeconds;
    video.currentTime = Math.min(Math.max(0, DATA.initialSeekSeconds), maxTime);
    if (DATA.pauseOnSeek) {{
      video.pause();
    }}
  }}
  updateDisplay(true);
}}

function loadActiveVideoSource() {{
  if (!DATA.videoUrl) {{
    showVideoFallback("URL video belum tersedia.", true);
    return;
  }}
  hideVideoFallback();
  armStallTimer();
  video.addEventListener("loadedmetadata", applyInitialSeek, {{ once: true }});
  video.src = DATA.videoUrl;
  video.load();
  if (video.readyState >= 1) {{
    applyInitialSeek();
  }}
}}

loadActiveVideoSource();

speedSelect.addEventListener("change", () => {{
  video.playbackRate = parseFloat(speedSelect.value || "1");
}});

tabPassed.addEventListener("click", () => {{
  feedMode = "passed";
  tabPassed.classList.add("active");
  tabAll.classList.remove("active");
  updateDisplay(true);
}});

tabAll.addEventListener("click", () => {{
  feedMode = "all";
  tabAll.classList.add("active");
  tabPassed.classList.remove("active");
  updateDisplay(true);
}});

function upperBoundByTime(currentTime) {{
  let lo = 0;
  let hi = events.length;
  while (lo < hi) {{
    const mid = (lo + hi) >> 1;
    if (events[mid].ts <= currentTime + 0.02) {{
      lo = mid + 1;
    }} else {{
      hi = mid;
    }}
  }}
  return lo;
}}

function triggerPulse() {{
  cardTotal.classList.add("pulse");
  if (pulseTimeout) clearTimeout(pulseTimeout);
  pulseTimeout = setTimeout(() => {{
    cardTotal.classList.remove("pulse");
  }}, 500);
}}

function setBannerSpans(...texts) {{
  liveBanner.textContent = "";
  for (const text of texts) {{
    const span = document.createElement("span");
    span.textContent = text;
    liveBanner.appendChild(span);
  }}
}}

function renderFeed(passedCount, currentTime) {{
  const sourceList = feedMode === "passed"
    ? events.slice(0, passedCount).map((e, idx) => ({{ ...e, seq: idx + 1 }})).reverse()
    : events.map((e, idx) => ({{ ...e, seq: idx + 1 }}));

  if (sourceList.length === 0) {{
    const emptyTr = document.createElement("tr");
    const emptyTd = document.createElement("td");
    emptyTd.colSpan = 6;
    emptyTd.className = "empty-row";
    emptyTd.textContent = "Belum ada track melewati garis hingga detik ini.";
    emptyTr.appendChild(emptyTd);
    feedBody.textContent = "";
    feedBody.appendChild(emptyTr);
    return;
  }}

  const visibleRows = sourceList.slice(0, 120);
  const fragment = document.createDocumentFragment();
  for (const ev of visibleRows) {{
    const tr = document.createElement("tr");
    tr.className = "feed-item";
    if (selectedSeq === ev.seq) {{
      tr.className = "feed-item selected";
    }} else if (ev.ts <= currentTime + 0.02 && currentTime - ev.ts <= 2.5) {{
      tr.className = "feed-item recent";
    }}
    const cells = [
      String(ev.seq),
      ev.ts.toFixed(1) + " dtk",
      "T" + ev.track_id,
      String(ev.class_label),
      String(ev.direction),
      ev.score.toFixed(1) + "%",
    ];
    for (const cellText of cells) {{
      const td = document.createElement("td");
      td.textContent = cellText;
      tr.appendChild(td);
    }}
    tr.addEventListener("click", () => {{
      selectedSeq = ev.seq;
      video.pause();
      video.currentTime = ev.ts;
      openCropModal(ev);
      updateDisplay(true);
    }});
    fragment.appendChild(tr);
  }}
  feedBody.textContent = "";
  feedBody.appendChild(fragment);
}}

function updateLiveFpsMonitor(now) {{
  const videoFps = (typeof DATA.fps === "number" && Number.isFinite(DATA.fps) && DATA.fps > 0) ? DATA.fps : 25;
  const targetFps = (typeof DATA.targetRealtimeFps === "number" && Number.isFinite(DATA.targetRealtimeFps) && DATA.targetRealtimeFps > 0) ? DATA.targetRealtimeFps : 25;
  const infFps = (typeof DATA.inferenceFpsNum === "number" && Number.isFinite(DATA.inferenceFpsNum) && DATA.inferenceFpsNum > 0) ? DATA.inferenceFpsNum : null;
  const frameIdx = Math.max(0, Math.round(now * videoFps));
  fpsFrameVal.textContent = String(frameIdx) + " frame";

  if (infFps === null) {{
    fpsRatioVal.textContent = "n/a (target " + targetFps.toFixed(1) + " FPS)";
    fpsElapsedVal.textContent = "n/a vs " + now.toFixed(2) + " dtk";
    fpsMonitorStatus.textContent = "FPS tidak tersedia";
    fpsMonitorStatus.className = "fps-monitor-status offline";
    fpsBarFill.className = "fps-bar-fill offline";
    fpsBarFill.style.width = "0%";
    fpsMonitorNote.textContent = "Statistik FPS inferensi belum tersedia untuk video ini.";
    return;
  }}

  const rtRatio = infFps / targetFps;
  const simInferSec = frameIdx / infFps;
  const isRealtime = infFps >= targetFps;
  const pct = Math.min(100, Math.max(4, rtRatio * 100));

  fpsRatioVal.textContent = infFps.toFixed(1) + " FPS (" + rtRatio.toFixed(2) + "× real-time)";
  fpsElapsedVal.textContent = simInferSec.toFixed(2) + " dtk vs " + now.toFixed(2) + " dtk";
  fpsMonitorStatus.textContent = isRealtime ? "Real-time OK (≥ 25 FPS)" : "Offline only (< 25 FPS)";
  fpsMonitorStatus.className = "fps-monitor-status " + (isRealtime ? "realtime" : "offline");
  fpsBarFill.className = "fps-bar-fill " + (isRealtime ? "realtime" : "offline");
  fpsBarFill.style.width = pct.toFixed(1) + "%";

  if (isRealtime) {{
    fpsMonitorNote.textContent = "Sanggup live: " + frameIdx + " frame selesai dalam " + simInferSec.toFixed(2) + " dtk (lebih cepat dari " + now.toFixed(2) + " dtk video).";
  }} else {{
    const lagSec = Math.max(0, simInferSec - now);
    fpsMonitorNote.textContent = "Tidak sanggup live: butuh " + simInferSec.toFixed(2) + " dtk untuk memproses " + now.toFixed(2) + " dtk video (tertinggal " + lagSec.toFixed(2) + " dtk).";
  }}
}}

function updateDisplay(forceFeed) {{
  const now = Number.isFinite(video.currentTime) ? video.currentTime : 0;
  videoClock.textContent = "Detik " + now.toFixed(1) + " / " + DATA.duration.toFixed(1);
  updateLiveFpsMonitor(now);

  const passedCount = upperBoundByTime(now);
  let downCount = 0;
  let upCount = 0;
  for (let i = 0; i < passedCount; i++) {{
    if (events[i].direction === "up") upCount++;
    else downCount++;
  }}

  valTotal.textContent = String(passedCount);
  valDown.textContent = String(downCount);
  valUp.textContent = String(upCount);

  if (passedCount < events.length) {{
    const nxt = events[passedCount];
    nextEventHint.textContent = "Berikutnya: " + nxt.ts.toFixed(1) + " dtk (T" + nxt.track_id + ")";
  }} else {{
    nextEventHint.textContent = "Seluruh event video selesai";
  }}

  if (passedCount > 0) {{
    const latest = events[passedCount - 1];
    const age = now - latest.ts;
    if (age >= -0.05 && age <= 2.5) {{
      liveBanner.className = "live-banner active";
      setBannerSpans(
        "Baru terhitung: T" + latest.track_id + " · " + latest.class_label + " (" + latest.direction + ")",
        latest.ts.toFixed(1) + " dtk · " + latest.score.toFixed(1) + "%"
      );
    }} else {{
      liveBanner.className = "live-banner";
      setBannerSpans(
        "Terakhir melintas: T" + latest.track_id + " · " + latest.class_label,
        latest.ts.toFixed(1) + " dtk"
      );
    }}
  }} else {{
    liveBanner.className = "live-banner";
    setBannerSpans("Menunggu track TidakStandar melewati garis hitung...");
  }}

  if (passedCount > lastCountedIndex && lastCountedIndex >= 0 && passedCount - lastCountedIndex <= 3) {{
    triggerPulse();
  }}
  lastCountedIndex = passedCount;

  const sig = feedMode + ":" + passedCount;
  if (forceFeed || sig !== lastRenderedSignature) {{
    lastRenderedSignature = sig;
    renderFeed(passedCount, now);
  }}
}}

let rafId = null;

function stopLoop() {{
  if (rafId !== null) {{
    cancelAnimationFrame(rafId);
    rafId = null;
  }}
}}

function tick() {{
  rafId = null;
  updateDisplay(false);
  if (!video.paused && !video.ended) {{
    rafId = requestAnimationFrame(tick);
  }}
}}

video.addEventListener("play", () => {{
  stopLoop();
  rafId = requestAnimationFrame(tick);
}});
video.addEventListener("pause", () => {{
  stopLoop();
  updateDisplay(false);
}});
video.addEventListener("ended", () => {{
  stopLoop();
  updateDisplay(false);
}});
video.addEventListener("timeupdate", () => updateDisplay(false));
video.addEventListener("seeked", () => updateDisplay(true));
video.addEventListener("loadeddata", hideVideoFallback);
video.addEventListener("canplay", hideVideoFallback);
video.addEventListener("playing", hideVideoFallback);
video.addEventListener("waiting", armStallTimer);
video.addEventListener("stalled", () => {{
  if (video.readyState < 3) {{
    showVideoFallback("Jaringan ke server video tersendat. Anda dapat menunggu atau membuka video langsung.", false);
  }}
}});
video.addEventListener("error", () => {{
  clearStallTimer();
  showVideoFallback("Video gagal dimuat (jaringan terputus/CORS atau format tidak didukung).", true);
}});
if (videoRetryBtn) {{
  videoRetryBtn.addEventListener("click", loadActiveVideoSource);
}}

updateDisplay(true);
</script>
</body>
</html>
"""


def render_playback(
    bundle: DashboardBundle,
    video_base_url: str | None,
    *,
    get_local_video_server: Callable[[], LocalVideoServer],
    build_remote_video_url: Callable[[str, object], str | None],
) -> None:
    st.subheader("Playback overlay & timeline pelintasan")
    sel_cols = st.columns([1, 1], gap="medium")
    selected_model = sel_cols[0].selectbox(
        "Model",
        options=list(MODEL_ORDER),
        index=_first_ready_model_index(bundle),
        format_func=lambda k: MODEL_LABELS.get(k, k),
        key="rk_playback_model",
    )
    snapshot: CountingSnapshot | None = bundle.models.get(selected_model)
    if snapshot is None or snapshot.state != STATE_READY or not snapshot.overlay_manifest:
        st.info(
            f"Video overlay belum tersedia untuk {MODEL_LABELS.get(selected_model, selected_model)}."
        )
        return

    manifest_frame = pd.DataFrame(snapshot.overlay_manifest)
    if manifest_frame.empty or "camera_id" not in manifest_frame.columns:
        st.info("Manifest overlay kosong.")
        return

    counted_splits = ("test",)
    if snapshot.summary:
        raw_splits = snapshot.summary.get("counted_splits")
        if isinstance(raw_splits, list) and raw_splits:
            counted_splits = tuple(str(s) for s in raw_splits)

    if "split" in manifest_frame.columns:
        split_series = manifest_frame["split"].where(
            manifest_frame["split"].notna(),
            manifest_frame["camera_id"].map(lambda c: DEFAULT_SPLIT_BY_CAMERA.get(str(c), "unknown")),
        )
    else:
        split_series = manifest_frame["camera_id"].map(
            lambda c: DEFAULT_SPLIT_BY_CAMERA.get(str(c), "unknown")
        )
    test_cams = sorted(
        manifest_frame.loc[split_series.isin(counted_splits), "camera_id"].unique().tolist()
    )
    other_cams = sorted(
        set(manifest_frame["camera_id"].unique().tolist()) - set(test_cams)
    )
    camera_options = [*test_cams, *other_cams]
    if not camera_options:
        st.info("Tidak ada titik CCTV pada manifest overlay.")
        return

    selected_camera = sel_cols[1].selectbox(
        "Titik CCTV",
        options=camera_options,
        index=0,
        format_func=format_camera_label,
        key="rk_playback_camera",
    )
    show_standar_bbox = st.toggle(
        "Tampilkan bbox Standar",
        value=False,
        key="rk_show_standar_bbox",
        help="Default nonaktif (hanya TidakStandar). Aktifkan untuk memuat video overlay dengan bbox Standar.",
    )

    cam_rows = manifest_frame[manifest_frame["camera_id"] == selected_camera]
    video_row = cam_rows.iloc[0]
    cam_label = format_camera_label(str(selected_camera))
    raw_split = video_row.get("split") if "split" in manifest_frame.columns else None
    split_name = (
        str(raw_split)
        if pd.notna(raw_split) and str(raw_split).strip()
        else DEFAULT_SPLIT_BY_CAMERA.get(str(selected_camera), "unknown")
    )
    if split_name not in counted_splits:
        st.info(
            f"Titik CCTV **{cam_label}** (`{selected_camera}`) berada pada split `{split_name}` "
            "(mode presentasi/inspeksi, bukan angka resmi evaluasi test)."
        )

    active_show_standar = show_standar_bbox
    if video_base_url:
        raw_standar_rel = video_row.get("video_relpath_with_standar")
        standar_rel = (
            str(raw_standar_rel).strip()
            if pd.notna(raw_standar_rel)
            and str(raw_standar_rel).strip()
            and str(raw_standar_rel).strip().lower() != "nan"
            else ""
        )
        raw_default_rel = video_row.get("video_relpath")
        default_rel = (
            str(raw_default_rel).strip()
            if pd.notna(raw_default_rel)
            and str(raw_default_rel).strip()
            and str(raw_default_rel).strip().lower() != "nan"
            else f"revisi_kp/{selected_model}/{selected_camera}_overlay.mp4"
        )
        if show_standar_bbox and standar_rel:
            relpath = standar_rel
        else:
            if show_standar_bbox and not standar_rel:
                st.info(
                    "Video overlay dengan bbox Standar (`_overlay_with_standar.mp4`) belum tersedia di manifest; "
                    "menampilkan overlay default."
                )
                active_show_standar = False
            relpath = default_rel
        video_url = build_remote_video_url(video_base_url, relpath)
        if not video_url:
            st.warning("Manifest video tidak memuat `video_relpath` untuk mode cloud streaming.")
            return
    else:
        overlay_path = _resolve_local_video_path(
            video_row, selected_model, str(selected_camera), with_standar=show_standar_bbox
        )
        if overlay_path is None and show_standar_bbox:
            fallback_path = _resolve_local_video_path(
                video_row, selected_model, str(selected_camera), with_standar=False
            )
            if fallback_path is not None:
                st.info(
                    "Video overlay dengan bbox Standar (`_overlay_with_standar.mp4`) belum tersedia secara lokal; "
                    "menampilkan overlay default."
                )
                overlay_path = fallback_path
                active_show_standar = False
        if overlay_path is None:
            st.info(
                "Video overlay lokal belum ditemukan. Untuk deployment Streamlit Cloud, tambahkan "
                "`VIDEO_BASE_URL` di **App Settings → Secrets** yang mengarah ke HuggingFace Dataset "
                "berisi subfolder `revisi_kp/<model_key>/<camera_id>_overlay.mp4` (lihat `README.md`)."
            )
            return
        if not bool(video_row.get("overlay_h264", True)):
            st.caption(
                "Video overlay lokal menggunakan codec `mp4v` (bukan H.264); "
                "jika tidak terputar di browser, konversi ke H.264 atau gunakan `VIDEO_BASE_URL`."
            )
        video_url = get_local_video_server().register(overlay_path)

    raw_stem = video_row.get("video_stem")
    video_stem = str(raw_stem) if pd.notna(raw_stem) and str(raw_stem).strip() else str(selected_camera)
    fps = _safe_float(video_row.get("fps"), 25.0)
    if fps <= 0.0:
        fps = 25.0
    duration_seconds = _safe_float(video_row.get("duration_seconds"), 0.0)
    inf_fps, ms_per_frame, csv_video_fps = get_video_inference_stats(
        snapshot, str(selected_camera), video_stem
    )
    badge_video_fps = fps if video_row.get("fps") is not None else csv_video_fps

    if snapshot.timeline_frame is not None and not snapshot.timeline_frame.empty:
        timeline_df = snapshot.timeline_frame
        if "video_stem" in timeline_df.columns:
            video_timeline = timeline_df[timeline_df["video_stem"] == video_stem].copy()
        else:
            video_timeline = timeline_df[timeline_df["camera_id"] == selected_camera].copy()
    else:
        video_timeline = pd.DataFrame()

    events = _serialize_timeline_events(
        video_timeline,
        fps,
        event_clip_manifest=snapshot.event_clip_manifest,
        camera_id=str(selected_camera),
        video_stem=video_stem,
    )

    player_html = build_realtime_playback_html(
        video_url=video_url,
        model_label=MODEL_LABELS.get(selected_model, selected_model),
        camera_id=str(selected_camera),
        camera_label=cam_label,
        video_stem=video_stem,
        fps=fps,
        duration_seconds=duration_seconds,
        events=events,
        inference_fps=inf_fps,
        ms_per_frame=ms_per_frame,
        video_fps=badge_video_fps,
        show_standar_bbox=active_show_standar,
    )
    if hasattr(st, "iframe"):
        st.iframe(player_html, height=790)
    else:
        components.html(player_html, height=790, scrolling=False)
    if (
        video_base_url
        and isinstance(video_url, str)
        and video_url.startswith(("http://", "https://"))
    ):
        st.link_button("Buka / Unduh Video Langsung", video_url)


def render_event_footage(bundle: DashboardBundle) -> None:
    st.subheader("Galeri crop event TidakStandar")
    st.caption("Crop bbox kendaraan TidakStandar saat melintasi garis hitung.")

    sel_cols = st.columns(2, gap="medium")
    selected_model = sel_cols[0].selectbox(
        "Model",
        options=list(MODEL_ORDER),
        index=_first_ready_model_index(bundle),
        format_func=lambda k: MODEL_LABELS.get(k, k),
        key="rk_gallery_model",
    )
    snapshot: CountingSnapshot | None = bundle.models.get(selected_model)
    if snapshot is None or snapshot.state != STATE_READY or not snapshot.event_clip_manifest:
        st.info(
            f"Crop event belum tersedia untuk {MODEL_LABELS.get(selected_model, selected_model)}."
        )
        return

    clips = pd.DataFrame(snapshot.event_clip_manifest)
    if clips.empty or "camera_id" not in clips.columns:
        st.info("Tidak ada event crossing yang terekam untuk model ini.")
        return

    cameras = sorted(clips["camera_id"].dropna().unique().tolist())
    selected_camera = sel_cols[1].selectbox(
        "Titik CCTV",
        options=["Semua titik", *cameras],
        index=0,
        format_func=lambda c: "Semua titik" if c == "Semua titik" else format_camera_label(str(c)),
        key="rk_gallery_camera",
    )

    filtered = clips if selected_camera == "Semua titik" else clips[clips["camera_id"] == selected_camera]
    filtered = filtered.reset_index(drop=True)
    if filtered.empty:
        st.info("Tidak ada event untuk titik CCTV tersebut.")
        return

    st.caption(f"{len(filtered)} event tersedia.")
    render_event_gallery(filtered)


def render_event_gallery(filtered: pd.DataFrame) -> None:
    detail_tab, grid_tab = st.tabs(["Detail event", "Grid 8 × 8"])
    with detail_tab:
        if "rk_gallery_index" not in st.session_state or st.session_state.rk_gallery_index >= len(filtered):
            st.session_state.rk_gallery_index = 0
        selected_index = int(st.session_state.rk_gallery_index)
        selected_clip = filtered.iloc[selected_index]
        crop_path = _resolve_crop_path(selected_clip.get("crop_path"))

        img_col, meta_col = st.columns([1.25, 1], gap="large")
        with img_col:
            if crop_path is not None and crop_path.is_file():
                st.image(
                    str(crop_path),
                    caption=f"Track T{selected_clip.get('track_id', 0)} · {selected_clip.get('class_name', 'TidakStandar')}",
                    width="stretch",
                )
            else:
                st.warning(f"Crop belum ditemukan: `{crop_path}`.")
        with meta_col:
            st.markdown(f"**Track ID:** T{selected_clip.get('track_id', NOT_AVAILABLE_LABEL)}")
            st.write(f"**Kelas:** {selected_clip.get('class_name', NOT_AVAILABLE_LABEL)}")
            cam_val = selected_clip.get("camera_id")
            cam_display = format_camera_label(str(cam_val)) if pd.notna(cam_val) else NOT_AVAILABLE_LABEL
            st.write(f"**Titik CCTV:** {cam_display}")
            st.write(f"**Split:** {selected_clip.get('split', NOT_AVAILABLE_LABEL)}")
            ts_val = selected_clip.get("timestamp_seconds")
            ts_text = f"{float(ts_val):.2f} dtk" if pd.notna(ts_val) else NOT_AVAILABLE_LABEL
            st.write(f"**Timestamp:** {ts_text}")
            st.write(f"**Frame crossing:** {selected_clip.get('crossing_frame', NOT_AVAILABLE_LABEL)}")
            st.write(f"**Arah:** {selected_clip.get('crossing_direction', NOT_AVAILABLE_LABEL)}")
            score_val = selected_clip.get("mean_score", selected_clip.get("score"))
            score_text = f"{float(score_val) * 100:.1f}%" if pd.notna(score_val) else NOT_AVAILABLE_LABEL
            st.write(f"**Skor rata-rata:** {score_text}")

            prev_col, next_col = st.columns(2)
            if prev_col.button("← Sebelumnya", disabled=selected_index == 0, width="stretch", key="rk_prev_btn"):
                st.session_state.rk_gallery_index = max(0, selected_index - 1)
                st.rerun()
            if next_col.button("Berikutnya →", disabled=selected_index >= len(filtered) - 1, width="stretch", key="rk_next_btn"):
                st.session_state.rk_gallery_index = min(len(filtered) - 1, selected_index + 1)
                st.rerun()

    with grid_tab:
        page_count = max(1, (len(filtered) - 1) // 64 + 1)
        page = st.number_input(
            "Halaman grid",
            min_value=1,
            max_value=page_count,
            value=1,
            step=1,
            key="rk_gallery_grid_page",
        )
        page_frame = filtered.iloc[(int(page) - 1) * 64 : int(page) * 64]
        st.caption(f"Menampilkan {len(page_frame)} crop pada halaman {int(page)}/{page_count}.")
        for start in range(0, len(page_frame), 8):
            cols = st.columns(8, gap="small")
            for col, (_, item) in zip(cols, page_frame.iloc[start : start + 8].iterrows()):
                item_path = _resolve_crop_path(item.get("crop_path"))
                with col:
                    if item_path is not None and item_path.is_file():
                        st.image(
                            str(item_path),
                            caption=f"T{item.get('track_id', 0)} · {format_camera_label(str(item.get('camera_id', '')))}",
                            width="stretch",
                        )


def render_camera_section(bundle: DashboardBundle) -> None:
    st.subheader("Perbandingan lintas kamera (5 titik CCTV)")
    cam_df = build_camera_comparison_table(bundle).copy()
    if "camera_id" in cam_df.columns:
        cam_df["camera_id"] = cam_df["camera_id"].map(format_camera_label)
        cam_df = cam_df.rename(columns={"camera_id": "Titik CCTV", "split": "Split", "status": "Status"})
    st.dataframe(cam_df, hide_index=True, width="stretch")
    st.caption(
        "Titik CCTV berstatus `di luar split hitung (<split>)` berasal dari split `train` atau `val`; "
        "tetap ditampilkan untuk transparansi cakupan, sedangkan angka resmi hanya dihitung pada split `test` "
        "(Bappenda 2 — Lokasi Uji Model, PDAM 2 — Lokasi Uji Model)."
    )


def _resolve_revisi_artifact(relpath: str) -> Path | None:
    clean = str(relpath or "").strip().replace("\\", "/").lstrip("/")
    if not clean:
        return None
    for base in (resolve_revisi_kp_root(), DEFAULT_REVISI_KP_ARTIFACTS, LOCAL_REVISI_KP_OUTPUTS):
        candidate = base / clean
        if candidate.is_file():
            return candidate
    return None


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
            val_df = _clean_finite_chart_df(curve_df[["epoch", *val_cols]], ["epoch"])
            val_df = val_df.dropna(subset=val_cols, how="all").set_index("epoch")
            if not val_df.empty:
                st.line_chart(val_df, height=200)
        if "train_loss" in curve_df.columns:
            loss_df = _clean_finite_chart_df(curve_df[["epoch", "train_loss"]], ["epoch", "train_loss"]).set_index("epoch")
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
        metric_df = _clean_finite_chart_df(curve_df[["epoch", *yolo_metric_cols]], ["epoch", *yolo_metric_cols])
        if not metric_df.empty:
            st.line_chart(metric_df.set_index("epoch"), height=200)
    if yolo_loss_cols:
        loss_df = _clean_finite_chart_df(curve_df[["epoch", *yolo_loss_cols]], ["epoch", *yolo_loss_cols])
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

    t_params_m = _safe_float(teacher.get("params_total"), 172_250_626.0) / 1e6
    s_params_m = _safe_float(summary.get("student_params"), 2_605_126.0) / 1e6
    param_red = _safe_float(summary.get("param_reduction_factor"), 66.12)
    param_pct = _safe_float(summary.get("param_reduction_pct"), 98.49)
    t_mb = _safe_float(teacher.get("dir_size_mb_decimal"), 689.85)
    s_mb_range = summary.get("student_disk_mb_decimal_range") or [5.5, 5.5]
    s_mb = _safe_float(s_mb_range[0] if isinstance(s_mb_range, list) and s_mb_range else 5.5, 5.5)
    disk_red = _safe_float(summary.get("disk_reduction_factor_avg"), 125.39)

    hybrid_map50: float | None = None
    if bundle.kd_ablation_5model is not None and not bundle.kd_ablation_5model.empty:
        matched = bundle.kd_ablation_5model[
            bundle.kd_ablation_5model["model"] == "Hybrid Feature+Response KD"
        ]
        if not matched.empty:
            hybrid_map50 = _finite_float_or_none(matched.iloc[0].get("mAP50"))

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
        st.info("Artefak `model_footprint.json` belum ditemukan; menampilkan ringkasan standar.")
        return

    teacher_stack = pkg.get("teacher_inference_stack", {}) if isinstance(pkg, dict) else {}
    student_stack = pkg.get("student_edge_stack", {}) if isinstance(pkg, dict) else {}
    footprint_rows: list[dict[str, str]] = [
        {
            "Komponen / Model": str(teacher.get("label", "Teacher v3 (Grounding DINO-tiny)")),
            "Arsitektur / Stack": str(teacher.get("architecture", "Swin-T + BERT + DETR")),
            "Parameter": _format_int_id(teacher.get("params_total")),
            "Ukuran Bobot": f"{t_mb:.2f} MB".replace(".", ","),
            "Kompresi": "1,0× (acuan)",
            "Runtime": str(teacher_stack.get("runtime", "PyTorch + CUDA + Transformers")),
        }
    ]
    for s_key in ("student_baseline", "student_distilled", "student_distilled_feature_only", "student_distilled_hybrid"):
        s_info = students.get(s_key, {})
        if not isinstance(s_info, dict) or not s_info:
            continue
        p_comp = _safe_float(s_info.get("param_compression_vs_teacher"), param_red)
        d_comp = _safe_float(s_info.get("disk_compression_vs_teacher"), disk_red)
        s_size = _safe_float(s_info.get("size_mb_decimal"), s_mb)
        footprint_rows.append(
            {
                "Komponen / Model": str(s_info.get("label", MODEL_LABELS.get(s_key, s_key))),
                "Arsitektur / Stack": str(s_info.get("architecture", "YOLO11n")),
                "Parameter": _format_int_id(s_info.get("params_total")),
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
    st.dataframe(pd.DataFrame(footprint_rows), hide_index=True, width="stretch")


def render_training_curves_5model(bundle: DashboardBundle) -> None:
    st.subheader("Kurva Pelatihan & Validasi 5 Model (Per Epoch)")
    curves_by_model = _all_training_curves(bundle)
    present_keys = [k for k in MODEL_ORDER if k in curves_by_model and not curves_by_model[k].empty]
    if not present_keys:
        st.info("Kurva pelatihan belum tersedia di `artifacts/revisi_kp/`.")
        return

    combined_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, str]] = []
    for model_key in present_keys:
        df = curves_by_model[model_key]
        short_name = SHORT_MODEL_LABELS.get(model_key, MODEL_LABELS.get(model_key, model_key))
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
                _finite_float_or_none(df[loss_col].dropna().iloc[-1])
                if loss_col in df.columns and not df[loss_col].dropna().empty
                else None
            )
            loss_label = f"{final_loss:.4f} (train_loss)" if final_loss is not None else NOT_AVAILABLE_LABEL
        else:
            box_val = (
                _finite_float_or_none(df["train/box_loss"].dropna().iloc[-1])
                if "train/box_loss" in df.columns and not df["train/box_loss"].dropna().empty
                else None
            )
            cls_val = (
                _finite_float_or_none(df["train/cls_loss"].dropna().iloc[-1])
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
                "Final Val mAP@50": _format_decimal(final_map, 4),
                "Final Train Loss": loss_label,
            }
        )

    left_col, right_col = st.columns([1.25, 1.0], gap="medium")
    with left_col:
        combined_df = _clean_finite_chart_df(pd.DataFrame(combined_rows), ["Epoch", "Val mAP@50"])
        if not combined_df.empty:
            epoch_domain = _finite_domain(combined_df, ["Epoch"], zero_floor=False, min_span=1.0, pad_ratio=0.02)
            map_domain = _finite_domain(combined_df, ["Val mAP@50"], zero_floor=False, min_span=0.02, pad_ratio=0.08)
            st.vega_lite_chart(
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
                                "domain": list(MODEL_PALETTE.keys()),
                                "range": list(MODEL_PALETTE.values()),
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
        st.dataframe(pd.DataFrame(summary_rows), hide_index=True, width="stretch")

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


def render_visual_evidence_tab(bundle: DashboardBundle) -> None:
    """Render Tab 3 Bukti Visual & Ground Truth dengan switcher 1-layar fokus."""
    ev_view = st.radio(
        "Tampilan Bukti Visual",
        options=[
            "Inferensi 5 Model vs Ground Truth",
            "Bukti CV: Refleksi, ROI & Deduplikasi",
        ],
        horizontal=True,
        label_visibility="collapsed",
        key="rk_evidence_view",
    )
    if ev_view == "Inferensi 5 Model vs Ground Truth":
        render_visual_panels_explorer(bundle)
    else:
        render_reflection_and_cv_proof(bundle)


def render_visual_panels_explorer(bundle: DashboardBundle) -> None:
    st.subheader("Perbandingan Visual Inferensi 5 Model vs Ground Truth")
    manifest = bundle.cv_panels_manifest if isinstance(bundle.cv_panels_manifest, dict) else None
    panels = manifest.get("panels") if manifest else None
    if not isinstance(panels, list) or not panels:
        st.info("Artefak panel visual (`cv_evidence/panels_manifest.json`) belum tersedia.")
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
    conf_thresh = _safe_float(manifest.get("conf_threshold"), 0.25)
    st.caption(
        f"Frame: `{panel.get('frame_stem', NOT_AVAILABLE_LABEL)}` | "
        f"Split: `{panel.get('split', NOT_AVAILABLE_LABEL)}` | "
        f"Resolusi asli: {panel.get('source_width', '?')}×{panel.get('source_height', '?')} | "
        f"Ambang visualisasi: conf ≥ {conf_thresh:.2f}"
    )

    panel_path = _resolve_revisi_artifact(str(panel.get("panel_relpath", "")))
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
        mean_conf = _finite_float_or_none(entry.get("mean_conf"))
        rows.append(
            {
                "Sumber / Model": label,
                "Standar": _format_int_id(entry.get("Standar")),
                "TidakStandar": _format_int_id(entry.get("TidakStandar")),
                "Total BBox": _format_int_id(tot),
                "Selisih vs GT": delta_gt,
                "Mean Conf": f"{mean_conf:.3f}" if mean_conf is not None else NOT_AVAILABLE_LABEL,
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def render_reflection_and_cv_proof(bundle: DashboardBundle) -> None:
    st.subheader("Bukti CV: Audit Refleksi Cahaya, Pembagian ROI & Deduplikasi")
    proof = bundle.reflection_cv_proof if isinstance(bundle.reflection_cv_proof, dict) else None
    if not proof:
        st.info("Artefak `cv_evidence/reflection_and_cv_proof.json` belum tersedia.")
        return

    models_5 = proof.get("shared_split_5model_comparison") or []
    prog_3 = proof.get("teacher_v1_to_v3_progression") or []

    min_trigger_label = NOT_AVAILABLE_LABEL
    if models_5:
        best_refl = min(
            models_5,
            key=lambda m: _safe_float((m.get("reflection_audit") or {}).get("reflection_trigger_rate"), 1.0),
        )
        min_rate = _safe_float((best_refl.get("reflection_audit") or {}).get("reflection_trigger_rate"), 0.0) * 100.0
        min_trigger_label = f"{best_refl.get('model', '')}: {min_rate:.2f}%".replace(".", ",")

    kpi_cols = st.columns(4, gap="medium")
    kpi_cols[0].metric("Frame Uji Bersama", _format_int_id(proof.get("test_frames")), delta="Bappenda 2 & PDAM 2", delta_color="off", border=True)
    kpi_cols[1].metric("GT Kotak Refleksi", _format_int_id(proof.get("reflection_gt_boxes")), delta="Pantulan cahaya di jalan basah", delta_color="off", border=True)
    kpi_cols[2].metric("Trigger Refleksi Terendah", min_trigger_label, delta="Dari 829 kotak refleksi GT", delta_color="off", border=True)
    if len(prog_3) >= 2:
        v1_map = _safe_float(prog_3[0].get("mAP50"), 0.0)
        v3_map = _safe_float(prog_3[-1].get("mAP50"), 0.0)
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
            trig_pct = _safe_float(ra.get("reflection_trigger_rate"), 0.0) * 100.0
            fp_share_pct = _safe_float(ra.get("reflection_share_of_fp"), 0.0) * 100.0
            model_name = str(item.get("model", ""))
            refl_chart_rows.append({"Model": model_name, "Metrik": "Trigger Rate Refleksi (%)", "Persen": round(trig_pct, 2)})
            refl_chart_rows.append({"Model": model_name, "Metrik": "Porsi FP dari Refleksi (%)", "Persen": round(fp_share_pct, 2)})
            refl_table_rows.append(
                {
                    "Model": model_name,
                    "mAP@50": _format_decimal(item.get("mAP50"), 4),
                    "Total Prediksi": _format_int_id(ra.get("total_predictions")),
                    "Total FP": _format_int_id(ra.get("total_fp")),
                    "FP di Refleksi": _format_int_id(ra.get("fp_on_reflection")),
                    "Porsi FP Refleksi": f"{fp_share_pct:.2f}%",
                    "Trigger Rate Refleksi": f"{trig_pct:.2f}%",
                    "FPS": format_fps(item.get("fps")),
                }
            )
        c_left, c_right = st.columns([1.0, 1.35], gap="medium")
        with c_left:
            refl_df = _clean_finite_chart_df(pd.DataFrame(refl_chart_rows), ["Persen"])
            if not refl_df.empty:
                st.vega_lite_chart(
                    refl_df,
                    {
                        "height": 230,
                        "mark": {"type": "bar", "cornerRadiusEnd": 3},
                        "encoding": {
                            "y": {"field": "Model", "type": "nominal", "sort": list(MODEL_PALETTE.keys()), "title": None},
                            "yOffset": {"field": "Metrik"},
                            "x": {
                                "field": "Persen",
                                "type": "quantitative",
                                "title": "Persentase (%)",
                                "scale": {"domain": _finite_domain(refl_df, ["Persen"], zero_floor=True, min_upper=10.0)},
                            },
                            "color": {
                                "field": "Metrik",
                                "type": "nominal",
                                "scale": {"range": ["#1F7A4D", "#D97706"]},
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
            st.dataframe(pd.DataFrame(refl_table_rows), hide_index=True, width="stretch")

    if prog_3:
        st.divider()
        st.markdown("**2. Progresi Teacher Grounding DINO (`v1 → v2 → v3`) via Human-in-the-Loop**")
        prog_chart_rows: list[dict[str, Any]] = []
        prog_table_rows: list[dict[str, str]] = []
        for item in prog_3:
            ra = item.get("reflection_audit") or {}
            model_name = str(item.get("model", ""))
            prog_chart_rows.append({"Tahap": model_name, "Metrik": "mAP@50", "Nilai": round(_safe_float(item.get("mAP50"), 0.0), 4)})
            prog_chart_rows.append({"Tahap": model_name, "Metrik": "F1 Macro", "Nilai": round(_safe_float(item.get("f1_macro"), 0.0), 4)})
            prog_table_rows.append(
                {
                    "Tahap Teacher": model_name,
                    "mAP@50": _format_decimal(item.get("mAP50"), 4),
                    "Standar AP@50": _format_decimal(item.get("Standar_ap50"), 4),
                    "TidakStandar AP@50": _format_decimal(item.get("TidakStandar_ap50"), 4),
                    "F1 Macro": _format_decimal(item.get("f1_macro"), 4),
                    "Total Class FP": _format_int_id(item.get("total_class_fp")),
                    "FP Refleksi": _format_int_id(ra.get("fp_on_reflection")),
                }
            )
        p_left, p_right = st.columns([0.95, 1.35], gap="medium")
        with p_left:
            prog_df = _clean_finite_chart_df(pd.DataFrame(prog_chart_rows), ["Nilai"])
            if not prog_df.empty:
                st.vega_lite_chart(
                    prog_df,
                    {
                        "height": 200,
                        "mark": {"type": "bar", "cornerRadiusEnd": 3},
                        "encoding": {
                            "x": {"field": "Tahap", "type": "nominal", "sort": None, "title": None},
                            "xOffset": {"field": "Metrik"},
                            "y": {
                                "field": "Nilai",
                                "type": "quantitative",
                                "scale": {"domain": _finite_domain(prog_df, ["Nilai"], zero_floor=True, min_upper=0.7)},
                            },
                            "color": {"field": "Metrik", "type": "nominal", "scale": {"range": ["#0F172A", "#1F7A4D"]}},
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
            st.dataframe(pd.DataFrame(prog_table_rows), hide_index=True, width="stretch")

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
            img_path = _resolve_revisi_artifact(str(relpath))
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

    chart_df = _clean_finite_chart_df(df, ["mAP50"])
    if not chart_df.empty:
        chart_df["mAP50_label"] = chart_df["mAP50"].map(lambda v: f"{float(v):.4f}")

    table_rows: list[dict[str, str]] = []
    for _, row in df.iterrows():
        table_rows.append(
            {
                "Model": str(row["model"]),
                "mAP@50": _format_decimal(row.get("mAP50"), 4),
                "mAP@50-95": _format_decimal(row.get("mAP50_95"), 4),
                "Precision": _format_decimal(row.get("precision"), 4),
                "Recall": _format_decimal(row.get("recall"), 4),
                "F1": _format_decimal(row.get("f1"), 4),
                "FPS": format_fps(row.get("fps")),
            }
        )

    left_col, right_col = st.columns([1.05, 1.35], gap="medium")
    with left_col:
        if not chart_df.empty:
            model_order = [str(m) for m in df["model"].tolist()]
            max_map50 = max(0.50, float(chart_df["mAP50"].max()) * 1.15)
            st.vega_lite_chart(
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
                            "mark": {"type": "bar", "cornerRadiusEnd": 4},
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
                                            "#64748B",
                                            "#3B82F6",
                                            "#F59E0B",
                                            "#1F7A4D",
                                            "#0F172A",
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
        st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")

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

        st.dataframe(pd.DataFrame(quality_rows), hide_index=True, width="stretch")
        st.caption("Ambang confidence terpilih (`selected_thresholds`):")
        st.dataframe(pd.DataFrame(threshold_rows), hide_index=True, width="stretch")


def _short_camera_label(camera_id: str) -> str:
    return format_camera_label(camera_id).split(" — ")[0]


def _format_int_id(value: object) -> str:
    if value is None or pd.isna(value):
        return NOT_AVAILABLE_LABEL
    try:
        return f"{int(value):,}".replace(",", ".")
    except (TypeError, ValueError):
        return NOT_AVAILABLE_LABEL


def _format_decimal(value: object, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return NOT_AVAILABLE_LABEL
    try:
        num = float(value)
    except (TypeError, ValueError):
        return NOT_AVAILABLE_LABEL
    if not math.isfinite(num):
        return NOT_AVAILABLE_LABEL
    return f"{num:.{digits}f}"


def _format_p_value(value: object) -> str:
    if value is None or pd.isna(value):
        return NOT_AVAILABLE_LABEL
    try:
        num = float(value)
    except (TypeError, ValueError):
        return NOT_AVAILABLE_LABEL
    if not math.isfinite(num):
        return NOT_AVAILABLE_LABEL
    if num < 1e-4:
        return f"{num:.2e}"
    return f"{num:.4f}"


def _select_quant_camera(
    per_camera: dict[str, Any], *, key: str, label: str
) -> tuple[str | None, str]:
    cam_by_label = {_short_camera_label(cid): cid for cid in per_camera}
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
    u_stat = _safe_float(mw_stats.get("u_statistic"), float("nan"))
    r_rb = _safe_float(mw_stats.get("rank_biserial_r"), float("nan"))
    p_text = _format_p_value(mw_stats.get("p_value"))

    m_cols = st.columns(4, gap="medium")
    m_cols[0].metric(
        "Mann-Whitney U",
        f"{u_stat:,.1f}".replace(",", "_").replace(".", ",").replace("_", ".") if math.isfinite(u_stat) else NOT_AVAILABLE_LABEL,
        border=True,
    )
    m_cols[1].metric("p-value", p_text, border=True)
    m_cols[2].metric(
        "Rank-Biserial r (r_rb)",
        _format_decimal(r_rb, 4),
        border=True,
    )
    m_cols[3].metric(
        "Median (TS vs Standar)",
        f"{_format_decimal(ts_stats.get('median'), digits)} vs {_format_decimal(std_stats.get('median'), digits)}",
        border=True,
    )

    group_rows = []
    for class_name, stats_dict in (("TidakStandar", ts_stats), ("Standar", std_stats)):
        q25 = _format_decimal(stats_dict.get("q25"), digits)
        q75 = _format_decimal(stats_dict.get("q75"), digits)
        mean_txt = _format_decimal(stats_dict.get("mean"), digits)
        std_txt = _format_decimal(stats_dict.get("std"), digits)
        group_rows.append(
            {
                "Kelas": class_name,
                "n": _format_int_id(stats_dict.get("n")),
                "Median": _format_decimal(stats_dict.get("median"), digits),
                "IQR": _format_decimal(stats_dict.get("iqr"), digits),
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
            plot_df = _clean_finite_chart_df(plot_df, ["Nilai"])
            if not plot_df.empty:
                x_domain = _finite_domain(plot_df, ["Nilai"], zero_floor=False, min_span=0.01, pad_ratio=0.06)
                st.vega_lite_chart(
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
        st.dataframe(pd.DataFrame(group_rows), hide_index=True, width="stretch")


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
    st.subheader("Kuantifikasi Lintas Sumber: Ground Truth, One-Shot (nb06), Teacher v3 & 4 Student (nb09)")
    q = bundle.quantification_all_sources if isinstance(bundle.quantification_all_sources, dict) else None
    if not q:
        st.info("Artefak `quantification_all_sources.json` belum tersedia di `artifacts/revisi_kp/`.")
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
        f"{_format_int_id(gt_tot)} bbox",
        delta=f"{_format_int_id(gt.get('total_frames'))} frame · {_format_int_id(gt_ts)} TS",
        delta_color="off",
        border=True,
    )
    kpi_cols[1].metric(
        "One-Shot Pseudo-Labeling (nb06)",
        f"{_format_int_id(nb06.get('line_crossings_counted'))} crossing",
        delta=f"{_format_int_id(nb06_refl)} PantulanCahaya (test)",
        delta_color="off",
        border=True,
    )
    kpi_cols[2].metric(
        "Teacher v3 (nb09)",
        f"{_format_int_id(t_info.get('line_crossings_counted_test'))} crossing (test)",
        delta=f"{_format_int_id(t_info.get('line_crossings_all_videos'))} semua kamera · {format_fps(t_info.get('inference_fps'))} FPS",
        delta_color="off",
        border=True,
    )
    kpi_cols[3].metric(
        "Hybrid KD Student (nb09)",
        f"{_format_int_id(h_info.get('line_crossings_counted_test'))} crossing (test)",
        delta=f"{_format_int_id(h_info.get('line_crossings_all_videos'))} semua kamera · {format_fps(h_info.get('inference_fps'))} FPS",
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
            "Sumber": "One-Shot Pseudo-Labeling (nb06)",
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
                "Sumber": SHORT_MODEL_LABELS.get(m_key, m_key),
                "Frames": int(m_data.get("frames_processed", 0)),
                "Standar": s_cnt,
                "TidakStandar": ts_cnt,
                "PantulanCahaya": 0,
                "Total": s_cnt + ts_cnt,
                "Tracks": int(m_data.get("tracks_total", 0)),
                "CrossingTest": int(m_data.get("line_crossings_counted_test", 0)),
                "CrossingAll": int(m_data.get("line_crossings_all_videos", 0)),
                "FPS": _finite_float_or_none(m_data.get("inference_fps")),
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
        crossing_df = _clean_finite_chart_df(pd.DataFrame(crossing_chart_rows), ["Crossing Test"])
        if not crossing_df.empty:
            st.vega_lite_chart(
                crossing_df,
                {
                    "height": 230,
                    "mark": {"type": "bar", "cornerRadiusEnd": 4, "color": "#1F7A4D"},
                    "encoding": {
                        "y": {"field": "Sumber", "type": "nominal", "sort": "-x", "title": None},
                        "x": {
                            "field": "Crossing Test",
                            "type": "quantitative",
                            "title": "Jumlah Crossing (Split Test)",
                            "scale": {
                                "domain": _finite_domain(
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
        share_df = _clean_finite_chart_df(pd.DataFrame(share_chart_rows), ["Proporsi (%)"])
        if not share_df.empty:
            st.vega_lite_chart(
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
                                "range": ["#3B82F6", "#D97706", "#94A3B8"],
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
            "Frame": _format_int_id(r["Frames"]),
            "Standar": _format_int_id(r["Standar"]),
            "TidakStandar": _format_int_id(r["TidakStandar"]),
            "PantulanCahaya": _format_int_id(r["PantulanCahaya"]),
            "Total BBox/Deteksi": _format_int_id(r["Total"]),
            "Track": _format_int_id(r["Tracks"]) if r["Tracks"] is not None else "—",
            "Crossing Test": _format_int_id(r["CrossingTest"]) if r["CrossingTest"] is not None else "—",
            "Crossing Semua": _format_int_id(r["CrossingAll"]) if r["CrossingAll"] is not None else "—",
            "FPS": format_fps(r["FPS"]) if r["FPS"] is not None else "—",
        }
        for r in source_rows
    ]
    st.dataframe(pd.DataFrame(formatted_table), hide_index=True, width="stretch")

    gt_cams = gt.get("per_camera") or []
    if gt_cams:
        with st.expander("Rincian Dataset Ground Truth HITL (1.790 Frame · 16.894 BBox per Kamera)"):
            gt_cam_rows = [
                {
                    "Titik CCTV": _short_camera_label(str(c.get("camera_id", ""))),
                    "Split": str(c.get("split", "")),
                    "Frame": _format_int_id(c.get("frames")),
                    "Standar": _format_int_id(c.get("Standar")),
                    "TidakStandar": _format_int_id(c.get("TidakStandar")),
                    "Total BBox": _format_int_id(c.get("total_boxes")),
                }
                for c in gt_cams
            ]
            st.dataframe(pd.DataFrame(gt_cam_rows), hide_index=True, width="stretch")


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
        f"{_format_int_id(meta.get('n_videos'))} video ATCS (2 Okt 2026) | "
        f"{_format_int_id(meta.get('total_tracks_valid'))} track valid "
        f"(dari {_format_int_id(meta.get('total_tracks_raw'))} raw) | "
        f"Total durasi {_format_decimal(meta.get('total_duration_minutes'), 2)} menit | "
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
    share_pct = _safe_float(overall.get("tidak_standar_share"), float("nan")) * 100.0
    ci_low_pct = _safe_float(wilson_overall.get("ci_low"), float("nan")) * 100.0
    ci_high_pct = _safe_float(wilson_overall.get("ci_high"), float("nan")) * 100.0
    top_rank = ranking[0] if ranking else {}
    top_cam_label = _short_camera_label(str(top_rank.get("camera_id", "")))

    kpi_cols = st.columns(4, gap="medium")
    kpi_cols[0].metric(
        "Total Track Valid",
        _format_int_id(overall.get("tracks_total")),
        delta=f"TS: {_format_int_id(overall.get('TidakStandar'))} | Standar: {_format_int_id(overall.get('Standar'))}",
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
        f"χ² = {_format_decimal(chi_sq.get('chi2'), 2)}",
        delta=f"df={chi_sq.get('dof', 4)}, p={_format_p_value(chi_sq.get('p_value'))}, V={_format_decimal(chi_sq.get('cramers_v'), 4)}",
        delta_color="off",
        border=True,
    )
    kpi_cols[3].metric(
        "Prioritas Survei #1",
        f"#{top_rank.get('priority_rank', 1)} {top_cam_label}" if top_rank else NOT_AVAILABLE_LABEL,
        delta=(
            f"Skor komposit {_format_decimal(top_rank.get('composite_priority_score'), 4)}"
            if top_rank
            else None
        ),
        delta_color="off",
        border=True,
    )

    cam_chart_rows = []
    cam_table_rows = []
    for cam_id, cam_data in per_camera.items():
        cam_label = _short_camera_label(cam_id)
        ci = cam_data.get("tidak_standar_wilson_ci95", {})
        c_share = _safe_float(cam_data.get("tidak_standar_share"), 0.0) * 100.0
        c_low = _safe_float(ci.get("ci_low"), c_share / 100.0) * 100.0
        c_high = _safe_float(ci.get("ci_high"), c_share / 100.0) * 100.0
        rate_ts = _safe_float(cam_data.get("arrival_rate_per_min", {}).get("TidakStandar"), float("nan"))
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
                "Standar": _format_int_id(cam_data.get("Standar")),
                "TidakStandar": _format_int_id(cam_data.get("TidakStandar")),
                "Total": _format_int_id(cam_data.get("tracks_valid")),
                "Share (%)": f"{c_share:.2f}%",
                "95% Wilson CI": f"{c_low:.2f}%–{c_high:.2f}%",
                "Rate TS/mnt": _format_decimal(rate_ts, 2),
            }
        )

    cam_df = _clean_finite_chart_df(pd.DataFrame(cam_chart_rows), ["Share (%)", "CI Low (%)", "CI High (%)"])
    if not cam_df.empty:
        x_domain = _finite_domain(
            cam_df,
            ["Share (%)", "CI Low (%)", "CI High (%)"],
            zero_floor=True,
            min_upper=10.0,
        )
        b1_left, b1_right = st.columns([1.0, 1.35], gap="medium")
        with b1_left:
            st.vega_lite_chart(
                cam_df,
                {
                    "height": 240,
                    "encoding": {
                        "y": {"field": "Kamera", "type": "nominal", "sort": "-x", "title": None},
                    },
                    "layer": [
                        {
                            "mark": {"type": "bar", "cornerRadiusEnd": 4, "opacity": 0.85, "color": "#d95f02"},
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
            st.dataframe(pd.DataFrame(cam_table_rows), hide_index=True, width="stretch")
    elif cam_table_rows:
        st.info("Data proporsi per kamera belum memiliki nilai numerik valid untuk grafik.")
        st.dataframe(pd.DataFrame(cam_table_rows), hide_index=True, width="stretch")
    st.caption(
        f"Uji homogenitas proporsi 5 kamera: χ² = {_format_decimal(chi_sq.get('chi2'), 4)}, "
        f"df = {chi_sq.get('dof', 4)}, p = {_format_p_value(chi_sq.get('p_value'))}, "
        f"Cramér's V = {_format_decimal(chi_sq.get('cramers_v'), 4)} "
        f"(min expected freq = {_format_decimal(chi_sq.get('min_expected_freq'), 2)})."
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
                "Kamera": _short_camera_label(cam_id),
                "Standar (tracks/mnt)": round(_safe_float(rates.get("Standar"), 0.0), 2),
                "TidakStandar (tracks/mnt)": round(_safe_float(rates.get("TidakStandar"), 0.0), 2),
                "Total (tracks/mnt)": round(_safe_float(rates.get("total"), 0.0), 2),
                "Durasi (mnt)": round(_safe_float(cam_data.get("duration_minutes"), 0.0), 2),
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
        rate_long_df = _clean_finite_chart_df(pd.DataFrame(rate_long_rows), ["Laju (tracks/mnt)"])
        r_left, r_right = st.columns([1.0, 1.15], gap="medium")
        with r_left:
            if not rate_long_df.empty:
                st.vega_lite_chart(
                    rate_long_df,
                    {
                        "height": 220,
                        "mark": {"type": "bar", "cornerRadiusEnd": 3},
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
                                    "domain": _finite_domain(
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
                                    "range": ["#3B82F6", "#D97706"],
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
            st.dataframe(rate_df, hide_index=True, width="stretch")

    st.divider()

    # Blok 4 — Matriks Prioritas Survei Pemkot/Diskominfo + Unduh CSV + Batas Metodologis
    st.markdown("**4. Matriks Prioritas Survei Pemkot/Diskominfo & Batas Metodologis**")
    priority_rows = []
    export_rows = []
    for item in ranking:
        cam_id = str(item.get("camera_id", ""))
        cam_label = _short_camera_label(cam_id)
        rank = int(item.get("priority_rank", 0))
        cam_detail = per_camera.get(cam_id, {})
        ci = cam_detail.get("tidak_standar_wilson_ci95", {})
        share_pct_val = _safe_float(item.get("tidak_standar_share"), 0.0) * 100.0
        rate_ts_val = _safe_float(item.get("tidak_standar_per_min"), 0.0)
        exp_ts_mean = _safe_float(item.get("tidak_standar_exposure_mean"), 0.0)
        exp_all_mean = _safe_float(item.get("overall_exposure_mean"), 0.0)
        score_val = _safe_float(item.get("composite_priority_score"), 0.0)

        priority_rows.append(
            {
                "Prioritas": f"{cam_label} #{rank}",
                "Split": str(item.get("split", NOT_AVAILABLE_LABEL)),
                "Skor Komposit": _format_decimal(score_val, 4),
                "Share (%)": f"{share_pct_val:.2f}%",
                "Rate TS/mnt": _format_decimal(rate_ts_val, 2),
                "Exposure TS Mean": _format_decimal(exp_ts_mean, 2),
                "Exposure Mean": _format_decimal(exp_all_mean, 2),
            }
        )
        export_rows.append(
            {
                "priority_rank": rank,
                "camera_id": cam_id,
                "camera_label": cam_label,
                "split": str(item.get("split", "")),
                "composite_priority_score": round(score_val, 4),
                "mean_rank": round(_safe_float(item.get("mean_rank"), 0.0), 2),
                "tracks_valid": int(cam_detail.get("tracks_valid", 0)),
                "standar_tracks": int(cam_detail.get("Standar", 0)),
                "tidak_standar_tracks": int(cam_detail.get("TidakStandar", 0)),
                "tidak_standar_share_pct": round(share_pct_val, 4),
                "wilson_ci95_low_pct": round(_safe_float(ci.get("ci_low"), 0.0) * 100.0, 4),
                "wilson_ci95_high_pct": round(_safe_float(ci.get("ci_high"), 0.0) * 100.0, 4),
                "tidak_standar_per_min": round(rate_ts_val, 4),
                "tidak_standar_exposure_mean": round(exp_ts_mean, 4),
                "overall_exposure_mean": round(exp_all_mean, 4),
            }
        )

    if priority_rows:
        st.dataframe(pd.DataFrame(priority_rows), hide_index=True, width="stretch")
        csv_bytes = pd.DataFrame(export_rows).to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Unduh Ringkasan Prioritas Survei (CSV)",
            data=csv_bytes,
            file_name="ringkasan_prioritas_survei_5cctv.csv",
            mime="text/csv",
            key="download_quant_priority_csv",
        )

    total_dur_val = meta.get("total_duration_minutes")
    total_dur_str = _format_decimal(total_dur_val, 2) if total_dur_val is not None else "45,23"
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


def render_footer() -> None:
    st.caption(
        "Sumber: `artifacts/revisi_kp/` (`nb09_bytetrack/`, `ablation/`, `cv_evidence/`, "
        "`nb10_quantitative_stats/`, `model_footprint.json`, `quantification_all_sources.json`)."
    )
