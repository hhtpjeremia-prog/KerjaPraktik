"""Dashboard Streamlit perbandingan ByteTrack Teacher v3 vs Student Baseline vs Student Distilled."""

from __future__ import annotations

import base64
import html
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.data import (  # noqa: E402
    CAMERA_LABELS,
    COMPARISON_SUMMARY_FILENAME,
    COUNTING_BY_VIDEO_FILENAME,
    COUNTING_SUMMARY_FILENAME,
    COUNTING_TIMELINE_FILENAME,
    DEFAULT_QUANT_ROOT,
    EVENT_CLIP_MANIFEST_FILENAME,
    MODEL_LABELS,
    MODEL_ORDER,
    NOT_AVAILABLE_LABEL,
    OVERLAY_MANIFEST_FILENAME,
    STATE_EMPTY,
    STATE_ERROR,
    STATE_PARTIAL,
    STATE_READY,
    CountingSnapshot,
    DashboardBundle,
    build_bytetrack_comparison_numeric_table,
    build_bytetrack_comparison_table,
    build_camera_comparison_table,
    build_fps_comparison_table,
    build_mimicry_comparison_table,
    format_camera_label,
    format_count,
    format_fps,
    format_signed_delta,
    load_dashboard_bundle,
    resolve_bytetrack_root,
)
from app.media_server import LocalVideoServer  # noqa: E402
from src.config import DEFAULT_SPLIT_BY_CAMERA  # noqa: E402

PAGE_TITLE = "Perbandingan Model & Tracking CCTV — Kab. Bogor"
COMPARE_COMMAND = "python scripts/12_run_bytetrack_comparison.py"
QUANT_COMMAND = "python scripts/run_quantitative_stats.py"
QUANT_SUMMARY_FILENAME = "summary_stats.json"
QUANT_TRACKS_FILENAME = "tracks_summary.csv"
QUANT_POOLED_OPTION = "Semua Kamera (Pooled)"

SCOPE_ALL = "Semua Lokasi (5 Titik CCTV)"
SCOPE_TEST = "Lokasi Uji Model (2 Titik CCTV)"

MAX_CROP_FILE_BYTES = 128 * 1024
MAX_TOTAL_CROP_BYTES = 4 * 1024 * 1024
IMAGE_MIME_BY_SUFFIX: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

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

STYLE_BLOCK = """
<style>
[data-testid="stMetricValue"] {
  font-variant-numeric: tabular-nums;
}
[data-testid="stMetricLabel"] p {
  font-size: 0.8rem;
  letter-spacing: 0.02em;
}
</style>
"""


def main() -> None:
    st.set_page_config(page_title=PAGE_TITLE, layout="wide")
    st.markdown(STYLE_BLOCK, unsafe_allow_html=True)
    st.sidebar.caption(f"Sumber artefak ByteTrack: `{resolve_bytetrack_root().resolve()}`")
    bundle = load_cached_dashboard_bundle()
    render_header(bundle)
    if not render_state_notice(bundle):
        return
    tab_monitoring, tab_eval, tab_quant = st.tabs(
        [
            "Pemantauan Umum",
            "Performa Model pada Data Uji",
            "Analisis Kuantitatif & Survei",
        ]
    )
    with tab_monitoring:
        render_general_monitoring_tab(bundle)
    with tab_eval:
        render_model_performance_tab(bundle)
    with tab_quant:
        render_quantitative_survey_tab(bundle)


def render_general_monitoring_tab(bundle: DashboardBundle) -> None:
    scope = st.radio(
        "Cakupan Lokasi CCTV",
        options=[SCOPE_ALL, SCOPE_TEST],
        index=0,
        horizontal=True,
        key="monitoring_scope",
    )
    test_only = scope == SCOPE_TEST
    render_comparison_overview(bundle, test_only=test_only)
    st.divider()
    render_playback(bundle, test_only=test_only)
    st.divider()
    render_event_footage(bundle, test_only=test_only)
    st.divider()
    render_camera_section(bundle, test_only=test_only)


def render_model_performance_tab(bundle: DashboardBundle) -> None:
    render_model_validation(bundle)
    st.divider()
    render_quality_section(bundle)


def bundle_fingerprint(root: Path) -> tuple[tuple[str, int | None, int | None], ...]:
    items: list[tuple[str, int | None, int | None]] = []
    for model_key in MODEL_ORDER:
        model_dir = root / model_key
        for filename in FINGERPRINT_FILES:
            key = f"{model_key}/{filename}"
            try:
                stat = (model_dir / filename).stat()
                items.append((key, stat.st_mtime_ns, stat.st_size))
            except OSError:
                items.append((key, None, None))
    try:
        comp_stat = (root / COMPARISON_SUMMARY_FILENAME).stat()
        items.append((COMPARISON_SUMMARY_FILENAME, comp_stat.st_mtime_ns, comp_stat.st_size))
    except OSError:
        items.append((COMPARISON_SUMMARY_FILENAME, None, None))
    for quant_filename in (QUANT_SUMMARY_FILENAME, QUANT_TRACKS_FILENAME):
        quant_key = f"nb10_quantitative_stats/{quant_filename}"
        try:
            q_stat = (DEFAULT_QUANT_ROOT / quant_filename).stat()
            items.append((quant_key, q_stat.st_mtime_ns, q_stat.st_size))
        except OSError:
            items.append((quant_key, None, None))
    return tuple(items)


@st.cache_data(ttl=30, show_spinner=False)
def _load_dashboard_bundle_cached(root_value: str, fingerprint: tuple) -> DashboardBundle:
    del fingerprint
    return load_dashboard_bundle(bytetrack_root=Path(root_value))


@st.cache_resource(show_spinner=False)
def get_local_video_server() -> LocalVideoServer:
    return LocalVideoServer()


def load_cached_dashboard_bundle() -> DashboardBundle:
    root = resolve_bytetrack_root().resolve()
    return _load_dashboard_bundle_cached(str(root), bundle_fingerprint(root))


def render_header(bundle: DashboardBundle) -> None:
    del bundle
    st.title(PAGE_TITLE)
    st.caption(
        "1 track TidakStandar melintasi garis = 1 kendaraan unik; "
        "lokasi uji resmi model: Bappenda 2 & PDAM 2 (split test)."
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


def _model_crossing_metric(
    bundle: DashboardBundle, model_key: str, *, test_only: bool
) -> int | None:
    snap = bundle.models.get(model_key)
    if snap is None or snap.state != STATE_READY or snap.summary is None:
        return None
    field = "line_crossings_counted" if test_only else "line_crossings_all_videos"
    val = snap.summary.get(field)
    return None if val is None else int(val)


def _safe_float(value: object, default: float) -> float:
    if value is None or pd.isna(value):
        return default
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    return numeric if math.isfinite(numeric) else default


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


def _render_fps_speedup_panel(bundle: DashboardBundle) -> None:
    st.markdown("**(a) Perbandingan FPS Inferensi & Kesiapan Real-Time (Target ≥ 25 FPS)**")
    fps_df = build_fps_comparison_table(bundle)
    chart_rows = []
    table_rows = []
    for _, row in fps_df.iterrows():
        raw_fps = row["FPS Inferensi"]
        fps_val = float(raw_fps) if pd.notna(raw_fps) and math.isfinite(float(raw_fps)) else None
        raw_ms = row["ms/frame"]
        ms_val = float(raw_ms) if pd.notna(raw_ms) and math.isfinite(float(raw_ms)) else None
        if ms_val is None and fps_val is not None and fps_val > 0.0:
            ms_val = 1000.0 / fps_val
        raw_sp = row["Speedup vs Teacher"]
        speedup_val = float(raw_sp) if pd.notna(raw_sp) and math.isfinite(float(raw_sp)) else None
        if fps_val is not None:
            chart_rows.append({"Model": str(row["Model"]), "FPS Inferensi": fps_val})
            rt_status = "Real-time OK" if fps_val >= 25.0 else "Offline only"
        else:
            rt_status = NOT_AVAILABLE_LABEL
        if speedup_val is None:
            speedup_label = NOT_AVAILABLE_LABEL
        elif row["model_key"] == "teacher_v3":
            speedup_label = "1.0× (acuan)"
        else:
            speedup_label = f"{speedup_val:.1f}×"
        table_rows.append(
            {
                "Model": str(row["Model"]),
                "FPS Inferensi": format_fps(fps_val),
                "Latensi (ms/frame)": _format_decimal(ms_val, 2),
                "Speedup vs Teacher": speedup_label,
                "Status Real-Time (≥ 25 FPS)": rt_status,
            }
        )
    if chart_rows:
        st.bar_chart(pd.DataFrame(chart_rows).set_index("Model"), height=210)
    else:
        st.info("Data FPS inferensi belum tersedia untuk grafik.")
    st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")


def _render_objects_and_crossings_panel(bundle: DashboardBundle, *, test_only: bool) -> None:
    st.markdown("**(b) Perbandingan Total Objek & Crossing per Model**")
    scope_suffix = "Test — 2 Titik" if test_only else "Semua — 5 Titik"
    teacher_val = _model_crossing_metric(bundle, "teacher_v3", test_only=test_only)
    baseline_val = _model_crossing_metric(bundle, "student_baseline", test_only=test_only)
    distilled_val = _model_crossing_metric(bundle, "student_distilled", test_only=test_only)
    delta_val = (
        int(distilled_val) - int(teacher_val)
        if distilled_val is not None and teacher_val is not None
        else None
    )

    cols = st.columns(4, gap="medium")
    cols[0].metric(f"Teacher v3 ({scope_suffix})", format_count(teacher_val), border=True)
    cols[1].metric(f"Student Baseline ({scope_suffix})", format_count(baseline_val), border=True)
    cols[2].metric(f"Student Distilled ({scope_suffix})", format_count(distilled_val), border=True)
    cols[3].metric(
        f"Selisih Distilled vs Teacher ({scope_suffix})",
        format_signed_delta(delta_val),
        border=True,
    )

    num_df = build_bytetrack_comparison_numeric_table(bundle)
    chart_cols = ["Crossing Test (Resmi)", "Crossing Semua Kamera"]
    chart_df = num_df[["Model", *chart_cols]].dropna(subset=chart_cols, how="all")
    if not chart_df.empty:
        st.bar_chart(chart_df.set_index("Model"), height=220)
    st.dataframe(build_bytetrack_comparison_table(bundle), hide_index=True, width="stretch")


def _render_mimicry_panel(bundle: DashboardBundle) -> None:
    st.markdown("**(c) Keselarasan (Mimicry) Student vs Teacher v3**")
    mimicry_df = build_mimicry_comparison_table(bundle)
    if mimicry_df.empty:
        st.info("Data keselarasan (mimicry) dari `comparison_summary.json` belum tersedia.")
        return

    cols = st.columns(len(mimicry_df), gap="medium")
    for col, (_, row) in zip(cols, mimicry_df.iterrows()):
        with col:
            st.caption(str(row["Model"]))
            m_cols = st.columns(4)
            m_cols[0].metric("Count MAE", _format_decimal(row["Count MAE"], 1), border=True)
            m_cols[1].metric(
                "Temporal Precision",
                f"{float(row['Temporal Precision']) * 100:.1f}%"
                if pd.notna(row["Temporal Precision"])
                else NOT_AVAILABLE_LABEL,
                border=True,
            )
            m_cols[2].metric(
                "Temporal Recall",
                f"{float(row['Temporal Recall']) * 100:.1f}%"
                if pd.notna(row["Temporal Recall"])
                else NOT_AVAILABLE_LABEL,
                border=True,
            )
            m_cols[3].metric(
                "Temporal F1",
                f"{float(row['Temporal F1']) * 100:.1f}%"
                if pd.notna(row["Temporal F1"])
                else NOT_AVAILABLE_LABEL,
                border=True,
            )

    display_rows = []
    for _, row in mimicry_df.iterrows():
        matched_text = (
            f"{int(row['Matched Events'])} / {int(row['Student Events'])} / {int(row['Teacher Events'])}"
            if pd.notna(row["Matched Events"])
            and pd.notna(row["Student Events"])
            and pd.notna(row["Teacher Events"])
            else NOT_AVAILABLE_LABEL
        )
        display_rows.append(
            {
                "Model": str(row["Model"]),
                "Count MAE": _format_decimal(row["Count MAE"], 1),
                "Temporal Precision": _format_decimal(row["Temporal Precision"], 4),
                "Temporal Recall": _format_decimal(row["Temporal Recall"], 4),
                "Temporal F1": _format_decimal(row["Temporal F1"], 4),
                "Matched / Student / Teacher": matched_text,
            }
        )
    tol_series = mimicry_df["Tolerance (dtk)"].dropna()
    tol = float(tol_series.iloc[0]) if not tol_series.empty else 2.0
    st.dataframe(pd.DataFrame(display_rows), hide_index=True, width="stretch")
    st.caption(
        f"Temporal agreement dihitung dengan toleransi pencocokan waktu ±{tol:.1f} detik terhadap event crossing Teacher v3."
    )


def render_comparison_overview(bundle: DashboardBundle, *, test_only: bool = False) -> None:
    st.subheader("Ringkasan Perbandingan Model (ByteTrack)")
    _render_fps_speedup_panel(bundle)
    st.markdown("")
    _render_objects_and_crossings_panel(bundle, test_only=test_only)
    st.markdown("")
    _render_mimicry_panel(bundle)


def _resolve_project_path(raw_path: object) -> Path | None:
    text = str(raw_path or "").strip()
    if not text or text.lower() == "nan":
        return None
    candidate = Path(text)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate


def _first_ready_model_index(bundle: DashboardBundle) -> int:
    for idx, key in enumerate(MODEL_ORDER):
        snap = bundle.models.get(key)
        if snap is not None and snap.state == STATE_READY:
            return idx
    return 0


def _encode_crop_data_uri(
    raw_path: object,
    *,
    max_file_bytes: int = MAX_CROP_FILE_BYTES,
) -> tuple[str, int]:
    crop_path = _resolve_project_path(raw_path)
    if crop_path is None or not crop_path.is_file():
        return "", 0
    mime_type = IMAGE_MIME_BY_SUFFIX.get(crop_path.suffix.lower())
    if mime_type is None:
        return "", 0
    try:
        file_size = crop_path.stat().st_size
        if file_size <= 0 or file_size > max_file_bytes:
            return "", 0
        raw_bytes = crop_path.read_bytes()
    except OSError:
        return "", 0
    encoded = base64.b64encode(raw_bytes).decode("ascii")
    return f"data:{mime_type};base64,{encoded}", len(raw_bytes)


def _build_crop_lookup(
    event_clip_manifest: list[dict[str, Any]] | None,
) -> dict[tuple[str, int], str]:
    lookup: dict[tuple[str, int], str] = {}
    if not event_clip_manifest:
        return lookup
    for item in event_clip_manifest:
        if not isinstance(item, dict):
            continue
        crop_path = str(item.get("crop_path") or "").strip()
        if not crop_path or item.get("track_id") is None:
            continue
        try:
            track_id = int(item["track_id"])
        except (TypeError, ValueError):
            continue
        stem = str(item.get("video_stem") or "").strip()
        cam = str(item.get("camera_id") or "").strip()
        if stem:
            lookup[(stem, track_id)] = crop_path
        if cam and (cam, track_id) not in lookup:
            lookup[(cam, track_id)] = crop_path
    return lookup


def _serialize_timeline_events(
    video_timeline: pd.DataFrame,
    fps: float,
    crop_lookup: dict[tuple[str, int], str] | None = None,
) -> list[dict[str, Any]]:
    if video_timeline.empty:
        return []
    safe_fps = _safe_float(fps, 25.0)
    if safe_fps <= 0.0:
        safe_fps = 25.0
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

        raw_crop = row.get("crop_path")
        if (raw_crop is None or pd.isna(raw_crop) or not str(raw_crop).strip()) and crop_lookup:
            stem = str(row.get("video_stem") or "").strip()
            cam = str(row.get("camera_id") or "").strip()
            raw_crop = crop_lookup.get((stem, track_id)) or crop_lookup.get((cam, track_id))

        crop_data_uri = ""
        if raw_crop and total_crop_bytes < MAX_TOTAL_CROP_BYTES:
            uri, byte_len = _encode_crop_data_uri(raw_crop)
            if uri and total_crop_bytes + byte_len <= MAX_TOTAL_CROP_BYTES:
                crop_data_uri = uri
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
                "crop_data_uri": crop_data_uri,
            }
        )
    return events


def build_realtime_playback_html(
    *,
    video_url: str,
    model_label: str,
    camera_id: str,
    video_stem: str,
    fps: float,
    duration_seconds: float,
    events: list[dict[str, Any]],
    inference_fps: float | None = None,
    ms_per_frame: float | None = None,
    show_standar: bool = False,
) -> str:
    safe_fps = _safe_float(fps, 25.0)
    if safe_fps <= 0.0:
        safe_fps = 25.0
    safe_duration = _safe_float(duration_seconds, 0.0)
    inf_fps_val = _safe_float(inference_fps, float("nan"))
    ms_val = _safe_float(ms_per_frame, float("nan"))
    if math.isnan(ms_val) and math.isfinite(inf_fps_val) and inf_fps_val > 0.0:
        ms_val = 1000.0 / inf_fps_val
    inf_fps_text = f"{inf_fps_val:.1f}" if math.isfinite(inf_fps_val) else NOT_AVAILABLE_LABEL
    ms_text = f"{ms_val:.1f}" if math.isfinite(ms_val) else NOT_AVAILABLE_LABEL
    camera_label = format_camera_label(camera_id)

    inf_fps_num = inf_fps_val if math.isfinite(inf_fps_val) and inf_fps_val > 0.0 else None
    target_realtime_fps = 25.0
    if inf_fps_num is not None:
        rt_ratio_text = f"{inf_fps_num:.1f} FPS ({inf_fps_num / target_realtime_fps:.2f}× real-time)"
        rt_status_text = (
            "Real-time OK (≥ 25 FPS)" if inf_fps_num >= target_realtime_fps else "Offline only (< 25 FPS)"
        )
        rt_status_cls = "realtime" if inf_fps_num >= target_realtime_fps else "offline"
    else:
        rt_ratio_text = f"{NOT_AVAILABLE_LABEL} (target 25.0 FPS)"
        rt_status_text = "FPS tidak tersedia"
        rt_status_cls = "offline"

    payload = {
        "videoUrl": video_url,
        "modelLabel": model_label,
        "cameraId": camera_id,
        "cameraLabel": camera_label,
        "videoStem": video_stem,
        "fps": safe_fps,
        "duration": safe_duration,
        "inferenceFps": inf_fps_text,
        "inferenceFpsNum": inf_fps_num,
        "targetRealtimeFps": target_realtime_fps,
        "msPerFrame": ms_text,
        "showStandar": bool(show_standar),
        "events": events,
    }
    payload_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    safe_title = html.escape(f"{model_label} — {camera_label}")
    safe_inf_badge = html.escape(f"Inferensi: {inf_fps_text} FPS ({ms_text} ms/frame)")
    safe_vid_badge = html.escape(f"Video: {safe_fps:.1f} fps (offline)")
    standar_legend = (
        '<span class="legend-item"><span class="swatch" style="background:#00A6D6;"></span>BBox biru = Standar (aktif)</span>'
        if show_standar
        else '<span class="legend-item"><span class="swatch" style="background:#00A6D6;"></span>BBox biru = Standar (disembunyikan)</span>'
    )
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
    align-items: flex-start;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 12px;
  }}
  .title-block {{
    font-size: 14px;
    font-weight: 600;
    color: var(--text);
  }}
  .badge-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 4px;
    align-items: center;
  }}
  .fps-badge {{
    display: inline-block;
    font-size: 11px;
    font-weight: 600;
    padding: 2px 8px;
    border: 1px solid var(--border);
    font-variant-numeric: tabular-nums;
  }}
  .fps-infer {{
    background: var(--accent-soft);
    border-color: var(--accent);
    color: var(--accent);
  }}
  .fps-video {{
    background: var(--surface);
    color: var(--muted);
  }}
  .meta-line {{
    font-size: 12px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
    margin-top: 4px;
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
    margin-bottom: 10px;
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
  .crop-preview-card {{
    border: 1px solid var(--border);
    background: var(--surface);
    padding: 10px;
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    gap: 12px;
    min-height: 86px;
  }}
  .crop-preview-card.has-selection {{
    border-color: var(--accent);
    background: #F9FCFA;
  }}
  .crop-thumb {{
    width: 84px;
    height: 68px;
    object-fit: contain;
    background: #111312;
    border: 1px solid var(--border);
    flex-shrink: 0;
  }}
  .crop-placeholder {{
    width: 84px;
    height: 68px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: var(--bg);
    border: 1px dashed var(--border);
    color: var(--muted);
    font-size: 11px;
    text-align: center;
    padding: 4px;
    flex-shrink: 0;
  }}
  .crop-meta {{
    display: flex;
    flex-direction: column;
    gap: 2px;
    font-size: 12px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }}
  .crop-meta-title {{
    font-size: 13px;
    font-weight: 600;
    color: var(--text);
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
    max-height: 245px;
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
  tbody tr.selected {{
    outline: 2px solid var(--accent);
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
</style>
</head>
<body>
<div class="layout">
  <div class="panel">
    <div class="toolbar">
      <div>
        <div class="title-block">{safe_title}</div>
        <div class="badge-row">
          <span class="fps-badge fps-infer">{safe_inf_badge}</span>
          <span class="fps-badge fps-video">{safe_vid_badge}</span>
        </div>
        <div class="meta-line" id="videoClock">Detik 0.0 / {duration_seconds:.1f}</div>
      </div>
      <select id="speedSelect" class="speed-select" aria-label="Kecepatan putar">
        <option value="0.5">0.5x</option>
        <option value="1" selected>1.0x</option>
        <option value="1.5">1.5x</option>
        <option value="2">2.0x</option>
      </select>
    </div>
    <video id="overlayVideo" controls playsinline preload="metadata"></video>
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

    <div class="crop-preview-card" id="cropPreviewCard">
      <div class="crop-meta">
        <div class="crop-meta-title">Preview Crop Event</div>
        <div>Klik salah satu baris di Log pelintasan garis untuk menjeda video dan melihat foto kendaraan.</div>
      </div>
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
    <div class="jump-hint">Klik baris log untuk jeda video, lompat ke momen crossing, dan tampilkan foto crop.</div>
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
const cropPreviewCard = document.getElementById("cropPreviewCard");
const feedBody = document.getElementById("feedBody");
const speedSelect = document.getElementById("speedSelect");
const tabPassed = document.getElementById("tabPassed");
const tabAll = document.getElementById("tabAll");
const fpsMonitorStatus = document.getElementById("fpsMonitorStatus");
const fpsRatioVal = document.getElementById("fpsRatioVal");
const fpsFrameVal = document.getElementById("fpsFrameVal");
const fpsElapsedVal = document.getElementById("fpsElapsedVal");
const fpsBarFill = document.getElementById("fpsBarFill");
const fpsMonitorNote = document.getElementById("fpsMonitorNote");

const events = DATA.events || [];
let feedMode = "passed";
let lastCountedIndex = -1;
let lastRenderedSignature = "";
let pulseTimeout = null;
let selectedEventKey = "";

video.src = DATA.videoUrl;
video.load();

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

function showCropPreview(ev) {{
  cropPreviewCard.textContent = "";
  cropPreviewCard.className = "crop-preview-card has-selection";

  if (typeof ev.crop_data_uri === "string" && ev.crop_data_uri.startsWith("data:image/")) {{
    const img = document.createElement("img");
    img.className = "crop-thumb";
    img.src = ev.crop_data_uri;
    img.alt = "Crop T" + ev.track_id;
    cropPreviewCard.appendChild(img);
  }} else {{
    const placeholder = document.createElement("div");
    placeholder.className = "crop-placeholder";
    placeholder.textContent = "Foto crop tidak tersedia";
    cropPreviewCard.appendChild(placeholder);
  }}

  const meta = document.createElement("div");
  meta.className = "crop-meta";

  const title = document.createElement("div");
  title.className = "crop-meta-title";
  title.textContent = "Track T" + ev.track_id + " · " + String(ev.class_label);
  meta.appendChild(title);

  const line1 = document.createElement("div");
  line1.textContent = "Waktu: " + ev.ts.toFixed(2) + " dtk (frame " + ev.frame + ")";
  meta.appendChild(line1);

  const line2 = document.createElement("div");
  line2.textContent = "Arah: " + String(ev.direction) + " · Skor: " + ev.score.toFixed(1) + "%";
  meta.appendChild(line2);

  cropPreviewCard.appendChild(meta);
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
    const evKey = String(ev.track_id) + "@" + String(ev.frame);
    if (selectedEventKey === evKey) {{
      tr.className = "selected";
    }} else if (ev.ts <= currentTime + 0.02 && currentTime - ev.ts <= 2.5) {{
      tr.className = "recent";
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
      selectedEventKey = evKey;
      video.pause();
      video.currentTime = ev.ts;
      showCropPreview(ev);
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

  const sig = feedMode + ":" + passedCount + ":" + selectedEventKey;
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

updateDisplay(true);
</script>
</body>
</html>
"""


def _extract_video_inference_speed(
    snapshot: CountingSnapshot,
    *,
    video_stem: str,
    camera_id: str,
) -> tuple[float | None, float | None]:
    inf_fps: float | None = None
    ms_per_frame: float | None = None
    if snapshot.per_video_frame is not None and not snapshot.per_video_frame.empty:
        frame = snapshot.per_video_frame
        if "video_stem" in frame.columns:
            matched = frame[frame["video_stem"] == video_stem]
        else:
            matched = pd.DataFrame()
        if matched.empty and "camera_id" in frame.columns:
            matched = frame[frame["camera_id"] == camera_id]
        if not matched.empty:
            row = matched.iloc[0]
            if "inference_fps" in row and pd.notna(row["inference_fps"]):
                inf_fps = _safe_float(row["inference_fps"], float("nan"))
                if not math.isfinite(inf_fps):
                    inf_fps = None
            if "ms_per_frame" in row and pd.notna(row["ms_per_frame"]):
                ms_per_frame = _safe_float(row["ms_per_frame"], float("nan"))
                if not math.isfinite(ms_per_frame):
                    ms_per_frame = None
    if inf_fps is None and snapshot.summary:
        raw = snapshot.summary.get("mean_inference_fps")
        if raw is not None:
            inf_fps = _safe_float(raw, float("nan"))
            if not math.isfinite(inf_fps):
                inf_fps = None
    if ms_per_frame is None and snapshot.summary:
        raw_ms = snapshot.summary.get("mean_ms_per_frame")
        if raw_ms is not None:
            ms_per_frame = _safe_float(raw_ms, float("nan"))
            if not math.isfinite(ms_per_frame):
                ms_per_frame = None
    if ms_per_frame is None and inf_fps is not None and inf_fps > 0.0:
        ms_per_frame = 1000.0 / inf_fps
    return inf_fps, ms_per_frame


def render_playback(bundle: DashboardBundle, *, test_only: bool = False) -> None:
    st.subheader("Playback Overlay & Auto-Counter Pelintasan Garis")
    sel_cols = st.columns([1.2, 1.2, 0.9], gap="medium")
    selected_model = sel_cols[0].selectbox(
        "Model",
        options=list(MODEL_ORDER),
        index=_first_ready_model_index(bundle),
        format_func=lambda k: MODEL_LABELS.get(k, k),
        key="playback_model",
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
    camera_options = test_cams if (test_only and test_cams) else [*test_cams, *other_cams]
    if not camera_options:
        st.info("Tidak ada titik CCTV pada manifest overlay.")
        return

    selected_camera = sel_cols[1].selectbox(
        "Titik CCTV",
        options=camera_options,
        index=0,
        format_func=format_camera_label,
        key="playback_camera",
    )
    with sel_cols[2]:
        st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
        show_standar = st.toggle(
            "Tampilkan bbox Standar",
            value=False,
            key="playback_show_standar",
        )

    cam_rows = manifest_frame[manifest_frame["camera_id"] == selected_camera]
    video_row = cam_rows.iloc[0]
    raw_split = video_row.get("split") if "split" in manifest_frame.columns else None
    split_name = (
        str(raw_split)
        if pd.notna(raw_split) and str(raw_split).strip()
        else DEFAULT_SPLIT_BY_CAMERA.get(str(selected_camera), "unknown")
    )
    if split_name not in counted_splits:
        st.info(
            f"Titik CCTV `{format_camera_label(selected_camera)}` berada pada split `{split_name}` "
            "(mode presentasi/inspeksi, bukan angka resmi evaluasi test)."
        )

    default_overlay_path = _resolve_project_path(video_row.get("overlay_path"))
    standar_overlay_path = _resolve_project_path(video_row.get("overlay_path_with_standar"))
    active_show_standar = False
    if show_standar:
        if standar_overlay_path is not None and standar_overlay_path.is_file():
            overlay_path = standar_overlay_path
            active_show_standar = True
        else:
            overlay_path = default_overlay_path
            st.caption(
                "Overlay dengan bbox Standar (`overlay_path_with_standar`) belum tersedia untuk video ini; menampilkan overlay default."
            )
    else:
        overlay_path = default_overlay_path

    if overlay_path is None or not overlay_path.is_file():
        st.warning(f"File video overlay belum ditemukan: `{overlay_path}`")
        return

    if not bool(video_row.get("overlay_h264", True)):
        st.caption(
            "Video overlay menggunakan fallback codec `mp4v` (bukan H.264); "
            "jika tidak terputar di browser, konversi ke H.264 atau install ffmpeg."
        )

    raw_stem = video_row.get("video_stem")
    video_stem = str(raw_stem) if pd.notna(raw_stem) and str(raw_stem).strip() else str(selected_camera)
    fps = _safe_float(video_row.get("fps"), 25.0)
    if fps <= 0.0:
        fps = 25.0
    duration_seconds = _safe_float(video_row.get("duration_seconds"), 0.0)
    inf_fps, ms_per_frame = _extract_video_inference_speed(
        snapshot,
        video_stem=video_stem,
        camera_id=str(selected_camera),
    )

    if snapshot.timeline_frame is not None and not snapshot.timeline_frame.empty:
        timeline_df = snapshot.timeline_frame
        if "video_stem" in timeline_df.columns:
            video_timeline = timeline_df[timeline_df["video_stem"] == video_stem].copy()
        else:
            video_timeline = timeline_df[timeline_df["camera_id"] == selected_camera].copy()
    else:
        video_timeline = pd.DataFrame()

    crop_lookup = _build_crop_lookup(snapshot.event_clip_manifest)
    events = _serialize_timeline_events(video_timeline, fps, crop_lookup=crop_lookup)
    server = get_local_video_server()
    video_url = server.register(overlay_path)

    player_html = build_realtime_playback_html(
        video_url=video_url,
        model_label=MODEL_LABELS.get(selected_model, selected_model),
        camera_id=str(selected_camera),
        video_stem=video_stem,
        fps=fps,
        duration_seconds=duration_seconds,
        events=events,
        inference_fps=inf_fps,
        ms_per_frame=ms_per_frame,
        show_standar=active_show_standar,
    )
    if hasattr(st, "iframe"):
        st.iframe(player_html, height=810)
    else:
        components.html(player_html, height=810, scrolling=False)


def render_event_footage(bundle: DashboardBundle, *, test_only: bool = False) -> None:
    st.subheader("Galeri Foto Kendaraan")
    st.caption("Crop bbox kendaraan TidakStandar saat melintasi garis hitung.")

    sel_cols = st.columns(2, gap="medium")
    selected_model = sel_cols[0].selectbox(
        "Model",
        options=list(MODEL_ORDER),
        index=_first_ready_model_index(bundle),
        format_func=lambda k: MODEL_LABELS.get(k, k),
        key="gallery_model",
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

    if test_only:
        test_camera_ids = {
            cam_id
            for cam_id, split_name in DEFAULT_SPLIT_BY_CAMERA.items()
            if split_name == "test"
        }
        clips = clips[clips["camera_id"].isin(test_camera_ids)].copy()
        if clips.empty:
            st.info("Tidak ada event crossing pada lokasi uji model (split test).")
            return

    cameras = sorted(clips["camera_id"].dropna().unique().tolist())
    selected_camera = sel_cols[1].selectbox(
        "Titik CCTV",
        options=["Semua titik", *cameras],
        index=0,
        format_func=lambda c: "Semua titik" if c == "Semua titik" else format_camera_label(c),
        key="gallery_camera",
    )

    filtered = clips if selected_camera == "Semua titik" else clips[clips["camera_id"] == selected_camera]
    filtered = filtered.reset_index(drop=True)
    if filtered.empty:
        st.info("Tidak ada event untuk titik CCTV tersebut.")
        return

    st.caption(f"{len(filtered)} event tersedia.")
    render_event_gallery(filtered)


def render_event_gallery(filtered: pd.DataFrame) -> None:
    detail_tab, grid_tab = st.tabs(["Detail", "Grid 8 × 8"])
    with detail_tab:
        if "gallery_index" not in st.session_state or st.session_state.gallery_index >= len(filtered):
            st.session_state.gallery_index = 0
        selected_index = int(st.session_state.gallery_index)
        selected_clip = filtered.iloc[selected_index]
        crop_path = _resolve_project_path(selected_clip.get("crop_path"))
        cam_label = format_camera_label(selected_clip.get("camera_id"))

        img_col, meta_col = st.columns([1.25, 1], gap="large")
        with img_col:
            if crop_path is not None and crop_path.is_file():
                st.image(
                    str(crop_path),
                    caption=(
                        f"Track T{selected_clip.get('track_id', 0)} · "
                        f"{selected_clip.get('class_name', 'TidakStandar')} · {cam_label}"
                    ),
                    width="stretch",
                )
            else:
                st.warning(f"Crop belum ditemukan: `{crop_path}`.")
        with meta_col:
            st.markdown(f"**Track ID:** T{selected_clip.get('track_id', NOT_AVAILABLE_LABEL)}")
            st.write(f"**Kelas:** {selected_clip.get('class_name', NOT_AVAILABLE_LABEL)}")
            st.write(f"**Titik CCTV:** {cam_label}")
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
            if prev_col.button("← Sebelumnya", disabled=selected_index == 0, width="stretch"):
                st.session_state.gallery_index = max(0, selected_index - 1)
                st.rerun()
            if next_col.button("Berikutnya →", disabled=selected_index >= len(filtered) - 1, width="stretch"):
                st.session_state.gallery_index = min(len(filtered) - 1, selected_index + 1)
                st.rerun()

    with grid_tab:
        page_count = max(1, (len(filtered) - 1) // 64 + 1)
        page = st.number_input(
            "Halaman grid",
            min_value=1,
            max_value=page_count,
            value=1,
            step=1,
            key="gallery_grid_page",
        )
        page_frame = filtered.iloc[(int(page) - 1) * 64 : int(page) * 64]
        st.caption(f"Menampilkan {len(page_frame)} crop pada halaman {int(page)}/{page_count}.")
        for start in range(0, len(page_frame), 8):
            cols = st.columns(8, gap="small")
            for col, (_, item) in zip(cols, page_frame.iloc[start : start + 8].iterrows()):
                item_path = _resolve_project_path(item.get("crop_path"))
                with col:
                    if item_path is not None and item_path.is_file():
                        st.image(
                            str(item_path),
                            caption=f"T{item.get('track_id', 0)} · {format_camera_label(item.get('camera_id'))}",
                            width="stretch",
                        )


def render_camera_section(bundle: DashboardBundle, *, test_only: bool = False) -> None:
    st.subheader("Ringkasan per Titik CCTV")
    cam_df = build_camera_comparison_table(bundle)
    if test_only:
        cam_df = cam_df[cam_df["split"] == "test"].copy()
    display_df = cam_df.copy()
    display_df.insert(0, "Titik CCTV", display_df["camera_id"].map(format_camera_label))
    display_df = display_df.drop(columns=["camera_id"])
    st.dataframe(display_df, hide_index=True, width="stretch")
    st.caption(
        "Titik CCTV berstatus `di luar split hitung (<split>)` berasal dari split `train` atau `val`; "
        "tetap ditampilkan untuk transparansi cakupan, sedangkan angka resmi hanya dihitung pada split `test` "
        "(Bappenda 2 & PDAM 2)."
    )


def _render_training_curve(model_key: str, curve_df: pd.DataFrame) -> None:
    st.markdown(f"**{MODEL_LABELS.get(model_key, model_key)}**")
    if "epoch" not in curve_df.columns or curve_df.empty:
        st.caption("Data epoch tidak tersedia.")
        return

    if model_key == "teacher_v3":
        val_cols = [c for c in ("val_mAP50", "val_f1_macro") if c in curve_df.columns]
        if val_cols:
            val_df = curve_df[["epoch", *val_cols]].dropna(subset=val_cols, how="all").set_index("epoch")
            if not val_df.empty:
                st.line_chart(val_df, height=220)
        if "train_loss" in curve_df.columns:
            loss_df = curve_df[["epoch", "train_loss"]].dropna().set_index("epoch")
            if not loss_df.empty:
                st.line_chart(loss_df, height=180)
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
        st.line_chart(curve_df[["epoch", *yolo_metric_cols]].set_index("epoch"), height=220)
    if yolo_loss_cols:
        st.line_chart(curve_df[["epoch", *yolo_loss_cols]].set_index("epoch"), height=180)


def render_model_validation(bundle: DashboardBundle) -> None:
    st.subheader("Performa Model pada Data Uji & Kurva Pelatihan")

    test_cams = [
        format_camera_label(cam)
        for cam, split in sorted(DEFAULT_SPLIT_BY_CAMERA.items())
        if split == "test"
    ]
    train_val_cams = [
        f"{format_camera_label(cam)} ({split})"
        for cam, split in sorted(DEFAULT_SPLIT_BY_CAMERA.items())
        if split != "test"
    ]
    split_cols = st.columns(2, gap="medium")
    with split_cols[0]:
        st.info(
            "**Lokasi Uji Model (2 Titik CCTV — Split `test`)**\n\n"
            + "\n".join(f"- {name}" for name in test_cams)
            + "\n\nDigunakan sebagai acuan resmi evaluasi holdout & angka crossing resmi."
        )
    with split_cols[1]:
        st.info(
            "**Lokasi Training / Validasi (3 Titik CCTV — Split `train`/`val`)**\n\n"
            + "\n".join(f"- {name}" for name in train_val_cams)
            + "\n\nDigunakan untuk melatih & menyetel model; tidak dihitung sebagai angka test resmi."
        )

    st.markdown("**Tabel Ablasi Holdout (`ablation_table.csv`)**")
    if bundle.ablation_table is not None:
        st.caption("Sumber: `outputs/ablation/holdout_with_teacher_v3/ablation_table.csv`")
        st.dataframe(bundle.ablation_table, hide_index=True, width="stretch")
    else:
        st.info("Tabel ablasi `ablation_table.csv` belum ditemukan.")

    st.markdown("**Tabel Evaluasi Cosine (`evaluation_table.csv`)**")
    if bundle.cosine_eval_table is not None:
        st.caption("Evaluasi test skema cosine full60 / fullkd (`evaluation_table.csv`)")
        st.dataframe(bundle.cosine_eval_table, hide_index=True, width="stretch")
    else:
        st.info("Tabel evaluasi `evaluation_table.csv` belum ditemukan.")

    st.markdown("**Kurva Pelatihan per Epoch**")
    if bundle.training_curves:
        st.caption("Kurva pelatihan per epoch (train & validation; bukan evaluasi test)")
        curve_keys = [k for k in MODEL_ORDER if k in bundle.training_curves]
        curve_cols = st.columns(len(curve_keys), gap="medium")
        for col, model_key in zip(curve_cols, curve_keys):
            with col:
                _render_training_curve(model_key, bundle.training_curves[model_key])
    else:
        st.info("Kurva pelatihan belum tersedia.")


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
            plot_df = filtered[["class_name", metric_col]].dropna(subset=[metric_col]).copy()
            plot_df = plot_df[plot_df["class_name"].isin(["TidakStandar", "Standar"])]
            plot_df = plot_df.rename(columns={"class_name": "Kelas", metric_col: "Nilai"})
            if not plot_df.empty:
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
                                "scale": {"zero": False},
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
    stats = bundle.quantitative_stats
    if stats is None:
        st.info(
            "Artefak statistik kuantitatif 2-kelas (`outputs/nb10_quantitative_stats/summary_stats.json`) "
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
    tracks_total_str = f"{tracks_total_val:,}".replace(",", "_").replace(".", ",").replace("_", ".") if isinstance(tracks_total_val, (int, float)) else str(tracks_total_val or "5.109")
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

    if cam_chart_rows:
        b1_left, b1_right = st.columns([1.0, 1.35], gap="medium")
        with b1_left:
            st.vega_lite_chart(
                pd.DataFrame(cam_chart_rows),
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
                                "x": {"field": "CI Low (%)", "type": "quantitative"},
                                "x2": {"field": "CI High (%)"},
                            },
                        },
                    ],
                },
                width="stretch",
            )
        with b1_right:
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
        r_left, r_right = st.columns([1.0, 1.15], gap="medium")
        with r_left:
            st.bar_chart(
                rate_df.set_index("Kamera")[["Standar (tracks/mnt)", "TidakStandar (tracks/mnt)"]],
                height=220,
            )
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


if __name__ == "__main__":
    main()
