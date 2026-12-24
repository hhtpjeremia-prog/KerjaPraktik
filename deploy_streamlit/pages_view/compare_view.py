"""/0.2 Multi-Channel Compare: 2–4 channel bebas (Model × Kamera) dan dinding video sinkron."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from config import (
    CAMERA_IDS,
    CAMERA_LOCATIONS,
    UNIFIED_MODEL_COLORS,
    UNIFIED_MODEL_LABELS,
    UNIFIED_MODEL_ORDER,
    UNIFIED_MODEL_SHORT,
)
from pages_view.landing_view import get_kd_camera_stats, get_one_shot_camera_row
from services.formatters import finite_float_or_none, pick_nonempty_value, safe_int
from services.kd_data import (
    DEFAULT_SPLIT_BY_CAMERA,
    NOT_AVAILABLE_LABEL,
    DashboardBundle,
    format_camera_label,
    format_count,
)
from services.media_server import LocalVideoServer
from services.one_shot_data import CountingSnapshot as OneShotSnapshot
from services.video_urls import build_remote_video_url, resolve_kd_video_path, resolve_one_shot_path
from ui.theme import render_themed_table
from ui.video_wall import build_video_wall_html


def _get_one_shot_video_info(
    snapshot: OneShotSnapshot | None,
    camera_id: str,
    video_base_url: str | None,
    media_server: LocalVideoServer,
) -> tuple[str, float, list[float]]:
    if snapshot is None or not snapshot.overlay_manifest:
        return "", 0.0, []
    mf = pd.DataFrame(snapshot.overlay_manifest)
    matches = mf[mf["camera_id"] == camera_id]
    if matches.empty:
        return "", 0.0, []
    row = matches.iloc[0]
    stem = str(row.get("video_stem", ""))
    duration = finite_float_or_none(row.get("duration_seconds")) or 0.0
    video_url = ""
    if video_base_url:
        rel = pick_nonempty_value(row.get("video_relpath_with_mask"), row.get("overlay_path_with_mask"))
        if rel:
            video_url = build_remote_video_url(video_base_url, rel) or ""
    else:
        local_p = resolve_one_shot_path(row.get("overlay_path_with_mask") or row.get("overlay_path"))
        if local_p is not None and local_p.exists():
            video_url = media_server.register(local_p)

    ts_list: list[float] = []
    if snapshot.timeline_frame is not None and not snapshot.timeline_frame.empty:
        tl = snapshot.timeline_frame
        if "video_stem" in tl.columns and stem:
            tl = tl[tl["video_stem"] == stem]
        elif "camera_id" in tl.columns:
            tl = tl[tl["camera_id"] == camera_id]
        if "timestamp_seconds" in tl.columns:
            ts_list = sorted(round(float(x), 2) for x in tl["timestamp_seconds"].dropna().tolist())
    return video_url, duration, ts_list


def _get_kd_video_info(
    bundle: DashboardBundle,
    model_key: str,
    camera_id: str,
    video_base_url: str | None,
    media_server: LocalVideoServer,
) -> tuple[str, float, list[float]]:
    snap = bundle.models.get(model_key)
    if snap is None or not snap.overlay_manifest:
        return "", 0.0, []
    mf = pd.DataFrame(snap.overlay_manifest)
    matches = mf[mf["camera_id"] == camera_id]
    if matches.empty:
        return "", 0.0, []
    row = matches.iloc[0]
    stem = str(row.get("video_stem", camera_id))
    duration = finite_float_or_none(row.get("duration_seconds")) or 0.0
    video_url = ""
    if video_base_url:
        rel = pick_nonempty_value(row.get("video_relpath")) or f"revisi_kp/{model_key}/{camera_id}_overlay.mp4"
        video_url = build_remote_video_url(video_base_url, rel) or ""
    else:
        local_p = resolve_kd_video_path(row, model_key, camera_id, with_standar=False)
        if local_p is not None and local_p.exists():
            video_url = media_server.register(local_p)

    ts_list: list[float] = []
    if snap.timeline_frame is not None and not snap.timeline_frame.empty:
        tl = snap.timeline_frame
        if "video_stem" in tl.columns:
            tl = tl[tl["video_stem"] == stem]
        elif "camera_id" in tl.columns:
            tl = tl[tl["camera_id"] == camera_id]
        ts_col = "timestamp_seconds" if "timestamp_seconds" in tl.columns else ("ts" if "ts" in tl.columns else None)
        if ts_col:
            ts_list = sorted(round(float(x), 2) for x in tl[ts_col].dropna().tolist())
    return video_url, duration, ts_list


def render_multichannel_compare(
    one_shot: OneShotSnapshot | None,
    bundle: DashboardBundle,
    video_base_url: str | None,
    *,
    media_server: LocalVideoServer,
    dark_mode: bool = False,
) -> None:
    """Render halaman /0.2 Multi-Channel Compare."""
    st.markdown(
        '<div class="pl-eyebrow"><span class="pl-dot"></span>/0.2 · MULTI-CHANNEL COMPARE</div>'
        '<div class="pl-page-title">Perbandingan Multi-Channel Bebas</div>'
        '<div class="pl-page-sub">Pilih 2 sampai 4 kombinasi model dan titik CCTV untuk dibandingkan metrik maupun videonya secara paralel.</div>',
        unsafe_allow_html=True,
    )

    default_cam = st.session_state.get("compare_default_camera", "bogor-kab-bappenda2")
    if default_cam not in CAMERA_IDS:
        default_cam = "bogor-kab-bappenda2"

    def _apply_preset(slots: list[tuple[str, str]]) -> None:
        st.session_state["mc_num_channels"] = len(slots)
        for i, (m_k, c_k) in enumerate(slots):
            st.session_state[f"mc_model_{i}"] = m_k
            st.session_state[f"mc_cam_{i}"] = c_k

    p_cols = st.columns([1, 1, 1, 1], gap="small")
    p_cols[0].button(
        "4 Student (Test Bappenda 2)",
        width="stretch",
        key="mc_preset_4s",
        on_click=_apply_preset,
        args=([
            ("student_distilled_hybrid", "bogor-kab-bappenda2"),
            ("student_distilled", "bogor-kab-bappenda2"),
            ("student_distilled_feature_only", "bogor-kab-bappenda2"),
            ("student_baseline", "bogor-kab-bappenda2"),
        ],),
    )
    p_cols[1].button(
        "Teacher vs Hybrid vs One-Shot",
        width="stretch",
        key="mc_preset_3m",
        on_click=_apply_preset,
        args=([
            ("teacher_v3", default_cam),
            ("student_distilled_hybrid", default_cam),
            ("one_shot", default_cam),
        ],),
    )
    p_cols[2].button(
        "Hybrid di 4 Titik CCTV",
        width="stretch",
        key="mc_preset_4c",
        on_click=_apply_preset,
        args=([
            ("student_distilled_hybrid", "bogor-kab-bappenda1"),
            ("student_distilled_hybrid", "bogor-kab-bappenda2"),
            ("student_distilled_hybrid", "bogor-kab-pdam2"),
            ("student_distilled_hybrid", "bogor-kab-pemda2"),
        ],),
    )
    st.session_state.setdefault("mc_num_channels", 3)
    num_channels = p_cols[3].selectbox("Jumlah channel", options=[2, 3, 4], key="mc_num_channels")

    defaults = [
        ("teacher_v3", default_cam),
        ("student_distilled_hybrid", default_cam),
        ("one_shot", default_cam),
        ("student_baseline", default_cam),
    ]
    selected_pairs: list[tuple[str, str]] = []
    slot_cols = st.columns(int(num_channels), gap="small")
    for idx, col in enumerate(slot_cols):
        dm, dc = defaults[idx]
        with col:
            with st.container(border=True):
                st.caption(f"CHANNEL 0{idx + 1}")
                st.session_state.setdefault(f"mc_model_{idx}", dm)
                if st.session_state[f"mc_model_{idx}"] not in UNIFIED_MODEL_ORDER:
                    st.session_state[f"mc_model_{idx}"] = dm
                st.session_state.setdefault(f"mc_cam_{idx}", dc)
                if st.session_state[f"mc_cam_{idx}"] not in CAMERA_IDS:
                    st.session_state[f"mc_cam_{idx}"] = dc
                m_key = st.selectbox(
                    "Model",
                    options=list(UNIFIED_MODEL_ORDER),
                    format_func=lambda k: UNIFIED_MODEL_SHORT[k],
                    key=f"mc_model_{idx}",
                    label_visibility="collapsed",
                )
                c_id = st.selectbox(
                    "Kamera",
                    options=list(CAMERA_IDS),
                    format_func=lambda c: format_camera_label(c).split(" — ")[0],
                    key=f"mc_cam_{idx}",
                    label_visibility="collapsed",
                )
                selected_pairs.append((m_key, c_id))

    has_one_shot = any(m == "one_shot" for m, _ in selected_pairs)
    table_rows: list[dict[str, str]] = []
    chart_rows: list[dict[str, Any]] = []
    for idx, (m_key, c_id) in enumerate(selected_pairs):
        cam_short = format_camera_label(c_id).split(" — ")[0]
        split_name = DEFAULT_SPLIT_BY_CAMERA.get(c_id, "unknown").upper()
        if m_key == "one_shot":
            os_row = get_one_shot_camera_row(one_shot, c_id)
            cross = safe_int(os_row.get("crossings_counted")) if os_row is not None else None
            tracks = None
            fps_val = None
            dur_val = next((c["duration_s"] for c in CAMERA_LOCATIONS if c["camera_id"] == c_id), 600.0)
        else:
            st_m = get_kd_camera_stats(bundle, m_key, c_id)
            cross = st_m["crossings"]
            tracks = st_m["tracks"]
            fps_val = st_m["fps"]
            dur_val = st_m["duration_s"] or next(
                (c["duration_s"] for c in CAMERA_LOCATIONS if c["camera_id"] == c_id), 600.0
            )
        rate = (cross / (dur_val / 60.0)) if (cross is not None and dur_val and dur_val > 0) else None
        table_rows.append(
            {
                "Channel": f"0{idx + 1}",
                "Model": UNIFIED_MODEL_LABELS[m_key],
                "Titik CCTV": cam_short,
                "Split": split_name,
                "Crossing": format_count(cross),
                "Laju/mnt": f"{rate:.1f}" if rate is not None else NOT_AVAILABLE_LABEL,
                "Track Total": format_count(tracks) if tracks is not None else "n/a",
                "FPS Inferensi": f"{fps_val:.1f}" if fps_val is not None else "n/a",
            }
        )
        if cross is not None:
            chart_rows.append(
                {
                    "Channel": f"{UNIFIED_MODEL_SHORT[m_key]} · {cam_short}",
                    "Model": UNIFIED_MODEL_SHORT[m_key],
                    "Crossing": cross,
                }
            )

    c_left, c_right = st.columns([0.95, 1.45], gap="medium")
    with c_left:
        if chart_rows:
            axis_ink = "#F3F4F6" if dark_mode else "#1E2124"
            grid_col = "#3A4048" if dark_mode else "#E5E7EB"
            st.vega_lite_chart(
                pd.DataFrame(chart_rows),
                {
                    "background": "transparent",
                    "config": {
                        "axis": {"labelColor": axis_ink, "titleColor": axis_ink, "gridColor": grid_col, "domainColor": grid_col},
                        "legend": {"labelColor": axis_ink, "titleColor": axis_ink},
                        "view": {"stroke": "transparent"},
                    },
                    "height": 230,
                    "mark": {"type": "bar", "cornerRadiusEnd": 0},
                    "encoding": {
                        "y": {"field": "Channel", "type": "nominal", "sort": None, "title": None, "axis": {"labelLimit": 240}},
                        "x": {"field": "Crossing", "type": "quantitative", "title": "Jumlah Crossing Tidak Standar"},
                        "color": {
                            "field": "Model",
                            "type": "nominal",
                            "scale": {
                                "domain": list(UNIFIED_MODEL_COLORS.keys()),
                                "range": (
                                    ["#60A5FA", "#E5E7EB", "#3D8B68", "#93B4C9", "#E0B454", "#9CA3AF"]
                                    if dark_mode
                                    else list(UNIFIED_MODEL_COLORS.values())
                                ),
                            },
                            "legend": None,
                        },
                        "tooltip": [
                            {"field": "Channel", "type": "nominal"},
                            {"field": "Crossing", "type": "quantitative"},
                        ],
                    },
                },
                width="stretch",
            )
        else:
            st.info("Data crossing belum tersedia untuk channel yang dipilih.")
    with c_right:
        st.markdown(render_themed_table(pd.DataFrame(table_rows), dark_mode=dark_mode), unsafe_allow_html=True)
        if has_one_shot:
            st.caption(
                "Catatan perbandingan: One-Shot memakai skema 5 kelas (Mobil/Motor TidakStandar), "
                "sedangkan Teacher v3 & 4 Student KD memakai skema 2 kelas (Standar vs TidakStandar)."
            )

    st.divider()
    load_wall = st.toggle(
        "Muat Video Wall Sinkron (Play/Pause/Seek bersama)",
        value=False,
        key="mc_load_video_wall",
        help="Nonaktif secara default agar pindah channel instan. Aktifkan untuk memutar 2–4 video secara sinkron.",
    )
    if not load_wall:
        st.caption("Aktifkan toggle di atas untuk memuat dan menyinkronkan pemutar video untuk channel terpilih.")
        return

    wall_channels: list[dict[str, Any]] = []
    for m_key, c_id in selected_pairs:
        cam_short = format_camera_label(c_id).split(" — ")[0]
        split_name = DEFAULT_SPLIT_BY_CAMERA.get(c_id, "unknown")
        if m_key == "one_shot":
            v_url, dur, ts_list = _get_one_shot_video_info(one_shot, c_id, video_base_url, media_server)
        else:
            v_url, dur, ts_list = _get_kd_video_info(bundle, m_key, c_id, video_base_url, media_server)
        wall_channels.append(
            {
                "model_short": UNIFIED_MODEL_SHORT[m_key],
                "camera_label": cam_short,
                "split": split_name,
                "video_url": v_url,
                "duration": dur or 600.0,
                "total_events": len(ts_list),
                "timestamps": ts_list,
            }
        )

    wall_height = 510 if len(wall_channels) <= 2 else 820
    wall_html = build_video_wall_html(wall_channels, dark_mode=dark_mode)
    if hasattr(st, "iframe"):
        st.iframe(wall_html, height=wall_height)
    else:
        components.html(wall_html, height=wall_height, scrolling=False)
