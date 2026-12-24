"""Entry point dashboard Streamlit CCTV ATCS Kabupaten Bogor.

Struktur singkat:
- config.py          : konstanta navigasi, metadata 5 kamera, label/warna model, secrets
- services/          : pemuat data One-Shot & KD, server video lokal, resolver URL, formatter
- ui/                : tema Palantir/Night Mode, tabel, grafik Vega-Lite, peta v2, player & wall
- pages_view/        : 1 modul per ruang kerja (/0.1 sampai /0.5)
- assets/            : file HTML, CSS, dan JS murni (tanpa template raksasa di Python)
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_ROOT = Path(__file__).resolve().parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from config import (
    APPROACH_KD,
    CAMERA_IDS,
    NAV_COMPARE,
    NAV_DATASET,
    NAV_LANDING,
    NAV_OPTIONS,
    NAV_VIDEO,
    PAGE_TITLE,
    resolve_optional_secret,
    resolve_video_base_url,
)
from pages_view.compare_view import render_multichannel_compare
from pages_view.dataset_view import render_dataset_pipeline_tab
from pages_view.landing_view import render_landing_page
from pages_view.playback_view import render_playback_workspace
from pages_view.stats_kd_view import render_perf_efficiency_tab
from pages_view.stats_oneshot_view import render_one_shot_quality, render_one_shot_validation
from pages_view.stats_quant_view import render_quantitative_survey_tab
from services.loaders import (
    get_local_video_server,
    load_cached_kd_bundle,
    load_cached_one_shot_snapshot,
)
from ui.theme import get_streamlit_style_block


def _apply_video_navigation(cam_id: str) -> None:
    """Pindahkan state ke /0.3 Pemutar Video pada titik kamera yang dipilih."""
    st.session_state["active_workspace"] = NAV_VIDEO
    st.session_state["ws_video_pipeline"] = APPROACH_KD
    st.session_state["ws_video_subview"] = "Pemutar Video"
    if cam_id in CAMERA_IDS:
        st.session_state["rk_playback_camera"] = cam_id
        st.session_state["playback_camera"] = cam_id
        st.session_state["selected_map_camera"] = cam_id
        st.session_state.pop("playback_video", None)


def _apply_pending_navigation() -> None:
    """Terapkan navigasi dari query params atau tombol sebelum widget dirender."""
    qp_ws = str(st.query_params.get("ws", "")).strip().lower()
    qp_cam = str(st.query_params.get("cam", "")).strip()
    if qp_ws == "video":
        _apply_video_navigation(qp_cam)
        st.query_params.clear()
    elif qp_ws == "compare":
        st.session_state["active_workspace"] = NAV_COMPARE
        if qp_cam in CAMERA_IDS:
            st.session_state["compare_default_camera"] = qp_cam
        st.query_params.clear()

    pending_ws = st.session_state.pop("pending_workspace", None)
    if pending_ws in NAV_OPTIONS:
        st.session_state["active_workspace"] = pending_ws

    pending_cam = st.session_state.pop("pending_video_camera", None)
    if pending_cam:
        _apply_video_navigation(str(pending_cam))

    pending_cmp_cam = st.session_state.pop("pending_compare_camera", None)
    if pending_cmp_cam in CAMERA_IDS:
        st.session_state["compare_default_camera"] = pending_cmp_cam
        for idx in range(4):
            if f"mc_cam_{idx}" in st.session_state:
                st.session_state[f"mc_cam_{idx}"] = pending_cmp_cam


def _render_stats_workspace(one_shot, bundle) -> None:
    """Render halaman /0.5 Statistik & Rekomendasi (3 sub-tampilan)."""
    st.markdown(
        '<div class="pl-eyebrow"><span class="pl-dot"></span>/0.5 · STATISTIK &amp; REKOMENDASI</div>'
        '<div class="pl-page-title">Evaluasi Model, Statistika &amp; Prioritas Survei</div>',
        unsafe_allow_html=True,
    )
    stat_view = st.radio(
        "Tampilan Statistik",
        options=[
            "Statistika & Prioritas Survei",
            "Performa & Kompresi Model (KD)",
            "Validasi One-Shot (Holdout)",
        ],
        horizontal=True,
        label_visibility="collapsed",
        key="ws_stats_view",
    )
    if stat_view == "Statistika & Prioritas Survei":
        render_quantitative_survey_tab(bundle)
    elif stat_view == "Performa & Kompresi Model (KD)":
        render_perf_efficiency_tab(bundle)
    else:
        render_one_shot_validation(one_shot)
        render_one_shot_quality(one_shot.summary)


def main() -> None:
    st.set_page_config(page_title=PAGE_TITLE, layout="wide")
    dark_mode = bool(st.session_state.get("night_mode", False))
    st.markdown(get_streamlit_style_block(dark_mode), unsafe_allow_html=True)

    _apply_pending_navigation()
    if st.session_state.get("active_workspace") not in NAV_OPTIONS:
        st.session_state["active_workspace"] = NAV_LANDING

    with st.sidebar:
        st.markdown(
            '<div class="pl-eyebrow"><span class="pl-dot"></span>CCTV ATCS · BOGOR</div>'
            '<div class="pl-sidebar-brand">Monitoring Lampu Kendaraan</div>',
            unsafe_allow_html=True,
        )
        workspace = st.radio(
            "Navigasi",
            options=list(NAV_OPTIONS),
            key="active_workspace",
            label_visibility="collapsed",
        )
        st.divider()
        st.toggle("Night Mode", key="night_mode")
        video_base_url = resolve_video_base_url()
        st.caption("Arsip rekaman 2 Okt 2026 (18:57–19:44 WIB), bukan live streaming.")
        st.caption("Open-source credits tercantum di `CREDITS.md`.")

    one_shot = load_cached_one_shot_snapshot()
    bundle = load_cached_kd_bundle()
    media_server = get_local_video_server()

    def _go_video(cam_id: str) -> None:
        st.session_state["pending_workspace"] = NAV_VIDEO
        st.session_state["pending_video_camera"] = cam_id
        st.rerun()

    def _go_compare(cam_id: str) -> None:
        st.session_state["pending_workspace"] = NAV_COMPARE
        st.session_state["pending_compare_camera"] = cam_id
        st.rerun()

    if workspace == NAV_LANDING:
        render_landing_page(
            one_shot,
            bundle,
            video_base_url=video_base_url,
            media_server=media_server,
            carto_api_key=resolve_optional_secret("CARTO_API_KEY"),
            dark_mode=dark_mode,
            on_open_video=_go_video,
            on_open_compare=_go_compare,
        )
    elif workspace == NAV_COMPARE:
        render_multichannel_compare(
            one_shot,
            bundle,
            video_base_url,
            media_server=media_server,
            dark_mode=dark_mode,
        )
    elif workspace == NAV_VIDEO:
        render_playback_workspace(
            one_shot,
            bundle,
            video_base_url,
            media_server=media_server,
        )
    elif workspace == NAV_DATASET:
        st.markdown(
            '<div class="pl-eyebrow"><span class="pl-dot"></span>/0.4 · DATASET &amp; AUDIT</div>'
            '<div class="pl-page-title">Alur Penyusunan Dataset (Format Deck)</div>',
            unsafe_allow_html=True,
        )
        render_dataset_pipeline_tab(bundle)
    else:
        _render_stats_workspace(one_shot, bundle)


if __name__ == "__main__":
    main()
