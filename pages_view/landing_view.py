"""/0.1 Peta & Ringkasan: pengantar pembaca baru, peta Leaflet interaktif, dan kronologi 2 Okt 2026."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd
import streamlit as st

from config import (
    CAMERA_IDS,
    CAMERA_LOCATIONS,
    UNIFIED_MODEL_ORDER,
    UNIFIED_MODEL_SHORT,
)
from services.formatters import safe_float, safe_int
from services.kd_data import (
    NOT_AVAILABLE_LABEL,
    DashboardBundle,
    format_camera_label,
    format_count,
)
from services.media_server import LocalVideoServer
from services.one_shot_data import CountingSnapshot as OneShotSnapshot
from services.video_urls import resolve_raw_video_url
from ui.map_component import render_landing_map
from ui.theme import render_themed_table


def get_one_shot_camera_row(snapshot: OneShotSnapshot | None, camera_id: str) -> pd.Series | None:
    """Ambil baris statistik per kamera dari snapshot One-Shot."""
    if snapshot is None or snapshot.camera_table is None or snapshot.camera_table.empty:
        return None
    df = snapshot.camera_table
    if "camera_id" not in df.columns:
        return None
    matches = df[df["camera_id"] == camera_id]
    return matches.iloc[0] if not matches.empty else None


def get_kd_camera_stats(bundle: DashboardBundle, model_key: str, camera_id: str) -> dict[str, Any]:
    """Ambil jumlah crossing, track, FPS, dan durasi satu model KD pada satu kamera."""
    snap = bundle.models.get(model_key)
    empty = {"crossings": None, "tracks": None, "fps": None, "duration_s": None}
    if snap is None or snap.camera_table is None or snap.camera_table.empty:
        return empty
    df = snap.camera_table
    if "camera_id" not in df.columns:
        return empty
    matches = df[df["camera_id"] == camera_id]
    if matches.empty:
        return empty
    row = matches.iloc[0]
    cross_col = next(
        (c for c in ("line_crossings_counted", "crossings_counted", "crossings") if c in df.columns),
        None,
    )
    track_col = next((c for c in ("tracks_total", "track_count") if c in df.columns), None)
    fps_val = None
    dur_val = None
    vdf = getattr(snap, "per_video_frame", None)
    if vdf is not None and not vdf.empty and "camera_id" in vdf.columns:
        vm = vdf[vdf["camera_id"] == camera_id]
        if not vm.empty:
            raw_fps = vm.iloc[0].get("inference_fps")
            raw_dur = vm.iloc[0].get("duration_seconds")
            fps_val = safe_float(raw_fps, -1.0) if pd.notna(raw_fps) else None
            if fps_val is not None and fps_val < 0:
                fps_val = None
            dur_val = safe_float(raw_dur, -1.0) if pd.notna(raw_dur) else None
            if dur_val is not None and dur_val <= 0:
                dur_val = None
    return {
        "crossings": safe_int(row.get(cross_col)) if cross_col else None,
        "tracks": safe_int(row.get(track_col)) if track_col else None,
        "fps": fps_val,
        "duration_s": dur_val,
    }


def _build_map_markers(
    one_shot: OneShotSnapshot | None,
    bundle: DashboardBundle,
    video_base_url: str | None,
    media_server: LocalVideoServer,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for cam in CAMERA_LOCATIONS:
        cid = cam["camera_id"]
        os_row = get_one_shot_camera_row(one_shot, cid)
        os_cross = safe_int(os_row.get("crossings_counted")) if os_row is not None else None
        t_stats = get_kd_camera_stats(bundle, "teacher_v3", cid)
        h_stats = get_kd_camera_stats(bundle, "student_distilled_hybrid", cid)
        items.append(
            {
                **cam,
                "one_shot_crossings": os_cross,
                "teacher_crossings": t_stats["crossings"],
                "hybrid_crossings": h_stats["crossings"],
                "raw_video_url": resolve_raw_video_url(cid, video_base_url, media_server),
                "maps_url": f"https://www.google.com/maps?q={cam['lat']},{cam['lon']}",
            }
        )
    return items


def render_landing_page(
    one_shot: OneShotSnapshot | None,
    bundle: DashboardBundle,
    *,
    video_base_url: str | None,
    media_server: LocalVideoServer,
    carto_api_key: str = "",
    dark_mode: bool = False,
    on_open_video: Callable[[str], None],
    on_open_compare: Callable[[str], None],
) -> None:
    """Render halaman utama /0.1 Peta & Ringkasan."""
    st.markdown(
        '<div class="pl-eyebrow"><span class="pl-dot"></span>/0.1 · ARSIP REKAMAN CCTV ATCS KAB. BOGOR (BUKAN LIVE STREAMING)</div>'
        '<div class="pl-page-title">Peta Titik Pantau &amp; Ringkasan Sistem</div>'
        '<div class="pl-page-sub">Analisis rekaman historis malam hari tanggal <strong>2 Oktober 2026 (18:57–19:44 WIB)</strong> dari 5 kamera CCTV ATCS Kabupaten Bogor (bukan pemantauan live streaming).</div>'
        '<div class="pl-intro-grid">'
        '<div class="pl-intro-cell"><div class="pl-intro-kicker">01 · Sumber Rekaman (Offline)</div><div class="pl-intro-body">5 klip direkam <strong>berurutan</strong> (bukan simultan &amp; bukan <em>live streaming</em>) pada 2 Okt 2026, total ~45 menit (4 kamera × 600 dtk, Pemda 2: 313,6 dtk).</div></div>'
        '<div class="pl-intro-cell"><div class="pl-intro-kicker">02 · Cara Kerja Singkat</div><div class="pl-intro-body">Setiap kamera diuji dengan beberapa model deteksi (<em>One-Shot</em>, <em>Teacher v3</em>, dan versi ringan hasil <em>Knowledge Distillation</em>) agar hasil bisa dibandingkan secara transparan.</div></div>'
        '<div class="pl-intro-cell"><div class="pl-intro-kicker">03 · Mulai dari Sini</div><div class="pl-intro-body">Klik titik pada peta untuk menonton video asli (<em>raw</em>), atau buka menu <strong>Multi-Channel Compare</strong> di sidebar untuk menyandingkan hingga 4 video dan angka sekaligus.</div></div>'
        "</div>",
        unsafe_allow_html=True,
    )

    hybrid_map50 = NOT_AVAILABLE_LABEL
    if bundle.kd_ablation_5model is not None and not bundle.kd_ablation_5model.empty:
        row = bundle.kd_ablation_5model[bundle.kd_ablation_5model["model"] == "Hybrid Feature+Response KD"]
        if not row.empty and pd.notna(row.iloc[0].get("mAP50")):
            hybrid_map50 = f"{safe_float(row.iloc[0].get('mAP50')):.4f}"

    os_total = safe_int(one_shot.summary.get("line_crossings_counted")) if one_shot else None
    t_snap = bundle.models.get("teacher_v3")
    t_test = safe_int(t_snap.summary.get("line_crossings_counted")) if (t_snap and t_snap.summary) else None

    kpi = st.columns(4, gap="small")
    kpi[0].metric("Titik CCTV ATCS", "5", delta="2 train · 1 val · 2 test", delta_color="off", border=True)
    kpi[1].metric("Model Terpadu", "6", delta="1 One-Shot + 5 KD", delta_color="off", border=True)
    kpi[2].metric("Hybrid KD mAP@50", hybrid_map50, delta="Split test 254 frame", delta_color="off", border=True)
    kpi[3].metric(
        "Crossing Test (Ref)",
        format_count(t_test),
        delta=f"One-Shot 5K: {format_count(os_total)}",
        delta_color="off",
        border=True,
    )

    if st.session_state.get("selected_map_camera") not in CAMERA_IDS:
        st.session_state["selected_map_camera"] = "bogor-kab-bappenda2"

    map_col, side_col = st.columns([1.85, 1.0], gap="medium")
    markers = _build_map_markers(one_shot, bundle, video_base_url, media_server)

    with side_col:
        selected_cam = st.selectbox(
            "Inspeksi Titik CCTV",
            options=list(CAMERA_IDS),
            index=CAMERA_IDS.index(st.session_state["selected_map_camera"]),
            format_func=format_camera_label,
        )
        st.session_state["selected_map_camera"] = selected_cam
        cam_meta = next(c for c in markers if c["camera_id"] == selected_cam)
        st.markdown(
            f"**{cam_meta['full_name']}**  \n"
            f"Split: `{cam_meta['split'].upper()}` · Resolusi: `{cam_meta['resolution']}` · Durasi: `{cam_meta['duration_s']:.0f} dtk`  \n"
            f"Direkam: `{cam_meta['recorded_window']}` (2 Okt 2026)  \n"
            f"GPS: `{cam_meta['lat']:.6f}, {cam_meta['lon']:.6f}`"
        )
        if cam_meta["shared_anchor"]:
            st.caption("Catatan: koordinat metadata Bappenda 1, 2, dan 3 identik (berimpit).")

        rows: list[dict[str, str]] = []
        for m_key in UNIFIED_MODEL_ORDER:
            if m_key == "one_shot":
                os_r = get_one_shot_camera_row(one_shot, selected_cam)
                cnt = safe_int(os_r.get("crossings_counted")) if os_r is not None else None
                rows.append({"Model": UNIFIED_MODEL_SHORT[m_key], "Crossing": format_count(cnt), "FPS": "n/a"})
            else:
                st_m = get_kd_camera_stats(bundle, m_key, selected_cam)
                fps_txt = f"{st_m['fps']:.1f}" if st_m["fps"] is not None else "n/a"
                rows.append({"Model": UNIFIED_MODEL_SHORT[m_key], "Crossing": format_count(st_m["crossings"]), "FPS": fps_txt})
        st.markdown(render_themed_table(pd.DataFrame(rows), dark_mode=dark_mode), unsafe_allow_html=True)

        act1, act2 = st.columns(2, gap="small")
        if act1.button("Pemantauan Video", type="primary", width="stretch", key="landing_go_video"):
            on_open_video(selected_cam)
        if act2.button("Multi-Channel", width="stretch", key="landing_go_compare"):
            on_open_compare(selected_cam)
        st.link_button(
            f"Buka Koordinat di Google Maps ({cam_meta['lat']:.5f}, {cam_meta['lon']:.5f})",
            cam_meta["maps_url"],
            width="stretch",
        )

    with map_col:
        clicked_cam = render_landing_map(
            markers,
            st.session_state["selected_map_camera"],
            carto_api_key=carto_api_key,
            dark_mode=dark_mode,
        )
        if clicked_cam and clicked_cam in CAMERA_IDS:
            on_open_video(clicked_cam)

    st.markdown("#### Kronologi Perekaman (2 Oktober 2026 · Berurutan, Bukan Live Streaming)")
    chrono_rows = [
        {
            "Urutan": f"0{c['recorded_order']}",
            "Titik CCTV": c["label"],
            "Split": c["split"].upper(),
            "Waktu Rekam (WIB)": c["recorded_window"],
            "Durasi": f"{c['duration_s']:.1f} dtk",
            "Catatan": "Aliran HLS terputus di tengah sesi" if c["camera_id"] == "bogor-kab-pemda2" else "Sesi penuh",
        }
        for c in sorted(CAMERA_LOCATIONS, key=lambda x: x["recorded_order"])
    ]
    st.markdown(render_themed_table(pd.DataFrame(chrono_rows), dark_mode=dark_mode), unsafe_allow_html=True)
    st.caption(
        "Jeda awal antara Bappenda 1 (18:57:59) hingga Pemda 2 (19:39:06) sekitar ~41 menit; "
        "angka lintas kamera mencerminkan sesi berurutan tersebut, bukan kondisi simultan real-time."
    )
