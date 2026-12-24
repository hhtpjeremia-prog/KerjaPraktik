"""/0.3 Pemantauan Video: pemutar overlay & galeri crop event untuk kedua metode."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from config import APPROACH_KD, APPROACH_ONE_SHOT, KD_CLASS_LABELS, ONE_SHOT_CLASS_LABELS
from services.formatters import pick_nonempty_value, safe_float
from services.kd_data import (
    DEFAULT_SPLIT_BY_CAMERA,
    MODEL_LABELS,
    MODEL_ORDER,
    STATE_READY,
    CountingSnapshot as KdSnapshot,
    DashboardBundle,
    format_camera_label,
    get_video_inference_stats,
)
from services.media_server import LocalVideoServer
from services.one_shot_data import (
    STATE_EMPTY,
    STATE_ERROR,
    STATE_PARTIAL,
    CountingSnapshot as OneShotSnapshot,
)
from services.video_urls import (
    build_remote_video_url,
    resolve_kd_crop_path,
    resolve_kd_video_path,
    resolve_one_shot_path,
    serialize_kd_events,
    serialize_one_shot_events,
)
from ui.video_player import build_player_html


def _first_ready_model_index(bundle: DashboardBundle) -> int:
    for idx, key in enumerate(MODEL_ORDER):
        snap = bundle.models.get(key)
        if snap is not None and snap.state == STATE_READY:
            return idx
    return 0


def render_one_shot_state_notice(snapshot: OneShotSnapshot) -> bool:
    """Tampilkan peringatan jika artefak One-Shot belum lengkap; True jika siap ditampilkan."""
    if snapshot.state == STATE_EMPTY:
        st.warning(
            "Belum ada hasil model One-Shot. Pastikan `artifacts/nb06/counting_summary.json` "
            "dan `counting_by_video.csv` tersedia."
        )
        return False
    if snapshot.state == STATE_PARTIAL:
        missing_list = ", ".join(f"`{name}`" for name in snapshot.missing_artifacts)
        st.warning(f"Data ringkasan One-Shot (5 Classes) belum lengkap: {missing_list}.")
        return False
    if snapshot.state == STATE_ERROR:
        st.error(f"Data One-Shot (5 Classes) tidak dapat dibaca: {snapshot.error_message}")
        return False
    return True


def _render_kd_playback(
    bundle: DashboardBundle,
    video_base_url: str | None,
    media_server: LocalVideoServer,
) -> None:
    st.subheader("Playback overlay & timeline pelintasan")
    sel_cols = st.columns([1, 1], gap="medium")
    model_options = list(MODEL_ORDER)
    if (
        "rk_playback_model" not in st.session_state
        or st.session_state["rk_playback_model"] not in model_options
    ):
        st.session_state["rk_playback_model"] = model_options[_first_ready_model_index(bundle)]
    selected_model = sel_cols[0].selectbox(
        "Model",
        options=model_options,
        format_func=lambda k: MODEL_LABELS.get(k, k),
        key="rk_playback_model",
    )
    snapshot: KdSnapshot | None = bundle.models.get(selected_model)
    if snapshot is None or snapshot.state != STATE_READY or not snapshot.overlay_manifest:
        st.info(f"Video overlay belum tersedia untuk {MODEL_LABELS.get(selected_model, selected_model)}.")
        return

    manifest_frame = pd.DataFrame(snapshot.overlay_manifest)
    if manifest_frame.empty or "camera_id" not in manifest_frame.columns:
        st.info("Manifest overlay kosong.")
        return

    counted_splits = ("test",)
    if snapshot.summary and isinstance(snapshot.summary.get("counted_splits"), list) and snapshot.summary["counted_splits"]:
        counted_splits = tuple(str(s) for s in snapshot.summary["counted_splits"])

    split_series = (
        manifest_frame["split"].where(
            manifest_frame["split"].notna(),
            manifest_frame["camera_id"].map(lambda c: DEFAULT_SPLIT_BY_CAMERA.get(str(c), "unknown")),
        )
        if "split" in manifest_frame.columns
        else manifest_frame["camera_id"].map(lambda c: DEFAULT_SPLIT_BY_CAMERA.get(str(c), "unknown"))
    )
    test_cams = sorted(manifest_frame.loc[split_series.isin(counted_splits), "camera_id"].unique().tolist())
    other_cams = sorted(set(manifest_frame["camera_id"].unique().tolist()) - set(test_cams))
    camera_options = [*test_cams, *other_cams]
    if not camera_options:
        st.info("Tidak ada titik CCTV pada manifest overlay.")
        return

    if (
        "rk_playback_camera" not in st.session_state
        or st.session_state["rk_playback_camera"] not in camera_options
    ):
        st.session_state["rk_playback_camera"] = camera_options[0]
    selected_camera = sel_cols[1].selectbox(
        "Titik CCTV",
        options=camera_options,
        format_func=format_camera_label,
        key="rk_playback_camera",
    )
    show_standar_bbox = st.toggle(
        "Tampilkan bbox Standar",
        value=False,
        key="rk_show_standar_bbox",
        help="Default nonaktif (hanya TidakStandar). Aktifkan untuk memuat video overlay dengan bbox Standar.",
    )

    video_row = manifest_frame[manifest_frame["camera_id"] == selected_camera].iloc[0]
    cam_label = format_camera_label(str(selected_camera))
    split_name = pick_nonempty_value(video_row.get("split")) or DEFAULT_SPLIT_BY_CAMERA.get(str(selected_camera), "unknown")
    if split_name not in counted_splits:
        st.info(
            f"Titik CCTV **{cam_label}** (`{selected_camera}`) berada pada split `{split_name}` "
            "(mode presentasi/inspeksi, bukan angka resmi evaluasi test)."
        )

    active_show_standar = show_standar_bbox
    if video_base_url:
        standar_rel = pick_nonempty_value(video_row.get("video_relpath_with_standar")) or ""
        default_rel = pick_nonempty_value(video_row.get("video_relpath")) or f"revisi_kp/{selected_model}/{selected_camera}_overlay.mp4"
        if show_standar_bbox and standar_rel:
            relpath = standar_rel
        else:
            if show_standar_bbox and not standar_rel:
                st.info("Video overlay dengan bbox Standar belum tersedia di manifest; menampilkan overlay default.")
                active_show_standar = False
            relpath = default_rel
        video_url = build_remote_video_url(video_base_url, relpath)
        if not video_url:
            st.warning("Manifest video tidak memuat `video_relpath` untuk mode cloud streaming.")
            return
    else:
        overlay_path = resolve_kd_video_path(video_row, selected_model, str(selected_camera), with_standar=show_standar_bbox)
        if overlay_path is None and show_standar_bbox:
            fallback = resolve_kd_video_path(video_row, selected_model, str(selected_camera), with_standar=False)
            if fallback is not None:
                st.info("Video overlay dengan bbox Standar belum tersedia secara lokal; menampilkan overlay default.")
                overlay_path = fallback
                active_show_standar = False
        if overlay_path is None:
            st.info(
                "Video overlay lokal belum ditemukan. Tambahkan `VIDEO_BASE_URL` di **App Settings → Secrets** "
                "untuk mode streaming cloud."
            )
            return
        video_url = media_server.register(overlay_path)

    video_stem = pick_nonempty_value(video_row.get("video_stem")) or str(selected_camera)
    fps = safe_float(video_row.get("fps"), 25.0)
    if fps <= 0.0:
        fps = 25.0
    duration_seconds = safe_float(video_row.get("duration_seconds"), 0.0)
    inf_fps, ms_per_frame, csv_video_fps = get_video_inference_stats(snapshot, str(selected_camera), video_stem)
    badge_video_fps = fps if video_row.get("fps") is not None else csv_video_fps

    video_timeline = pd.DataFrame()
    if snapshot.timeline_frame is not None and not snapshot.timeline_frame.empty:
        tl = snapshot.timeline_frame
        video_timeline = (
            tl[tl["video_stem"] == video_stem].copy()
            if "video_stem" in tl.columns
            else tl[tl["camera_id"] == selected_camera].copy()
        )
    events = serialize_kd_events(
        video_timeline,
        fps,
        event_clip_manifest=snapshot.event_clip_manifest,
        camera_id=str(selected_camera),
        video_stem=video_stem,
    )
    standar_note = "aktif" if active_show_standar else "nonaktif (hanya TidakStandar)"
    legend_html = (
        '<span class="legend-item"><span class="legend-dot" style="background:#ef4444;"></span>'
        "TidakStandar (pelintasan garis)</span>"
        '<span class="legend-item"><span class="legend-dot" style="background:#38bdf8;"></span>'
        f"Standar bbox: {standar_note}</span>"
    )
    player_html = build_player_html(
        video_url_primary=video_url,
        title_text=f"{MODEL_LABELS.get(selected_model, selected_model)} — {cam_label}",
        camera_label=cam_label,
        video_stem=video_stem,
        fps=fps,
        duration_seconds=duration_seconds,
        events=events,
        metric_cards=(
            ("total", "Total Crossing", "Semua kelas tidak standar"),
            ("tidak_standar", "TidakStandar", "Lampu menyimpang / silau"),
            ("standar", "Standar", "Lampu sesuai standar"),
        ),
        legend_items_html=legend_html,
        id_prefix="T",
        show_direction=False,
        show_fps_monitor=True,
        inference_fps=inf_fps,
        ms_per_frame=ms_per_frame,
        video_fps=badge_video_fps,
        empty_waiting_text="Menunggu kendaraan melewati garis hitung...",
        progress_caption="Siap diputar — angka counting bertambah otomatis saat kendaraan melewati garis hitung.",
        dark_mode=bool(st.session_state.get("night_mode", False)),
    )
    if hasattr(st, "iframe"):
        st.iframe(player_html, height=780)
    else:
        components.html(player_html, height=780, scrolling=False)
    if video_base_url and video_url.startswith(("http://", "https://")):
        st.link_button("Buka / Unduh Video Langsung", video_url)


def _render_kd_gallery(bundle: DashboardBundle) -> None:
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
    snapshot: KdSnapshot | None = bundle.models.get(selected_model)
    if snapshot is None or snapshot.state != STATE_READY or not snapshot.event_clip_manifest:
        st.info(f"Crop event belum tersedia untuk {MODEL_LABELS.get(selected_model, selected_model)}.")
        return

    clips = pd.DataFrame(snapshot.event_clip_manifest)
    if clips.empty or "camera_id" not in clips.columns:
        st.info("Tidak ada event crossing yang terekam untuk model ini.")
        return
    cameras = sorted(clips["camera_id"].dropna().unique().tolist())
    selected_camera = sel_cols[1].selectbox(
        "Titik CCTV",
        options=["Semua titik", *cameras],
        format_func=lambda c: "Semua titik" if c == "Semua titik" else format_camera_label(str(c)),
        key="rk_gallery_camera",
    )
    filtered = clips if selected_camera == "Semua titik" else clips[clips["camera_id"] == selected_camera]
    if filtered.empty:
        st.info("Tidak ada crop event untuk filter kamera tersebut.")
        return
    filtered = filtered.reset_index(drop=True)
    st.caption(f"{len(filtered)} event crossing cocok dengan filter.")

    detail_tab, grid_tab = st.tabs(["Detail event", "Grid 8 × 8"])
    with detail_tab:
        idx_key = f"rk_gallery_idx_{selected_model}"
        if idx_key not in st.session_state or st.session_state[idx_key] >= len(filtered):
            st.session_state[idx_key] = 0
        idx = int(st.session_state[idx_key])
        item = filtered.iloc[idx]
        crop_path = resolve_kd_crop_path(item.get("crop_path"))
        img_col, det_col = st.columns([1.25, 1.0], gap="large")
        with img_col:
            if crop_path is not None and crop_path.is_file():
                st.image(str(crop_path), caption=f"Track {item.get('track_id', '?')} · {item.get('class_name', 'TidakStandar')}", width="stretch")
            else:
                st.warning("File crop tidak ditemukan pada lingkungan ini.")
        with det_col:
            st.markdown(f"### {KD_CLASS_LABELS.get(str(item.get('class_name', 'TidakStandar')), 'TidakStandar')}")
            st.write(f"**Track ID:** {item.get('track_id', 'n/a')}")
            st.write(f"**CCTV:** {format_camera_label(str(item.get('camera_id', '')))}")
            st.write(f"**Detik crossing:** {safe_float(item.get('timestamp_seconds', 0.0)):.2f} dtk")
            st.write(f"**Frame:** {item.get('crossing_frame', item.get('first_frame', 'n/a'))}")
            st.write(f"**Confidence:** {safe_float(item.get('score', 0.0)) * 100.0:.1f}%")
            p_col, n_col = st.columns(2)
            if p_col.button("← Sebelumnya", disabled=idx == 0, width="stretch", key="rk_gal_prev"):
                st.session_state[idx_key] = max(0, idx - 1)
                st.rerun()
            if n_col.button("Berikutnya →", disabled=idx >= len(filtered) - 1, width="stretch", key="rk_gal_next"):
                st.session_state[idx_key] = min(len(filtered) - 1, idx + 1)
                st.rerun()
    with grid_tab:
        page_count = max(1, (len(filtered) - 1) // 64 + 1)
        page = st.number_input("Halaman grid", min_value=1, max_value=page_count, value=1, step=1, key="rk_gallery_page")
        page_frame = filtered.iloc[(page - 1) * 64 : page * 64]
        for start in range(0, len(page_frame), 8):
            cols = st.columns(8, gap="small")
            for col, (_, item) in zip(cols, page_frame.iloc[start : start + 8].iterrows()):
                cp = resolve_kd_crop_path(item.get("crop_path"))
                with col:
                    if cp is not None and cp.is_file():
                        st.image(str(cp), caption=f"T{item.get('track_id', '?')}", width="stretch")


def _render_one_shot_playback(
    snapshot: OneShotSnapshot,
    video_base_url: str | None,
    media_server: LocalVideoServer,
) -> None:
    st.subheader("Playback overlay dan timeline pelintasan")
    if not snapshot.overlay_manifest or snapshot.timeline_frame is None:
        st.info("Video pemantauan tersedia setelah artefak `overlay_manifest.json` dan `counting_timeline.csv` disiapkan.")
        return
    manifest_frame = pd.DataFrame(snapshot.overlay_manifest)
    counted_splits = set(snapshot.summary.get("counted_splits", []))
    counted_cams = sorted(manifest_frame.loc[manifest_frame["split"].isin(counted_splits), "camera_id"].unique().tolist())
    other_cams = sorted(set(manifest_frame["camera_id"].unique().tolist()) - set(counted_cams))
    camera_options = ["Semua titik", *counted_cams, *other_cams]
    default_idx = 1 if counted_cams else 0
    if (
        "playback_camera" not in st.session_state
        or st.session_state["playback_camera"] not in camera_options
    ):
        st.session_state["playback_camera"] = camera_options[default_idx]
    sel_cols = st.columns([1, 1.4], gap="medium")
    selected_camera = sel_cols[0].selectbox(
        "Titik CCTV",
        camera_options,
        format_func=lambda c: "Semua titik" if c == "Semua titik" else format_camera_label(str(c)),
        key="playback_camera",
    )
    filtered_manifest = (
        manifest_frame if selected_camera == "Semua titik" else manifest_frame[manifest_frame["camera_id"] == selected_camera]
    )
    if filtered_manifest.empty:
        st.info("Tidak ada video overlay untuk titik ini.")
        return
    selected_video = sel_cols[1].selectbox("Video overlay", filtered_manifest["video_stem"].tolist(), key="playback_video")
    video_row = filtered_manifest[filtered_manifest["video_stem"] == selected_video].iloc[0]
    video_timeline = snapshot.timeline_frame[snapshot.timeline_frame["video_stem"] == selected_video].copy()
    if video_timeline.empty:
        st.warning("Belum ada event tracking pada video ini.")
    elif video_row["split"] not in counted_splits:
        st.info(
            f"Video ini berasal dari split `{video_row['split']}`. Counting yang tampil adalah "
            "mode presentasi/inspeksi, bukan angka resmi evaluasi test."
        )

    if video_base_url:
        url_with = build_remote_video_url(
            video_base_url,
            pick_nonempty_value(video_row.get("video_relpath_with_mask"), video_row.get("overlay_path_with_mask")),
        )
        url_without = build_remote_video_url(
            video_base_url,
            pick_nonempty_value(video_row.get("video_relpath_without_mask"), video_row.get("overlay_path_without_mask")),
        )
        if not url_with and not url_without:
            st.warning("Manifest video tidak memuat path relatif untuk mode cloud streaming.")
            return
    else:
        with_p = resolve_one_shot_path(pick_nonempty_value(video_row.get("overlay_path_with_mask"), video_row.get("overlay_path")))
        without_p = resolve_one_shot_path(pick_nonempty_value(video_row.get("overlay_path_without_mask")))
        if (with_p is None or not with_p.exists()) and (without_p is None or not without_p.exists()):
            st.info("Video overlay belum terhubung. Tambahkan `VIDEO_BASE_URL` di **App Settings → Secrets**.")
            return
        url_with = media_server.register(with_p) if (with_p is not None and with_p.exists()) else None
        url_without = media_server.register(without_p) if (without_p is not None and without_p.exists()) else None

    fps = float(video_row.get("fps", 25.0))
    duration_seconds = float(video_row.get("duration_seconds", 0.0))
    events = serialize_one_shot_events(
        video_timeline, fps, event_clip_manifest=snapshot.event_clip_manifest, video_stem=str(selected_video)
    )
    legend_html = (
        '<span class="legend-item"><span class="legend-dot" style="background:#ef4444;"></span>'
        "Mobil Tidak Standar</span>"
        '<span class="legend-item"><span class="legend-dot" style="background:#f59e0b;"></span>'
        "Motor Tidak Standar</span>"
    )
    primary_url = url_with or url_without or ""
    alt_url = url_without if (url_with and url_without) else ""
    player_html = build_player_html(
        video_url_primary=primary_url,
        video_url_alt=alt_url or "",
        title_text=f"One-Shot (5 Classes) — {format_camera_label(str(video_row['camera_id']))}",
        camera_label=format_camera_label(str(video_row["camera_id"])),
        video_stem=str(selected_video),
        fps=fps,
        duration_seconds=duration_seconds,
        events=events,
        metric_cards=(
            ("total", "Total Crossing", "Mobil + Motor tidak standar"),
            ("mobil", "Mobil Tidak Standar", "Melintasi garis hitung"),
            ("motor", "Motor Tidak Standar", "Melintasi garis hitung"),
        ),
        legend_items_html=legend_html,
        id_prefix="ID",
        show_direction=False,
        show_mask_toggle=bool(url_with and url_without),
        show_fps_monitor=False,
        empty_waiting_text="Menunggu kendaraan melewati garis hitung...",
        progress_caption="Siap diputar — angka counting bertambah otomatis saat kendaraan melewati garis hitung.",
        dark_mode=bool(st.session_state.get("night_mode", False)),
    )
    if hasattr(st, "iframe"):
        st.iframe(player_html, height=690)
    else:
        components.html(player_html, height=690, scrolling=False)
    fallback_remote = url_with or url_without
    if video_base_url and isinstance(fallback_remote, str) and fallback_remote.startswith(("http://", "https://")):
        st.link_button("Buka / Unduh Video Langsung", fallback_remote)


def _render_one_shot_gallery(snapshot: OneShotSnapshot) -> None:
    st.subheader("Galeri crop event")
    st.caption("Setiap item menampilkan crop bbox kendaraan agar event mudah dibandingkan.")
    if not snapshot.event_clip_manifest:
        st.info("Event belum tersedia.")
        return
    clips = pd.DataFrame(snapshot.event_clip_manifest)
    clips = clips[clips["class_name"].isin({"MobilTidakStandar", "MotorTidakStandar"})].copy()
    f_cols = st.columns(2, gap="medium")
    class_filter = f_cols[0].selectbox(
        "Kelas event", ["Semua tidak standar", "Mobil tidak standar", "Motor tidak standar"], key="clip_class"
    )
    cam_filter = f_cols[1].selectbox(
        "Titik CCTV",
        ["Semua titik", *sorted(clips["camera_id"].unique().tolist())],
        format_func=lambda c: "Semua titik" if c == "Semua titik" else format_camera_label(str(c)),
        key="clip_camera",
    )
    filtered = clips.copy()
    if class_filter == "Mobil tidak standar":
        filtered = filtered[filtered["class_name"].str.startswith("Mobil")]
    elif class_filter == "Motor tidak standar":
        filtered = filtered[filtered["class_name"].str.startswith("Motor")]
    if cam_filter != "Semua titik":
        filtered = filtered[filtered["camera_id"] == cam_filter]
    if filtered.empty:
        st.info("Tidak ada footage untuk filter tersebut.")
        return
    filtered = filtered.reset_index(drop=True)
    st.caption(f"{len(filtered)} event cocok dengan filter.")

    gallery_tab, grid_tab = st.tabs(["Detail event", "Grid 8 × 8"])
    mask_ok = False
    if "crop_path_with_mask" in filtered.columns and "crop_path_without_mask" in filtered.columns:
        vals = filtered[["crop_path_with_mask", "crop_path_without_mask"]].fillna("").astype(str)
        mask_ok = bool(vals.apply(lambda col: col.str.strip().ne("").any()).all())
    if mask_ok:
        mask_view = st.radio("Tampilan segmentasi crop", ["Mask tampil", "Mask disembunyikan"], horizontal=True, key="gallery_mask_view")
        crop_col = "crop_path_with_mask" if mask_view == "Mask tampil" else "crop_path_without_mask"
    else:
        crop_col = "crop_path"
    with gallery_tab:
        if "gallery_index" not in st.session_state or st.session_state.gallery_index >= len(filtered):
            st.session_state.gallery_index = 0
        idx = int(st.session_state.gallery_index)
        clip = filtered.iloc[idx]
        raw_val = clip.get(crop_col, "")
        if pd.isna(raw_val) or not str(raw_val).strip():
            raw_val = clip.get("crop_path", "") if crop_col == "crop_path_without_mask" else ""
        cp = resolve_one_shot_path(raw_val)
        img_col, det_col = st.columns([1.25, 1], gap="large")
        with img_col:
            if cp is not None and cp.exists():
                st.image(str(cp), caption=f"ID {clip['vehicle_id']} · {ONE_SHOT_CLASS_LABELS.get(clip['class_name'], clip['class_name'])}", width="stretch")
            else:
                st.warning(f"Crop belum ditemukan: `{cp}`.")
        with det_col:
            cls_name = str(clip["class_name"])
            st.markdown(f"### {ONE_SHOT_CLASS_LABELS.get(cls_name, cls_name)}")
            st.write(f"**ID kendaraan:** {clip['vehicle_id']}")
            st.write(f"**Jenis:** {'Mobil' if cls_name.startswith('Mobil') else 'Motor'}")
            st.write(f"**CCTV:** {format_camera_label(str(clip['camera_id']))}")
            st.write(f"**Menit:** {float(clip.get('timestamp_seconds', 0)) / 60:.2f}")
            st.write(f"**Frame:** {clip['first_frame']}–{clip['last_frame']}")
            st.write(f"**Confidence rata-rata:** {float(clip['mean_score']) * 100:.1f}%")
            p_col, n_col = st.columns(2)
            if p_col.button("← Sebelumnya", disabled=idx == 0, width="stretch"):
                st.session_state.gallery_index = max(0, idx - 1)
                st.rerun()
            if n_col.button("Berikutnya →", disabled=idx == len(filtered) - 1, width="stretch"):
                st.session_state.gallery_index = min(len(filtered) - 1, idx + 1)
                st.rerun()
    with grid_tab:
        page_count = max(1, (len(filtered) - 1) // 64 + 1)
        page = st.number_input("Halaman grid", min_value=1, max_value=page_count, value=1, step=1, key="gallery_page")
        page_frame = filtered.iloc[(page - 1) * 64 : page * 64]
        for start in range(0, len(page_frame), 8):
            cols = st.columns(8, gap="small")
            for col, (_, item) in zip(cols, page_frame.iloc[start : start + 8].iterrows()):
                val = item.get(crop_col, "")
                if pd.isna(val) or not str(val).strip():
                    val = item.get("crop_path", "") if crop_col == "crop_path_without_mask" else ""
                ip = resolve_one_shot_path(val)
                with col:
                    if ip is not None and ip.exists():
                        st.image(str(ip), caption=f"ID {item['vehicle_id']}", width="stretch")


def render_playback_workspace(
    one_shot: OneShotSnapshot,
    bundle: DashboardBundle,
    video_base_url: str | None,
    *,
    media_server: LocalVideoServer,
) -> None:
    """Render halaman /0.3 Pemantauan Video."""
    st.markdown(
        '<div class="pl-eyebrow"><span class="pl-dot"></span>/0.3 · PEMUTARAN REKAMAN (OFFLINE)</div>'
        '<div class="pl-page-title">Pemutar Overlay &amp; Bukti Crop</div>'
        '<div class="pl-page-sub">Pemutaran ulang arsip rekaman malam 2 Oktober 2026 (18:57–19:44 WIB), bukan pemantauan live streaming.</div>',
        unsafe_allow_html=True,
    )
    ctrl = st.columns([1.2, 1.0], gap="medium")
    source_mode = ctrl[0].selectbox(
        "Pipeline",
        options=[APPROACH_KD, APPROACH_ONE_SHOT],
        key="ws_video_pipeline",
    )
    sub_view = ctrl[1].radio(
        "Tampilan",
        options=["Pemutar Video", "Galeri Crop Event"],
        horizontal=True,
        key="ws_video_subview",
    )
    if source_mode == APPROACH_KD:
        if sub_view == "Pemutar Video":
            _render_kd_playback(bundle, video_base_url, media_server)
        else:
            _render_kd_gallery(bundle)
    else:
        if not render_one_shot_state_notice(one_shot):
            return
        if sub_view == "Pemutar Video":
            _render_one_shot_playback(one_shot, video_base_url, media_server)
        else:
            _render_one_shot_gallery(one_shot)
