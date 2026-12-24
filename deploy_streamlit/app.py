"""Dashboard Streamlit hasil hitung kendaraan per titik CCTV (siap deploy Streamlit Cloud & lokal)."""

import importlib
import json
import os
import sys
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

APP_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = APP_ROOT
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))


def _reload_stale_local_modules() -> None:
    """Reload local modules on Streamlit hot-reload when their .py files changed on disk."""
    mtimes: dict[str, float] = sys.__dict__.setdefault("_kp_local_module_mtimes", {})
    reloaded_deps = False
    for mod_name in ("data", "media_server", "player_ui", "revisi_kp_data", "revisi_kp_view", "workspace_views"):
        mod_path = APP_ROOT / f"{mod_name}.py"
        try:
            current_mtime = mod_path.stat().st_mtime
        except OSError:
            continue
        existing = sys.modules.get(mod_name)
        must_reload = existing is not None and (
            mtimes.get(mod_name) != current_mtime
            or (mod_name in ("revisi_kp_view", "workspace_views") and reloaded_deps)
        )
        if must_reload:
            importlib.reload(existing)
            if mod_name in ("media_server", "player_ui", "revisi_kp_data"):
                reloaded_deps = True
        mtimes[mod_name] = current_mtime


_reload_stale_local_modules()

from data import (
    CLASS_NAMES,
    NOT_AVAILABLE_LABEL,
    STATE_EMPTY,
    STATE_ERROR,
    STATE_PARTIAL,
    CountingSnapshot,
    build_camera_status_table,
    format_count,
    load_counting_snapshot,
    resolve_nb06_root,
)
from media_server import LocalVideoServer
from player_ui import (
    MAX_CROP_FILE_BYTES,
    MAX_TOTAL_CROP_BYTES,
    build_unified_player_html,
    encode_crop_data_uri,
    get_streamlit_style_block,
    render_themed_table,
)
from revisi_kp_data import format_camera_label, resolve_revisi_kp_root
from revisi_kp_view import (
    _resolve_local_video_path as _resolve_rk_local_video,
    load_cached_dashboard_bundle,
    render_dataset_pipeline_tab,
    render_event_footage as render_rk_event_footage,
    render_perf_efficiency_tab,
    render_playback as render_rk_playback,
    render_quantitative_survey_tab,
    render_reflection_and_cv_proof,
    render_revisi_kp_dashboard,
    render_visual_panels_explorer,
)
from workspace_views import CAMERA_IDS, render_landing_page, render_multichannel_compare

PAGE_TITLE = "Monitoring CCTV Lampu Kendaraan | Kab. Bogor"
NAV_LANDING = "/0.1  Peta & Ringkasan"
NAV_COMPARE = "/0.2  Multi-Channel Compare"
NAV_VIDEO = "/0.3  Pemantauan Video"
NAV_DATASET = "/0.4  Dataset & Audit"
NAV_STATS = "/0.5  Statistik & Rekomendasi"
NAV_OPTIONS = (NAV_LANDING, NAV_COMPARE, NAV_VIDEO, NAV_DATASET, NAV_STATS)

APPROACH_NEWSTYLE = "Metode One-Shot Pseudo-Labeling"
APPROACH_REVISI_KP = "Metode Offline Distillation"

CLASS_LABELS = {
    "MobilStandar": "Mobil standar",
    "MobilTidakStandar": "Mobil tidak standar",
    "MotorStandar": "Motor standar",
    "MotorTidakStandar": "Motor tidak standar",
    "PantulanCahaya": "Pantulan cahaya",
}

SNAPSHOT_ARTIFACTS = (
    "counting_summary.json",
    "counting_by_video.csv",
    "counting_timeline.csv",
    "overlay_manifest.json",
    "event_clip_manifest.json",
)



def resolve_optional_secret(key: str) -> str:
    """Ambil secret opsional dari env var atau Streamlit Secrets tanpa membocorkan error."""
    env_val = os.environ.get(key, "").strip()
    if env_val:
        return env_val
    try:
        secret_val = str(st.secrets.get(key, "")).strip()
        if secret_val and "<" not in secret_val:
            return secret_val
    except (KeyError, FileNotFoundError):
        pass
    return ""


def resolve_video_base_url() -> str | None:
    """Ambil VIDEO_BASE_URL dari Streamlit Secrets atau environment variable untuk mode cloud."""
    raw = resolve_optional_secret("VIDEO_BASE_URL")
    return raw.rstrip("/") if raw else None


def _apply_video_navigation(cam_id: str) -> None:
    """Pindahkan navigasi ke /0.3 Pemutar Video pada kamera yang dipilih."""
    st.session_state["active_workspace"] = NAV_VIDEO
    st.session_state["ws_video_pipeline"] = APPROACH_REVISI_KP
    st.session_state["ws_video_subview"] = "Pemutar Video"
    if cam_id in CAMERA_IDS:
        st.session_state["rk_playback_camera"] = cam_id
        st.session_state["playback_camera"] = cam_id
        st.session_state["selected_map_camera"] = cam_id
        st.session_state.pop("playback_video", None)


def _apply_pending_navigation() -> None:
    """Terapkan perpindahan halaman/kamera dari query params atau tombol sebelum widget dirender."""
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


def _show_table(df: pd.DataFrame, **kwargs) -> None:
    """Render st.dataframe di Light Mode atau tabel HTML kontras tinggi di Night Mode."""
    if st.session_state.get("night_mode", False):
        st.markdown(render_themed_table(df, dark_mode=True), unsafe_allow_html=True)
    else:
        st.dataframe(df, **kwargs)


def main() -> None:
    st.set_page_config(page_title=PAGE_TITLE, layout="wide")
    dark_mode = bool(st.session_state.get("night_mode", False))
    st.markdown(get_streamlit_style_block(dark_mode), unsafe_allow_html=True)
    _apply_pending_navigation()
    if "active_workspace" not in st.session_state or st.session_state["active_workspace"] not in NAV_OPTIONS:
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

    one_shot = load_cached_counting_snapshot()
    bundle = load_cached_dashboard_bundle()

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
            get_local_video_server=get_local_video_server,
            build_remote_video_url=_build_remote_video_url,
            carto_api_key=resolve_optional_secret("CARTO_API_KEY"),
            dark_mode=dark_mode,
            on_open_video=_go_video,
            on_open_compare=_go_compare,
        )
        return

    if workspace == NAV_COMPARE:
        render_multichannel_compare(
            one_shot,
            bundle,
            video_base_url,
            get_local_video_server=get_local_video_server,
            build_remote_video_url=_build_remote_video_url,
            resolve_local_os_path=_resolve_project_path,
            resolve_local_rk_video=lambda row, mk, cid: _resolve_rk_local_video(row, mk, cid, with_standar=False),
            dark_mode=dark_mode,
        )
        return

    if workspace == NAV_VIDEO:
        st.markdown(
            '<div class="pl-eyebrow"><span class="pl-dot"></span>/0.3 · PEMUTARAN REKAMAN (OFFLINE)</div>'
            '<div class="pl-page-title">Pemutar Overlay &amp; Bukti Crop</div>'
            '<div class="pl-page-sub">Pemutaran ulang arsip rekaman malam 2 Oktober 2026 (18:57–19:44 WIB), bukan pemantauan live streaming.</div>',
            unsafe_allow_html=True,
        )
        ctrl = st.columns([1.2, 1.0], gap="medium")
        source_mode = ctrl[0].selectbox(
            "Pipeline",
            options=[APPROACH_REVISI_KP, APPROACH_NEWSTYLE],
            key="ws_video_pipeline",
        )
        sub_view = ctrl[1].radio(
            "Tampilan",
            options=["Pemutar Video", "Galeri Crop Event"],
            horizontal=True,
            key="ws_video_subview",
        )
        if source_mode == APPROACH_REVISI_KP:
            if sub_view == "Pemutar Video":
                render_rk_playback(
                    bundle,
                    video_base_url,
                    get_local_video_server=get_local_video_server,
                    build_remote_video_url=_build_remote_video_url,
                )
            else:
                render_rk_event_footage(bundle)
        else:
            if not render_state_notice(one_shot):
                return
            if sub_view == "Pemutar Video":
                render_playback(one_shot)
            else:
                render_event_footage(one_shot)
        return

    if workspace == NAV_DATASET:
        st.markdown(
            '<div class="pl-eyebrow"><span class="pl-dot"></span>/0.4 · DATASET &amp; AUDIT</div>'
            '<div class="pl-page-title">Alur Penyusunan Dataset (Format Deck)</div>',
            unsafe_allow_html=True,
        )
        render_dataset_pipeline_tab(bundle)
        return

    # /0.5 Statistik & Rekomendasi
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
        render_model_validation(one_shot)
        render_quality_section(one_shot.summary)


def snapshot_fingerprint(root: Path) -> tuple[tuple[str, int | None, int | None], ...]:
    fingerprints = []
    for name in SNAPSHOT_ARTIFACTS:
        try:
            stat = (root / name).stat()
            fingerprints.append((name, stat.st_mtime_ns, stat.st_size))
        except OSError:
            fingerprints.append((name, None, None))
    return tuple(fingerprints)


@st.cache_data(ttl=30, show_spinner=False)
def _load_counting_snapshot_cached(root_value: str, fingerprint: tuple) -> CountingSnapshot:
    del fingerprint  # Fingerprints participate in Streamlit's cache key.
    return load_counting_snapshot(Path(root_value))


@st.cache_resource(show_spinner=False)
def get_local_video_server() -> LocalVideoServer:
    return LocalVideoServer()


def load_cached_counting_snapshot() -> CountingSnapshot:
    root = resolve_nb06_root().resolve()
    return _load_counting_snapshot_cached(str(root), snapshot_fingerprint(root))


def render_header(summary: dict | None) -> None:
    st.title(PAGE_TITLE)
    unit_note = "Counting utama = kendaraan tidak standar yang melintasi counting line; setiap vehicle track dihitung sekali per video."
    if summary is None:
        st.caption(unit_note)
        return
    counted_splits = ", ".join(summary.get("counted_splits", []))
    st.caption(
        f"{unit_note} Split dihitung: {counted_splits}. "
        f"Filter minimal {format_count(summary.get('min_track_hits'))} kemunculan hanya berlaku "
        "untuk menyaring track singkat dan audit temporal. Bbox-per-frame tersedia sebagai metrik pendamping."
    )


def render_state_notice(snapshot: CountingSnapshot) -> bool:
    if snapshot.state == STATE_EMPTY:
        st.warning(
            "Belum ada hasil model. Dashboard membaca `output/nb06/counting_summary.json` dan "
            "`output/nb06/counting_by_video.csv`; keduanya belum ada."
        )
        st.markdown(
            "Jalankan pipeline hingga tahap tracking dan counting selesai, lalu muat ulang halaman ini. "
            "Urutan lengkap ada di `README.md`."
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


def render_smoke_notice(summary: dict) -> None:
    if summary.get("smoke_mode"):
        st.info("Mode SMOKE: angka di halaman ini berasal dari data sintetis, bukan hasil riset.")


def render_totals(snapshot: CountingSnapshot) -> None:
    summary = snapshot.summary
    counting_totals = summary["counting_totals"]
    official_video_count = (
        int(snapshot.per_video_frame["video_stem"].nunique())
        if snapshot.per_video_frame is not None and not snapshot.per_video_frame.empty
        else summary.get("videos_counted")
    )
    total_columns = st.columns(4)
    total_columns[0].metric(
        "Track tidak standar crossing", format_count(summary.get("line_crossings_counted")), border=True
    )
    total_columns[1].metric(
        "Mobil tidak standar crossing",
        format_count(counting_totals.get("jumlah_kendaraan_mobil_tidak_standar_melintasi_garis")),
        border=True,
    )
    total_columns[2].metric(
        "Motor tidak standar crossing",
        format_count(counting_totals.get("jumlah_kendaraan_motor_tidak_standar_melintasi_garis")),
        border=True,
    )
    total_columns[3].metric(
        "Video diproses", format_count(official_video_count), border=True
    )
    total_overlay_videos = len(snapshot.overlay_manifest) if snapshot.overlay_manifest else summary.get("videos_found")
    if (
        isinstance(official_video_count, int)
        and isinstance(total_overlay_videos, int)
        and total_overlay_videos > official_video_count
    ):
        st.caption(
            f"Total crossing resmi berasal dari {official_video_count} video split test; "
            f"{total_overlay_videos - official_video_count} video split train/val lainnya tetap tersedia "
            "pada pemutar playback di bawah untuk inspeksi presentasi."
        )


def _resolve_project_path(raw_path: object) -> Path | None:
    text = str(raw_path or "").strip()
    if not text or text.lower() == "nan":
        return None
    normalized = text.replace("\\", "/")
    candidate = Path(normalized)
    if candidate.is_absolute():
        return candidate
    in_app = APP_ROOT / candidate
    if in_app.exists():
        return in_app
    in_nb06 = resolve_nb06_root() / candidate
    if in_nb06.exists():
        return in_nb06
    in_pl_output = APP_ROOT.parent / "pseudo-labelingMethods" / "output" / "nb06" / candidate
    if in_pl_output.exists():
        return in_pl_output
    in_parent_output = APP_ROOT.parent / "output" / "nb06" / candidate
    if in_parent_output.exists():
        return in_parent_output
    return in_app


def _pick_nonempty_value(*values: object) -> str | None:
    for val in values:
        if pd.notna(val):
            text = str(val).strip()
            if text:
                return text
    return None


def _build_remote_video_url(base_url: str, relpath: object) -> str | None:
    if relpath is None or pd.isna(relpath):
        return None
    text = str(relpath).strip().replace("\\", "/").lstrip("/")
    if not text or text.lower() == "nan":
        return None
    if text.startswith("overlays_browser/"):
        text = text[len("overlays_browser/") :]
    encoded = "/".join(quote(part, safe="") for part in text.split("/"))
    return f"{base_url}/{encoded}"


def _encode_crop_data_uri(
    path: Path | None,
    *,
    max_file_bytes: int = MAX_CROP_FILE_BYTES,
) -> tuple[str, int]:
    return encode_crop_data_uri(path, max_file_bytes=max_file_bytes)


def _serialize_timeline_events(
    video_timeline: pd.DataFrame,
    fps: float,
    *,
    event_clip_manifest: list[dict] | None = None,
    video_stem: str = "",
) -> list[dict]:
    if video_timeline.empty:
        return []
    crop_by_vehicle: dict[int, tuple[str, str]] = {}
    if event_clip_manifest:
        for item in event_clip_manifest:
            item_stem = str(item.get("video_stem", ""))
            if video_stem and item_stem and item_stem != video_stem:
                continue
            vid = item.get("vehicle_id")
            if vid is None:
                continue
            raw_with = _pick_nonempty_value(item.get("crop_path_with_mask")) or ""
            raw_without = _pick_nonempty_value(item.get("crop_path_without_mask"), item.get("crop_path")) or ""
            crop_by_vehicle[int(vid)] = (raw_with, raw_without)

    frame_column = "crossing_frame" if "crossing_frame" in video_timeline.columns else "frame_index"
    ordered = video_timeline.sort_values([frame_column, "vehicle_id"])
    events = []
    total_crop_bytes = 0
    for _, row in ordered.iterrows():
        frame_index = int(row[frame_column])
        if "timestamp_seconds" in row and pd.notna(row["timestamp_seconds"]):
            timestamp_seconds = float(row["timestamp_seconds"])
        else:
            timestamp_seconds = frame_index / max(fps, 1e-6)
        class_name = str(row["class_name"])
        vehicle_id = int(row["vehicle_id"]) if "vehicle_id" in row and pd.notna(row["vehicle_id"]) else 0
        raw_with, raw_without = crop_by_vehicle.get(vehicle_id, ("", ""))
        crop_with_uri = ""
        if raw_with and total_crop_bytes < MAX_TOTAL_CROP_BYTES:
            uri, byte_len = _encode_crop_data_uri(_resolve_project_path(raw_with))
            if uri and total_crop_bytes + byte_len <= MAX_TOTAL_CROP_BYTES:
                crop_with_uri = uri
                total_crop_bytes += byte_len
        crop_without_uri = ""
        if raw_without and total_crop_bytes < MAX_TOTAL_CROP_BYTES:
            uri, byte_len = _encode_crop_data_uri(_resolve_project_path(raw_without))
            if uri and total_crop_bytes + byte_len <= MAX_TOTAL_CROP_BYTES:
                crop_without_uri = uri
                total_crop_bytes += byte_len
        events.append({
            "vehicle_id": vehicle_id,
            "track_id": int(row["track_id"]) if "track_id" in row and pd.notna(row["track_id"]) else 0,
            "class_name": class_name,
            "class_label": CLASS_LABELS.get(class_name, class_name),
            "frame": frame_index,
            "ts": round(timestamp_seconds, 3),
            "direction": str(row.get("crossing_direction", "down")),
            "score": round(float(row.get("score", 0.0)) * 100.0, 1),
            "cropWithMask": crop_with_uri,
            "cropWithoutMask": crop_without_uri,
        })
    return events


def build_realtime_playback_html(
    *,
    video_url_with_mask: str | None,
    video_url_without_mask: str | None,
    camera_id: str,
    video_stem: str,
    fps: float,
    duration_seconds: float,
    events: list[dict],
    initial_seek_seconds: float | None = None,
    pause_on_seek: bool = False,
) -> str:
    cam_label = format_camera_label(camera_id)
    legend_html = (
        '<span class="legend-item"><span class="swatch" style="background:#B42318;"></span>BBox merah = lampu tidak standar</span>'
        '<span class="legend-item"><span class="swatch" style="background:#D9A441;"></span>Garis kuning/amber = garis hitung virtual</span>'
        '<span class="legend-item"><span class="swatch" style="background:transparent;border:1px solid #595F66;"></span>Tanpa bbox = standar / tidak ditampilkan</span>'
    )
    primary = video_url_with_mask or video_url_without_mask or ""
    alt = video_url_without_mask or "" if video_url_with_mask else ""
    return build_unified_player_html(
        video_url_primary=primary,
        video_url_alt=alt,
        title_text=f"Pemutar overlay sinkron — {cam_label}",
        camera_label=cam_label,
        video_stem=video_stem,
        fps=fps,
        duration_seconds=duration_seconds,
        events=events,
        metric_cards=(
            ("total", "Total crossing", f"dari {len(events)}"),
            ("MobilTidakStandar", "Mobil tidak std", "terhitung"),
            ("MotorTidakStandar", "Motor tidak std", "terhitung"),
        ),
        legend_items_html=legend_html,
        id_prefix="ID",
        show_direction=False,
        show_mask_toggle=bool(video_url_with_mask and video_url_without_mask),
        show_fps_monitor=False,
        empty_waiting_text="Menunggu kendaraan melewati garis hitung...",
        progress_caption="Siap diputar — angka counting bertambah otomatis saat kendaraan melewati garis hitung.",
        initial_seek_seconds=(
            float(initial_seek_seconds)
            if initial_seek_seconds is not None and pd.notna(initial_seek_seconds)
            else None
        ),
        pause_on_seek=bool(pause_on_seek),
        dark_mode=bool(st.session_state.get("night_mode", False)),
    )


def render_playback(snapshot: CountingSnapshot) -> None:
    st.subheader("Playback real-time dan counting timeline")
    if not snapshot.overlay_manifest or snapshot.timeline_frame is None:
        st.info(
            "Video pemantauan tersedia setelah artefak hasil pelacakan disiapkan "
            "`overlay_manifest.json` dan `counting_timeline.csv`."
        )
        return
    manifest_frame = pd.DataFrame(snapshot.overlay_manifest)
    counted_splits = set(snapshot.summary.get("counted_splits", []))
    counted_cameras = sorted(
        manifest_frame.loc[manifest_frame["split"].isin(counted_splits), "camera_id"].unique().tolist()
    )
    other_cameras = sorted(
        set(manifest_frame["camera_id"].unique().tolist()) - set(counted_cameras)
    )
    camera_options = ["Semua titik", *counted_cameras, *other_cameras]
    default_camera_index = 1 if counted_cameras else 0
    if (
        "playback_camera" not in st.session_state
        or st.session_state["playback_camera"] not in camera_options
    ):
        st.session_state["playback_camera"] = camera_options[default_camera_index]
    selector_cols = st.columns([1, 1.4], gap="medium")
    selected_camera = selector_cols[0].selectbox(
        "Titik CCTV",
        camera_options,
        format_func=lambda c: "Semua titik" if c == "Semua titik" else format_camera_label(str(c)),
        key="playback_camera",
    )
    filtered_manifest = (
        manifest_frame
        if selected_camera == "Semua titik"
        else manifest_frame[manifest_frame["camera_id"] == selected_camera]
    )
    if filtered_manifest.empty:
        st.info("Tidak ada video overlay untuk titik ini.")
        return
    selected_video = selector_cols[1].selectbox(
        "Video overlay", filtered_manifest["video_stem"].tolist(), key="playback_video"
    )
    video_row = filtered_manifest[filtered_manifest["video_stem"] == selected_video].iloc[0]
    video_timeline = snapshot.timeline_frame[
        snapshot.timeline_frame["video_stem"] == selected_video
    ].copy()
    if video_timeline.empty:
        st.warning("Belum ada event tracking pada video ini.")
    elif video_row["split"] not in counted_splits:
        st.info(
            f"Video ini berasal dari split `{video_row['split']}`. Counting yang tampil adalah "
            "mode presentasi/inspeksi, bukan angka resmi evaluasi test."
        )

    video_base_url = resolve_video_base_url()
    if video_base_url:
        rel_with = _pick_nonempty_value(
            video_row.get("video_relpath_with_mask"),
            video_row.get("overlay_path_with_mask"),
        )
        rel_without = _pick_nonempty_value(
            video_row.get("video_relpath_without_mask"),
            video_row.get("overlay_path_without_mask"),
        )
        url_with_mask = _build_remote_video_url(video_base_url, rel_with)
        url_without_mask = _build_remote_video_url(video_base_url, rel_without)
        if not url_with_mask and not url_without_mask:
            st.warning("Manifest video tidak memuat path relatif untuk mode cloud streaming.")
            return
    else:
        with_mask_path = _resolve_project_path(
            _pick_nonempty_value(
                video_row.get("overlay_path_with_mask"),
                video_row.get("overlay_path"),
            )
        )
        without_mask_path = _resolve_project_path(
            _pick_nonempty_value(video_row.get("overlay_path_without_mask"))
        )
        with_mask_exists = with_mask_path is not None and with_mask_path.exists()
        without_mask_exists = without_mask_path is not None and without_mask_path.exists()

        if not with_mask_exists and not without_mask_exists:
            st.info(
                "Video overlay belum terhubung. Untuk deployment Streamlit Cloud, tambahkan "
                "`VIDEO_BASE_URL` di **App Settings → Secrets** yang mengarah ke HuggingFace Dataset "
                "berisi 10 file MP4 `overlays_browser/` (lihat `README.md`)."
            )
            return

        media_server = get_local_video_server()
        url_with_mask = media_server.register(with_mask_path) if with_mask_exists else None
        url_without_mask = media_server.register(without_mask_path) if without_mask_exists else None
    fps = float(video_row.get("fps", 25.0))
    duration_seconds = float(video_row.get("duration_seconds", 0.0))
    events = _serialize_timeline_events(
        video_timeline,
        fps,
        event_clip_manifest=snapshot.event_clip_manifest,
        video_stem=str(selected_video),
    )

    player_html = build_realtime_playback_html(
        video_url_with_mask=url_with_mask,
        video_url_without_mask=url_without_mask,
        camera_id=str(video_row["camera_id"]),
        video_stem=str(selected_video),
        fps=fps,
        duration_seconds=duration_seconds,
        events=events,
    )
    if hasattr(st, "iframe"):
        st.iframe(player_html, height=690)
    else:
        components.html(player_html, height=690, scrolling=False)
    fallback_remote_url = url_with_mask or url_without_mask
    if (
        video_base_url
        and isinstance(fallback_remote_url, str)
        and fallback_remote_url.startswith(("http://", "https://"))
    ):
        st.link_button("Buka / Unduh Video Langsung", fallback_remote_url)
    st.caption(
        "Pemutar ini menyinkronkan posisi detik video secara real-time dengan artefak pelintasan garis "
        ". Toggle mask hanya mengganti lapisan tampilan tanpa mengubah hasil "
        "klasifikasi maupun jumlah kendaraan."
    )


def render_model_validation(snapshot: CountingSnapshot) -> None:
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
        results_frame.columns = [column.strip() for column in results_frame.columns]
        preferred_columns = [
            column for column in (
                "epoch", "train/box_loss", "train/cls_loss", "val/box_loss", "val/cls_loss",
                "metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)",
            ) if column in results_frame.columns
        ]
        if "epoch" in results_frame.columns and len(preferred_columns) > 1:
            st.caption("Kurva train dan validation per epoch. Ini bukan kurva akurasi test.")
            st.line_chart(results_frame[preferred_columns].set_index("epoch"), height=300)
    if metrics_path.exists():
        metrics_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        overall = metrics_payload.get("overall", {})
        metric_frame = pd.DataFrame(
            [{"Metrik validation": key, "Nilai": round(float(value), 4)} for key, value in overall.items()]
        )
        per_class = metrics_payload.get("per_class", [])
        val_cols = st.columns([1, 1.8], gap="medium")
        with val_cols[0]:
            if not metric_frame.empty:
                _show_table(metric_frame, hide_index=True, width="stretch")
        with val_cols[1]:
            if per_class:
                per_class_frame = pd.DataFrame(per_class)
                _show_table(per_class_frame, hide_index=True, width="stretch")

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
        uses_legacy_detector_export = bool(exported_gt_classes) and exported_gt_classes != set(CLASS_NAMES)
        if uses_legacy_detector_export:
            st.info(
                "Pada arsitektur inferensi akhir, YOLO11n berperan sebagai lokalisator objek kendaraan, "
                "sedangkan penetapan akhir 5 kelas kondisi lampu dikerjakan oleh klasifier atribut "
                "ResNet-18 + SAM2 + e-means. Evaluasi holdout 5-kelas penuh atas seluruh 2.982 objek "
                "direpresentasikan secara langsung oleh metrik klasifier atribut di bawah."
            )
        elif detector_test and detector_test.get("status") == "computed":
            detector_overall = detector_test.get("overall", {})
            st.markdown(
                f"**YOLO test** · {int(detector_test.get('frames', 0)):,} frame berlabel "
                f"· sumber: {detector_test.get('label_source', 'ground truth')}"
            )
            detector_metric_names = {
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
            detector_rows = [
                {"Metrik test YOLO": label, "Nilai": detector_overall[key]}
                for key, label in detector_metric_names.items()
                if key in detector_overall
            ]
            if detector_rows:
                _show_table(pd.DataFrame(detector_rows), hide_index=True, width="stretch")
    else:
        st.info("Ringkasan Ground Truth belum tersedia.")

    attribute_root = nb06_root.parent / "attribute_classifier"
    attribute_history_path = attribute_root / "training_history.csv"
    attribute_metrics_path = attribute_root / "metrics.json"
    if attribute_history_path.exists():
        st.markdown("#### Klasifier kondisi lampu (ResNet-18 + SAM2 + e-means)")
        attribute_history = pd.read_csv(attribute_history_path)
        history_columns = [
            column for column in (
                "epoch",
                "train_loss", "val_loss",
                "train_f1_macro", "val_f1_macro",
                "train_f1", "val_f1",
                "train_accuracy", "val_accuracy",
            ) if column in attribute_history.columns
        ]
        if "epoch" in attribute_history.columns and len(history_columns) > 1:
            st.line_chart(attribute_history[history_columns].set_index("epoch"), height=280)
        if attribute_metrics_path.exists():
            attribute_metrics = json.loads(attribute_metrics_path.read_text(encoding="utf-8"))
            test_metrics = attribute_metrics.get("test_metrics")
            if test_metrics is None:
                if gt_summary:
                    st.info("GT holdout tersedia, tetapi metrik test klasifier belum tercatat.")
                else:
                    st.info("Metrik test klasifier belum tersedia karena GT holdout belum ditemukan.")
            else:
                st.markdown("**Klasifier kondisi lampu — evaluasi test holdout (5 kelas)**")
                overall_rows = [
                    ("Accuracy", f"{float(test_metrics.get('accuracy', 0.0)) * 100:.2f}%"),
                    ("Macro Precision", f"{float(test_metrics.get('precision_macro', 0.0)) * 100:.2f}%"),
                    ("Macro Recall", f"{float(test_metrics.get('recall_macro', 0.0)) * 100:.2f}%"),
                    ("Macro F1-Score", f"{float(test_metrics.get('f1_macro', 0.0)) * 100:.2f}%"),
                    ("Brier MSE", f"{float(test_metrics.get('brier_mse', 0.0)):.4f}"),
                    ("Brier RMSE", f"{float(test_metrics.get('brier_rmse', 0.0)):.4f}"),
                    ("Total objek uji", format_count(test_metrics.get("support"))),
                ]
                per_class_rows = []
                for class_name in CLASS_NAMES:
                    precision = float(test_metrics.get(f"precision_{class_name}", 0.0))
                    recall = float(test_metrics.get(f"recall_{class_name}", 0.0))
                    f1_val = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
                    per_class_rows.append({
                        "Kelas": CLASS_LABELS.get(class_name, class_name),
                        "Precision": f"{precision * 100:.1f}%",
                        "Recall": f"{recall * 100:.1f}%",
                        "F1-Score": f"{f1_val * 100:.1f}%",
                        "Support": format_count(test_metrics.get(f"support_{class_name}", 0)),
                    })
                cnn_cols = st.columns([1, 1.6], gap="medium")
                with cnn_cols[0]:
                    _show_table(
                        pd.DataFrame(overall_rows, columns=["Metrik holdout", "Nilai"]),
                        hide_index=True,
                        width="stretch",
                    )
                with cnn_cols[1]:
                    _show_table(pd.DataFrame(per_class_rows), hide_index=True, width="stretch")
    if gt_summary:
        st.caption(
            "Metrik di atas membandingkan prediksi model dengan label holdout yang direview. "
            "Counting video tetap merupakan keluaran inferensi pipeline; metrik ini tidak "
            "mengubah atau menggantikan angka counting."
        )


def render_event_footage(snapshot: CountingSnapshot) -> None:
    st.subheader("Galeri crop event")
    st.caption("Setiap item hanya menampilkan crop bbox kendaraan agar event mudah dibandingkan.")
    if not snapshot.event_clip_manifest:
        st.info(
            "Event belum tersedia. Jalankan tahap tracking/counting versi terbaru untuk membuat "
            "`event_clip_manifest.json` dan folder `event_crops/`."
        )
        return
    clips = pd.DataFrame(snapshot.event_clip_manifest)
    nonstandard_classes = {"MobilTidakStandar", "MotorTidakStandar"}
    clips = clips[clips["class_name"].isin(nonstandard_classes)].copy()
    filter_cols = st.columns(2, gap="medium")
    class_filter = filter_cols[0].selectbox(
        "Kelas event", ["Semua tidak standar", "Mobil tidak standar", "Motor tidak standar"], key="clip_class"
    )
    camera_filter = filter_cols[1].selectbox(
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
    if camera_filter != "Semua titik":
        filtered = filtered[filtered["camera_id"] == camera_filter]
    if filtered.empty:
        st.info("Tidak ada footage untuk filter tersebut.")
        return
    filtered = filtered.reset_index(drop=True)
    st.caption(f"{len(filtered)} event cocok dengan filter.")
    render_event_gallery(filtered)


def render_event_gallery(filtered: pd.DataFrame) -> None:
    gallery_tab, grid_tab = st.tabs(["Detail event", "Grid 8 × 8"])
    mask_columns_available = False
    if "crop_path_with_mask" in filtered.columns and "crop_path_without_mask" in filtered.columns:
        crop_values = filtered[["crop_path_with_mask", "crop_path_without_mask"]].fillna("").astype(str)
        mask_columns_available = bool(crop_values.apply(lambda column: column.str.strip().ne("").any()).all())
    if mask_columns_available:
        mask_view = st.radio(
            "Tampilan segmentasi crop", ["Mask tampil", "Mask disembunyikan"],
            horizontal=True, key="gallery_mask_view",
        )
        crop_column = "crop_path_with_mask" if mask_view == "Mask tampil" else "crop_path_without_mask"
        st.caption("Pilihan ini hanya mengubah tampilan crop; hasil klasifikasi dan hitungan tetap sama.")
    else:
        crop_column = "crop_path"
        st.info("Pasangan crop dengan dan tanpa mask akan tersedia setelah artefak galeri dibangun.")
    with gallery_tab:
        if "gallery_index" not in st.session_state or st.session_state.gallery_index >= len(filtered):
            st.session_state.gallery_index = 0
        selected_index = st.session_state.gallery_index
        selected_clip = filtered.iloc[selected_index]
        crop_value = selected_clip.get(crop_column, "")
        if pd.isna(crop_value) or not str(crop_value).strip():
            crop_value = selected_clip.get("crop_path", "") if crop_column == "crop_path_without_mask" else ""
        crop_path = _resolve_project_path(crop_value)
        image_column, detail_column = st.columns([1.25, 1], gap="large")
        with image_column:
            if crop_path is not None and crop_path.exists():
                st.image(
                    str(crop_path),
                    caption=f"ID {selected_clip['vehicle_id']} · {CLASS_LABELS.get(selected_clip['class_name'], selected_clip['class_name'])}",
                    width="stretch",
                )
            else:
                st.warning(f"Crop belum ditemukan: `{crop_path}`.")
        with detail_column:
            class_name = str(selected_clip["class_name"])
            vehicle_type = "Mobil" if class_name.startswith("Mobil") else "Motor"
            st.markdown(f"### {CLASS_LABELS.get(class_name, class_name)}")
            st.write(f"**ID kendaraan:** {selected_clip['vehicle_id']}")
            st.write(f"**Jenis kendaraan:** {vehicle_type}")
            st.write(f"**CCTV:** {format_camera_label(str(selected_clip['camera_id']))}")
            st.write(f"**Menit:** {float(selected_clip.get('timestamp_seconds', 0)) / 60:.2f}")
            st.write(f"**Frame:** {selected_clip['first_frame']}–{selected_clip['last_frame']}")
            st.write(f"**Confidence rata-rata:** {float(selected_clip['mean_score']) * 100:.1f}%")
            previous_column, next_column = st.columns(2)
            if previous_column.button("← Sebelumnya", disabled=selected_index == 0, width="stretch"):
                st.session_state.gallery_index = max(0, selected_index - 1)
                st.rerun()
            if next_column.button("Berikutnya →", disabled=selected_index == len(filtered) - 1, width="stretch"):
                st.session_state.gallery_index = min(len(filtered) - 1, selected_index + 1)
                st.rerun()
    with grid_tab:
        page_count = max(1, (len(filtered) - 1) // 64 + 1)
        page = st.number_input("Halaman grid", min_value=1, max_value=page_count, value=1, step=1, key="gallery_page")
        page_frame = filtered.iloc[(page - 1) * 64: page * 64]
        st.caption(f"Menampilkan {len(page_frame)} crop pada halaman {page}/{page_count}.")
        for start in range(0, len(page_frame), 8):
            columns = st.columns(8, gap="small")
            for column, (_, item) in zip(columns, page_frame.iloc[start:start + 8].iterrows()):
                item_value = item.get(crop_column, "")
                if pd.isna(item_value) or not str(item_value).strip():
                    item_value = item.get("crop_path", "") if crop_column == "crop_path_without_mask" else ""
                item_path = _resolve_project_path(item_value)
                with column:
                    if item_path is not None and item_path.exists():
                        st.image(
                            str(item_path),
                            caption=f"ID {item['vehicle_id']}\n{CLASS_LABELS.get(item['class_name'], item['class_name'])}",
                            width="stretch",
                        )


def render_camera_section(snapshot: CountingSnapshot) -> None:
    st.subheader("Per titik CCTV")
    status_frame = build_camera_status_table(
        snapshot.camera_table, snapshot.summary.get("counted_splits", [])
    )
    _show_table(camera_display_frame(status_frame), hide_index=True, width="stretch")
    st.caption(
        "Titik CCTV di luar split hitung tetap ditampilkan agar cakupan dashboard tidak "
        "tampak lebih luas dari yang benar-benar dihitung pada evaluasi test."
    )
    if snapshot.camera_table is None:
        return
    with st.expander("Rincian per kelas untuk tiap titik CCTV"):
        _show_table(class_display_frame(snapshot.camera_table), hide_index=True, width="stretch")
        st.caption("Rincian kelas adalah bbox deteksi per frame; angka utama adalah track tidak standar yang melintasi garis.")


def camera_display_frame(status_frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Titik CCTV": status_frame["camera_id"].map(format_camera_label),
            "Split": status_frame["split"],
            "Status": status_frame["status"],
            "Video": formatted_column(status_frame, "videos_counted"),
            "Kendaraan crossing": formatted_column(status_frame, "crossings_counted"),
            "Mobil tidak standar crossing": formatted_column(status_frame, "jumlah_kendaraan_mobil_tidak_standar_melintasi_garis"),
            "Motor tidak standar crossing": formatted_column(status_frame, "jumlah_kendaraan_motor_tidak_standar_melintasi_garis"),
        }
    )


def class_display_frame(camera_table: pd.DataFrame) -> pd.DataFrame:
    class_columns = {
        CLASS_LABELS[class_name]: formatted_column(camera_table, class_name)
        for class_name in CLASS_NAMES
    }
    return pd.DataFrame({"Titik CCTV": camera_table["camera_id"].map(format_camera_label), **class_columns})


def formatted_column(frame: pd.DataFrame, column_name: str) -> list[str]:
    if column_name not in frame.columns:
        return [NOT_AVAILABLE_LABEL for _ in range(len(frame))]
    return [format_count(value) for value in frame[column_name]]


def render_contract_section(summary: dict) -> None:
    counting_totals = summary["counting_totals"]
    st.subheader("Kendaraan tidak standar melintasi garis")
    st.caption("Satu track dihitung sekali saat center bbox melewati garis hitung; arah crossing ikut dicatat.")
    _show_table(
        pd.DataFrame({
            "Keluaran": ["Mobil tidak standar", "Motor tidak standar"],
            "Jumlah": [
                format_count(counting_totals.get("jumlah_kendaraan_mobil_tidak_standar_melintasi_garis", 0)),
                format_count(counting_totals.get("jumlah_kendaraan_motor_tidak_standar_melintasi_garis", 0)),
            ],
        }),
        hide_index=True,
        width="stretch",
    )


def render_quality_section(summary: dict) -> None:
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
        _show_table(
            pd.DataFrame(quality_rows, columns=["Tahap", "Nilai"]),
            hide_index=True,
            width="stretch",
        )
        render_threshold_table(summary.get("selected_thresholds", {}))


def render_threshold_table(selected_thresholds: dict) -> None:
    if not selected_thresholds:
        return
    _show_table(
        pd.DataFrame(
            [
                {"Kelas": CLASS_LABELS.get(class_name, class_name), "Ambang": threshold}
                for class_name, threshold in selected_thresholds.items()
            ]
        ),
        hide_index=True,
        width="stretch",
    )


def render_footer() -> None:
    st.caption(
        ""
        "Angka resmi hanya berasal dari tahap tracking dan counting video kontinu."
    )


if __name__ == "__main__":
    main()
