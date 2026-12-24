"""Ruang kerja /0.1 Peta & Ringkasan dan /0.2 Multi-Channel Compare (gaya Palantir Editorial)."""

from __future__ import annotations

from collections.abc import Callable
import html
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from data import CountingSnapshot as OneShotSnapshot
from media_server import LocalVideoServer
from player_ui import render_themed_table
from revisi_kp_data import (
    DEFAULT_SPLIT_BY_CAMERA,
    MODEL_LABELS,
    MODEL_ORDER,
    NOT_AVAILABLE_LABEL,
    DashboardBundle,
    format_camera_label,
    format_count,
)

# Exact coordinates sourced from Laporan_KP_Jeremia/kode_program/group_split.csv.
# Bappenda 1, 2, and 3 share identical metadata coordinates (-6.484866, 106.835879);
# display_lat/display_lon apply a small spider offset strictly for clickable pin separation.
CAMERA_LOCATIONS: tuple[dict[str, Any], ...] = (
    {
        "camera_id": "bogor-kab-bappenda1",
        "label": "Bappenda 1",
        "full_name": "Simpang Bappenda 1 (Arah Kantor Bupati)",
        "split": "train",
        "lat": -6.484866,
        "lon": 106.835879,
        "display_lat": -6.48345,
        "display_lon": 106.83425,
        "label_pos": "left",
        "shared_anchor": True,
        "resolution": "704×576",
        "duration_s": 600.0,
        "recorded_window": "18:57:59 – 19:07:59 WIB",
        "recorded_order": 1,
    },
    {
        "camera_id": "bogor-kab-bappenda2",
        "label": "Bappenda 2",
        "full_name": "Simpang Bappenda 2 (Lokasi Uji Model)",
        "split": "test",
        "lat": -6.484866,
        "lon": 106.835879,
        "display_lat": -6.48635,
        "display_lon": 106.83588,
        "label_pos": "bottom",
        "shared_anchor": True,
        "resolution": "640×480",
        "duration_s": 600.0,
        "recorded_window": "19:08:17 – 19:18:17 WIB",
        "recorded_order": 2,
    },
    {
        "camera_id": "bogor-kab-bappenda3",
        "label": "Bappenda 3",
        "full_name": "Simpang Bappenda 3 (Arah Cibinong)",
        "split": "train",
        "lat": -6.484866,
        "lon": 106.835879,
        "display_lat": -6.48345,
        "display_lon": 106.83750,
        "label_pos": "right",
        "shared_anchor": True,
        "resolution": "640×480",
        "duration_s": 600.0,
        "recorded_window": "19:18:42 – 19:28:42 WIB",
        "recorded_order": 3,
    },
    {
        "camera_id": "bogor-kab-pdam2",
        "label": "PDAM 2",
        "full_name": "Simpang PDAM 2 (Lokasi Uji Model)",
        "split": "test",
        "lat": -6.482619,
        "lon": 106.817786,
        "display_lat": -6.482619,
        "display_lon": 106.817786,
        "label_pos": "right",
        "shared_anchor": False,
        "resolution": "640×360",
        "duration_s": 600.0,
        "recorded_window": "19:28:54 – 19:38:54 WIB",
        "recorded_order": 4,
    },
    {
        "camera_id": "bogor-kab-pemda2",
        "label": "Pemda 2",
        "full_name": "Simpang Pemda 2 (Validasi)",
        "split": "val",
        "lat": -6.485058,
        "lon": 106.843667,
        "display_lat": -6.485058,
        "display_lon": 106.843667,
        "label_pos": "right",
        "shared_anchor": False,
        "resolution": "640×480",
        "duration_s": 313.6,
        "recorded_window": "19:39:06 – 19:44:20 WIB",
        "recorded_order": 5,
    },
)

UNIFIED_MODEL_ORDER: tuple[str, ...] = (
    "one_shot",
    "teacher_v3",
    "student_distilled_hybrid",
    "student_distilled",
    "student_distilled_feature_only",
    "student_baseline",
)

UNIFIED_MODEL_LABELS: dict[str, str] = {
    "one_shot": "One-Shot Pseudo-Labeling (5 Classes)",
    "teacher_v3": "Teacher v3 · Grounding DINO",
    "student_distilled_hybrid": "Hybrid KD (Feature + Response)",
    "student_distilled": "Response-Only KD",
    "student_distilled_feature_only": "Feature-Only KD",
    "student_baseline": "Baseline (YOLO11n)",
}

UNIFIED_MODEL_SHORT: dict[str, str] = {
    "one_shot": "One-Shot (5 Classes)",
    "teacher_v3": "Teacher v3",
    "student_distilled_hybrid": "Hybrid KD",
    "student_distilled": "Response KD",
    "student_distilled_feature_only": "Feature KD",
    "student_baseline": "Baseline",
}

UNIFIED_MODEL_COLORS: dict[str, str] = {
    "One-Shot (5 Classes)": "#335C81",
    "Teacher v3": "#1E2124",
    "Hybrid KD": "#2B5945",
    "Response KD": "#5A7285",
    "Feature KD": "#9A7426",
    "Baseline": "#8C9298",
}

RAW_VIDEO_FILENAMES: dict[str, str] = {
    "bogor-kab-bappenda1": "atcs_bogor-kab-bappenda1_20261002_185759.mp4",
    "bogor-kab-bappenda2": "atcs_bogor-kab-bappenda2_20261002_190817.mp4",
    "bogor-kab-bappenda3": "atcs_bogor-kab-bappenda3_20261002_191842.mp4",
    "bogor-kab-pdam2": "atcs_bogor-kab-pdam2_20261002_192854.mp4",
    "bogor-kab-pemda2": "atcs_bogor-kab-pemda2_20261002_193906.mp4",
}

CAMERA_IDS: tuple[str, ...] = tuple(c["camera_id"] for c in CAMERA_LOCATIONS)


def _resolve_raw_video_url(
    camera_id: str,
    video_base_url: str | None,
    *,
    get_local_video_server: Callable[[], LocalVideoServer],
    build_remote_video_url: Callable[[str, object], str | None],
) -> str:
    if video_base_url:
        return build_remote_video_url(video_base_url, f"raw/{camera_id}.mp4") or ""
    fname = RAW_VIDEO_FILENAMES.get(camera_id, "")
    if not fname:
        return ""
    local_root = Path(__file__).resolve().parents[1] / "data" / "raw" / "videos" / fname
    if local_root.is_file():
        return get_local_video_server().register(local_root)
    return ""


def _safe_int(value: object) -> int | None:
    if value is None or pd.isna(value):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _safe_float_or_none(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _get_one_shot_camera_row(snapshot: OneShotSnapshot | None, camera_id: str) -> pd.Series | None:
    if snapshot is None or snapshot.camera_table is None or snapshot.camera_table.empty:
        return None
    df = snapshot.camera_table
    if "camera_id" not in df.columns:
        return None
    matches = df[df["camera_id"] == camera_id]
    return matches.iloc[0] if not matches.empty else None


def _get_one_shot_video_info(
    snapshot: OneShotSnapshot | None,
    camera_id: str,
    video_base_url: str | None,
    *,
    get_local_video_server: Callable[[], LocalVideoServer],
    build_remote_video_url: Callable[[str, object], str | None],
    resolve_local_path: Callable[[object], Path | None],
) -> tuple[str, float, list[float]]:
    if snapshot is None or not snapshot.overlay_manifest:
        return "", 0.0, []
    mf = pd.DataFrame(snapshot.overlay_manifest)
    matches = mf[mf["camera_id"] == camera_id]
    if matches.empty:
        return "", 0.0, []
    row = matches.iloc[0]
    stem = str(row.get("video_stem", ""))
    duration = _safe_float_or_none(row.get("duration_seconds")) or 0.0
    video_url = ""
    if video_base_url:
        rel = row.get("video_relpath_with_mask") or row.get("overlay_path_with_mask")
        if rel and str(rel).strip():
            video_url = build_remote_video_url(video_base_url, rel) or ""
    else:
        local_p = resolve_local_path(row.get("overlay_path_with_mask") or row.get("overlay_path"))
        if local_p is not None and local_p.exists():
            video_url = get_local_video_server().register(local_p)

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


def _get_rk_camera_stats(bundle: DashboardBundle, model_key: str, camera_id: str) -> dict[str, Any]:
    snap = bundle.models.get(model_key)
    if snap is None or snap.camera_table is None or snap.camera_table.empty:
        return {"crossings": None, "tracks": None, "fps": None, "duration_s": None}
    df = snap.camera_table
    if "camera_id" not in df.columns:
        return {"crossings": None, "tracks": None, "fps": None, "duration_s": None}
    matches = df[df["camera_id"] == camera_id]
    if matches.empty:
        return {"crossings": None, "tracks": None, "fps": None, "duration_s": None}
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
            fps_val = _safe_float_or_none(vm.iloc[0].get("inference_fps"))
            dur_val = _safe_float_or_none(vm.iloc[0].get("duration_seconds"))
    return {
        "crossings": _safe_int(row.get(cross_col)) if cross_col else None,
        "tracks": _safe_int(row.get(track_col)) if track_col else None,
        "fps": fps_val,
        "duration_s": dur_val,
    }


def _get_rk_video_info(
    bundle: DashboardBundle,
    model_key: str,
    camera_id: str,
    video_base_url: str | None,
    *,
    get_local_video_server: Callable[[], LocalVideoServer],
    build_remote_video_url: Callable[[str, object], str | None],
    resolve_local_rk_video: Callable[[pd.Series, str, str], Path | None],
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
    duration = _safe_float_or_none(row.get("duration_seconds")) or 0.0
    video_url = ""
    if video_base_url:
        raw_rel = row.get("video_relpath")
        rel = (
            str(raw_rel).strip()
            if pd.notna(raw_rel) and str(raw_rel).strip() and str(raw_rel).strip().lower() != "nan"
            else f"revisi_kp/{model_key}/{camera_id}_overlay.mp4"
        )
        video_url = build_remote_video_url(video_base_url, rel) or ""
    else:
        local_p = resolve_local_rk_video(row, model_key, camera_id)
        if local_p is not None and local_p.exists():
            video_url = get_local_video_server().register(local_p)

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


def _camera_summary_for_map(
    one_shot: OneShotSnapshot | None,
    bundle: DashboardBundle,
    video_base_url: str | None,
    *,
    get_local_video_server: Callable[[], LocalVideoServer],
    build_remote_video_url: Callable[[str, object], str | None],
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for cam in CAMERA_LOCATIONS:
        cid = cam["camera_id"]
        os_row = _get_one_shot_camera_row(one_shot, cid)
        os_cross = _safe_int(os_row.get("crossings_counted")) if os_row is not None else None
        t_stats = _get_rk_camera_stats(bundle, "teacher_v3", cid)
        h_stats = _get_rk_camera_stats(bundle, "student_distilled_hybrid", cid)
        raw_url = _resolve_raw_video_url(
            cid,
            video_base_url,
            get_local_video_server=get_local_video_server,
            build_remote_video_url=build_remote_video_url,
        )
        items.append(
            {
                **cam,
                "one_shot_crossings": os_cross,
                "teacher_crossings": t_stats["crossings"],
                "hybrid_crossings": h_stats["crossings"],
                "raw_video_url": raw_url,
                "maps_url": f"https://www.google.com/maps?q={cam['lat']},{cam['lon']}",
                "monitor_url": f"?ws=video&cam={cid}",
            }
        )
    return items


_LANDING_MAP_V2_HTML = """
<div class="atcs-lmap" id="atcsLandingMapRoot">
  <div class="atcs-map-shell">
    <div class="atcs-map-head">
      <span class="atcs-map-head-title">Peta Koridor Cibinong, Kab. Bogor (5 Kanal ATCS)</span>
      <span class="atcs-map-legend">
        <span class="atcs-lg-item"><span class="atcs-lg-dot" style="background:#B42318;"></span>Test</span>
        <span class="atcs-lg-item"><span class="atcs-lg-dot" style="background:#9A7426;"></span>Val</span>
        <span class="atcs-lg-item"><span class="atcs-lg-dot" style="background:#2B5945;"></span>Train</span>
      </span>
    </div>
    <div class="atcs-map-canvas" aria-label="Peta interaktif 5 titik CCTV ATCS Kabupaten Bogor"></div>
    <div class="atcs-map-foot">Koordinat metadata Bappenda 1–3 berimpit (-6.484866, 106.835879); posisi penanda digeser kecil di dalam lingkaran putus-putus agar tiap titik tetap dapat diklik.</div>
  </div>
</div>
"""

_LANDING_MAP_V2_CSS = """
.atcs-lmap {
  --m-bg: #FFFFFF;
  --m-surface: #F7F7F7;
  --m-ink: #1E2124;
  --m-muted: #595F66;
  --m-border: #D8DCE0;
  --m-accent: #2B5945;
  --m-canvas: #F4F5F6;
  --m-pop-bg: #FFFFFF;
  --m-pop-line: #ECEEF0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  color: var(--m-ink);
  width: 100%;
}
.atcs-lmap.is-dark {
  --m-bg: #1E2124;
  --m-surface: #262A2F;
  --m-ink: #F3F4F6;
  --m-muted: #B3B8BE;
  --m-border: #3A4048;
  --m-accent: #3D8B68;
  --m-canvas: #181A1D;
  --m-pop-bg: #1E2124;
  --m-pop-line: #3A4048;
}
.atcs-lmap * { box-sizing: border-box; }
.atcs-lmap .atcs-map-shell { border: 1px solid var(--m-border); background: var(--m-bg); }
.atcs-lmap .atcs-map-head {
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
  gap: 8px; padding: 8px 12px; border-bottom: 1px solid var(--m-border);
  background: var(--m-surface); font-size: 11.5px;
}
.atcs-lmap .atcs-map-head-title {
  font-weight: 600; color: var(--m-ink); letter-spacing: 0.02em; text-transform: uppercase;
}
.atcs-lmap .atcs-map-legend {
  display: inline-flex; flex-wrap: wrap; gap: 12px; color: var(--m-muted); font-size: 11px;
}
.atcs-lmap .atcs-lg-item { display: inline-flex; align-items: center; gap: 5px; }
.atcs-lmap .atcs-lg-dot { width: 8px; height: 8px; border-radius: 9999px; display: inline-block; }
.atcs-lmap .atcs-map-canvas {
  width: 100%; height: 455px; background: var(--m-canvas); position: relative; z-index: 1;
}
.atcs-lmap .atcs-map-inner {
  width: 100%; height: 100%;
}
.atcs-lmap .atcs-pin-wrap {
  display: flex; align-items: center; gap: 5px; transform: translate(-50%, -50%); white-space: nowrap;
}
.atcs-lmap .atcs-pin-wrap.pos-left { flex-direction: row-reverse; transform: translate(calc(-100% + 8px), -50%); }
.atcs-lmap .atcs-pin-wrap.pos-right { flex-direction: row; transform: translate(-8px, -50%); }
.atcs-lmap .atcs-pin-wrap.pos-bottom { flex-direction: column; transform: translate(-50%, -8px); gap: 3px; }
.atcs-lmap .atcs-pin-dot {
  width: 13px; height: 13px; border-radius: 9999px; border: 2px solid #FFFFFF;
  box-shadow: 0 0 0 1px #1E2124; flex-shrink: 0;
}
.atcs-lmap .atcs-pin-dot.selected { width: 16px; height: 16px; box-shadow: 0 0 0 2px #1E2124; }
.atcs-lmap .atcs-pin-tag {
  background: var(--m-bg); border: 1px solid var(--m-ink); color: var(--m-ink);
  font-size: 10.5px; font-weight: 600; padding: 1px 5px; font-variant-numeric: tabular-nums;
}
.atcs-lmap .atcs-pin-tag.selected { background: var(--m-ink); color: var(--m-bg); }
.atcs-lmap .leaflet-popup-content-wrapper {
  border-radius: 0px !important; border: 1px solid var(--m-border) !important;
  background: var(--m-pop-bg) !important; color: var(--m-ink) !important; box-shadow: none !important;
}
.atcs-lmap .leaflet-popup-tip { box-shadow: none !important; background: var(--m-pop-bg) !important; }
.atcs-lmap .leaflet-control-zoom a {
  background: var(--m-bg) !important; color: var(--m-ink) !important;
  border-color: var(--m-border) !important; border-radius: 0px !important;
}
.atcs-lmap .leaflet-control-zoom a:hover { background: var(--m-surface) !important; }
.atcs-lmap .leaflet-control-attribution {
  background: var(--m-bg) !important; color: var(--m-muted) !important; opacity: 0.92;
}
.atcs-lmap .leaflet-control-attribution a { color: var(--m-accent) !important; }
.atcs-lmap .atcs-pop-box {
  font-size: 12px; line-height: 1.4; width: 296px; max-width: 78vw;
  font-variant-numeric: tabular-nums; color: var(--m-ink);
}
.atcs-lmap .atcs-pop-title { font-weight: 700; color: var(--m-ink); margin-bottom: 2px; padding-right: 16px; }
.atcs-lmap .atcs-pop-meta {
  font-size: 10.5px; color: var(--m-muted); margin-bottom: 6px;
  text-transform: uppercase; letter-spacing: 0.03em;
}
.atcs-lmap .atcs-pop-video-wrap {
  background: #1E2124; border: 1px solid #D8DCE0; aspect-ratio: 16 / 10;
  margin-bottom: 6px; overflow: hidden;
}
.atcs-lmap .atcs-pop-video-wrap video {
  width: 100%; height: 100%; object-fit: contain; display: block; background: #1E2124;
}
.atcs-lmap .atcs-pop-video-empty { color: #D8DCE0; font-size: 11px; padding: 18px 10px; text-align: center; }
.atcs-lmap .atcs-pop-row {
  display: flex; justify-content: space-between; border-top: 1px solid var(--m-pop-line);
  padding: 2px 0; font-size: 11.5px; color: var(--m-ink);
}
.atcs-lmap .atcs-pop-actions {
  display: grid; grid-template-columns: 1.25fr 1fr; gap: 5px; margin-top: 7px;
}
.atcs-lmap .atcs-pop-btn {
  display: inline-flex; align-items: center; justify-content: center;
  padding: 5px 7px; font-size: 11px; font-weight: 600; text-decoration: none !important;
  border: 1px solid var(--m-ink); color: var(--m-ink) !important; background: var(--m-bg);
  cursor: pointer; text-align: center; border-radius: 0px; line-height: 1.25;
}
.atcs-lmap .atcs-pop-btn.primary { background: var(--m-ink); color: var(--m-bg) !important; }
.atcs-lmap .atcs-pop-btn:hover {
  background: #2B5945 !important; border-color: #2B5945 !important; color: #FFFFFF !important;
}
.atcs-lmap .atcs-pop-copy-row {
  margin-top: 4px; display: flex; justify-content: space-between; align-items: center;
  font-size: 10.5px; color: var(--m-muted);
}
.atcs-lmap .atcs-pop-copy-btn {
  border: none; background: transparent; color: var(--m-accent); font-size: 10.5px;
  font-weight: 600; cursor: pointer; text-decoration: underline; padding: 0;
}
.atcs-lmap .atcs-map-foot {
  padding: 7px 12px; border-top: 1px solid var(--m-border); background: var(--m-surface);
  font-size: 11px; color: var(--m-muted); font-variant-numeric: tabular-nums;
}
.atcs-lmap .atcs-svg-fallback { width: 100%; height: 100%; display: block; background: var(--m-canvas); }
"""

_LANDING_MAP_V2_JS = """
const LEAFLET_CSS = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.css";
const LEAFLET_JS = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.js";

function ensureLeaflet() {
  if (!document.getElementById("atcs-leaflet-css")) {
    const link = document.createElement("link");
    link.id = "atcs-leaflet-css";
    link.rel = "stylesheet";
    link.href = LEAFLET_CSS;
    link.crossOrigin = "";
    document.head.appendChild(link);
  }
  if (window.L) return Promise.resolve(true);
  if (window.__atcsLeafletPromise) return window.__atcsLeafletPromise;
  window.__atcsLeafletPromise = new Promise((resolve) => {
    const existing = document.getElementById("atcs-leaflet-js");
    if (existing) {
      existing.addEventListener("load", () => resolve(Boolean(window.L)), { once: true });
      existing.addEventListener("error", () => resolve(false), { once: true });
      return;
    }
    const sc = document.createElement("script");
    sc.id = "atcs-leaflet-js";
    sc.src = LEAFLET_JS;
    sc.crossOrigin = "";
    sc.onload = () => resolve(Boolean(window.L));
    sc.onerror = () => resolve(false);
    document.head.appendChild(sc);
  });
  return window.__atcsLeafletPromise;
}

function splitColor(sp) {
  if (sp === "test") return "#B42318";
  if (sp === "val") return "#9A7426";
  return "#2B5945";
}

function fmtVal(v) {
  return (v === null || v === undefined) ? "n/a" : String(v);
}

export default function(component) {
  const { data, parentElement, setTriggerValue } = component;
  const payload = data || {};
  const markers = Array.isArray(payload.markers) ? payload.markers : [];
  const selectedId = String(payload.selected || "");
  const cartoKey = String(payload.cartoKey || "").trim();
  const isDark = Boolean(payload.darkMode);

  const root = parentElement.querySelector(".atcs-lmap");
  const container = parentElement.querySelector(".atcs-map-canvas");
  if (!root || !container) return;

  root.classList.toggle("is-dark", isDark);
  container.textContent = "";

  let disposed = false;
  let map = null;
  let resizeTimer = null;

  function renderSvgFallback() {
    if (!markers.length) return;
    const lons = markers.map((m) => m.display_lon);
    const lats = markers.map((m) => m.display_lat);
    const minLon = Math.min(...lons) - 0.004, maxLon = Math.max(...lons) + 0.004;
    const minLat = Math.min(...lats) - 0.0025, maxLat = Math.max(...lats) + 0.0025;
    const W = 760, H = 410;
    const px = (lon) => ((lon - minLon) / (maxLon - minLon)) * (W - 100) + 50;
    const py = (lat) => H - (((lat - minLat) / (maxLat - minLat)) * (H - 90) + 45);
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 " + W + " " + H);
    svg.setAttribute("class", "atcs-svg-fallback");
    const ring = document.createElementNS(ns, "circle");
    ring.setAttribute("cx", String(px(106.835879)));
    ring.setAttribute("cy", String(py(-6.484866)));
    ring.setAttribute("r", "44");
    ring.setAttribute("fill", "none");
    ring.setAttribute("stroke", "#767676");
    ring.setAttribute("stroke-dasharray", "4 4");
    svg.appendChild(ring);
    for (const m of markers) {
      const c = document.createElementNS(ns, "circle");
      c.setAttribute("cx", String(px(m.display_lon)));
      c.setAttribute("cy", String(py(m.display_lat)));
      c.setAttribute("r", m.camera_id === selectedId ? "9" : "7");
      c.setAttribute("fill", splitColor(m.split));
      c.setAttribute("stroke", isDark ? "#F3F4F6" : "#1E2124");
      c.setAttribute("stroke-width", "1.5");
      c.style.cursor = "pointer";
      c.addEventListener("click", () => setTriggerValue("open_video", String(m.camera_id)));
      svg.appendChild(c);
      const t = document.createElementNS(ns, "text");
      t.setAttribute("x", String(px(m.display_lon) + 12));
      t.setAttribute("y", String(py(m.display_lat) + 4));
      t.setAttribute("font-size", "12");
      t.setAttribute("font-weight", "600");
      t.setAttribute("fill", isDark ? "#F3F4F6" : "#1E2124");
      t.textContent = m.label + " (" + String(m.split || "").toUpperCase() + ")";
      svg.appendChild(t);
    }
    container.textContent = "";
    container.appendChild(svg);
  }

  function buildPopupEl(m) {
    const box = document.createElement("div");
    box.className = "atcs-pop-box";
    const t = document.createElement("div");
    t.className = "atcs-pop-title";
    t.textContent = m.full_name;
    const meta = document.createElement("div");
    meta.className = "atcs-pop-meta";
    meta.textContent = m.split + " · " + m.resolution + " · 2 Okt 2026 " + (m.recorded_window || "");
    box.appendChild(t);
    box.appendChild(meta);

    const vwrap = document.createElement("div");
    vwrap.className = "atcs-pop-video-wrap";
    const lowerRaw = String(m.raw_video_url || "").toLowerCase();
    if (lowerRaw.startsWith("http://") || lowerRaw.startsWith("https://")) {
      vwrap.setAttribute("data-raw-url", String(m.raw_video_url));
      const hint = document.createElement("div");
      hint.className = "atcs-pop-video-empty";
      hint.textContent = "Memuat pratinjau video raw...";
      vwrap.appendChild(hint);
    } else {
      const empty = document.createElement("div");
      empty.className = "atcs-pop-video-empty";
      empty.textContent = "Video raw belum tersedia untuk titik ini.";
      vwrap.appendChild(empty);
    }
    box.appendChild(vwrap);

    const rows = [
      ["One-Shot (5 Classes)", fmtVal(m.one_shot_crossings)],
      ["Teacher v3", fmtVal(m.teacher_crossings)],
      ["Hybrid KD", fmtVal(m.hybrid_crossings)],
    ];
    for (const [k, v] of rows) {
      const r = document.createElement("div");
      r.className = "atcs-pop-row";
      const kl = document.createElement("span");
      kl.textContent = k;
      const vl = document.createElement("strong");
      vl.textContent = v;
      r.appendChild(kl);
      r.appendChild(vl);
      box.appendChild(r);
    }

    const acts = document.createElement("div");
    acts.className = "atcs-pop-actions";
    const btnMon = document.createElement("button");
    btnMon.type = "button";
    btnMon.className = "atcs-pop-btn primary";
    btnMon.textContent = "Hasil Pemrosesan";
    btnMon.addEventListener("click", (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      const popVid = box.querySelector("video");
      if (popVid) popVid.pause();
      setTriggerValue("open_video", String(m.camera_id));
    });
    const btnMap = document.createElement("a");
    btnMap.className = "atcs-pop-btn";
    const mapsUrl = String(m.maps_url || "");
    if (mapsUrl.startsWith("https://")) btnMap.href = mapsUrl;
    btnMap.target = "_blank";
    btnMap.rel = "noopener noreferrer";
    btnMap.textContent = "Koordinat Maps";
    acts.appendChild(btnMon);
    acts.appendChild(btnMap);
    box.appendChild(acts);

    const copyRow = document.createElement("div");
    copyRow.className = "atcs-pop-copy-row";
    const gpsTxt = Number(m.lat).toFixed(6) + ", " + Number(m.lon).toFixed(6);
    const gpsSpan = document.createElement("span");
    gpsSpan.textContent = gpsTxt;
    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "atcs-pop-copy-btn";
    copyBtn.textContent = "Salin GPS";
    copyBtn.addEventListener("click", (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(gpsTxt).then(() => {
          copyBtn.textContent = "Tersalin!";
          setTimeout(() => { copyBtn.textContent = "Salin GPS"; }, 1800);
        }).catch(() => {});
      }
    });
    copyRow.appendChild(gpsSpan);
    copyRow.appendChild(copyBtn);
    box.appendChild(copyRow);
    return box;
  }

  ensureLeaflet().then((ok) => {
    if (disposed) return;
    if (!ok || !window.L) {
      renderSvgFallback();
      return;
    }
    const L = window.L;
    if (container.__atcsLeafletMap) {
      try { container.__atcsLeafletMap.remove(); } catch (_) {}
      container.__atcsLeafletMap = null;
    }
    const mapNode = document.createElement("div");
    mapNode.className = "atcs-map-inner";
    container.textContent = "";
    container.appendChild(mapNode);
    map = L.map(mapNode, { zoomControl: false, scrollWheelZoom: false });
    L.control.zoom({ position: "bottomleft" }).addTo(map);
    container.__atcsLeafletMap = map;
    if (cartoKey) {
      const styleName = isDark ? "dark_all" : "light_all";
      L.tileLayer(
        "https://{s}.basemaps.cartocdn.com/" + styleName + "/{z}/{x}/{y}{r}.png?apikey=" + encodeURIComponent(cartoKey),
        { attribution: "&copy; OpenStreetMap contributors &copy; CARTO", maxZoom: 19 }
      ).addTo(map);
    } else {
      const baseName = isDark ? "World_Dark_Gray_Base" : "World_Light_Gray_Base";
      const refName = isDark ? "World_Dark_Gray_Reference" : "World_Light_Gray_Reference";
      L.tileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/" + baseName + "/MapServer/tile/{z}/{y}/{x}",
        { attribution: "Tiles &copy; Esri &mdash; Esri, HERE, Garmin, OpenStreetMap contributors", maxZoom: 16 }
      ).addTo(map);
      L.tileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/" + refName + "/MapServer/tile/{z}/{y}/{x}",
        { attribution: "", maxZoom: 16, opacity: 0.85 }
      ).addTo(map);
    }

    L.circle([-6.484866, 106.835879], {
      radius: 260,
      color: "#595F66",
      weight: 1.2,
      dashArray: "4 4",
      fillColor: "#1E2124",
      fillOpacity: 0.04,
    }).addTo(map);

    const bounds = [];
    for (const m of markers) {
      bounds.push([m.display_lat, m.display_lon]);
      if (m.shared_anchor) {
        L.polyline([[m.lat, m.lon], [m.display_lat, m.display_lon]], {
          color: "#767676",
          weight: 1,
          dashArray: "2 3",
        }).addTo(map);
      }
      const isSel = m.camera_id === selectedId;
      const icon = L.divIcon({ className: "", html: "", iconSize: [0, 0] });
      const mk = L.marker([m.display_lat, m.display_lon], { icon }).addTo(map);
      mk.on("add", () => {
        const el = mk.getElement();
        if (!el) return;
        const wrap = document.createElement("div");
        const posCls = m.label_pos ? (" pos-" + m.label_pos) : " pos-right";
        wrap.className = "atcs-pin-wrap" + posCls;
        const dot = document.createElement("span");
        dot.className = "atcs-pin-dot" + (isSel ? " selected" : "");
        dot.style.background = splitColor(m.split);
        const tag = document.createElement("span");
        tag.className = "atcs-pin-tag" + (isSel ? " selected" : "");
        tag.textContent = m.label;
        wrap.appendChild(dot);
        wrap.appendChild(tag);
        el.appendChild(wrap);
      });
      mk.bindPopup(buildPopupEl(m), {
        maxWidth: 340,
        minWidth: 296,
        autoPanPaddingTopLeft: [28, 28],
        autoPanPaddingBottomRight: [28, 86],
      });
      mk.on("popupopen", (ev) => {
        const el = ev.popup ? ev.popup.getElement() : null;
        if (!el) return;
        const vwrap = el.querySelector(".atcs-pop-video-wrap[data-raw-url]");
        if (!vwrap || vwrap.querySelector("video")) return;
        const rawUrl = vwrap.getAttribute("data-raw-url") || "";
        const lower = rawUrl.toLowerCase();
        if (!lower.startsWith("http://") && !lower.startsWith("https://")) return;
        const vid = document.createElement("video");
        vid.controls = true;
        vid.playsInline = true;
        vid.muted = true;
        vid.preload = "metadata";
        vid.crossOrigin = "anonymous";
        vid.src = rawUrl;
        vwrap.textContent = "";
        vwrap.appendChild(vid);
      });
      mk.on("popupclose", (ev) => {
        const el = ev.popup ? ev.popup.getElement() : null;
        if (!el) return;
        const v = el.querySelector("video");
        if (v) {
          v.pause();
          v.removeAttribute("src");
          v.load();
          const vwrap = v.parentElement;
          if (vwrap && vwrap.hasAttribute("data-raw-url")) {
            const hint = document.createElement("div");
            hint.className = "atcs-pop-video-empty";
            hint.textContent = "Memuat pratinjau video raw...";
            vwrap.textContent = "";
            vwrap.appendChild(hint);
          }
        }
      });
    }
    if (bounds.length > 0) {
      map.fitBounds(bounds, { padding: [56, 86], maxZoom: 15 });
    }
    resizeTimer = setTimeout(() => {
      if (!disposed && map) map.invalidateSize();
    }, 150);
  });

  return () => {
    disposed = true;
    if (resizeTimer) {
      clearTimeout(resizeTimer);
      resizeTimer = null;
    }
    if (map) {
      try { map.remove(); } catch (_) {}
      map = null;
    }
    if (container.__atcsLeafletMap) {
      try { container.__atcsLeafletMap.remove(); } catch (_) {}
      container.__atcsLeafletMap = null;
    }
    container.textContent = "";
  };
}
"""

_LANDING_MAP_COMPONENT = (
    st.components.v2.component(
        "atcs_landing_map",
        html=_LANDING_MAP_V2_HTML,
        css=_LANDING_MAP_V2_CSS,
        js=_LANDING_MAP_V2_JS,
        isolate_styles=False,
    )
    if hasattr(getattr(st, "components", None), "v2")
    else None
)


def build_landing_map_html(
    markers: list[dict[str, Any]],
    selected_camera_id: str,
    *,
    carto_api_key: str = "",
    dark_mode: bool = False,
) -> str:
    """Bangun peta interaktif Leaflet (Esri Light Gray / CARTO opsional) dengan fallback SVG."""
    payload_json = json.dumps(
        {
            "markers": markers,
            "selected": selected_camera_id,
            "cartoKey": carto_api_key.strip(),
            "darkMode": bool(dark_mode),
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")
    if dark_mode:
        m_bg, m_surface, m_ink, m_muted, m_border, m_accent = "#1E2124", "#262A2F", "#F3F4F6", "#B3B8BE", "#3A4048", "#3D8B68"
        m_canvas, m_pop_bg, m_pop_line = "#181A1D", "#1E2124", "#3A4048"
    else:
        m_bg, m_surface, m_ink, m_muted, m_border, m_accent = "#FFFFFF", "#F7F7F7", "#1E2124", "#595F66", "#D8DCE0", "#2B5945"
        m_canvas, m_pop_bg, m_pop_line = "#F4F5F6", "#FFFFFF", "#ECEEF0"
    return f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8" />
<title>Peta 5 Titik CCTV ATCS Kab. Bogor</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" crossorigin="" />
<style>
  :root {{
    --bg: {m_bg};
    --surface: {m_surface};
    --ink: {m_ink};
    --muted: {m_muted};
    --border: {m_border};
    --accent: {m_accent};
    --test: #B42318;
    --val: #9A7426;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--ink);
  }}
  .map-shell {{
    border: 1px solid var(--border);
    background: var(--bg);
  }}
  .map-head {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 8px 12px;
    border-bottom: 1px solid var(--border);
    background: var(--surface);
    font-size: 11.5px;
  }}
  .map-head-title {{
    font-weight: 600;
    color: var(--ink);
    letter-spacing: 0.02em;
    text-transform: uppercase;
  }}
  .map-legend {{
    display: inline-flex;
    flex-wrap: wrap;
    gap: 12px;
    color: var(--muted);
    font-size: 11px;
  }}
  .lg-item {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }}
  .lg-dot {{
    width: 8px;
    height: 8px;
    border-radius: 9999px;
    display: inline-block;
  }}
  #mapCanvas {{
    width: 100%;
    height: 455px;
    background: {m_canvas};
    position: relative;
  }}
  .pin-wrap {{
    display: flex;
    align-items: center;
    gap: 5px;
    transform: translate(-50%, -50%);
    white-space: nowrap;
  }}
  .pin-wrap.pos-left {{
    flex-direction: row-reverse;
    transform: translate(calc(-100% + 8px), -50%);
  }}
  .pin-wrap.pos-right {{
    flex-direction: row;
    transform: translate(-8px, -50%);
  }}
  .pin-wrap.pos-bottom {{
    flex-direction: column;
    transform: translate(-50%, -8px);
    gap: 3px;
  }}
  .pin-dot {{
    width: 13px;
    height: 13px;
    border-radius: 9999px;
    border: 2px solid #FFFFFF;
    box-shadow: 0 0 0 1px #1E2124;
    flex-shrink: 0;
  }}
  .pin-dot.selected {{
    width: 16px;
    height: 16px;
    box-shadow: 0 0 0 2px #1E2124;
  }}
  .pin-tag {{
    background: {m_bg};
    border: 1px solid {m_ink};
    color: {m_ink};
    font-size: 10.5px;
    font-weight: 600;
    padding: 1px 5px;
    font-variant-numeric: tabular-nums;
  }}
  .pin-tag.selected {{
    background: {m_ink};
    color: {m_bg};
  }}
  .leaflet-popup-content-wrapper {{
    border-radius: 0px !important;
    border: 1px solid {m_border} !important;
    background: {m_pop_bg} !important;
    color: {m_ink} !important;
    box-shadow: none !important;
  }}
  .leaflet-popup-tip {{
    box-shadow: none !important;
    background: {m_pop_bg} !important;
  }}
  .leaflet-control-zoom a {{
    background: {m_bg} !important;
    color: {m_ink} !important;
    border-color: {m_border} !important;
    border-radius: 0px !important;
  }}
  .leaflet-control-zoom a:hover {{
    background: {m_surface} !important;
  }}
  .leaflet-control-attribution {{
    background: {m_bg} !important;
    color: {m_muted} !important;
    opacity: 0.92;
  }}
  .leaflet-control-attribution a {{
    color: {m_accent} !important;
  }}
  .pop-box {{
    font-size: 12px;
    line-height: 1.4;
    width: 296px;
    max-width: 78vw;
    font-variant-numeric: tabular-nums;
  }}
  .pop-title {{
    font-weight: 700;
    color: {m_ink};
    margin-bottom: 2px;
    padding-right: 16px;
  }}
  .pop-meta {{
    font-size: 10.5px;
    color: {m_muted};
    margin-bottom: 6px;
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }}
  .pop-video-wrap {{
    background: #1E2124;
    border: 1px solid #D8DCE0;
    aspect-ratio: 16 / 10;
    margin-bottom: 6px;
    overflow: hidden;
  }}
  .pop-video-wrap video {{
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
    background: #1E2124;
  }}
  .pop-video-empty {{
    color: #D8DCE0;
    font-size: 11px;
    padding: 18px 10px;
    text-align: center;
  }}
  .pop-row {{
    display: flex;
    justify-content: space-between;
    border-top: 1px solid {m_pop_line};
    padding: 2px 0;
    font-size: 11.5px;
  }}
  .pop-actions {{
    display: grid;
    grid-template-columns: 1.25fr 1fr;
    gap: 5px;
    margin-top: 7px;
  }}
  .pop-btn {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    padding: 5px 7px;
    font-size: 11px;
    font-weight: 600;
    text-decoration: none;
    border: 1px solid {m_ink};
    color: {m_ink} !important;
    background: {m_bg};
    cursor: pointer;
    text-align: center;
  }}
  .pop-btn.primary {{
    background: {m_ink};
    color: {m_bg} !important;
  }}
  .pop-btn:hover {{
    background: #2B5945;
    border-color: #2B5945;
    color: #FFFFFF !important;
  }}
  .pop-copy-row {{
    margin-top: 4px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 10.5px;
    color: {m_muted};
  }}
  .pop-copy-btn {{
    border: none;
    background: transparent;
    color: {m_accent};
    font-size: 10.5px;
    font-weight: 600;
    cursor: pointer;
    text-decoration: underline;
    padding: 0;
  }}
  .map-foot {{
    padding: 7px 12px;
    border-top: 1px solid var(--border);
    background: var(--surface);
    font-size: 11px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }}
  .svg-fallback {{
    width: 100%;
    height: 100%;
    display: block;
    background: {m_canvas};
  }}
</style>
</head>
<body>
<div class="map-shell">
  <div class="map-head">
    <span class="map-head-title">Peta Koridor Cibinong, Kab. Bogor (5 Kanal ATCS)</span>
    <span class="map-legend">
      <span class="lg-item"><span class="lg-dot" style="background:#B42318;"></span>Test</span>
      <span class="lg-item"><span class="lg-dot" style="background:#9A7426;"></span>Val</span>
      <span class="lg-item"><span class="lg-dot" style="background:#2B5945;"></span>Train</span>
    </span>
  </div>
  <div id="mapCanvas" aria-label="Peta interaktif 5 titik CCTV ATCS Kabupaten Bogor"></div>
  <div class="map-foot">Koordinat metadata Bappenda 1–3 berimpit (-6.484866, 106.835879); posisi penanda digeser kecil di dalam lingkaran putus-putus agar tiap titik tetap dapat diklik.</div>
</div>

<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" crossorigin=""></script>
<script>
const DATA = {payload_json};
const markers = DATA.markers || [];
const selectedId = DATA.selected || "";

function splitColor(sp) {{
  if (sp === "test") return "#B42318";
  if (sp === "val") return "#9A7426";
  return "#2B5945";
}}

function fmtVal(v) {{
  return (v === null || v === undefined) ? "n/a" : String(v);
}}

function renderSvgFallback(container) {{
  const lons = markers.map(m => m.display_lon);
  const lats = markers.map(m => m.display_lat);
  const minLon = Math.min(...lons) - 0.004, maxLon = Math.max(...lons) + 0.004;
  const minLat = Math.min(...lats) - 0.0025, maxLat = Math.max(...lats) + 0.0025;
  const W = 760, H = 410;
  const px = lon => ((lon - minLon) / (maxLon - minLon)) * (W - 100) + 50;
  const py = lat => H - (((lat - minLat) / (maxLat - minLat)) * (H - 90) + 45);
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `0 0 ${{W}} ${{H}}`);
  svg.setAttribute("class", "svg-fallback");
  const ax = px(106.835879), ay = py(-6.484866);
  const ring = document.createElementNS(ns, "circle");
  ring.setAttribute("cx", String(ax)); ring.setAttribute("cy", String(ay)); ring.setAttribute("r", "44");
  ring.setAttribute("fill", "none"); ring.setAttribute("stroke", "#767676"); ring.setAttribute("stroke-dasharray", "4 4");
  svg.appendChild(ring);
  for (const m of markers) {{
    const x = px(m.display_lon), y = py(m.display_lat);
    const c = document.createElementNS(ns, "circle");
    c.setAttribute("cx", String(x)); c.setAttribute("cy", String(y));
    c.setAttribute("r", m.camera_id === selectedId ? "9" : "7");
    c.setAttribute("fill", splitColor(m.split));
    c.setAttribute("stroke", "#1E2124"); c.setAttribute("stroke-width", "1.5");
    svg.appendChild(c);
    const t = document.createElementNS(ns, "text");
    t.setAttribute("x", String(x + 12)); t.setAttribute("y", String(y + 4));
    t.setAttribute("font-size", "12"); t.setAttribute("font-weight", "600"); t.setAttribute("fill", "#1E2124");
    t.textContent = m.label + " (" + m.split.toUpperCase() + ")";
    svg.appendChild(t);
  }}
  const note = document.createElementNS(ns, "text");
  note.setAttribute("x", "14"); note.setAttribute("y", String(H - 14));
  note.setAttribute("font-size", "11"); note.setAttribute("fill", "#595F66");
  note.textContent = "Mode peta skematik offline (tile peta eksternal tidak dapat dimuat).";
  svg.appendChild(note);
  container.textContent = "";
  container.appendChild(svg);
}}

function buildPopupEl(m) {{
  const box = document.createElement("div");
  box.className = "pop-box";
  const t = document.createElement("div"); t.className = "pop-title"; t.textContent = m.full_name;
  const meta = document.createElement("div"); meta.className = "pop-meta";
  meta.textContent = m.split + " · " + m.resolution + " · 2 Okt 2026 " + (m.recorded_window || "");
  box.appendChild(t); box.appendChild(meta);

  const vwrap = document.createElement("div");
  vwrap.className = "pop-video-wrap";
  const lowerRaw = String(m.raw_video_url || "").toLowerCase();
  if (lowerRaw.startsWith("http://") || lowerRaw.startsWith("https://")) {{
    const vid = document.createElement("video");
    vid.controls = true;
    vid.playsInline = true;
    vid.muted = true;
    vid.preload = "metadata";
    vid.crossOrigin = "anonymous";
    vid.src = m.raw_video_url;
    vwrap.appendChild(vid);
  }} else {{
    const empty = document.createElement("div");
    empty.className = "pop-video-empty";
    empty.textContent = "Video raw belum tersedia untuk titik ini.";
    vwrap.appendChild(empty);
  }}
  box.appendChild(vwrap);

  const rows = [
    ["One-Shot (5 Classes)", fmtVal(m.one_shot_crossings)],
    ["Teacher v3", fmtVal(m.teacher_crossings)],
    ["Hybrid KD", fmtVal(m.hybrid_crossings)],
  ];
  for (const [k, v] of rows) {{
    const r = document.createElement("div"); r.className = "pop-row";
    const kl = document.createElement("span"); kl.textContent = k;
    const vl = document.createElement("strong"); vl.textContent = v;
    r.appendChild(kl); r.appendChild(vl); box.appendChild(r);
  }}

  const acts = document.createElement("div");
  acts.className = "pop-actions";
  const btnMon = document.createElement("a");
  btnMon.className = "pop-btn primary";
  btnMon.href = m.monitor_url || ("?ws=video&cam=" + encodeURIComponent(m.camera_id));
  btnMon.target = "_top";
  btnMon.textContent = "Hasil Pemrosesan";
  const btnMap = document.createElement("a");
  btnMap.className = "pop-btn";
  const mapsUrl = String(m.maps_url || "");
  if (mapsUrl.startsWith("https://")) {{
    btnMap.href = mapsUrl;
  }}
  btnMap.target = "_blank";
  btnMap.rel = "noopener noreferrer";
  btnMap.textContent = "Koordinat Maps";
  acts.appendChild(btnMon);
  acts.appendChild(btnMap);
  box.appendChild(acts);

  const copyRow = document.createElement("div");
  copyRow.className = "pop-copy-row";
  const gpsTxt = m.lat.toFixed(6) + ", " + m.lon.toFixed(6);
  const gpsSpan = document.createElement("span");
  gpsSpan.textContent = gpsTxt;
  const copyBtn = document.createElement("button");
  copyBtn.type = "button";
  copyBtn.className = "pop-copy-btn";
  copyBtn.textContent = "Salin GPS";
  copyBtn.addEventListener("click", () => {{
    if (navigator.clipboard && navigator.clipboard.writeText) {{
      navigator.clipboard.writeText(gpsTxt).then(() => {{
        copyBtn.textContent = "Tersalin!";
        setTimeout(() => {{ copyBtn.textContent = "Salin GPS"; }}, 1800);
      }}).catch(() => {{}});
    }}
  }});
  copyRow.appendChild(gpsSpan);
  copyRow.appendChild(copyBtn);
  box.appendChild(copyRow);
  return box;
}}

const container = document.getElementById("mapCanvas");
if (typeof L === "undefined") {{
  renderSvgFallback(container);
}} else {{
  const map = L.map("mapCanvas", {{ zoomControl: true, scrollWheelZoom: false }});
  const cartoKey = String(DATA.cartoKey || "").trim();
  const isDark = Boolean(DATA.darkMode);
  if (cartoKey) {{
    const styleName = isDark ? "dark_all" : "light_all";
    L.tileLayer(
      "https://{{s}}.basemaps.cartocdn.com/" + styleName + "/{{z}}/{{x}}/{{y}}{{r}}.png?apikey=" + encodeURIComponent(cartoKey),
      {{
        attribution: "&copy; OpenStreetMap contributors &copy; CARTO",
        maxZoom: 19,
      }}
    ).addTo(map);
  }} else {{
    const baseName = isDark ? "World_Dark_Gray_Base" : "World_Light_Gray_Base";
    const refName = isDark ? "World_Dark_Gray_Reference" : "World_Light_Gray_Reference";
    L.tileLayer(
      "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/" + baseName + "/MapServer/tile/{{z}}/{{y}}/{{x}}",
      {{
        attribution: "Tiles &copy; Esri &mdash; Esri, HERE, Garmin, OpenStreetMap contributors",
        maxZoom: 16,
      }}
    ).addTo(map);
    L.tileLayer(
      "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/" + refName + "/MapServer/tile/{{z}}/{{y}}/{{x}}",
      {{
        attribution: "",
        maxZoom: 16,
        opacity: 0.85,
      }}
    ).addTo(map);
  }}

  // Dashed ring marking the shared true coordinate for Bappenda 1-3.
  L.circle([-6.484866, 106.835879], {{
    radius: 260,
    color: "#595F66",
    weight: 1.2,
    dashArray: "4 4",
    fillColor: "#1E2124",
    fillOpacity: 0.04,
  }}).addTo(map);

  const bounds = [];
  let selectedMarker = null;
  for (const m of markers) {{
    bounds.push([m.display_lat, m.display_lon]);
    if (m.shared_anchor) {{
      L.polyline([[m.lat, m.lon], [m.display_lat, m.display_lon]], {{
        color: "#767676",
        weight: 1,
        dashArray: "2 3",
      }}).addTo(map);
    }}
    const isSel = m.camera_id === selectedId;
    const icon = L.divIcon({{
      className: "",
      html: "",
      iconSize: [0, 0],
    }});
    const mk = L.marker([m.display_lat, m.display_lon], {{ icon }}).addTo(map);
    mk.on("add", () => {{
      const el = mk.getElement();
      if (!el) return;
      const wrap = document.createElement("div");
      const posCls = m.label_pos ? (" pos-" + m.label_pos) : " pos-right";
      wrap.className = "pin-wrap" + posCls;
      const dot = document.createElement("span");
      dot.className = "pin-dot" + (isSel ? " selected" : "");
      dot.style.background = splitColor(m.split);
      const tag = document.createElement("span");
      tag.className = "pin-tag" + (isSel ? " selected" : "");
      tag.textContent = m.label;
      wrap.appendChild(dot);
      wrap.appendChild(tag);
      el.appendChild(wrap);
    }});
    mk.bindPopup(buildPopupEl(m), {{
      maxWidth: 340,
      minWidth: 296,
      autoPanPaddingTopLeft: [20, 20],
      autoPanPaddingBottomRight: [24, 24],
    }});
    mk.on("popupclose", (ev) => {{
      const el = ev.popup ? ev.popup.getElement() : null;
      if (!el) return;
      const v = el.querySelector("video");
      if (v) v.pause();
    }});
    if (isSel) selectedMarker = mk;
  }}
  if (bounds.length > 0) {{
    map.fitBounds(bounds, {{ padding: [56, 86], maxZoom: 15 }});
  }}
}}
</script>
</body>
</html>
"""


def build_multichannel_video_wall_html(channels: list[dict[str, Any]], *, dark_mode: bool = False) -> str:
    """Bangun grid video 2-up/4-up dengan kontrol Play/Pause/Seek/Speed bersama."""
    payload_json = json.dumps({"channels": channels}, ensure_ascii=False).replace("</", "<\\/")
    grid_cols = "1fr 1fr" if len(channels) >= 2 else "1fr"
    if dark_mode:
        w_bg, w_surface, w_ink, w_muted, w_border, w_accent, w_badge_bg = "#1E2124", "#262A2F", "#F3F4F6", "#B3B8BE", "#3A4048", "#3D8B68", "#1E3028"
    else:
        w_bg, w_surface, w_ink, w_muted, w_border, w_accent, w_badge_bg = "#FFFFFF", "#F7F7F7", "#1E2124", "#595F66", "#D8DCE0", "#2B5945", "#EEF4F1"
    return f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8" />
<title>Multi-Channel Synchronized Video Wall</title>
<style>
  :root {{
    --bg: {w_bg};
    --surface: {w_surface};
    --ink: {w_ink};
    --muted: {w_muted};
    --border: {w_border};
    --accent: {w_accent};
    --danger: #F04438;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--ink);
    font-size: 12.5px;
  }}
  .wall-shell {{
    border: 1px solid var(--border);
    background: var(--bg);
  }}
  .master-bar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    padding: 9px 12px;
    border-bottom: 1px solid var(--border);
    background: var(--surface);
  }}
  .ctrl-btn {{
    border: 1px solid var(--ink);
    background: var(--bg);
    color: var(--ink);
    padding: 5px 10px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    border-radius: 0px;
  }}
  .ctrl-btn.primary {{
    background: var(--ink);
    color: #FFFFFF;
  }}
  .ctrl-btn:hover {{
    background: var(--accent);
    border-color: var(--accent);
    color: #FFFFFF;
  }}
  .ctrl-btn:focus-visible {{
    outline: 2px solid var(--accent);
    outline-offset: 2px;
  }}
  .seek-wrap {{
    flex: 1 1 200px;
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  input[type="range"] {{
    flex: 1 1 auto;
    accent-color: var(--accent);
    cursor: pointer;
  }}
  .clock {{
    font-variant-numeric: tabular-nums;
    font-weight: 600;
    font-size: 12px;
    color: var(--ink);
    min-width: 96px;
    text-align: right;
  }}
  select.speed-sel {{
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--ink);
    padding: 4px 7px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }}
  .wall-grid {{
    display: grid;
    grid-template-columns: {grid_cols};
    gap: 1px;
    background: var(--border);
  }}
  @media (max-width: 820px) {{
    .wall-grid {{
      grid-template-columns: 1fr;
    }}
  }}
  .tile {{
    background: var(--bg);
    display: flex;
    flex-direction: column;
  }}
  .tile-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 6px 10px;
    border-bottom: 1px solid var(--border);
    background: var(--bg);
  }}
  .tile-title {{
    font-weight: 600;
    font-size: 12px;
    color: var(--ink);
  }}
  .tile-sub {{
    font-size: 11px;
    color: var(--muted);
  }}
  .tile-count {{
    font-size: 11.5px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    color: var(--accent);
    background: {w_badge_bg};
    border: 1px solid {w_accent};
    padding: 2px 7px;
    white-space: nowrap;
  }}
  .tile-video-box {{
    background: #1E2124;
    aspect-ratio: 4 / 3;
    position: relative;
  }}
  .tile video {{
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
    background: #1E2124;
  }}
  .tile-msg {{
    padding: 6px 10px;
    font-size: 11px;
    color: var(--danger);
    background: #FEF3F2;
    border-top: 1px solid #FECDCA;
    display: none;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
  }}
  .tile-msg a {{
    color: var(--danger);
    font-weight: 600;
  }}
</style>
</head>
<body>
<div class="wall-shell">
  <div class="master-bar">
    <button type="button" id="btnPlayPause" class="ctrl-btn primary">Putar Semua</button>
    <button type="button" id="btnBack" class="ctrl-btn" aria-label="Mundur 5 detik">-5 dtk</button>
    <button type="button" id="btnFwd" class="ctrl-btn" aria-label="Maju 5 detik">+5 dtk</button>
    <button type="button" id="btnReset" class="ctrl-btn">00:00</button>
    <div class="seek-wrap">
      <input type="range" id="masterSeek" min="0" max="600" step="0.5" value="0" aria-label="Posisi waktu sinkron" />
      <span class="clock" id="masterClock">00:00 / 10:00</span>
    </div>
    <select id="masterSpeed" class="speed-sel" aria-label="Kecepatan putar">
      <option value="0.5">0.5×</option>
      <option value="1" selected>1.0×</option>
      <option value="1.5">1.5×</option>
      <option value="2">2.0×</option>
    </select>
  </div>
  <div class="wall-grid" id="wallGrid"></div>
</div>
<script>
const DATA = {payload_json};
const channels = DATA.channels || [];
const grid = document.getElementById("wallGrid");
const btnPlayPause = document.getElementById("btnPlayPause");
const btnBack = document.getElementById("btnBack");
const btnFwd = document.getElementById("btnFwd");
const btnReset = document.getElementById("btnReset");
const masterSeek = document.getElementById("masterSeek");
const masterClock = document.getElementById("masterClock");
const masterSpeed = document.getElementById("masterSpeed");

const maxDur = Math.max(10, ...channels.map(c => Number(c.duration || 0)));
masterSeek.max = String(Math.round(maxDur));

function fmtClock(sec) {{
  const s = Math.max(0, Math.floor(sec));
  return String(Math.floor(s / 60)).padStart(2, "0") + ":" + String(s % 60).padStart(2, "0");
}}

function upperBound(arr, t) {{
  let lo = 0, hi = arr.length;
  while (lo < hi) {{
    const mid = (lo + hi) >> 1;
    if (arr[mid] <= t + 0.05) lo = mid + 1;
    else hi = mid;
  }}
  return lo;
}}

const tiles = [];
let isPlaying = false;
let isDraggingSeek = false;
let lastUiMs = 0;

for (const ch of channels) {{
  const tile = document.createElement("div");
  tile.className = "tile";
  const head = document.createElement("div");
  head.className = "tile-head";
  const left = document.createElement("div");
  const title = document.createElement("div");
  title.className = "tile-title";
  title.textContent = ch.model_short + " · " + ch.camera_label;
  const sub = document.createElement("div");
  sub.className = "tile-sub";
  sub.textContent = ch.split.toUpperCase() + " · total " + ch.total_events + " crossing";
  left.appendChild(title); left.appendChild(sub);
  const badge = document.createElement("span");
  badge.className = "tile-count";
  badge.textContent = "0 crossing";
  head.appendChild(left); head.appendChild(badge);
  const vbox = document.createElement("div");
  vbox.className = "tile-video-box";
  const vid = document.createElement("video");
  vid.controls = true;
  vid.muted = true;
  vid.playsInline = true;
  vid.preload = "metadata";
  vid.crossOrigin = "anonymous";
  if (ch.video_url) vid.src = ch.video_url;
  vbox.appendChild(vid);
  const msg = document.createElement("div");
  msg.className = "tile-msg";
  const msgTxt = document.createElement("span");
  msgTxt.textContent = ch.video_url ? "Video gagal dimuat." : "URL video belum tersedia.";
  msg.appendChild(msgTxt);
  const lower = String(ch.video_url || "").toLowerCase();
  if (lower.startsWith("http://") || lower.startsWith("https://")) {{
    const a = document.createElement("a");
    a.href = ch.video_url; a.target = "_blank"; a.rel = "noopener noreferrer";
    a.textContent = "Buka langsung";
    msg.appendChild(a);
  }}
  if (!ch.video_url) msg.style.display = "flex";
  vid.addEventListener("error", () => {{ msg.style.display = "flex"; }});
  vid.addEventListener("loadeddata", () => {{ msg.style.display = "none"; }});
  tile.appendChild(head); tile.appendChild(vbox); tile.appendChild(msg);
  grid.appendChild(tile);
  tiles.push({{ ch, vid, badge, lastCount: -1 }});
}}

function syncAllTo(targetTime) {{
  const clamped = Math.max(0, Math.min(maxDur, targetTime));
  for (const t of tiles) {{
    if (!t.ch.video_url) continue;
    const d = Number.isFinite(t.vid.duration) ? t.vid.duration : Number(t.ch.duration || maxDur);
    t.vid.currentTime = Math.min(clamped, Math.max(0, d - 0.05));
  }}
  updateCounts(clamped, true);
}}

function updateCounts(tNow, force) {{
  masterClock.textContent = fmtClock(tNow) + " / " + fmtClock(maxDur);
  if (!isDraggingSeek) masterSeek.value = String(tNow);
  for (const t of tiles) {{
    const cnt = upperBound(t.ch.timestamps || [], tNow);
    if (force || cnt !== t.lastCount) {{
      t.lastCount = cnt;
      t.badge.textContent = cnt + " crossing";
    }}
  }}
}}

function setPlaying(nextPlay) {{
  isPlaying = nextPlay;
  btnPlayPause.textContent = isPlaying ? "Jeda Semua" : "Putar Semua";
  for (const t of tiles) {{
    if (!t.ch.video_url) continue;
    if (isPlaying) t.vid.play().catch(() => {{}});
    else t.vid.pause();
  }}
}}

btnPlayPause.addEventListener("click", () => setPlaying(!isPlaying));
btnReset.addEventListener("click", () => {{ setPlaying(false); syncAllTo(0); }});
btnBack.addEventListener("click", () => syncAllTo(parseFloat(masterSeek.value || "0") - 5));
btnFwd.addEventListener("click", () => syncAllTo(parseFloat(masterSeek.value || "0") + 5));
masterSeek.addEventListener("input", () => {{ isDraggingSeek = true; masterClock.textContent = fmtClock(parseFloat(masterSeek.value)) + " / " + fmtClock(maxDur); }});
masterSeek.addEventListener("change", () => {{ isDraggingSeek = false; syncAllTo(parseFloat(masterSeek.value || "0")); }});
masterSpeed.addEventListener("change", () => {{
  const rate = parseFloat(masterSpeed.value || "1");
  for (const t of tiles) t.vid.playbackRate = rate;
}});

if (tiles.length > 0) {{
  const leader = tiles[0].vid;
  // Throttled ~4 Hz leader sync avoids continuous 60 Hz DOM churn.
  leader.addEventListener("timeupdate", () => {{
    const nowMs = performance.now();
    if (nowMs - lastUiMs < 240) return;
    lastUiMs = nowMs;
    const tNow = Number.isFinite(leader.currentTime) ? leader.currentTime : 0;
    updateCounts(tNow, false);
    if (isPlaying) {{
      for (let i = 1; i < tiles.length; i++) {{
        const slave = tiles[i].vid;
        if (!tiles[i].ch.video_url || slave.readyState < 2) continue;
        if (Math.abs(slave.currentTime - tNow) > 0.45 && tNow < (slave.duration || maxDur)) {{
          slave.currentTime = tNow;
        }}
      }}
    }}
  }});
}}

updateCounts(0, true);
</script>
</body>
</html>
"""


def render_landing_page(
    one_shot: OneShotSnapshot | None,
    bundle: DashboardBundle,
    *,
    video_base_url: str | None = None,
    get_local_video_server: Callable[[], LocalVideoServer],
    build_remote_video_url: Callable[[str, object], str | None],
    carto_api_key: str = "",
    dark_mode: bool = False,
    on_open_video: Callable[[str], None],
    on_open_compare: Callable[[str], None],
) -> None:
    """Render /0.1 Peta & Ringkasan sebagai landing page utama yang ringkas."""
    st.markdown(
        '<div class="pl-eyebrow"><span class="pl-dot"></span>/0.1 · ARSIP REKAMAN CCTV ATCS KAB. BOGOR (BUKAN LIVE STREAMING)</div>'
        '<div class="pl-page-title">Peta Titik Pantau &amp; Ringkasan Sistem</div>'
        '<div class="pl-page-sub">Analisis rekaman historis malam hari tanggal <strong>2 Oktober 2026 (18:57–19:44 WIB)</strong> dari 5 kamera CCTV ATCS Kabupaten Bogor (bukan pemantauan live streaming).</div>'
        '<div class="pl-intro-grid">'
        '<div class="pl-intro-cell"><div class="pl-intro-kicker">01 · Sumber Rekaman (Offline)</div><div class="pl-intro-body">5 klip direkam <strong>berurutan</strong> (bukan simultan &amp; bukan <em>live streaming</em>) pada 2 Okt 2026, total ~45 menit (4 kamera × 600 dtk, Pemda 2: 313,6 dtk).</div></div>'
        '<div class="pl-intro-cell"><div class="pl-intro-kicker">02 · Cara Kerja Singkat</div><div class="pl-intro-body">Setiap kamera diuji dengan beberapa model deteksi (<em>One-Shot</em>, <em>Teacher v3</em>, dan versi ringan hasil <em>Knowledge Distillation</em>) agar hasil bisa dibandingkan secara transparan.</div></div>'
        '<div class="pl-intro-cell"><div class="pl-intro-kicker">03 · Mulai dari Sini</div><div class="pl-intro-body">Klik titik pada peta untuk menonton video asli (<em>raw</em>), atau buka menu <strong>Multi-Channel Compare</strong> di sidebar untuk menyandingkan hingga 4 video dan angka sekaligus.</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    hybrid_map50 = NOT_AVAILABLE_LABEL
    if bundle.kd_ablation_5model is not None and not bundle.kd_ablation_5model.empty:
        row = bundle.kd_ablation_5model[bundle.kd_ablation_5model["model"] == "Hybrid Feature+Response KD"]
        if not row.empty:
            val = _safe_float_or_none(row.iloc[0].get("mAP50"))
            if val is not None:
                hybrid_map50 = f"{val:.4f}"

    os_total = _safe_int(one_shot.summary.get("line_crossings_counted")) if one_shot else None
    t_snap = bundle.models.get("teacher_v3")
    t_test = _safe_int(t_snap.summary.get("line_crossings_counted")) if (t_snap and t_snap.summary) else None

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

    if "selected_map_camera" not in st.session_state or st.session_state.selected_map_camera not in CAMERA_IDS:
        st.session_state.selected_map_camera = "bogor-kab-bappenda2"

    map_col, side_col = st.columns([1.85, 1.0], gap="medium")
    markers = _camera_summary_for_map(
        one_shot,
        bundle,
        video_base_url,
        get_local_video_server=get_local_video_server,
        build_remote_video_url=build_remote_video_url,
    )
    with side_col:
        selected_cam = st.selectbox(
            "Inspeksi Titik CCTV",
            options=list(CAMERA_IDS),
            index=CAMERA_IDS.index(st.session_state.selected_map_camera),
            format_func=format_camera_label,
        )
        st.session_state.selected_map_camera = selected_cam
        cam_meta = next(c for c in markers if c["camera_id"] == selected_cam)
        st.markdown(
            f"**{cam_meta['full_name']}**  \n"
            f"Split: `{cam_meta['split'].upper()}` · Resolusi: `{cam_meta['resolution']}` · Durasi: `{cam_meta['duration_s']:.0f} dtk`  \n"
            f"Direkam: `{cam_meta['recorded_window']}` (2 Okt 2026)  \n"
            f"GPS: `{cam_meta['lat']:.6f}, {cam_meta['lon']:.6f}`"
        )
        if cam_meta["shared_anchor"]:
            st.caption("Catatan: koordinat metadata Bappenda 1, 2, dan 3 identik (berimpit).")

        rows: list[dict[str, str]] = []
        for m_key in UNIFIED_MODEL_ORDER:
            if m_key == "one_shot":
                os_r = _get_one_shot_camera_row(one_shot, selected_cam)
                cnt = _safe_int(os_r.get("crossings_counted")) if os_r is not None else None
                rows.append({"Model": UNIFIED_MODEL_SHORT[m_key], "Crossing": format_count(cnt), "FPS": "n/a"})
            else:
                st_m = _get_rk_camera_stats(bundle, m_key, selected_cam)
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
        if _LANDING_MAP_COMPONENT is not None:
            map_result = _LANDING_MAP_COMPONENT(
                data={
                    "markers": markers,
                    "selected": st.session_state.selected_map_camera,
                    "cartoKey": carto_api_key.strip(),
                    "darkMode": bool(dark_mode),
                },
                key="atcs_landing_map_v2",
                width="stretch",
                height="content",
                on_open_video_change=lambda: None,
            )
            clicked_cam = map_result.get("open_video") if map_result is not None else None
            if isinstance(clicked_cam, str) and clicked_cam in CAMERA_IDS:
                on_open_video(clicked_cam)
        else:
            map_html = build_landing_map_html(
                markers,
                st.session_state.selected_map_camera,
                carto_api_key=carto_api_key,
                dark_mode=dark_mode,
            )
            if hasattr(st, "iframe"):
                st.iframe(map_html, height=540)
            else:
                components.html(map_html, height=540, scrolling=False)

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
    st.caption("Jeda awal antara Bappenda 1 (18:57:59) hingga Pemda 2 (19:39:06) sekitar ~41 menit; angka lintas kamera mencerminkan sesi berurutan tersebut, bukan kondisi simultan real-time.")


def render_multichannel_compare(
    one_shot: OneShotSnapshot | None,
    bundle: DashboardBundle,
    video_base_url: str | None,
    *,
    get_local_video_server: Callable[[], LocalVideoServer],
    build_remote_video_url: Callable[[str, object], str | None],
    resolve_local_os_path: Callable[[object], Path | None],
    resolve_local_rk_video: Callable[[pd.Series, str, str], Path | None],
    dark_mode: bool = False,
) -> None:
    """Render /0.2 Multi-Channel Compare: 2-4 channel bebas (Model x Kamera) + video wall sinkron."""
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

    # Quick presets eliminate tedious dropdown setup for common questions.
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

    # Build comparison rows & chart data
    has_one_shot = any(m == "one_shot" for m, _ in selected_pairs)
    table_rows: list[dict[str, str]] = []
    chart_rows: list[dict[str, Any]] = []
    for idx, (m_key, c_id) in enumerate(selected_pairs):
        cam_short = format_camera_label(c_id).split(" — ")[0]
        split_name = DEFAULT_SPLIT_BY_CAMERA.get(c_id, "unknown").upper()
        if m_key == "one_shot":
            os_row = _get_one_shot_camera_row(one_shot, c_id)
            cross = _safe_int(os_row.get("crossings_counted")) if os_row is not None else None
            tracks = None
            fps_val = None
            dur_val = next((c["duration_s"] for c in CAMERA_LOCATIONS if c["camera_id"] == c_id), 600.0)
        else:
            st_m = _get_rk_camera_stats(bundle, m_key, c_id)
            cross = st_m["crossings"]
            tracks = st_m["tracks"]
            fps_val = st_m["fps"]
            dur_val = st_m["duration_s"] or next((c["duration_s"] for c in CAMERA_LOCATIONS if c["camera_id"] == c_id), 600.0)

        ch_label = f"{UNIFIED_MODEL_SHORT[m_key]} · {cam_short}"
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
                    "Channel": ch_label,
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
            v_url, dur, ts_list = _get_one_shot_video_info(
                one_shot,
                c_id,
                video_base_url,
                get_local_video_server=get_local_video_server,
                build_remote_video_url=build_remote_video_url,
                resolve_local_path=resolve_local_os_path,
            )
        else:
            v_url, dur, ts_list = _get_rk_video_info(
                bundle,
                m_key,
                c_id,
                video_base_url,
                get_local_video_server=get_local_video_server,
                build_remote_video_url=build_remote_video_url,
                resolve_local_rk_video=resolve_local_rk_video,
            )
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
    wall_html = build_multichannel_video_wall_html(wall_channels, dark_mode=dark_mode)
    if hasattr(st, "iframe"):
        st.iframe(wall_html, height=wall_height)
    else:
        components.html(wall_html, height=wall_height, scrolling=False)
