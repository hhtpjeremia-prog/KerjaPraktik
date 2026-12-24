"""Builder HTML pemutar video sinkron dari template murni assets/player.html."""

from __future__ import annotations

import html
import json
from typing import Any

from config import ASSETS_DIR
from services.formatters import finite_float_or_none

_PLAYER_TEMPLATE = (ASSETS_DIR / "player.html").read_text(encoding="utf-8")


def build_player_html(
    *,
    video_url_primary: str,
    video_url_alt: str = "",
    title_text: str,
    camera_label: str,
    video_stem: str,
    fps: float,
    duration_seconds: float,
    events: list[dict[str, Any]],
    metric_cards: tuple[tuple[str, str, str], ...],
    legend_items_html: str,
    id_prefix: str = "T",
    show_direction: bool = True,
    show_mask_toggle: bool = False,
    show_fps_monitor: bool = False,
    inference_fps: float | None = None,
    ms_per_frame: float | None = None,
    video_fps: float | None = None,
    empty_waiting_text: str = "Menunggu kendaraan melewati garis hitung...",
    progress_caption: str = "Penghitung bertambah sinkron saat kendaraan melewati garis hitung virtual.",
    initial_seek_seconds: float | None = None,
    pause_on_seek: bool = False,
    not_available_label: str = "n/a",
    stride_badge_text: str = "",
    dark_mode: bool = False,
) -> str:
    """Bangun HTML pemutar video sinkron dengan timeline event dan modal bukti crop."""
    safe_fps = finite_float_or_none(fps) or 25.0
    if safe_fps <= 0.0:
        safe_fps = 25.0
    safe_duration = finite_float_or_none(duration_seconds) or 0.0
    display_video_fps = finite_float_or_none(video_fps) or safe_fps
    inf_fps_val = finite_float_or_none(inference_fps)
    ms_val = finite_float_or_none(ms_per_frame)
    if ms_val is None and inf_fps_val is not None and inf_fps_val > 0.0:
        ms_val = 1000.0 / inf_fps_val
    target_realtime_fps = 25.0

    has_pair = bool(show_mask_toggle and video_url_primary and video_url_alt)
    toggle_markup = (
        '<div class="seg-toggle" role="group" aria-label="Tampilan segmentasi">'
        '<button type="button" id="btnMaskOn" class="seg-btn active">Mask tampil</button>'
        '<button type="button" id="btnMaskOff" class="seg-btn">Mask disembunyikan</button>'
        "</div>"
        if has_pair
        else ""
    )

    badge_parts: list[str] = []
    if show_fps_monitor:
        inf_text = f"{inf_fps_val:.1f}" if inf_fps_val is not None else not_available_label
        ms_text = f"{ms_val:.1f}" if ms_val is not None else not_available_label
        badge_parts.append(
            f'<span class="meta-badge accent">Inferensi: {html.escape(inf_text)} FPS ({html.escape(ms_text)} ms/frame)</span>'
        )
        badge_parts.append(
            f'<span class="meta-badge">Video: {display_video_fps:.1f} fps (offline)</span>'
        )
    if stride_badge_text:
        badge_parts.append(f'<span class="meta-badge">{html.escape(stride_badge_text)}</span>')
    badge_row_html = f'<div class="badge-row">{"".join(badge_parts)}</div>' if badge_parts else ""

    fps_monitor_html = ""
    if show_fps_monitor:
        if inf_fps_val is not None and inf_fps_val > 0.0:
            rt_ratio_text = f"{inf_fps_val:.1f} FPS ({inf_fps_val / target_realtime_fps:.2f}× real-time)"
            rt_status_text = (
                "Real-time OK (≥ 25 FPS)" if inf_fps_val >= target_realtime_fps else "Offline only (< 25 FPS)"
            )
            rt_status_cls = "ok" if inf_fps_val >= target_realtime_fps else "warn"
        else:
            rt_ratio_text = f"{not_available_label} (target 25.0 FPS)"
            rt_status_text = "FPS tidak tersedia"
            rt_status_cls = "warn"
        fps_monitor_html = (
            '<div class="fps-monitor" id="fpsMonitor">'
            '<div class="fps-head">'
            '<span class="fps-title">Monitor FPS · Target 25 FPS</span>'
            f'<span class="fps-status {rt_status_cls}" id="fpsMonitorStatus">{html.escape(rt_status_text)}</span>'
            "</div>"
            '<div class="fps-grid">'
            f'<div><span class="fps-label">Inferensi vs Real-Time</span><div class="fps-val" id="fpsRatioVal">{html.escape(rt_ratio_text)}</div></div>'
            '<div><span class="fps-label">Frame Diproses</span><div class="fps-val" id="fpsFrameVal">0 frame</div></div>'
            '<div><span class="fps-label">Waktu Inferensi vs Video</span><div class="fps-val" id="fpsElapsedVal">0.00 dtk vs 0.00 dtk</div></div>'
            "</div>"
            f'<div class="fps-track"><div class="fps-fill {rt_status_cls}" id="fpsBarFill"></div></div>'
            '<div class="fps-note" id="fpsMonitorNote">Putar video untuk memantau estimasi kecepatan inferensi per frame.</div>'
            "</div>"
        )

    cards_html = "".join(
        f'<div class="metric-item" id="metricCard{idx}" data-slot="{html.escape(slot_key)}">'
        f'<div class="metric-label">{html.escape(label)}</div>'
        f'<div class="metric-value" id="metricVal{idx}">0</div>'
        f'<div class="metric-sub">{html.escape(sub_text)}</div>'
        "</div>"
        for idx, (slot_key, label, sub_text) in enumerate(metric_cards[:3])
    )

    payload = {
        "urlPrimary": video_url_primary or "",
        "urlAlt": video_url_alt or "",
        "hasMaskToggle": has_pair,
        "cameraLabel": camera_label,
        "videoStem": video_stem,
        "fps": safe_fps,
        "duration": safe_duration,
        "initialSeekSeconds": finite_float_or_none(initial_seek_seconds),
        "pauseOnSeek": bool(pause_on_seek),
        "idPrefix": id_prefix,
        "showDirection": bool(show_direction),
        "showFpsMonitor": bool(show_fps_monitor),
        "inferenceFpsNum": inf_fps_val,
        "targetRealtimeFps": target_realtime_fps,
        "emptyWaitingText": empty_waiting_text,
        "metricSlots": [slot_key for slot_key, _, _ in metric_cards[:3]],
        "totalCols": 7 if show_direction else 6,
        "events": events,
    }
    payload_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    palette = (
        {
            "__P_BG__": "#1E2124",
            "__P_SURFACE__": "#262A2F",
            "__P_HOVER__": "#2F353C",
            "__P_BORDER__": "#3A4048",
            "__P_BORDER_STRONG__": "#6B7280",
            "__P_TEXT__": "#F3F4F6",
            "__P_MUTED__": "#B3B8BE",
            "__P_ACCENT__": "#3D8B68",
            "__P_ACCENT_HOVER__": "#2B6D50",
            "__P_ACCENT_SOFT__": "#1E3028",
            "__P_DANGER__": "#F97066",
            "__P_DANGER_SOFT__": "#361D1C",
            "__P_WARN__": "#F0C674",
            "__P_WARN_SOFT__": "#332B19",
        }
        if dark_mode
        else {
            "__P_BG__": "#FFFFFF",
            "__P_SURFACE__": "#F7F7F7",
            "__P_HOVER__": "#ECEEF0",
            "__P_BORDER__": "#D8DCE0",
            "__P_BORDER_STRONG__": "#767676",
            "__P_TEXT__": "#1E2124",
            "__P_MUTED__": "#595F66",
            "__P_ACCENT__": "#2B5945",
            "__P_ACCENT_HOVER__": "#1F4333",
            "__P_ACCENT_SOFT__": "#EEF4F1",
            "__P_DANGER__": "#B42318",
            "__P_DANGER_SOFT__": "#FEF3F2",
            "__P_WARN__": "#7A5B00",
            "__P_WARN_SOFT__": "#FCF6E3",
        }
    )
    replacements = {
        **palette,
        "__SAFE_TITLE__": html.escape(title_text),
        "__SAFE_CAM__": html.escape(camera_label),
        "__SAFE_EMPTY_WAIT__": html.escape(empty_waiting_text),
        "__SAFE_PROGRESS__": html.escape(progress_caption),
        "__EVENT_COUNT__": str(len(events)),
        "__DURATION_LABEL__": f"{safe_duration:.1f}",
        "__TOGGLE_MARKUP__": toggle_markup,
        "__BADGE_ROW_HTML__": badge_row_html,
        "__FPS_MONITOR_HTML__": fps_monitor_html,
        "__CARDS_HTML__": cards_html,
        "__LEGEND_ITEMS_HTML__": legend_items_html,
        "__DIR_HEADER__": "<th>Arah</th>" if show_direction else "",
        "__PAYLOAD_JSON__": payload_json,
    }
    rendered = _PLAYER_TEMPLATE
    for key, val in replacements.items():
        rendered = rendered.replace(key, val)
    return rendered
