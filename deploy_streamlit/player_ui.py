"""Komponen pemutar overlay terpadu, token gaya, dan encoder crop untuk dashboard Streamlit."""

from __future__ import annotations

import base64
import html
import json
import math
from pathlib import Path
from typing import Any

MAX_CROP_FILE_BYTES = 128 * 1024
MAX_TOTAL_CROP_BYTES = 4 * 1024 * 1024

def render_themed_table(df: Any, *, dark_mode: bool = False) -> str:
    """Bangun tabel HTML Palantir tajam tanpa clipping kanvas dan cocok di Light/Night Mode."""
    import html as _html
    import pandas as _pd

    if df is None or (hasattr(df, "empty") and df.empty):
        return ""
    if not isinstance(df, _pd.DataFrame):
        df = _pd.DataFrame(df)

    if dark_mode:
        bg, head_bg, ink, muted, border, row_hover = "#1E2124", "#262A2F", "#F3F4F6", "#B3B8BE", "#3A4048", "#262B31"
    else:
        bg, head_bg, ink, muted, border, row_hover = "#FFFFFF", "#F7F7F7", "#1E2124", "#595F66", "#D8DCE0", "#F3F4F6"

    def _is_numeric_str(val: str) -> bool:
        clean = val.strip().replace(",", "").replace(".", "").replace("%", "").replace("+", "").replace("-", "").replace("×", "").replace("dtk", "").strip()
        return bool(clean) and clean.isdigit()

    ths = []
    aligns: list[bool] = []
    for col in df.columns:
        sample_vals = [str(v) for v in df[col].head(8).tolist() if str(v).strip() not in ("", "n/a", "—", "None", "nan")]
        is_num = bool(sample_vals) and all(_is_numeric_str(v) for v in sample_vals)
        aligns.append(is_num)
        align_css = "text-align:right;" if is_num else "text-align:left;"
        ths.append(
            f'<th style="padding:7px 9px;font-size:10.5px;font-weight:600;letter-spacing:0.03em;'
            f'text-transform:uppercase;color:{muted};background:{head_bg};border-bottom:1px solid {border};'
            f'white-space:nowrap;{align_css}">{_html.escape(str(col))}</th>'
        )

    trs = []
    for _, row in df.iterrows():
        tds = []
        for idx, col in enumerate(df.columns):
            raw = row[col]
            txt = "" if raw is None or (isinstance(raw, float) and raw != raw) else str(raw)
            align_css = "text-align:right;" if aligns[idx] else "text-align:left;"
            tds.append(
                f'<td style="padding:6px 9px;font-size:12px;color:{ink};border-bottom:1px solid {border};'
                f'font-variant-numeric:tabular-nums;{align_css}">{_html.escape(txt)}</td>'
            )
        trs.append(f'<tr class="pl-tbl-row">{"".join(tds)}</tr>')

    return (
        f'<div style="width:100%;overflow-x:auto;border:1px solid {border};background:{bg};margin:2px 0 8px 0;">'
        f'<style>.pl-tbl-row:hover td{{background:{row_hover};}}</style>'
        f'<table style="width:100%;border-collapse:collapse;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;">'
        f'<thead><tr>{"".join(ths)}</tr></thead>'
        f'<tbody>{"".join(trs)}</tbody>'
        f'</table></div>'
    )


def get_streamlit_style_block(dark_mode: bool = False) -> str:
    """Bangun CSS tema Palantir Stark White (Light) atau Tactical Dark (Night Mode)."""
    if dark_mode:
        bg = "#141618"
        surface = "#1E2124"
        elevated = "#262A2F"
        ink = "#F3F4F6"
        muted = "#B3B8BE"
        border = "#3A4048"
        accent = "#3D8B68"
        accent_dark = "#2B5945"
        btn_pri_bg = "#2B5945"
        btn_pri_fg = "#FFFFFF"
        tab_active = "#FFFFFF"
        code_bg = "#262A2F"
        code_fg = "#E5E7EB"
    else:
        bg = "#FFFFFF"
        surface = "#F7F7F7"
        elevated = "#FFFFFF"
        ink = "#1E2124"
        muted = "#595F66"
        border = "#D8DCE0"
        accent = "#2B5945"
        accent_dark = "#1F4333"
        btn_pri_bg = "#1E2124"
        btn_pri_fg = "#FFFFFF"
        tab_active = "#1E2124"
        code_bg = "#F1F3F5"
        code_fg = "#1E2124"

    return f"""
<style>
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"],
[data-testid="stToolbar"], [data-testid="stDecoration"] {{
  background-color: {bg} !important;
  color: {ink};
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
}}
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] span,
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label {{
  color: {ink};
}}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p,
[data-testid="stCaptionContainer"] span {{
  color: {muted} !important;
}}
code {{
  background-color: {code_bg} !important;
  color: {code_fg} !important;
  border: 1px solid {border} !important;
  border-radius: 2px !important;
  padding: 1px 5px !important;
  font-size: 0.85em !important;
  white-space: nowrap !important;
}}
h1, h2, h3, h4 {{
  letter-spacing: -0.02em;
  font-weight: 500;
  color: {ink} !important;
}}
section[data-testid="stSidebar"] {{
  background-color: {surface} !important;
  border-right: 1px solid {border};
}}
section[data-testid="stSidebar"] [role="radiogroup"] label {{
  padding: 7px 10px;
  border-radius: 0px;
  border-left: 2px solid transparent;
  margin-bottom: 2px;
  font-size: 0.88rem;
  font-variant-numeric: tabular-nums;
  color: {ink};
}}
section[data-testid="stSidebar"] [role="radiogroup"] label p {{
  color: {ink} !important;
}}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
  background-color: {elevated};
  border-left: 2px solid {accent};
  font-weight: 600;
}}
/* Metric cards & clean delta caption (no stray white pill or fake arrow) */
[data-testid="stMetric"] {{
  border-radius: 0px !important;
  border-color: {border} !important;
  background-color: {surface} !important;
  box-shadow: none !important;
}}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] div {{
  font-variant-numeric: tabular-nums;
  font-weight: 400;
  color: {ink} !important;
}}
[data-testid="stMetricLabel"] p {{
  font-size: 0.74rem;
  letter-spacing: 0.03em;
  text-transform: uppercase;
  color: {muted} !important;
}}
[data-testid="stMetricDelta"], [data-testid="stMetricDelta"] > div, [data-testid="stMetricDelta"] span {{
  background-color: transparent !important;
  color: {muted} !important;
  padding-left: 0px !important;
  padding-right: 0px !important;
  border: none !important;
  font-size: 0.78rem !important;
}}
[data-testid="stMetricDelta"] svg {{
  display: none !important;
}}
/* Containers & expanders */
[data-testid="stExpander"], [data-testid="stVerticalBlockBorderWrapper"] {{
  border-radius: 0px !important;
  border-color: {border} !important;
  background-color: {surface};
  box-shadow: none !important;
}}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary p {{
  background-color: {surface} !important;
  color: {ink} !important;
}}
[data-testid="stExpander"] svg {{
  fill: {ink} !important;
  color: {ink} !important;
}}
/* Selectbox, Multiselect, NumberInput & Popover (Streamlit 1.67 Emotion/React-Aria + BaseWeb) */
[data-testid="stSelectbox"] > div,
[data-testid="stMultiSelect"] > div,
[data-testid="stNumberInput"] > div {{
  background-color: transparent !important;
}}
[data-testid="stSelectbox"] > div > div,
[data-testid="stSelectbox"] [data-focus-within],
[data-testid="stSelectbox"] [role="combobox"],
[data-testid="stSelectbox"] [data-baseweb="select"],
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMultiSelect"] > div > div,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div,
[data-testid="stNumberInput"] > div > div {{
  background-color: {elevated} !important;
  border-color: {border} !important;
  border-radius: 0px !important;
  color: {ink} !important;
  box-shadow: none !important;
}}
[data-testid="stSelectbox"] input,
[data-testid="stMultiSelect"] input,
[data-testid="stNumberInput"] input {{
  background-color: transparent !important;
  color: {ink} !important;
  -webkit-text-fill-color: {ink} !important;
  caret-color: {ink} !important;
}}
[data-testid="stSelectbox"] span,
[data-testid="stSelectbox"] div,
[data-testid="stSelectbox"] button,
[data-testid="stMultiSelect"] span {{
  color: {ink} !important;
  -webkit-text-fill-color: {ink} !important;
}}
[data-testid="stSelectbox"] button,
[data-testid="stSelectbox"] input + div {{
  background-color: transparent !important;
}}
[data-testid="stSelectbox"] svg,
[data-testid="stMultiSelect"] svg,
[data-testid="stNumberInput"] svg {{
  fill: {ink} !important;
  color: {ink} !important;
}}
[data-testid="stSelectbox"] [data-item-hl],
[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-baseweb="popover"] ul,
[role="listbox"],
[role="listbox"] > div,
[role="listbox"] li,
[role="option"],
[data-testid="stSelectboxVirtualDropdown"] {{
  background-color: {elevated} !important;
  color: {ink} !important;
  border-color: {border} !important;
  border-radius: 0px !important;
}}
[role="option"] *, [data-item-hl] * {{
  color: {ink} !important;
  -webkit-text-fill-color: {ink} !important;
}}
[role="option"]:hover,
[role="option"][aria-selected="true"],
[role="option"][data-focused="true"],
[role="option"][data-hovered="true"] {{
  background-color: {surface} !important;
  color: {ink} !important;
}}
/* Buttons & Link buttons (strict descendant text contrast) */
button[kind="secondary"], button[data-testid="stBaseButton-secondary"],
a[kind="secondary"], a[data-testid="stBaseLinkButton-secondary"] {{
  background-color: {elevated} !important;
  border: 1px solid {border} !important;
  border-radius: 0px !important;
  color: {ink} !important;
  box-shadow: none !important;
}}
button[kind="secondary"] p, button[data-testid="stBaseButton-secondary"] p,
button[kind="secondary"] span, button[data-testid="stBaseButton-secondary"] span,
a[kind="secondary"] p, a[data-testid="stBaseLinkButton-secondary"] p,
a[kind="secondary"] span, a[data-testid="stBaseLinkButton-secondary"] span {{
  color: {ink} !important;
}}
button[kind="secondary"]:hover, button[data-testid="stBaseButton-secondary"]:hover,
a[kind="secondary"]:hover, a[data-testid="stBaseLinkButton-secondary"]:hover {{
  border-color: {accent} !important;
  background-color: {surface} !important;
}}
button[kind="primary"], button[data-testid="stBaseButton-primary"] {{
  background-color: {btn_pri_bg} !important;
  border: 1px solid {btn_pri_bg} !important;
  border-radius: 0px !important;
  color: {btn_pri_fg} !important;
  box-shadow: none !important;
}}
button[kind="primary"] p, button[data-testid="stBaseButton-primary"] p,
button[kind="primary"] span, button[data-testid="stBaseButton-primary"] span,
button[kind="primary"] div, button[data-testid="stBaseButton-primary"] div {{
  color: {btn_pri_fg} !important;
}}
button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {{
  background-color: {accent} !important;
  border-color: {accent} !important;
  color: #FFFFFF !important;
}}
button[kind="primary"]:hover p, button[data-testid="stBaseButton-primary"]:hover p {{
  color: #FFFFFF !important;
}}
/* Tabs & alerts */
button[data-baseweb="tab"] {{
  border-radius: 0px !important;
  font-weight: 500;
  color: {muted} !important;
}}
button[data-baseweb="tab"] p {{
  color: inherit !important;
}}
button[data-baseweb="tab"][aria-selected="true"] {{
  color: {tab_active} !important;
}}
[data-testid="stAlert"],
[data-testid="stAlertContainer"],
[data-testid="stAlert"] > div,
[data-testid="stAlert"] [role="alert"] {{
  border-radius: 0px !important;
  background-color: {surface} !important;
  color: {ink} !important;
}}
[data-testid="stAlert"] {{
  border: 1px solid {border} !important;
}}
[data-testid="stAlert"] p,
[data-testid="stAlert"] code,
[data-testid="stAlert"] strong {{
  color: {ink} !important;
}}
[data-testid="stRadio"] p, [data-testid="stToggle"] p {{
  color: {ink} !important;
}}
hr {{
  border-color: {border} !important;
}}
.pl-eyebrow {{
  display: inline-flex;
  align-items: center;
  gap: 7px;
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: {muted};
  margin-bottom: 4px;
  font-variant-numeric: tabular-nums;
}}
.pl-dot {{
  width: 7px;
  height: 7px;
  border-radius: 9999px;
  background-color: {accent};
  display: inline-block;
}}
.pl-page-title {{
  font-size: 1.75rem;
  font-weight: 400;
  letter-spacing: -0.025em;
  color: {ink};
  line-height: 1.15;
  margin: 0 0 4px 0;
}}
.pl-page-sub {{
  font-size: 0.9rem;
  color: {muted};
  margin: 0 0 12px 0;
}}
.pl-intro-grid {{
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  border: 1px solid {border};
  background-color: {surface};
  margin: 4px 0 14px 0;
}}
@media (max-width: 820px) {{
  .pl-intro-grid {{
    grid-template-columns: 1fr;
  }}
}}
.pl-intro-cell {{
  padding: 10px 14px;
  border-right: 1px solid {border};
}}
.pl-intro-cell:last-child {{
  border-right: none;
}}
.pl-intro-kicker {{
  font-size: 10.5px;
  font-weight: 600;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: {accent};
  margin-bottom: 3px;
}}
.pl-intro-body {{
  font-size: 12.5px;
  line-height: 1.45;
  color: {ink};
}}
/* Keep active/inactive step buttons crisp */
.st-key-ds_step_btn_0 button, .st-key-ds_step_btn_1 button, .st-key-ds_step_btn_2 button,
.st-key-ds_step_btn_3 button, .st-key-ds_step_btn_4 button, .st-key-ds_step_btn_5 button,
.st-key-ds_step_btn_6 button, .st-key-ds_step_btn_7 button {{
  min-height: 2.15rem !important;
  padding: 0.2rem 0.35rem !important;
  font-size: 0.74rem !important;
}}
.pl-sidebar-brand {{
  font-size: 15px;
  font-weight: 600;
  color: {ink};
  margin-bottom: 10px;
}}
</style>
"""


STREAMLIT_STYLE_BLOCK = get_streamlit_style_block(False)


def _finite_float_or_none(value: object) -> float | None:
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def encode_crop_data_uri(
    path: Path | None,
    *,
    max_file_bytes: int = MAX_CROP_FILE_BYTES,
) -> tuple[str, int]:
    """Encode file gambar crop lokal menjadi data URI base64 jika ukurannya dalam batas."""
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


def build_unified_player_html(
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
    """Bangun HTML pemutar video sinkron satu kontainer untuk kedua metode."""
    safe_fps = _finite_float_or_none(fps) or 25.0
    if safe_fps <= 0.0:
        safe_fps = 25.0
    safe_duration = _finite_float_or_none(duration_seconds) or 0.0
    display_video_fps = _finite_float_or_none(video_fps) or safe_fps
    inf_fps_val = _finite_float_or_none(inference_fps)
    ms_val = _finite_float_or_none(ms_per_frame)
    if ms_val is None and inf_fps_val is not None and inf_fps_val > 0.0:
        ms_val = 1000.0 / inf_fps_val
    target_realtime_fps = 25.0

    safe_title = html.escape(title_text)
    safe_cam = html.escape(camera_label)
    safe_stem = html.escape(video_stem)
    safe_empty_wait = html.escape(empty_waiting_text)
    safe_progress = html.escape(progress_caption)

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
        fps_monitor_html = f"""
        <div class="fps-monitor" id="fpsMonitor">
          <div class="fps-head">
            <span class="fps-title">Monitor FPS · Target 25 FPS</span>
            <span class="fps-status {rt_status_cls}" id="fpsMonitorStatus">{html.escape(rt_status_text)}</span>
          </div>
          <div class="fps-grid">
            <div><span class="fps-label">Inferensi vs Real-Time</span><div class="fps-val" id="fpsRatioVal">{html.escape(rt_ratio_text)}</div></div>
            <div><span class="fps-label">Frame Diproses</span><div class="fps-val" id="fpsFrameVal">0 frame</div></div>
            <div><span class="fps-label">Waktu Inferensi vs Video</span><div class="fps-val" id="fpsElapsedVal">0.00 dtk vs 0.00 dtk</div></div>
          </div>
          <div class="fps-track"><div class="fps-fill {rt_status_cls}" id="fpsBarFill"></div></div>
          <div class="fps-note" id="fpsMonitorNote">Putar video untuk memantau estimasi kecepatan inferensi per frame.</div>
        </div>
        """

    cards_html_parts: list[str] = []
    for idx, (slot_key, label, sub_text) in enumerate(metric_cards[:3]):
        cards_html_parts.append(
            f'<div class="metric-item" id="metricCard{idx}" data-slot="{html.escape(slot_key)}">'
            f'<div class="metric-label">{html.escape(label)}</div>'
            f'<div class="metric-value" id="metricVal{idx}">0</div>'
            f'<div class="metric-sub">{html.escape(sub_text)}</div>'
            "</div>"
        )
    cards_html = "".join(cards_html_parts)

    dir_header = "<th>Arah</th>" if show_direction else ""
    total_cols = 7 if show_direction else 6

    payload = {
        "urlPrimary": video_url_primary or "",
        "urlAlt": video_url_alt or "",
        "hasMaskToggle": has_pair,
        "cameraLabel": camera_label,
        "videoStem": video_stem,
        "fps": safe_fps,
        "duration": safe_duration,
        "initialSeekSeconds": _finite_float_or_none(initial_seek_seconds),
        "pauseOnSeek": bool(pause_on_seek),
        "idPrefix": id_prefix,
        "showDirection": bool(show_direction),
        "showFpsMonitor": bool(show_fps_monitor),
        "inferenceFpsNum": inf_fps_val,
        "targetRealtimeFps": target_realtime_fps,
        "emptyWaitingText": empty_waiting_text,
        "metricSlots": [slot_key for slot_key, _, _ in metric_cards[:3]],
        "totalCols": total_cols,
        "events": events,
    }
    payload_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    if dark_mode:
        p_bg, p_surface, p_hover = "#1E2124", "#262A2F", "#2F353C"
        p_border, p_border_strong = "#3A4048", "#6B7280"
        p_text, p_muted = "#F3F4F6", "#B3B8BE"
        p_accent, p_accent_hover, p_accent_soft = "#3D8B68", "#2B6D50", "#1E3028"
        p_danger, p_danger_soft = "#F97066", "#361D1C"
        p_warn, p_warn_soft = "#F0C674", "#332B19"
    else:
        p_bg, p_surface, p_hover = "#FFFFFF", "#F7F7F7", "#ECEEF0"
        p_border, p_border_strong = "#D8DCE0", "#767676"
        p_text, p_muted = "#1E2124", "#595F66"
        p_accent, p_accent_hover, p_accent_soft = "#2B5945", "#1F4333", "#EEF4F1"
        p_danger, p_danger_soft = "#B42318", "#FEF3F2"
        p_warn, p_warn_soft = "#7A5B00", "#FCF6E3"

    return f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8" />
<style>
  :root {{
    --bg: {p_bg};
    --surface: {p_surface};
    --surface-hover: {p_hover};
    --border: {p_border};
    --border-strong: {p_border_strong};
    --text: {p_text};
    --muted: {p_muted};
    --accent: {p_accent};
    --accent-hover: {p_accent_hover};
    --accent-soft: {p_accent_soft};
    --danger: {p_danger};
    --danger-soft: {p_danger_soft};
    --warn: {p_warn};
    --warn-soft: {p_warn_soft};
    --success: {p_accent};
    --success-soft: {p_accent_soft};
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    background: transparent;
    color: var(--text);
    font-size: 13px;
    line-height: 1.4;
  }}
  .player-shell {{
    display: grid;
    grid-template-columns: minmax(0, 1.92fr) minmax(350px, 1fr);
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 0px;
    overflow: hidden;
  }}
  @media (max-width: 980px) {{
    .player-shell {{
      grid-template-columns: 1fr;
    }}
    .side-col {{
      border-left: none !important;
      border-top: 1px solid var(--border);
    }}
  }}
  .video-col {{
    padding: 12px 14px;
    min-width: 0;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }}
  .side-col {{
    border-left: 1px solid var(--border);
    background: var(--bg);
    min-width: 0;
    display: flex;
    flex-direction: column;
  }}
  .toolbar {{
    display: flex;
    flex-wrap: wrap;
    align-items: flex-start;
    justify-content: space-between;
    gap: 8px;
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
    margin-top: 1px;
  }}
  .badge-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 4px;
  }}
  .meta-badge {{
    font-size: 11px;
    font-weight: 500;
    color: var(--muted);
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 2px;
    padding: 2px 7px;
    font-variant-numeric: tabular-nums;
  }}
  .meta-badge.accent {{
    color: var(--accent);
    background: var(--accent-soft);
    border-color: #B7D0C5;
  }}
  .controls-row {{
    display: inline-flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
  }}
  .seg-toggle {{
    display: inline-flex;
    border: 1px solid var(--border);
    border-radius: 0px;
    overflow: hidden;
    background: var(--surface);
  }}
  .seg-btn {{
    border: none;
    background: transparent;
    color: var(--muted);
    font-size: 11.5px;
    font-weight: 600;
    padding: 5px 9px;
    cursor: pointer;
    transition: background-color 120ms ease, color 120ms ease;
  }}
  .seg-btn.active {{
    background: var(--accent);
    color: #FFFFFF;
  }}
  .speed-select {{
    border: 1px solid var(--border);
    border-radius: 0px;
    background: var(--bg);
    color: var(--text);
    font-size: 12px;
    font-weight: 600;
    padding: 4px 8px;
    font-variant-numeric: tabular-nums;
    cursor: pointer;
  }}
  .video-stage {{
    background: #1E2124;
    border-radius: 0px;
    overflow: hidden;
    line-height: 0;
  }}
  video {{
    width: 100%;
    max-height: 455px;
    display: block;
    background: #1E2124;
  }}
  .video-fallback {{
    border: 1px solid #FECDCA;
    background: var(--danger-soft);
    color: var(--danger);
    border-radius: 0px;
    padding: 8px 10px;
    font-size: 12px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }}
  .video-fallback.stalled {{
    border-color: #F1C21B;
    background: var(--warn-soft);
    color: var(--warn);
  }}
  .video-fallback-actions {{
    display: inline-flex;
    flex-wrap: wrap;
    gap: 6px;
  }}
  .video-fallback-btn {{
    display: inline-block;
    border: 1px solid currentColor;
    background: var(--bg);
    color: inherit;
    border-radius: 0px;
    padding: 3px 9px;
    font-size: 11px;
    font-weight: 600;
    text-decoration: none;
    cursor: pointer;
  }}
  .progress-wrap {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 6px;
    font-size: 11.5px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }}
  .fps-monitor {{
    border-top: 1px solid var(--border);
    padding-top: 8px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }}
  .fps-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }}
  .fps-title {{
    font-size: 11.5px;
    font-weight: 600;
    color: var(--text);
  }}
  .fps-status {{
    font-size: 11px;
    font-weight: 600;
    padding: 1px 7px;
    border-radius: 2px;
    border: 1px solid transparent;
  }}
  .fps-status.ok {{
    color: var(--accent);
    background: var(--accent-soft);
    border-color: #B7D0C5;
  }}
  .fps-status.warn {{
    color: var(--warn);
    background: var(--warn-soft);
    border-color: #F1C21B;
  }}
  .fps-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 8px;
  }}
  .fps-label {{
    font-size: 10.5px;
    color: var(--muted);
  }}
  .fps-val {{
    font-size: 12px;
    font-weight: 600;
    color: var(--text);
    font-variant-numeric: tabular-nums;
  }}
  .fps-track {{
    width: 100%;
    height: 6px;
    background: var(--surface);
    border-radius: 2px;
    overflow: hidden;
  }}
  .fps-fill {{
    height: 100%;
    width: 0%;
    border-radius: 2px;
    transition: width 180ms ease;
  }}
  .fps-fill.ok {{ background: var(--accent); }}
  .fps-fill.warn {{ background: var(--warn); }}
  .fps-note {{
    font-size: 11px;
    color: var(--muted);
  }}
  .legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px 14px;
    padding-top: 6px;
    border-top: 1px solid var(--border);
    font-size: 11.5px;
    color: var(--muted);
  }}
  .legend-item {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }}
  .swatch {{
    width: 10px;
    height: 10px;
    border-radius: 2px;
    display: inline-block;
    flex-shrink: 0;
  }}
  .metrics-row {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    border-bottom: 1px solid var(--border);
    background: var(--surface);
  }}
  .metric-item {{
    padding: 10px 10px 9px;
    border-right: 1px solid var(--border);
    transition: background-color 180ms ease;
  }}
  .metric-item:last-child {{
    border-right: none;
  }}
  .metric-item.pulse {{
    background: var(--accent-soft);
  }}
  .metric-label {{
    font-size: 10.5px;
    font-weight: 600;
    color: var(--muted);
    letter-spacing: 0.01em;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .metric-value {{
    font-size: 20px;
    font-weight: 700;
    color: var(--text);
    font-variant-numeric: tabular-nums;
    line-height: 1.2;
    margin-top: 2px;
  }}
  .metric-sub {{
    font-size: 10.5px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }}
  .status-strip {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 4px 8px;
    padding: 7px 12px;
    border-bottom: 1px solid var(--border);
    font-size: 11.5px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }}
  .live-banner {{
    padding: 7px 12px;
    border-bottom: 1px solid var(--border);
    background: var(--bg);
    color: var(--muted);
    font-size: 11.5px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    min-height: 33px;
    transition: background-color 150ms ease, color 150ms ease;
  }}
  .live-banner.active {{
    background: var(--accent-soft);
    color: var(--accent);
    font-weight: 600;
  }}
  .feed-header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 8px 12px;
    border-bottom: 1px solid var(--border);
  }}
  .feed-title {{
    font-size: 12px;
    font-weight: 600;
    color: var(--text);
  }}
  .feed-tabs {{
    display: inline-flex;
    border: 1px solid var(--border);
    border-radius: 0px;
    overflow: hidden;
    background: var(--surface);
  }}
  .feed-tab {{
    border: none;
    background: transparent;
    color: var(--muted);
    font-size: 11px;
    font-weight: 600;
    padding: 3px 8px;
    cursor: pointer;
  }}
  .feed-tab.active {{
    background: var(--bg);
    color: var(--text);
    box-shadow: inset 0 -2px 0 var(--accent);
  }}
  .feed-wrap {{
    overflow-y: auto;
    overflow-x: auto;
    max-height: 410px;
    flex: 1 1 auto;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 11.5px;
    font-variant-numeric: tabular-nums;
  }}
  thead th {{
    position: sticky;
    top: 0;
    z-index: 2;
    background: var(--surface);
    color: var(--muted);
    font-size: 10px;
    font-weight: 600;
    text-align: left;
    padding: 5px 5px;
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }}
  thead th.num-col, tbody td.num-col {{
    text-align: right;
  }}
  thead th.action-col, tbody td.action-col {{
    text-align: right;
    padding-right: 7px;
  }}
  tbody td {{
    padding: 5px 5px;
    border-bottom: 1px solid var(--border);
    color: var(--text);
    white-space: nowrap;
    vertical-align: middle;
    font-size: 11px;
  }}
  tbody tr.feed-item {{
    cursor: pointer;
    transition: background-color 110ms ease;
  }}
  tbody tr.feed-item:hover {{
    background: var(--surface-hover);
  }}
  tbody tr.feed-item.recent {{
    background: var(--accent-soft);
  }}
  tbody tr.feed-item.selected {{
    background: var(--accent-soft);
  }}
  tbody tr.feed-item.selected td:first-child {{
    box-shadow: inset 3px 0 0 var(--accent);
  }}
  .cls-pill {{
    display: inline-block;
    font-size: 10.5px;
    font-weight: 600;
    padding: 1px 6px;
    border-radius: 2px;
    border: 1px solid transparent;
    line-height: 1.35;
  }}
  .cls-pill.nonstd {{
    color: var(--danger);
    background: var(--danger-soft);
    border-color: #FECDCA;
  }}
  .cls-pill.std {{
    color: var(--success);
    background: var(--success-soft);
    border-color: #B7D0C5;
  }}
  .btn-view-crop {{
    display: inline-flex;
    align-items: center;
    gap: 3px;
    border: 1px solid var(--border-strong);
    background: var(--bg);
    color: var(--text);
    border-radius: 0px;
    padding: 3px 6px;
    font-size: 10.5px;
    font-weight: 600;
    line-height: 1.15;
    cursor: pointer;
    transition: background-color 120ms ease, border-color 120ms ease, color 120ms ease;
  }}
  .btn-view-crop:hover {{
    background: var(--accent);
    border-color: var(--accent);
    color: #FFFFFF;
  }}
  .btn-view-crop:focus-visible {{
    outline: 2px solid var(--accent);
    outline-offset: 2px;
    border-color: var(--accent);
  }}
  .btn-view-crop svg {{
    width: 12px;
    height: 12px;
    flex-shrink: 0;
  }}
  .empty-row {{
    text-align: center;
    color: var(--muted);
    padding: 20px 12px !important;
    white-space: normal !important;
  }}
  .jump-hint {{
    padding: 7px 12px;
    border-top: 1px solid var(--border);
    background: var(--surface);
    font-size: 11px;
    color: var(--muted);
  }}
  .crop-modal-backdrop {{
    position: fixed;
    inset: 0;
    background: rgba(22, 22, 22, 0.65);
    display: none;
    align-items: center;
    justify-content: center;
    padding: 16px;
    z-index: 9999;
  }}
  .crop-modal-backdrop.open {{
    display: flex;
  }}
  .crop-modal {{
    width: min(640px, 100%);
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 0px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }}
  .crop-modal-header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 11px 14px;
    border-bottom: 1px solid var(--border);
    background: var(--surface);
  }}
  .crop-modal-title {{
    font-size: 13.5px;
    font-weight: 600;
    color: var(--text);
  }}
  .crop-modal-close {{
    border: 1px solid transparent;
    background: transparent;
    color: var(--muted);
    font-size: 20px;
    line-height: 1;
    width: 28px;
    height: 28px;
    border-radius: 0px;
    cursor: pointer;
  }}
  .crop-modal-close:hover {{
    background: var(--surface-hover);
    color: var(--text);
  }}
  .crop-modal-close:focus-visible {{
    outline: 2px solid var(--accent);
    outline-offset: 1px;
  }}
  .crop-modal-body {{
    display: grid;
    grid-template-columns: minmax(0, 1.3fr) minmax(190px, 1fr);
    gap: 14px;
    padding: 14px;
  }}
  @media (max-width: 560px) {{
    .crop-modal-body {{
      grid-template-columns: 1fr;
    }}
  }}
  .crop-img-box {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 0px;
    min-height: 190px;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    padding: 6px;
  }}
  .crop-img-box img {{
    max-width: 100%;
    max-height: 270px;
    object-fit: contain;
    border-radius: 2px;
    display: none;
  }}
  .crop-img-empty {{
    font-size: 12px;
    color: var(--muted);
    text-align: center;
    padding: 16px;
  }}
  .crop-meta {{
    display: flex;
    flex-direction: column;
    gap: 0;
    font-size: 12px;
  }}
  .crop-meta-row {{
    display: flex;
    justify-content: space-between;
    gap: 10px;
    padding: 7px 0;
    border-bottom: 1px solid var(--border);
  }}
  .crop-meta-row:last-child {{
    border-bottom: none;
  }}
  .crop-meta-label {{
    color: var(--muted);
  }}
  .crop-meta-val {{
    font-weight: 600;
    color: var(--text);
    text-align: right;
    font-variant-numeric: tabular-nums;
  }}
  .crop-modal-footer {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 10px 14px;
    border-top: 1px solid var(--border);
    background: var(--surface);
  }}
  .modal-actions {{
    display: inline-flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-left: auto;
  }}
  .modal-btn {{
    border: 1px solid var(--border-strong);
    background: var(--bg);
    color: var(--text);
    border-radius: 0px;
    padding: 6px 11px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }}
  .modal-btn:hover {{
    background: var(--surface-hover);
  }}
  .modal-btn.primary {{
    background: var(--accent);
    border-color: var(--accent);
    color: #FFFFFF;
  }}
  .modal-btn.primary:hover {{
    background: var(--accent-hover);
  }}
  .modal-btn:focus-visible {{
    outline: 2px solid var(--accent);
    outline-offset: 2px;
  }}
</style>
</head>
<body>
<div class="player-shell">
  <div class="video-col">
    <div class="toolbar">
      <div>
        <div class="title-block">{safe_title}</div>
        <div class="meta-line" id="videoClock">Detik 0.0 / {safe_duration:.1f} · Frame 0</div>
        {badge_row_html}
      </div>
      <div class="controls-row">
        {toggle_markup}
        <select id="speedSelect" class="speed-select" aria-label="Kecepatan putar">
          <option value="0.5">0.5×</option>
          <option value="1" selected>1.0×</option>
          <option value="1.5">1.5×</option>
          <option value="2">2.0×</option>
        </select>
      </div>
    </div>
    <div class="video-stage">
      <video id="overlayVideo" controls playsinline preload="metadata" crossorigin="anonymous"></video>
    </div>
    <div id="videoFallback" class="video-fallback" style="display:none;" role="status">
      <span id="videoFallbackMsg"></span>
      <div class="video-fallback-actions">
        <button type="button" id="videoRetryBtn" class="video-fallback-btn">Muat ulang</button>
        <a id="videoFallbackLink" class="video-fallback-btn" target="_blank" rel="noopener noreferrer" style="display:none;">Buka / Unduh Video Langsung</a>
      </div>
    </div>
    <div class="progress-wrap">
      <span>{safe_progress}</span>
      <span>Total: {len(events)} crossing</span>
    </div>
    {fps_monitor_html}
    <div class="legend">{legend_items_html}</div>
  </div>

  <div class="side-col">
    <div class="metrics-row">{cards_html}</div>

    <div class="status-strip">
      <span id="statusLeft">—</span>
      <span id="nextEventHint">Berikutnya: —</span>
    </div>

    <div class="live-banner" id="liveBanner">
      <span>{safe_empty_wait}</span>
    </div>

    <div class="feed-header">
      <span class="feed-title">Log pelintasan garis</span>
      <div class="feed-tabs">
        <button type="button" id="tabPassed" class="feed-tab active">Sudah lewat</button>
        <button type="button" id="tabAll" class="feed-tab">Semua</button>
      </div>
    </div>

    <div class="feed-wrap">
      <table>
        <thead>
          <tr>
            <th>#</th>
            <th class="num-col">Waktu</th>
            <th>ID</th>
            <th>Kelas</th>
            {dir_header}
            <th class="num-col">Skor</th>
            <th class="action-col">Aksi</th>
          </tr>
        </thead>
        <tbody id="feedBody"></tbody>
      </table>
    </div>
    <div class="jump-hint">Tekan tombol <strong>Foto</strong> pada baris log untuk menjeda video dan menampilkan foto kendaraan.</div>
  </div>
</div>

<div class="crop-modal-backdrop" id="cropModalBackdrop" role="dialog" aria-modal="true" aria-labelledby="cropModalTitle">
  <div class="crop-modal">
    <div class="crop-modal-header">
      <span class="crop-modal-title" id="cropModalTitle">Foto Kendaraan</span>
      <button type="button" class="crop-modal-close" id="cropModalClose" aria-label="Tutup dialog foto">&times;</button>
    </div>
    <div class="crop-modal-body">
      <div class="crop-img-box">
        <img id="cropModalImg" alt="Foto crop kendaraan" />
        <div class="crop-img-empty" id="cropImgEmpty" style="display:none;">Foto crop tidak tersedia untuk kendaraan ini.</div>
      </div>
      <div class="crop-meta">
        <div class="crop-meta-row"><span class="crop-meta-label">ID Kendaraan</span><span class="crop-meta-val" id="metaVehicleId">—</span></div>
        <div class="crop-meta-row"><span class="crop-meta-label">Kelas Lampu</span><span class="crop-meta-val" id="metaClass">—</span></div>
        <div class="crop-meta-row"><span class="crop-meta-label">Lokasi CCTV</span><span class="crop-meta-val" id="metaCamera">{safe_cam}</span></div>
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
const metricCards = [
  document.getElementById("metricCard0"),
  document.getElementById("metricCard1"),
  document.getElementById("metricCard2"),
];
const metricVals = [
  document.getElementById("metricVal0"),
  document.getElementById("metricVal1"),
  document.getElementById("metricVal2"),
];
const statusLeft = document.getElementById("statusLeft");
const nextEventHint = document.getElementById("nextEventHint");
const liveBanner = document.getElementById("liveBanner");
const feedBody = document.getElementById("feedBody");
const speedSelect = document.getElementById("speedSelect");
const btnMaskOn = document.getElementById("btnMaskOn");
const btnMaskOff = document.getElementById("btnMaskOff");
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
const metaVehicleId = document.getElementById("metaVehicleId");
const metaClass = document.getElementById("metaClass");
const metaTimeFrame = document.getElementById("metaTimeFrame");
const metaDir = document.getElementById("metaDir");
const metaConf = document.getElementById("metaConf");
const modalMaskToggle = document.getElementById("modalMaskToggle");
const modalBtnMask = document.getElementById("modalBtnMask");
const modalBtnRaw = document.getElementById("modalBtnRaw");
const cropModalClose = document.getElementById("cropModalClose");
const modalDismiss = document.getElementById("modalDismiss");
const modalJumpPlay = document.getElementById("modalJumpPlay");

const events = DATA.events || [];
const EYE_SVG = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 12s3.5-6 10-6 10 6 10 6-3.5 6-10 6-10-6-10-6z"/><circle cx="12" cy="12" r="3"/></svg>';

let feedMode = "passed";
let lastCountedIndex = -1;
let lastRenderedSignature = "";
let lastClockText = "";
let lastCountersSig = "";
let lastBannerSig = "";
let lastFpsBucket = -1;
let lastTimeUpdateMs = 0;
let pulseTimeout = null;
let selectedSeq = null;
let lastTriggerSeq = null;
let activeModalEvent = null;
let lastTriggerEl = null;
let modalShowMask = true;
let initialSeekApplied = false;
let currentVideoUrl = "";
let stallTimer = null;
let activeRestoreHandler = null;

function eventIdText(ev) {{
  const raw = (ev.track_id && ev.track_id > 0) ? ev.track_id : (ev.vehicle_id || 0);
  const idVal = (DATA.idPrefix === "ID" && ev.vehicle_id !== undefined) ? ev.vehicle_id : raw;
  return DATA.idPrefix + idVal;
}}

function formatClock(sec) {{
  const total = Math.max(0, Math.floor(sec));
  const m = Math.floor(total / 60);
  const s = total % 60;
  return String(m).padStart(2, "0") + ":" + String(s).padStart(2, "0");
}}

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
    const lowerUrl = String(currentVideoUrl || "").toLowerCase();
    const isRemote = lowerUrl.startsWith("http://") || lowerUrl.startsWith("https://");
    if (isRemote) {{
      videoFallbackLink.href = currentVideoUrl;
      videoFallbackLink.style.display = "inline-block";
    }} else {{
      videoFallbackLink.removeAttribute("href");
      videoFallbackLink.style.display = "none";
    }}
  }}
}}

function hideVideoFallback() {{
  clearStallTimer();
  if (videoFallback) videoFallback.style.display = "none";
}}

function armStallTimer() {{
  clearStallTimer();
  stallTimer = setTimeout(() => {{
    if (video.readyState < 2 && !video.error) {{
      showVideoFallback("Koneksi ke server video lambat. Menunggu buffer atau buka video langsung.", false);
    }}
  }}, 12000);
}}

function renderModalImage() {{
  if (!activeModalEvent) return;
  const singleSrc = activeModalEvent.cropDataUri || "";
  const maskSrc = activeModalEvent.cropWithMask || singleSrc;
  const rawSrc = activeModalEvent.cropWithoutMask || "";
  const hasBoth = Boolean(activeModalEvent.cropWithMask && activeModalEvent.cropWithoutMask);
  modalMaskToggle.style.display = hasBoth ? "inline-flex" : "none";
  const src = hasBoth ? (modalShowMask ? maskSrc : rawSrc) : (maskSrc || rawSrc || singleSrc);
  modalBtnMask.classList.toggle("active", modalShowMask);
  modalBtnRaw.classList.toggle("active", !modalShowMask);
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

function openCropModal(ev, triggerEl) {{
  if (!ev) return;
  video.pause();
  activeModalEvent = ev;
  lastTriggerSeq = ev.seq ?? null;
  lastTriggerEl = triggerEl || document.activeElement;
  modalShowMask = !(btnMaskOff && btnMaskOff.classList.contains("active"));
  const idLabel = eventIdText(ev);
  cropModalTitle.textContent = "Foto Kendaraan — " + idLabel;
  metaVehicleId.textContent = idLabel;
  metaClass.textContent = ev.class_label || ev.class_name || "—";
  const frameText = Number.isFinite(ev.frame) ? " · Frame " + ev.frame : "";
  metaTimeFrame.textContent = formatClock(ev.ts) + " (" + ev.ts.toFixed(1) + " dtk" + frameText + ")";
  metaDir.textContent = ev.direction === "up" ? "Naik" : "Turun";
  metaConf.textContent = Number(ev.score || 0).toFixed(1) + "%";
  renderModalImage();
  cropModalBackdrop.classList.add("open");
  cropModalClose.focus();
}}

function closeCropModal(restoreFocus) {{
  cropModalBackdrop.classList.remove("open");
  activeModalEvent = null;
  if (restoreFocus) {{
    const liveBtn = lastTriggerSeq !== null
      ? feedBody.querySelector('button.btn-view-crop[data-seq="' + lastTriggerSeq + '"]')
      : null;
    const target = liveBtn || lastTriggerEl;
    if (target && target.isConnected && typeof target.focus === "function") {{
      target.focus();
    }}
  }}
}}

modalBtnMask.addEventListener("click", () => {{
  modalShowMask = true;
  renderModalImage();
}});
modalBtnRaw.addEventListener("click", () => {{
  modalShowMask = false;
  renderModalImage();
}});
cropModalClose.addEventListener("click", () => closeCropModal(true));
modalDismiss.addEventListener("click", () => closeCropModal(true));
cropModalBackdrop.addEventListener("click", (e) => {{
  if (e.target === cropModalBackdrop) closeCropModal(true);
}});
document.addEventListener("keydown", (e) => {{
  if (e.key === "Escape" && cropModalBackdrop.classList.contains("open")) {{
    closeCropModal(true);
  }}
}});
modalJumpPlay.addEventListener("click", () => {{
  if (!activeModalEvent) return;
  const targetTime = Math.max(0, activeModalEvent.ts - 0.6);
  closeCropModal(false);
  video.currentTime = targetTime;
  video.play().catch(() => {{}});
  updateDisplay(true);
}});

function setVideoSource(url, preserveTime) {{
  if (!url) {{
    showVideoFallback("URL video belum tersedia.", true);
    return;
  }}
  currentVideoUrl = url;
  hideVideoFallback();
  armStallTimer();
  const savedTime = preserveTime ? video.currentTime : 0;
  const wasPlaying = preserveTime && !video.paused && !video.ended;
  const savedRate = parseFloat(speedSelect.value || "1");
  const shouldInitialSeek =
    !preserveTime &&
    !initialSeekApplied &&
    typeof DATA.initialSeekSeconds === "number" &&
    Number.isFinite(DATA.initialSeekSeconds);
  if (activeRestoreHandler) {{
    video.removeEventListener("loadedmetadata", activeRestoreHandler);
    activeRestoreHandler = null;
  }}
  activeRestoreHandler = () => {{
    activeRestoreHandler = null;
    video.playbackRate = savedRate;
    if (shouldInitialSeek) {{
      initialSeekApplied = true;
      const maxTime = Number.isFinite(video.duration) ? Math.max(0, video.duration - 0.05) : DATA.initialSeekSeconds;
      video.currentTime = Math.min(Math.max(0, DATA.initialSeekSeconds), maxTime);
      if (DATA.pauseOnSeek) video.pause();
    }} else if (savedTime > 0 && Number.isFinite(video.duration)) {{
      video.currentTime = Math.min(savedTime, Math.max(0, video.duration - 0.05));
    }}
    if (wasPlaying && !(shouldInitialSeek && DATA.pauseOnSeek)) {{
      video.play().catch(() => {{}});
    }}
    updateDisplay(true);
  }};
  video.addEventListener("loadedmetadata", activeRestoreHandler, {{ once: true }});
  video.src = url;
  video.load();
  if (video.readyState >= 1 && activeRestoreHandler) activeRestoreHandler();
}}

if (btnMaskOn && btnMaskOff) {{
  btnMaskOn.addEventListener("click", () => {{
    if (btnMaskOn.classList.contains("active")) return;
    btnMaskOn.classList.add("active");
    btnMaskOff.classList.remove("active");
    setVideoSource(DATA.urlPrimary, true);
  }});
  btnMaskOff.addEventListener("click", () => {{
    if (btnMaskOff.classList.contains("active")) return;
    btnMaskOff.classList.add("active");
    btnMaskOn.classList.remove("active");
    setVideoSource(DATA.urlAlt, true);
  }});
}}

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
    if (events[mid].ts <= currentTime + 0.02) lo = mid + 1;
    else hi = mid;
  }}
  return lo;
}}

function triggerPulse(className) {{
  if (metricCards[0]) metricCards[0].classList.add("pulse");
  for (let i = 1; i < metricCards.length; i++) {{
    const slot = metricCards[i] ? metricCards[i].dataset.slot : "";
    if (slot === className) metricCards[i].classList.add("pulse");
  }}
  if (pulseTimeout) clearTimeout(pulseTimeout);
  pulseTimeout = setTimeout(() => {{
    for (const card of metricCards) {{
      if (card) card.classList.remove("pulse");
    }}
  }}, 480);
}}

function setBannerSpans(...texts) {{
  liveBanner.textContent = "";
  for (const text of texts) {{
    const span = document.createElement("span");
    span.textContent = text;
    liveBanner.appendChild(span);
  }}
}}

function selectAndOpen(ev, btn) {{
  selectedSeq = ev.seq;
  video.pause();
  video.currentTime = ev.ts;
  openCropModal(ev, btn);
  updateDisplay(true);
}}

function renderFeed(passedCount, currentTime) {{
  const sourceList = feedMode === "passed"
    ? events.slice(0, passedCount).map((e, idx) => ({{ ...e, seq: idx + 1 }})).reverse()
    : events.map((e, idx) => ({{ ...e, seq: idx + 1 }}));

  if (sourceList.length === 0) {{
    const emptyTr = document.createElement("tr");
    const emptyTd = document.createElement("td");
    emptyTd.colSpan = DATA.totalCols;
    emptyTd.className = "empty-row";
    emptyTd.textContent = "Belum ada kendaraan melewati garis hingga detik ini.";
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
    if (selectedSeq === ev.seq) tr.className = "feed-item selected";
    else if (ev.ts <= currentTime + 0.02 && currentTime - ev.ts <= 2.5) tr.className = "feed-item recent";

    const idText = eventIdText(ev);
    const tdSeq = document.createElement("td");
    tdSeq.textContent = String(ev.seq);
    tr.appendChild(tdSeq);

    const tdTime = document.createElement("td");
    tdTime.className = "num-col";
    tdTime.textContent = ev.ts.toFixed(1) + "s";
    tr.appendChild(tdTime);

    const tdId = document.createElement("td");
    tdId.textContent = idText;
    tr.appendChild(tdId);

    const tdClass = document.createElement("td");
    const pill = document.createElement("span");
    const clsName = String(ev.class_name || "");
    const isNonStd = clsName.includes("TidakStandar");
    pill.className = "cls-pill " + (isNonStd ? "nonstd" : "std");
    pill.textContent = String(ev.class_label || clsName);
    tdClass.appendChild(pill);
    tr.appendChild(tdClass);

    if (DATA.showDirection) {{
      const tdDir = document.createElement("td");
      tdDir.textContent = ev.direction === "up" ? "Naik" : "Turun";
      tr.appendChild(tdDir);
    }}

    const tdScore = document.createElement("td");
    tdScore.className = "num-col";
    tdScore.textContent = Number(ev.score || 0).toFixed(1) + "%";
    tr.appendChild(tdScore);

    const tdAction = document.createElement("td");
    tdAction.className = "action-col";
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn-view-crop";
    btn.dataset.seq = String(ev.seq);
    btn.setAttribute("aria-label", "Lihat foto " + idText + " pada detik " + ev.ts.toFixed(1));
    btn.innerHTML = EYE_SVG + "<span>Foto</span>";
    btn.addEventListener("click", (e) => {{
      e.stopPropagation();
      selectAndOpen(ev, btn);
    }});
    tdAction.appendChild(btn);
    tr.appendChild(tdAction);

    tr.addEventListener("click", () => selectAndOpen(ev, btn));
    fragment.appendChild(tr);
  }}
  feedBody.textContent = "";
  feedBody.appendChild(fragment);
}}

function updateFpsMonitor(now, force) {{
  if (!DATA.showFpsMonitor || !fpsFrameVal) return;
  const bucket = Math.floor(now * 2);
  if (!force && bucket === lastFpsBucket) return;
  lastFpsBucket = bucket;

  const videoFps = (DATA.fps > 0) ? DATA.fps : 25;
  const targetFps = (DATA.targetRealtimeFps > 0) ? DATA.targetRealtimeFps : 25;
  const infFps = (typeof DATA.inferenceFpsNum === "number" && Number.isFinite(DATA.inferenceFpsNum) && DATA.inferenceFpsNum > 0) ? DATA.inferenceFpsNum : null;
  const frameIdx = Math.max(0, Math.round(now * videoFps));
  fpsFrameVal.textContent = String(frameIdx) + " frame";

  if (infFps === null) {{
    fpsRatioVal.textContent = "n/a (target " + targetFps.toFixed(1) + " FPS)";
    fpsElapsedVal.textContent = "n/a vs " + now.toFixed(1) + " dtk";
    fpsMonitorStatus.textContent = "FPS tidak tersedia";
    fpsMonitorStatus.className = "fps-status warn";
    fpsBarFill.className = "fps-fill warn";
    fpsBarFill.style.width = "0%";
    fpsMonitorNote.textContent = "Statistik FPS inferensi belum tersedia untuk video ini.";
    return;
  }}

  const rtRatio = infFps / targetFps;
  const simInferSec = frameIdx / infFps;
  const isRealtime = infFps >= targetFps;
  const pct = Math.min(100, Math.max(4, rtRatio * 100));

  fpsRatioVal.textContent = infFps.toFixed(1) + " FPS (" + rtRatio.toFixed(2) + "× real-time)";
  fpsElapsedVal.textContent = simInferSec.toFixed(1) + " dtk vs " + now.toFixed(1) + " dtk";
  fpsMonitorStatus.textContent = isRealtime ? "Real-time OK (≥ 25 FPS)" : "Offline only (< 25 FPS)";
  fpsMonitorStatus.className = "fps-status " + (isRealtime ? "ok" : "warn");
  fpsBarFill.className = "fps-fill " + (isRealtime ? "ok" : "warn");
  fpsBarFill.style.width = pct.toFixed(1) + "%";
  if (isRealtime) {{
    fpsMonitorNote.textContent = "Sanggup live: " + frameIdx + " frame selesai dalam " + simInferSec.toFixed(1) + " dtk.";
  }} else {{
    const lagSec = Math.max(0, simInferSec - now);
    fpsMonitorNote.textContent = "Offline: butuh " + simInferSec.toFixed(1) + " dtk untuk " + now.toFixed(1) + " dtk video (tertinggal " + lagSec.toFixed(1) + " dtk).";
  }}
}}

function updateDisplay(forceFeed) {{
  const now = Number.isFinite(video.currentTime) ? video.currentTime : 0;
  const frame = Math.round(now * (DATA.fps || 25));
  const clockText = "Detik " + now.toFixed(1) + " / " + DATA.duration.toFixed(1) + " · Frame " + frame;
  if (clockText !== lastClockText) {{
    lastClockText = clockText;
    videoClock.textContent = clockText;
  }}

  updateFpsMonitor(now, forceFeed);

  const passedCount = upperBoundByTime(now);
  let mobilCount = 0;
  let motorCount = 0;
  let downCount = 0;
  let upCount = 0;
  for (let i = 0; i < passedCount; i++) {{
    const ev = events[i];
    if (ev.class_name === "MobilTidakStandar") mobilCount++;
    else if (ev.class_name === "MotorTidakStandar") motorCount++;
    if (ev.direction === "up") upCount++;
    else downCount++;
  }}

  const slotValues = {{
    total: passedCount,
    MobilTidakStandar: mobilCount,
    MotorTidakStandar: motorCount,
    down: downCount,
    up: upCount,
  }};
  const countersSig = passedCount + ":" + mobilCount + ":" + motorCount + ":" + downCount + ":" + upCount;
  if (forceFeed || countersSig !== lastCountersSig) {{
    lastCountersSig = countersSig;
    for (let i = 0; i < DATA.metricSlots.length; i++) {{
      const el = metricVals[i];
      if (el) el.textContent = String(slotValues[DATA.metricSlots[i]] ?? 0);
    }}
    statusLeft.textContent = "Arah: turun " + downCount + " · naik " + upCount;
    if (passedCount < events.length) {{
      const nxt = events[passedCount];
      nextEventHint.textContent = "Berikutnya: " + nxt.ts.toFixed(1) + " dtk (" + eventIdText(nxt) + ")";
    }} else {{
      nextEventHint.textContent = "Seluruh event selesai";
    }}
  }}

  let bannerSig = "empty";
  if (passedCount > 0) {{
    const latest = events[passedCount - 1];
    const age = now - latest.ts;
    const isHot = age >= -0.05 && age <= 2.5;
    bannerSig = (isHot ? "hot:" : "old:") + passedCount;
    if (bannerSig !== lastBannerSig) {{
      lastBannerSig = bannerSig;
      if (isHot) {{
        liveBanner.className = "live-banner active";
        setBannerSpans(
          "Baru: " + eventIdText(latest) + " · " + (latest.class_label || latest.class_name),
          latest.ts.toFixed(1) + " dtk · " + Number(latest.score || 0).toFixed(1) + "%"
        );
      }} else {{
        liveBanner.className = "live-banner";
        setBannerSpans(
          "Terakhir: " + eventIdText(latest) + " · " + (latest.class_label || latest.class_name),
          latest.ts.toFixed(1) + " dtk"
        );
      }}
    }}
  }} else if (bannerSig !== lastBannerSig) {{
    lastBannerSig = bannerSig;
    liveBanner.className = "live-banner";
    setBannerSpans(DATA.emptyWaitingText);
  }}

  if (passedCount > lastCountedIndex && lastCountedIndex >= 0 && passedCount - lastCountedIndex <= 3) {{
    triggerPulse(events[passedCount - 1].class_name);
  }}
  lastCountedIndex = passedCount;

  const feedSig = feedMode + ":" + passedCount + ":" + (selectedSeq ?? "none");
  if (forceFeed || feedSig !== lastRenderedSignature) {{
    lastRenderedSignature = feedSig;
    renderFeed(passedCount, now);
  }}
}}

// Throttled event-driven updates (~4 Hz) avoid continuous 60 Hz DOM churn during playback.
video.addEventListener("timeupdate", () => {{
  const nowMs = performance.now();
  if (nowMs - lastTimeUpdateMs < 240) return;
  lastTimeUpdateMs = nowMs;
  updateDisplay(false);
}});
video.addEventListener("play", () => updateDisplay(false));
video.addEventListener("pause", () => updateDisplay(false));
video.addEventListener("ended", () => updateDisplay(false));
video.addEventListener("seeked", () => updateDisplay(true));
video.addEventListener("loadeddata", hideVideoFallback);
video.addEventListener("canplay", hideVideoFallback);
video.addEventListener("playing", hideVideoFallback);
video.addEventListener("waiting", armStallTimer);
video.addEventListener("stalled", () => {{
  if (video.readyState < 3) {{
    showVideoFallback("Jaringan ke server video tersendat. Menunggu buffer atau buka video langsung.", false);
  }}
}});
video.addEventListener("error", () => {{
  clearStallTimer();
  showVideoFallback("Video gagal dimuat (jaringan terputus/CORS atau format tidak didukung).", true);
}});
if (videoRetryBtn) {{
  videoRetryBtn.addEventListener("click", () => {{
    if (currentVideoUrl) setVideoSource(currentVideoUrl, true);
  }});
}}

setVideoSource(DATA.urlPrimary || DATA.urlAlt, false);
updateDisplay(true);
</script>
</body>
</html>
"""
