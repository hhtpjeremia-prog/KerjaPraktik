"""Builder HTML dinding video sinkron 2-up/4-up dari template assets/video_wall.html."""

from __future__ import annotations

import json
from typing import Any

from config import ASSETS_DIR

_VIDEO_WALL_TEMPLATE = (ASSETS_DIR / "video_wall.html").read_text(encoding="utf-8")


def build_video_wall_html(channels: list[dict[str, Any]], *, dark_mode: bool = False) -> str:
    """Bangun HTML grid 2-up/4-up dengan kontrol Play/Pause/Seek/Speed bersama."""
    payload_json = json.dumps({"channels": channels}, ensure_ascii=False).replace("</", "<\\/")
    grid_cols = "1fr 1fr" if len(channels) >= 2 else "1fr"
    palette = (
        {
            "__W_BG__": "#1E2124",
            "__W_SURFACE__": "#262A2F",
            "__W_INK__": "#F3F4F6",
            "__W_MUTED__": "#B3B8BE",
            "__W_BORDER__": "#3A4048",
            "__W_ACCENT__": "#3D8B68",
            "__W_BADGE_BG__": "#1E3028",
        }
        if dark_mode
        else {
            "__W_BG__": "#FFFFFF",
            "__W_SURFACE__": "#F7F7F7",
            "__W_INK__": "#1E2124",
            "__W_MUTED__": "#595F66",
            "__W_BORDER__": "#D8DCE0",
            "__W_ACCENT__": "#2B5945",
            "__W_BADGE_BG__": "#EEF4F1",
        }
    )
    rendered = _VIDEO_WALL_TEMPLATE
    for key, val in {**palette, "__GRID_COLS__": grid_cols, "__PAYLOAD_JSON__": payload_json}.items():
        rendered = rendered.replace(key, val)
    return rendered
