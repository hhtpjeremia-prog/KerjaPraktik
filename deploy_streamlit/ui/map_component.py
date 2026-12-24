"""Komponen peta interaktif Leaflet berbasis st.components.v2 (tanpa sandbox iframe)."""

from __future__ import annotations

from typing import Any

import streamlit as st

from config import ASSETS_DIR

_LANDING_MAP_HTML = (ASSETS_DIR / "landing_map.html").read_text(encoding="utf-8")
_LANDING_MAP_CSS = (ASSETS_DIR / "landing_map.css").read_text(encoding="utf-8")
_LANDING_MAP_JS = (ASSETS_DIR / "landing_map.js").read_text(encoding="utf-8")

# Didaftarkan sekali di level modul agar tidak memicu re-registration warning tiap rerun.
_LANDING_MAP_COMPONENT = st.components.v2.component(
    "atcs_landing_map",
    html=_LANDING_MAP_HTML,
    css=_LANDING_MAP_CSS,
    js=_LANDING_MAP_JS,
    isolate_styles=False,
)


def render_landing_map(
    markers: list[dict[str, Any]],
    selected_camera_id: str,
    *,
    carto_api_key: str = "",
    dark_mode: bool = False,
) -> str | None:
    """Render peta 5 titik CCTV ATCS; kembalikan camera_id jika tombol 'Hasil Pemrosesan' diklik."""
    result = _LANDING_MAP_COMPONENT(
        data={
            "markers": markers,
            "selected": selected_camera_id,
            "cartoKey": carto_api_key.strip(),
            "darkMode": bool(dark_mode),
        },
        key="atcs_landing_map_v2",
        width="stretch",
        height="content",
        on_open_video_change=lambda: None,
    )
    clicked = result.get("open_video") if result is not None else None
    return clicked if isinstance(clicked, str) and clicked else None
