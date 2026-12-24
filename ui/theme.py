"""Token warna, loader assets/theme.css, dan helper tabel HTML kontras tinggi."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from config import ASSETS_DIR

_THEME_CSS_TEMPLATE = (ASSETS_DIR / "theme.css").read_text(encoding="utf-8")


def render_themed_table(df: Any, *, dark_mode: bool = False) -> str:
    """Bangun tabel HTML tajam tanpa clipping kanvas untuk Light maupun Night Mode."""
    if df is None or (hasattr(df, "empty") and df.empty):
        return ""
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)

    if dark_mode:
        bg, head_bg, ink, muted, border, row_hover = "#1E2124", "#262A2F", "#F3F4F6", "#B3B8BE", "#3A4048", "#262B31"
    else:
        bg, head_bg, ink, muted, border, row_hover = "#FFFFFF", "#F7F7F7", "#1E2124", "#595F66", "#D8DCE0", "#F3F4F6"

    def _is_numeric_str(val: str) -> bool:
        cleaned = (
            val.strip()
            .replace(",", "")
            .replace(".", "")
            .replace("%", "")
            .replace("+", "")
            .replace("-", "")
            .replace("×", "")
            .replace("dtk", "")
            .strip()
        )
        return bool(cleaned) and cleaned.isdigit()

    ths: list[str] = []
    aligns: list[bool] = []
    for col in df.columns:
        samples = [
            str(v)
            for v in df[col].head(8).tolist()
            if str(v).strip() not in ("", "n/a", "—", "None", "nan")
        ]
        is_num = bool(samples) and all(_is_numeric_str(v) for v in samples)
        aligns.append(is_num)
        align_css = "text-align:right;" if is_num else "text-align:left;"
        ths.append(
            f'<th style="padding:7px 9px;font-size:10.5px;font-weight:600;letter-spacing:0.03em;'
            f'text-transform:uppercase;color:{muted};background:{head_bg};border-bottom:1px solid {border};'
            f'white-space:nowrap;{align_css}">{html.escape(str(col))}</th>'
        )

    trs: list[str] = []
    for _, row in df.iterrows():
        tds: list[str] = []
        for idx, col in enumerate(df.columns):
            raw = row[col]
            txt = "" if raw is None or (isinstance(raw, float) and raw != raw) else str(raw)
            align_css = "text-align:right;" if aligns[idx] else "text-align:left;"
            tds.append(
                f'<td style="padding:6px 9px;font-size:12px;color:{ink};border-bottom:1px solid {border};'
                f'font-variant-numeric:tabular-nums;{align_css}">{html.escape(txt)}</td>'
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


def show_table(df: pd.DataFrame, **kwargs: Any) -> None:
    """Tampilkan st.dataframe di Light Mode atau tabel HTML kontras tinggi di Night Mode."""
    if st.session_state.get("night_mode", False):
        st.markdown(render_themed_table(df, dark_mode=True), unsafe_allow_html=True)
    else:
        st.dataframe(df, **kwargs)


def get_streamlit_style_block(dark_mode: bool = False) -> str:
    """Render blok <style> global dari assets/theme.css sesuai mode terang/gelap."""
    tokens = (
        {
            "__BG__": "#141618",
            "__SURFACE__": "#1E2124",
            "__ELEVATED__": "#262A2F",
            "__INK__": "#F3F4F6",
            "__MUTED__": "#B3B8BE",
            "__BORDER__": "#3A4048",
            "__ACCENT__": "#3D8B68",
            "__BTN_PRI_BG__": "#2B5945",
            "__BTN_PRI_FG__": "#FFFFFF",
            "__TAB_ACTIVE__": "#FFFFFF",
            "__CODE_BG__": "#262A2F",
            "__CODE_FG__": "#E5E7EB",
        }
        if dark_mode
        else {
            "__BG__": "#FFFFFF",
            "__SURFACE__": "#F7F7F7",
            "__ELEVATED__": "#FFFFFF",
            "__INK__": "#1E2124",
            "__MUTED__": "#595F66",
            "__BORDER__": "#D8DCE0",
            "__ACCENT__": "#2B5945",
            "__BTN_PRI_BG__": "#1E2124",
            "__BTN_PRI_FG__": "#FFFFFF",
            "__TAB_ACTIVE__": "#1E2124",
            "__CODE_BG__": "#F1F3F5",
            "__CODE_FG__": "#1E2124",
        }
    )
    css = _THEME_CSS_TEMPLATE
    for key, val in tokens.items():
        css = css.replace(key, val)
    return f"<style>\n{css}\n</style>"
