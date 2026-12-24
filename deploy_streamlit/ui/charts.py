"""Helper grafik Vega-Lite yang aman terhadap NaN/Inf dan otomatis mengikuti Night Mode."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import pandas as pd
import streamlit as st

_DARK_COLOR_MAP: dict[str, str] = {
    "#1E2124": "#E5E7EB",
    "#161616": "#E5E7EB",
    "#2B5945": "#3D8B68",
    "#5A7285": "#93B4C9",
    "#9A7426": "#E0B454",
    "#8C9298": "#9CA3AF",
}


def clean_finite_chart_df(df: pd.DataFrame, numeric_cols: Sequence[str]) -> pd.DataFrame:
    """Buang baris bernilai non-finite (NaN/Inf) agar Vega-Lite tidak memunculkan warning extent."""
    if df.empty:
        return df
    out = df.copy()
    mask = pd.Series(True, index=out.index)
    for col in numeric_cols:
        if col in out.columns:
            series = pd.to_numeric(out[col], errors="coerce")
            out[col] = series
            mask &= series.notna() & series.map(lambda v: math.isfinite(float(v)) if pd.notna(v) else False)
    return out.loc[mask].reset_index(drop=True)


def finite_domain(
    df: pd.DataFrame,
    cols: Sequence[str],
    *,
    zero_floor: bool = False,
    min_span: float = 1e-3,
    pad_ratio: float = 0.08,
    min_upper: float | None = None,
) -> list[float]:
    """Hitung batas sumbu [lo, hi] finite untuk skala kuantitatif Vega-Lite."""
    vals: list[float] = []
    for col in cols:
        if col in df.columns:
            for raw in pd.to_numeric(df[col], errors="coerce").dropna().tolist():
                val = float(raw)
                if math.isfinite(val):
                    vals.append(val)
    if not vals:
        return [0.0, max(1.0, float(min_upper or 1.0))]
    lo = min(vals)
    hi = max(vals)
    span = hi - lo
    if zero_floor:
        lo = 0.0 if lo >= 0.0 else lo - max(min_span, abs(span) * pad_ratio)
        hi = max(hi * (1.0 + pad_ratio), hi + min_span)
    else:
        pad = max(min_span, span * pad_ratio) if span > 0.0 else max(min_span, abs(lo) * 0.1, 0.1)
        lo = lo - pad if lo < 0.0 or lo > pad else max(0.0, lo - pad)
        hi = hi + pad
    if min_upper is not None:
        hi = max(hi, float(min_upper))
    if hi <= lo:
        hi = lo + max(min_span, 1.0)
    return [round(lo, 4), round(hi, 4)]


def _remap_dark_colors(obj: Any) -> Any:
    if isinstance(obj, str):
        return _DARK_COLOR_MAP.get(obj, obj)
    if isinstance(obj, list):
        return [_remap_dark_colors(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _remap_dark_colors(v) for k, v in obj.items()}
    return obj


def render_vega_chart(df: pd.DataFrame, spec: dict[str, Any], **kwargs: Any) -> None:
    """Render st.vega_lite_chart dengan warna teks/grid/seri adaptif Light & Night Mode."""
    is_dark = bool(st.session_state.get("night_mode", False))
    ink = "#F3F4F6" if is_dark else "#1E2124"
    muted = "#B3B8BE" if is_dark else "#595F66"
    grid = "#3A4048" if is_dark else "#E5E7EB"

    themed = _remap_dark_colors(dict(spec)) if is_dark else dict(spec)
    themed.setdefault("background", "transparent")
    base_cfg = {
        "axis": {"labelColor": muted, "titleColor": ink, "gridColor": grid, "domainColor": grid, "tickColor": grid},
        "legend": {"labelColor": ink, "titleColor": ink},
        "title": {"color": ink},
        "view": {"stroke": "transparent"},
    }
    if isinstance(themed.get("config"), dict):
        merged = dict(base_cfg)
        merged.update(themed["config"])
        themed["config"] = merged
    else:
        themed["config"] = base_cfg
    st.vega_lite_chart(df, themed, **kwargs)
