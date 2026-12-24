"""Helper pemformatan angka, p-value, label kamera, dan konversi numerik aman."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd


def safe_int(value: object) -> int | None:
    """Konversi nilai ke int secara aman; kembalikan None jika kosong atau tidak valid."""
    if value is None or pd.isna(value):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def safe_float(value: Any, default: float = 0.0) -> float:
    """Konversi nilai ke float finite; kembalikan default jika NaN/Inf/invalid."""
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def finite_float_or_none(value: Any) -> float | None:
    """Konversi nilai ke float finite atau None jika kosong/NaN/Inf."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def pick_nonempty_value(*values: object) -> str | None:
    """Ambil string pertama yang tidak kosong/NaN."""
    for val in values:
        if val is not None and pd.notna(val):
            text = str(val).strip()
            if text and text.lower() != "nan":
                return text
    return None


def short_camera_label(camera_id: str) -> str:
    """Nama ringkas titik CCTV untuk tabel statistik & grafik."""
    return (
        str(camera_id)
        .replace("bogor-kab-", "")
        .replace("bappenda", "Bappenda ")
        .replace("pdam", "PDAM ")
        .replace("pemda", "Pemda ")
        .strip()
    )


def format_int_id(value: object) -> str:
    """Format bilangan bulat gaya Indonesia (pemisah ribuan titik)."""
    num = safe_int(value)
    if num is None:
        return "n/a"
    return f"{num:,}".replace(",", ".")


def format_decimal(value: object, digits: int = 2, suffix: str = "") -> str:
    """Format angka desimal dengan fallback 'n/a'."""
    num = finite_float_or_none(value)
    if num is None:
        return "n/a"
    return f"{num:.{digits}f}{suffix}"


def format_p_value(value: object) -> str:
    """Format nilai p agar angka sangat kecil terbaca jelas (notasi ilmiah)."""
    num = finite_float_or_none(value)
    if num is None:
        return "n/a"
    if num < 1e-4:
        return f"{num:.2e}"
    return f"{num:.4f}"
