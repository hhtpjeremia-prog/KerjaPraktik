"""Analisis proksi fotometrik 5-kanal (R, G, B, Y, S) & kalibrasi threshold dua-sisi (band-pass).

Catatan ilmiah (CIE TN 004:2016):
Nilai luminance relatif Y, bloom ratio, glare contrast, dan color ratio dihitung dari piksel citra CCTV
sebagai *proksi fotometrik berbasis gambar*, BUKAN konversi eksak satuan lumen/candela fisik.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from PIL import Image

from src.data.gold_dataset import GoldFrame

EPS = 1e-6


@dataclass(frozen=True)
class BandPassThreshold:
    """Batas operasional dua-sisi: Standar berada di dalam rentang aman [y_low, y_high] & warna legal."""

    y_p95_low: float
    y_p95_high: float
    bloom_high: float
    color_high: float
    train_f1_nonstandard: float
    train_f1_macro: float


def rgb_to_five_channel(rgb_uint8: np.ndarray) -> np.ndarray:
    """Konversi citra RGB uint8 (H, W, 3) menjadi representasi 5 kanal float32 [0, 1]: (R, G, B, Y, S).

    - Kanal 0..2: R, G, B ternormalisasi [0, 1]
    - Kanal 3: Relative Luminance ITU-R BT.709: Y = 0.2126 R + 0.7152 G + 0.0722 B
    - Kanal 4: Saturation HSV: S = (max - min) / (max + eps)
    """
    rgb = np.asarray(rgb_uint8, dtype=np.float32) / 255.0
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Citra RGB harus HxWx3, didapat {rgb.shape}")
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    sat = (cmax - cmin) / np.maximum(cmax, EPS)
    return np.stack((r, g, b, y, sat), axis=-1).astype(np.float32)


def rgb_to_hue_degrees(rgb_float: np.ndarray) -> np.ndarray:
    """Hitung sudut Hue dalam derajat [0, 360) dari citra RGB float [0, 1]."""
    r, g, b = rgb_float[..., 0], rgb_float[..., 1], rgb_float[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    hue = np.zeros_like(cmax, dtype=np.float32)
    nonzero = delta > EPS
    r_mask = nonzero & (cmax == r)
    g_mask = nonzero & (cmax == g)
    b_mask = nonzero & (cmax == b)
    hue[r_mask] = (60.0 * (((g[r_mask] - b[r_mask]) / delta[r_mask]) % 6.0))
    hue[g_mask] = (60.0 * (((b[g_mask] - r[g_mask]) / delta[g_mask]) + 2.0))
    hue[b_mask] = (60.0 * (((r[b_mask] - g[b_mask]) / delta[b_mask]) + 4.0))
    return hue % 360.0


def extract_box_photometrics(
    five_ch: np.ndarray,
    hue_deg: np.ndarray,
    box_xyxy: tuple[float, float, float, float],
    *,
    bg_luminance: float,
    bloom_y_thresh: float = 0.85,
    clipped_y_thresh: float = 0.95,
    color_sat_min: float = 0.35,
    color_val_min: float = 0.30,
    legal_yellow_hue_range: tuple[float, float] = (20.0, 70.0),
) -> dict[str, float]:
    """Ekstrak fitur proksi fotometrik dari satu bbox pada citra 5-kanal (R, G, B, Y, S)."""
    h_img, w_img = five_ch.shape[:2]
    x1 = max(0, min(w_img - 1, int(round(box_xyxy[0]))))
    y1 = max(0, min(h_img - 1, int(round(box_xyxy[1]))))
    x2 = max(x1 + 1, min(w_img, int(round(box_xyxy[2]))))
    y2 = max(y1 + 1, min(h_img, int(round(box_xyxy[3]))))

    crop5 = five_ch[y1:y2, x1:x2]
    crop_h = hue_deg[y1:y2, x1:x2]
    y_ch = crop5[..., 3]
    s_ch = crop5[..., 4]
    v_ch = crop5[..., :3].max(axis=-1)

    y_mean = float(y_ch.mean())
    y_p50 = float(np.quantile(y_ch, 0.50))
    y_p95 = float(np.quantile(y_ch, 0.95))
    y_max = float(y_ch.max())
    bloom_ratio = float((y_ch >= bloom_y_thresh).mean())
    clipped_ratio = float((y_ch >= clipped_y_thresh).mean())
    glare_contrast = float(y_p95 / max(bg_luminance, 0.02))

    # Warna non-standar: piksel cukup jenuh & terang yang hue-nya di luar kuning muda (20..70 deg).
    # (Cahaya putih legal memiliki saturasi rendah S < color_sat_min sehingga otomatis dianggap legal.)
    h_lo, h_hi = legal_yellow_hue_range
    colored_mask = (s_ch >= color_sat_min) & (v_ch >= color_val_min)
    non_legal_hue = (crop_h < h_lo) | (crop_h > h_hi)
    nonstandard_color_ratio = float((colored_mask & non_legal_hue).mean())

    area_px = float((x2 - x1) * (y2 - y1))
    area_ratio = area_px / max(float(w_img * h_img), 1.0)
    return {
        "box_width": float(x2 - x1),
        "box_height": float(y2 - y1),
        "area_px": area_px,
        "area_ratio": area_ratio,
        "bg_luminance": float(bg_luminance),
        "y_mean": y_mean,
        "y_p50": y_p50,
        "y_p95": y_p95,
        "y_max": y_max,
        "s_mean": float(s_ch.mean()),
        "s_p95": float(np.quantile(s_ch, 0.95)),
        "bloom_ratio": bloom_ratio,
        "clipped_ratio": clipped_ratio,
        "glare_contrast": glare_contrast,
        "nonstandard_color_ratio": nonstandard_color_ratio,
    }


def build_photometric_table(
    frames: list[GoldFrame],
    *,
    include_reflections: bool = True,
) -> pd.DataFrame:
    """Bangun DataFrame fitur proksi fotometrik untuk seluruh box pada daftar `GoldFrame`."""
    rows: list[dict] = []
    for frame in frames:
        with Image.open(frame.image_path) as img:
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        five_ch = rgb_to_five_channel(rgb)
        hue_deg = rgb_to_hue_degrees(five_ch[..., :3])
        # Latar jalan (non-hitam di dalam polygon ROI) sebagai referensi auto-exposure lokal
        y_full = five_ch[..., 3]
        valid_pixels = y_full[y_full > 0.01]
        bg_lum = float(np.median(valid_pixels)) if valid_pixels.size > 0 else float(np.median(y_full))

        for box in frame.boxes:
            feats = extract_box_photometrics(five_ch, hue_deg, box.box_xyxy, bg_luminance=bg_lum)
            rows.append(
                {
                    "frame_stem": frame.frame_stem,
                    "camera_id": frame.camera_id,
                    "split": frame.split,
                    "class_name": box.class_name,
                    "x1": box.box_xyxy[0],
                    "y1": box.box_xyxy[1],
                    "x2": box.box_xyxy[2],
                    "y2": box.box_xyxy[3],
                    **feats,
                }
            )
        if include_reflections:
            for rbox in frame.reflection_boxes:
                feats = extract_box_photometrics(five_ch, hue_deg, rbox, bg_luminance=bg_lum)
                rows.append(
                    {
                        "frame_stem": frame.frame_stem,
                        "camera_id": frame.camera_id,
                        "split": frame.split,
                        "class_name": "PantulanCahaya",
                        "x1": rbox[0],
                        "y1": rbox[1],
                        "x2": rbox[2],
                        "y2": rbox[3],
                        **feats,
                    }
                )
    return pd.DataFrame(rows)


def _binary_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    p1 = tp / max(tp + fp, 1)
    r1 = tp / max(tp + fn, 1)
    f1_1 = 2.0 * p1 * r1 / max(p1 + r1, EPS)

    p0 = tn / max(tn + fn, 1)
    r0 = tn / max(tn + fp, 1)
    f1_0 = 2.0 * p0 * r0 / max(p0 + r0, EPS)

    acc = (tp + tn) / max(len(y_true), 1)
    return {
        "accuracy": round(acc, 4),
        "precision_TidakStandar": round(p1, 4),
        "recall_TidakStandar": round(r1, 4),
        "f1_TidakStandar": round(f1_1, 4),
        "precision_Standar": round(p0, 4),
        "recall_Standar": round(r0, 4),
        "f1_Standar": round(f1_0, 4),
        "f1_macro": round(0.5 * (f1_0 + f1_1), 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def predict_bandpass_rule(df: pd.DataFrame, rule: BandPassThreshold) -> np.ndarray:
    """Prediksi biner (1=TidakStandar, 0=Standar) memakai aturan rentang dua-sisi + warna."""
    too_dim = df["y_p95"].to_numpy() < rule.y_p95_low
    too_bright = (df["y_p95"].to_numpy() >= rule.y_p95_high) | (df["bloom_ratio"].to_numpy() >= rule.bloom_high)
    off_color = df["nonstandard_color_ratio"].to_numpy() >= rule.color_high
    return (too_dim | too_bright | off_color).astype(np.int64)


def fit_bandpass_threshold(train_df: pd.DataFrame) -> BandPassThreshold:
    """Kalibrasi threshold dua-sisi (redup + silau + warna) pada split `train` untuk memaksimalkan Macro-F1."""
    sub = train_df[train_df["class_name"].isin(["Standar", "TidakStandar"])].copy()
    if sub.empty:
        raise ValueError("Data train kosong untuk kalibrasi threshold fotometrik.")
    y_true = (sub["class_name"] == "TidakStandar").astype(np.int64).to_numpy()

    y_low_grid = [0.0, 0.30, 0.45, 0.55, 0.65]
    y_high_grid = [0.80, 0.88, 0.94, 0.98, 1.05]
    bloom_grid = [0.05, 0.12, 0.20, 0.30, 0.45, 1.05]
    color_grid = [0.05, 0.15, 0.30, 1.05]

    best_rule: BandPassThreshold | None = None
    best_score = (-1.0, -1.0)

    for yl in y_low_grid:
        for yh in y_high_grid:
            if yh <= yl:
                continue
            for bh in bloom_grid:
                for ch in color_grid:
                    cand = BandPassThreshold(yl, yh, bh, ch, 0.0, 0.0)
                    preds = predict_bandpass_rule(sub, cand)
                    m = _binary_classification_metrics(y_true, preds)
                    key = (m["f1_macro"], m["f1_TidakStandar"])
                    if key > best_score:
                        best_score = key
                        best_rule = BandPassThreshold(
                            y_p95_low=yl,
                            y_p95_high=yh,
                            bloom_high=bh,
                            color_high=ch,
                            train_f1_nonstandard=m["f1_TidakStandar"],
                            train_f1_macro=m["f1_macro"],
                        )
    assert best_rule is not None
    return best_rule


def evaluate_photometric_baselines(train_df: pd.DataFrame, val_df: pd.DataFrame) -> dict:
    """Bandingkan threshold 1-sisi (bloom saja) vs threshold 2-sisi (redup + silau + warna) pada `val`."""
    tr = train_df[train_df["class_name"].isin(["Standar", "TidakStandar"])].copy()
    va = val_df[val_df["class_name"].isin(["Standar", "TidakStandar"])].copy()
    y_tr = (tr["class_name"] == "TidakStandar").astype(np.int64).to_numpy()
    y_va = (va["class_name"] == "TidakStandar").astype(np.int64).to_numpy()

    # 1. Baseline 1-sisi (hanya bloom_ratio >= tau)
    best_bloom_tau = 0.15
    best_one_f1 = -1.0
    for tau in np.arange(0.02, 0.60, 0.02):
        m = _binary_classification_metrics(y_tr, (tr["bloom_ratio"].to_numpy() >= tau).astype(np.int64))
        if m["f1_macro"] > best_one_f1:
            best_one_f1 = m["f1_macro"]
            best_bloom_tau = round(float(tau), 3)
    one_side_val = _binary_classification_metrics(y_va, (va["bloom_ratio"].to_numpy() >= best_bloom_tau).astype(np.int64))

    # 2. Baseline 2-sisi band-pass (redup + silau + warna)
    bp_rule = fit_bandpass_threshold(tr)
    bp_val = _binary_classification_metrics(y_va, predict_bandpass_rule(va, bp_rule))

    return {
        "one_sided_bloom": {
            "bloom_threshold": best_bloom_tau,
            "train_f1_macro": round(best_one_f1, 4),
            "val_metrics": one_side_val,
        },
        "two_sided_bandpass": {
            "rule": {
                "y_p95_low": bp_rule.y_p95_low,
                "y_p95_high": bp_rule.y_p95_high,
                "bloom_high": bp_rule.bloom_high,
                "color_high": bp_rule.color_high,
            },
            "train_f1_macro": bp_rule.train_f1_macro,
            "val_metrics": bp_val,
        },
    }
