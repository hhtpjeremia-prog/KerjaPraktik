"""Unit test untuk fitur proksi fotometrik 5-kanal, threshold band-pass dua-sisi, dan SSIM."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.photometrics import (
    evaluate_photometric_baselines,
    extract_box_photometrics,
    rgb_to_five_channel,
    rgb_to_hue_degrees,
)
from src.data.roi import compute_ssim


def test_five_channel_representation_and_photometrics() -> None:
    # Citra gelap dengan kotak putih sangat terang (silau) dan kotak biru mencolok (warna non-standar)
    img = np.full((120, 160, 3), 20, dtype=np.uint8)
    img[10:40, 10:40] = (255, 255, 255)  # silau putih
    img[60:90, 80:110] = (20, 60, 255)   # biru menyala

    five = rgb_to_five_channel(img)
    assert five.shape == (120, 160, 5)
    hue = rgb_to_hue_degrees(five[..., :3])

    glare_feat = extract_box_photometrics(five, hue, (10, 10, 40, 40), bg_luminance=0.08)
    assert glare_feat["bloom_ratio"] > 0.95
    assert glare_feat["nonstandard_color_ratio"] == pytest.approx(0.0)

    blue_feat = extract_box_photometrics(five, hue, (80, 60, 110, 90), bg_luminance=0.08)
    assert blue_feat["nonstandard_color_ratio"] > 0.90


def test_two_sided_bandpass_beats_one_sided_when_dim_nonstandard_exists() -> None:
    # Simulasi: Standar di tengah (y_p95 ~ 0.72), TidakStandar punya ekor redup (0.35) & ekor silau (0.98)
    rows = []
    for _ in range(20):
        rows.append({"class_name": "Standar", "y_p95": 0.72, "bloom_ratio": 0.04, "nonstandard_color_ratio": 0.0})
    for _ in range(10):
        rows.append({"class_name": "TidakStandar", "y_p95": 0.35, "bloom_ratio": 0.00, "nonstandard_color_ratio": 0.0})
    for _ in range(10):
        rows.append({"class_name": "TidakStandar", "y_p95": 0.98, "bloom_ratio": 0.40, "nonstandard_color_ratio": 0.0})
    df = pd.DataFrame(rows)
    res = evaluate_photometric_baselines(df, df)
    assert res["two_sided_bandpass"]["val_metrics"]["f1_macro"] > res["one_sided_bloom"]["val_metrics"]["f1_macro"]
    assert res["two_sided_bandpass"]["val_metrics"]["f1_macro"] == pytest.approx(1.0)


def test_ssim_identical_vs_different() -> None:
    rng = np.random.default_rng(42)
    img_a = rng.integers(0, 255, size=(120, 160), dtype=np.uint8)
    img_b = rng.integers(0, 255, size=(120, 160), dtype=np.uint8)
    assert compute_ssim(img_a, img_a) == pytest.approx(1.0, abs=1e-4)
    assert compute_ssim(img_a, img_b) < 0.2
