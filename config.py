"""Konfigurasi terpusat dashboard CCTV ATCS Kabupaten Bogor.

Semua path dasar, nama ruang kerja, metadata 5 kamera, label/warna model,
serta pembacaan secrets opsional dikumpulkan di sini agar pembaca baru cukup
melihat satu file untuk memahami ruang lingkup aplikasi.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import streamlit as st

APP_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = APP_ROOT.parent
ASSETS_DIR = APP_ROOT / "assets"
ARTIFACTS_DIR = APP_ROOT / "artifacts"

PAGE_TITLE = "Monitoring CCTV Lampu Kendaraan | Kab. Bogor"

# 5 ruang kerja utama (urut tampil di sidebar)
NAV_LANDING = "/0.1  Peta & Ringkasan"
NAV_COMPARE = "/0.2  Multi-Channel Compare"
NAV_VIDEO = "/0.3  Pemantauan Video"
NAV_DATASET = "/0.4  Dataset & Audit"
NAV_STATS = "/0.5  Statistik & Rekomendasi"
NAV_OPTIONS: tuple[str, ...] = (
    NAV_LANDING,
    NAV_COMPARE,
    NAV_VIDEO,
    NAV_DATASET,
    NAV_STATS,
)

# Dua pendekatan pipeline yang ditampilkan di dashboard
APPROACH_ONE_SHOT = "Metode One-Shot Pseudo-Labeling"
APPROACH_KD = "Metode Offline Distillation"

# Label kelas One-Shot (5 kelas) dan KD (2 kelas)
ONE_SHOT_CLASS_LABELS: dict[str, str] = {
    "MobilStandar": "Mobil standar",
    "MobilTidakStandar": "Mobil tidak standar",
    "MotorStandar": "Motor standar",
    "MotorTidakStandar": "Motor tidak standar",
    "PantulanCahaya": "Pantulan cahaya",
}
KD_CLASS_LABELS: dict[str, str] = {
    "Standar": "Standar",
    "TidakStandar": "TidakStandar",
}

# Koordinat GPS asli bersumber dari Laporan_KP_Jeremia/kode_program/group_split.csv.
# Bappenda 1, 2, dan 3 memiliki koordinat metadata identik (-6.484866, 106.835879);
# display_lat/display_lon hanya menggeser marker secara visual agar ketiga pin tetap bisa diklik.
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

CAMERA_IDS: tuple[str, ...] = tuple(c["camera_id"] for c in CAMERA_LOCATIONS)

# Nama file video mentah (raw) untuk pemutaran lokal di popup peta
RAW_VIDEO_FILENAMES: dict[str, str] = {
    "bogor-kab-bappenda1": "atcs_bogor-kab-bappenda1_20261002_185759.mp4",
    "bogor-kab-bappenda2": "atcs_bogor-kab-bappenda2_20261002_190817.mp4",
    "bogor-kab-bappenda3": "atcs_bogor-kab-bappenda3_20261002_191842.mp4",
    "bogor-kab-pdam2": "atcs_bogor-kab-pdam2_20261002_192854.mp4",
    "bogor-kab-pemda2": "atcs_bogor-kab-pemda2_20261002_193906.mp4",
}

# Urutan, label, dan warna terpadu lintas 6 model (1 One-Shot + 5 KD)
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

KD_SHORT_LABELS: dict[str, str] = {
    "teacher_v3": "Teacher v3",
    "student_baseline": "Student Baseline",
    "student_distilled": "Response-Only KD",
    "student_distilled_feature_only": "Feature-Only KD",
    "student_distilled_hybrid": "Hybrid Feature+Response KD",
}
KD_MODEL_PALETTE: dict[str, str] = {
    "Student Baseline": "#8C9298",
    "Response-Only KD": "#5A7285",
    "Feature-Only KD": "#9A7426",
    "Hybrid Feature+Response KD": "#2B5945",
    "Teacher v3": "#1E2124",
}

# Batas keamanan saat menyematkan crop gambar ke iframe pemutar video
MAX_CROP_FILE_BYTES = 160_000
MAX_TOTAL_CROP_BYTES = 6_000_000


def resolve_optional_secret(key: str) -> str:
    """Ambil nilai opsional dari environment variable atau Streamlit Secrets tanpa membocorkan error."""
    env_val = os.environ.get(key, "").strip()
    if env_val:
        return env_val
    try:
        secret_val = str(st.secrets.get(key, "")).strip()
        if secret_val and "<" not in secret_val:
            return secret_val
    except (KeyError, FileNotFoundError):
        pass
    return ""


def resolve_video_base_url() -> str | None:
    """Ambil VIDEO_BASE_URL untuk streaming cloud dari Hugging Face Dataset."""
    raw = resolve_optional_secret("VIDEO_BASE_URL")
    return raw.rstrip("/") if raw else None
