"""Satu sumber kebenaran konfigurasi proyek, taksonomi 2-kelas, split kamera, dan path relatif."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Taksonomi 2 kelas aktif (revisi dosen) — identik di Gold, Teacher (Grounding DINO), dan Student (YOLO11n).
CLASS_NAMES: tuple[str, ...] = (
    "Standar",
    "TidakStandar",
)
CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
ID_TO_CLASS: dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}

# Pemetaan otomatis dari label anotasi mentah 5-kelas di `annotations.json` -> kontrak 2-kelas aktif.
# `PantulanCahaya` dipetakan ke `None` (menjadi Background saat training/deteksi,
# dan tetap disimpan terpisah untuk audit Reflection-FP Rate pada evaluasi).
RAW_ANNOTATION_TO_ACTIVE_CLASS: dict[str, str | None] = {
    "Standar": "Standar",
    "TidakStandar": "TidakStandar",
    "MobilStandar": "Standar",
    "MotorStandar": "Standar",
    "MobilTidakStandar": "TidakStandar",
    "MotorTidakStandar": "TidakStandar",
    "PantulanCahaya": None,
}
REFLECTION_ANNOTATION_CLASS = "PantulanCahaya"

# Status anotasi sementara — tidak pernah menjadi kelas model.
PENDING_CLASS_NAME = "BelumDitentukan"

# Prompt disjoint 100% (tanpa token bersama) untuk Grounding DINO-tiny.
# Format lowercase bertitik sesuai dokumentasi Grounding DINO (`build_label_maps`).
# Kelas TidakStandar mencakup sinyal silau, redup, maupun warna non-standar.
DINO_PROMPTS_BY_CLASS: dict[str, str] = {
    "Standar": "normal headlight",
    "TidakStandar": "glaring dim colored lamp",
}
DINO_PROMPT_PHRASES: tuple[str, ...] = tuple(DINO_PROMPTS_BY_CLASS[name] for name in CLASS_NAMES)
DINO_COMBINED_PROMPT: str = ". ".join(DINO_PROMPT_PHRASES) + "."

# Default split per kamera (anti-leakage). Sumber kanonis tetap `data/config/group_split.csv`.
DEFAULT_SPLIT_BY_CAMERA: dict[str, str] = {
    "bogor-kab-bappenda1": "train",
    "bogor-kab-bappenda2": "test",
    "bogor-kab-bappenda3": "train",
    "bogor-kab-pdam2": "test",
    "bogor-kab-pemda2": "val",
}

# Parameter preprocessing ROI & dedup
MAX_CROP_SIDE = 640
DEDUP_HASH_SIZE = (9, 8)
DEDUP_HAMMING_THRESHOLD = 4
UNLABELED_MIN_FRAME_GAP = 30

# Seed global untuk reproduktibilitas
DEFAULT_SEED = 20261127


@dataclass(frozen=True)
class ProjectPaths:
    """Seluruh path proyek diturunkan dari `root` (tanpa path absolut mesin tertentu)."""

    root: Path = PROJECT_ROOT

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def videos_dir(self) -> Path:
        return self.data_dir / "raw" / "videos"

    @property
    def roi_config_path(self) -> Path:
        return self.data_dir / "config" / "roi_config.json"

    @property
    def group_split_path(self) -> Path:
        return self.data_dir / "config" / "group_split.csv"

    @property
    def gold_train_val_dir(self) -> Path:
        return self.data_dir / "gold" / "train_val"

    @property
    def gold_test_dir(self) -> Path:
        return self.data_dir / "gold" / "test"

    @property
    def outputs_dir(self) -> Path:
        return self.root / "outputs"

    @property
    def gold_yolo_dir(self) -> Path:
        return self.outputs_dir / "datasets" / "gold_yolo"

    @property
    def unlabeled_dir(self) -> Path:
        return self.outputs_dir / "datasets" / "unlabeled_train"

    @property
    def distilled_yolo_dir(self) -> Path:
        return self.outputs_dir / "datasets" / "distilled_yolo"

    @property
    def teacher_dir(self) -> Path:
        return self.outputs_dir / "teacher_dino"

    @property
    def pseudo_dir(self) -> Path:
        return self.outputs_dir / "pseudo_labels"

    @property
    def baseline_student_dir(self) -> Path:
        return self.outputs_dir / "student_baseline_yolo11n"

    @property
    def distilled_student_dir(self) -> Path:
        return self.outputs_dir / "student_distilled_yolo11n"

    @property
    def distilled_student_kd_v2_dir(self) -> Path:
        return self.outputs_dir / "student_distilled_yolo11n_kd_v2"

    @property
    def supervised_matched_student_dir(self) -> Path:
        return self.outputs_dir / "student_supervised_hitl_pseudo_yolo11n"

    @property
    def supervised_matched_student_v2_dir(self) -> Path:
        return self.outputs_dir / "student_supervised_hitl_pseudo_yolo11n_v2"

    @property
    def supervised_matched_student_v3_dir(self) -> Path:
        return self.outputs_dir / "student_supervised_hitl_pseudo_yolo11n_v3"

    @property
    def ablation_dir(self) -> Path:
        return self.outputs_dir / "ablation"

    # --- Round 2 (Iterative HITL) ---
    @property
    def curated_hitl_manifest_path(self) -> Path:
        return self.pseudo_dir / "curated_pseudo_manifest.json"

    @property
    def teacher_r2_dir(self) -> Path:
        return self.outputs_dir / "teacher_dino_r2"

    @property
    def unlabeled_r2_dir(self) -> Path:
        return self.outputs_dir / "datasets" / "unlabeled_train_r2"

    @property
    def pseudo_r2_dir(self) -> Path:
        return self.outputs_dir / "pseudo_labels_r2"

    @property
    def hitl_student_yolo_dir(self) -> Path:
        return self.outputs_dir / "datasets" / "gold_plus_hitl_yolo"

    @property
    def hitl_student_dir(self) -> Path:
        return self.outputs_dir / "student_hitl_yolo11n"

    @property
    def distilled_r2_yolo_dir(self) -> Path:
        return self.outputs_dir / "datasets" / "distilled_r2_yolo"

    # --- Round 2 HITL v2 (Val + Train expansion) ---
    @property
    def unlabeled_val_r2_dir(self) -> Path:
        return self.outputs_dir / "datasets" / "unlabeled_val_r2"

    @property
    def pseudo_hitl_v2_dir(self) -> Path:
        return self.outputs_dir / "pseudo_labels_hitl_v2"

    @property
    def curated_hitl_v2_manifest_path(self) -> Path:
        return self.pseudo_hitl_v2_dir / "curated_pseudo_manifest_v2.json"

    @property
    def hitl_v2_store_path(self) -> Path:
        return self.pseudo_hitl_v2_dir / "hitl_store_v2.json"

    @property
    def video_demo_dir(self) -> Path:
        return self.outputs_dir / "nb09_video_demo"


def map_raw_annotation_class(raw_class_name: str) -> str | None:
    """Petakan kelas anotasi mentah ke kelas aktif 2-kelas (`None` untuk `PantulanCahaya`/background)."""
    if raw_class_name not in RAW_ANNOTATION_TO_ACTIVE_CLASS:
        raise ValueError(f"Kelas anotasi tidak dikenal: {raw_class_name!r}")
    return RAW_ANNOTATION_TO_ACTIVE_CLASS[raw_class_name]


def load_split_by_camera(group_split_path: Path | None = None) -> dict[str, str]:
    """Baca peta kamera -> split dari `group_split.csv` dan validasi integritasnya."""
    path = group_split_path or ProjectPaths().group_split_path
    if not path.exists():
        return dict(DEFAULT_SPLIT_BY_CAMERA)
    mapping: dict[str, str] = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            camera_id = row["camera_id"].strip()
            split_name = row["split"].strip()
            if split_name not in {"train", "val", "test"}:
                raise ValueError(f"Split tidak dikenal untuk {camera_id}: {split_name!r}")
            if camera_id in mapping and mapping[camera_id] != split_name:
                raise ValueError(f"Kamera {camera_id} muncul di dua split berbeda.")
            mapping[camera_id] = split_name
    if not mapping:
        raise ValueError(f"group_split.csv kosong: {path}")
    return mapping


def to_relative_posix(path: Path, root: Path = PROJECT_ROOT) -> str:
    """Simpan path selalu relatif terhadap root proyek agar portabel antar mesin."""
    return path.resolve().relative_to(root.resolve()).as_posix()
