"""Pengujian integritas data: split anti-leakage, 2-class mapping + reflection audit, ROI crop, dan dHash."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.config import (
    CLASS_NAMES,
    DINO_PROMPT_PHRASES,
    ProjectPaths,
    load_split_by_camera,
    map_raw_annotation_class,
)
from src.data.gold_dataset import (
    GoldFrame,
    assert_no_camera_or_frame_leakage,
    export_gold_yolo_dataset,
    load_all_gold_frames,
)
from src.data.roi import build_roi_crop, difference_hash, hamming_distance


def test_config_two_class_and_disjoint_prompts() -> None:
    """Pastikan kontrak 2 kelas (Standar, TidakStandar) dan prompt DINO 100% tanpa token bersama."""
    assert CLASS_NAMES == ("Standar", "TidakStandar")
    assert len(DINO_PROMPT_PHRASES) == 2
    tokens_0 = set(DINO_PROMPT_PHRASES[0].lower().split())
    tokens_1 = set(DINO_PROMPT_PHRASES[1].lower().split())
    assert tokens_0.isdisjoint(tokens_1), f"Token prompt bertabrakan: {tokens_0 & tokens_1}"

    assert map_raw_annotation_class("MobilStandar") == "Standar"
    assert map_raw_annotation_class("MotorStandar") == "Standar"
    assert map_raw_annotation_class("MobilTidakStandar") == "TidakStandar"
    assert map_raw_annotation_class("MotorTidakStandar") == "TidakStandar"
    assert map_raw_annotation_class("PantulanCahaya") is None


def test_camera_leakage_guard_rejects_overlap() -> None:
    frame_a = GoldFrame("s1", "camA", "train", Path("a.png"), 100, 100, ())
    frame_b = GoldFrame("s2", "camA", "test", Path("b.png"), 100, 100, ())
    with pytest.raises(ValueError, match="Kebocoran kamera"):
        assert_no_camera_or_frame_leakage({"train": [frame_a], "val": [], "test": [frame_b]})


def test_roi_crop_and_dhash() -> None:
    img = Image.fromarray(np.full((480, 640, 3), 120, dtype=np.uint8))
    roi_entry = {"polygon": [[100, 100], [400, 100], [400, 350], [100, 350]]}
    cropped, ox, oy, scale = build_roi_crop(img, roi_entry)
    assert (ox, oy) == (100, 100)
    assert cropped.size == (300, 250)
    assert scale == pytest.approx(1.0)

    h1 = difference_hash(np.zeros((64, 64), dtype=np.uint8))
    h2 = difference_hash(np.zeros((64, 64), dtype=np.uint8))
    assert hamming_distance(h1, h2) == 0


def test_real_gold_dataset_is_clean_two_class_with_reflection_audit(tmp_path: Path) -> None:
    """Verifikasi data gold nyata di `data/gold/` terpetakan bersih ke 2 kelas di train, val, dan test."""
    paths = ProjectPaths()
    if not (paths.gold_train_val_dir / "annotations.json").exists():
        pytest.skip("Data gold lokal belum disalin.")

    split_map = load_split_by_camera(paths.group_split_path)
    assert split_map["bogor-kab-bappenda2"] == "test"
    assert split_map["bogor-kab-pdam2"] == "test"

    gold = load_all_gold_frames(paths)
    assert len(gold["train"]) == 195
    assert len(gold["val"]) == 79
    assert len(gold["test"]) == 254

    manifest = export_gold_yolo_dataset(gold, tmp_path / "gold_yolo", project_root=tmp_path)
    for split_name in ("train", "val", "test"):
        counts = manifest["splits"][split_name]["class_counts"]
        assert set(counts.keys()) == {"Standar", "TidakStandar"}
        assert counts["Standar"] > 0 and counts["TidakStandar"] > 0
        # PantulanCahaya tetap tercatat untuk audit background, tidak hilang dari catatan.
        assert manifest["splits"][split_name]["reflection_boxes_as_background"] > 0

    # Pastikan label test .txt benar-benar 2 kelas (class_id 0..1 saja).
    test_ids: set[int] = set()
    for lbl in (tmp_path / "gold_yolo" / "labels" / "test").glob("*.txt"):
        for line in lbl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                test_ids.add(int(line.split()[0]))
    assert test_ids == {0, 1}
