"""Test kontrak Iterative HITL: agregasi HITL, sampling D_U2 disjoint, dataset multi-sumber, ablasi 5-baris."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from src.config import CLASS_NAMES, ProjectPaths
from src.data.gold_dataset import (
    GoldBox,
    GoldFrame,
    load_curated_hitl_as_gold_frames,
    merge_gold_and_hitl_train,
)
from src.data.unlabeled_sampler import sample_unlabeled_train_frames
from src.eval.compare_ablation import plot_ablation_comparison, write_ablation_outputs
from src.student.yolo_trainer import build_multi_source_yolo_dataset

SPLIT = {"bogor-kab-bappenda1": "train", "bogor-kab-pemda2": "val", "bogor-kab-pdam2": "test"}


def _img(path: Path, size=(64, 48)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (20, 20, 20)).save(path)


def _gold(stem: str, cam: str, split: str, root: Path, cls: str = "Standar") -> GoldFrame:
    p = root / "gold" / f"{stem}.png"
    _img(p)
    cid = CLASS_NAMES.index(cls)
    return GoldFrame(stem, cam, split, p, 64, 48, (GoldBox(cls, cid, (5.0, 5.0, 30.0, 30.0)),))


def _hitl_manifest(root: Path, frames: list[dict]) -> Path:
    path = root / "curated.json"
    path.write_text(json.dumps({"status": "complete", "frames": frames}), encoding="utf-8")
    return path


def _rec(root: Path, stem: str, cam: str, split: str = "train", cls: str = "TidakStandar") -> dict:
    rel = f"imgs/{stem}.png"
    _img(root / rel)
    return {
        "frame_stem": stem, "camera_id": cam, "split": split, "image_path": rel, "width": 64, "height": 48,
        "detections": [{"class_id": CLASS_NAMES.index(cls), "class_name": cls, "score": 0.9, "box_xyxy": [4, 4, 40, 40]}],
    }


def test_load_curated_hitl_rejects_non_train_and_merge_deduplicates(tmp_path: Path) -> None:
    ok = _hitl_manifest(tmp_path, [_rec(tmp_path, "h1", "bogor-kab-bappenda1"), _rec(tmp_path, "g1", "bogor-kab-bappenda1")])
    frames = load_curated_hitl_as_gold_frames(ok, tmp_path, SPLIT)
    assert {f.frame_stem for f in frames} == {"h1", "g1"}

    gold_train = [_gold("g1", "bogor-kab-bappenda1", "train", tmp_path)]
    merged, summary = merge_gold_and_hitl_train(gold_train, frames)
    assert len(merged) == 2 and summary["hitl_frames_skipped_duplicate"] == 1

    bad = _hitl_manifest(tmp_path, [_rec(tmp_path, "v1", "bogor-kab-pemda2", split="train")])
    with pytest.raises(ValueError):
        load_curated_hitl_as_gold_frames(bad, tmp_path, SPLIT)


def test_unlabeled_sampler_r2_uses_separate_dir_and_excludes_blocked(tmp_path: Path) -> None:
    root = tmp_path
    (root / "data/config").mkdir(parents=True)
    (root / "data/raw/videos").mkdir(parents=True)
    (root / "data/config/group_split.csv").write_text("camera_id,split\nbogor-kab-bappenda1,train\n", encoding="utf-8")
    (root / "data/config/roi_config.json").write_text("{}", encoding="utf-8")
    stem = "atcs_bogor-kab-bappenda1_20261002_185759"
    writer = cv2.VideoWriter(str(root / f"data/raw/videos/{stem}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (64, 48))
    rng = np.random.default_rng(0)
    for _ in range(400):
        writer.write(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8))
    writer.release()

    paths = ProjectPaths(root)
    blocked = {f"{stem}_frame_000060"}
    out_dir = root / "out_r2"
    manifest = sample_unlabeled_train_frames(
        paths, [], target_frames=6, output_dir=out_dir, extra_blocked_stems=blocked, min_frame_gap=30,
    )
    stems = {r["frame_stem"] for r in manifest["frames"]}
    assert (out_dir / "unlabeled_manifest.json").exists()
    assert stems and not (stems & blocked)
    for s in stems:  # tidak ada frame berdekatan (< gap) dengan frame terblokir
        assert abs(int(s.split("_frame_")[-1]) - 60) >= 30


def test_build_multi_source_dataset_control_and_distilled(tmp_path: Path) -> None:
    gold = {
        "train": [_gold("g1", "bogor-kab-bappenda1", "train", tmp_path)],
        "val": [_gold("v1", "bogor-kab-pemda2", "val", tmp_path)],
        "test": [_gold("t1", "bogor-kab-pdam2", "test", tmp_path)],
    }
    hitl = load_curated_hitl_as_gold_frames(_hitl_manifest(tmp_path, [_rec(tmp_path, "h1", "bogor-kab-bappenda1")]), tmp_path, SPLIT)
    pseudo = {"status": "complete", "frames": [_rec(tmp_path, "p1", "bogor-kab-bappenda1", cls="Standar")]}

    ctrl = build_multi_source_yolo_dataset(gold, tmp_path / "ds_b", hitl_frames=hitl, gold_repeat_factor=2, project_root=tmp_path)
    assert ctrl["train_effective_frames"] == {"gold": 2, "hitl": 1, "pseudo": 0}
    final = build_multi_source_yolo_dataset(
        gold, tmp_path / "ds_c", hitl_frames=hitl, pseudo_manifest=pseudo, gold_repeat_factor=2, project_root=tmp_path
    )
    assert final["train_effective_frames"] == {"gold": 2, "hitl": 1, "pseudo": 1}
    assert len(list((tmp_path / "ds_c/images/train").glob("*.png"))) == 4
    assert len(list((tmp_path / "ds_c/images/val").glob("*.png"))) == 1
    assert len(list((tmp_path / "ds_c/images/test").glob("*.png"))) == 1

    leak = {"status": "complete", "frames": [_rec(tmp_path, "v1", "bogor-kab-bappenda1")]}
    with pytest.raises(ValueError):
        build_multi_source_yolo_dataset(gold, tmp_path / "ds_x", pseudo_manifest=leak, project_root=tmp_path)


def _fake_result(name: str, m: float) -> dict:
    return {
        "model_name": name, "train_data": "x", "val_thresholds": {"Standar": 0.3, "TidakStandar": 0.3},
        "test_metrics": {
            "overall": {"mAP50": m, "precision_macro": m, "recall_macro": m, "f1_macro": m},
            "per_class": [{"class_name": c, "ap50": m} for c in CLASS_NAMES],
        },
        "reflection_audit": {"fp_on_reflection": 1, "reflection_trigger_rate": 0.1},
        "benchmark": {"model_size_mb": 5.0, "fps": 100.0, "ms_per_frame": 10.0},
    }


def test_five_row_ablation_outputs_and_chart(tmp_path: Path) -> None:
    results = [_fake_result(f"Model {i}", 0.1 * (i + 1)) for i in range(5)]
    report = write_ablation_outputs(results, tmp_path)
    assert report.read_text(encoding="utf-8").count("| Model ") >= 5
    assert len(json.loads((tmp_path / "ablation_summary.json").read_text(encoding="utf-8"))) == 5
    chart = plot_ablation_comparison(results, tmp_path / "chart.png")
    assert chart.exists() and chart.stat().st_size > 0


def test_dashboard_and_video_demo_are_valid_python() -> None:
    root = Path(__file__).resolve().parent.parent
    ast.parse((root / "app" / "dashboard.py").read_text(encoding="utf-8"))
    import src.infer.video_demo as vd

    assert callable(vd.run_video_demo_inference)
