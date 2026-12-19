"""Unit test untuk store atomik HITL NB06b, provenance box, dan export manifest terkurasi."""

from __future__ import annotations

import json
from pathlib import Path

from src.distill.hitl_curator import (
    export_curated_manifest,
    init_or_load_hitl_store,
    save_hitl_store_atomic,
    summarise_hitl_store,
)


def test_hitl_store_init_resume_and_export_provenance(tmp_path: Path) -> None:
    pseudo_path = tmp_path / "pseudo_manifest.json"
    store_path = tmp_path / "hitl_store.json"
    curated_path = tmp_path / "curated_pseudo_manifest.json"

    pseudo_payload = {
        "status": "complete",
        "frames": [
            {
                "frame_stem": "f1",
                "camera_id": "bogor-kab-bappenda1",
                "split": "train",
                "image_path": "outputs/datasets/unlabeled_train/images/f1.png",
                "width": 640,
                "height": 480,
                "detections": [
                    {"class_id": 1, "class_name": "TidakStandar", "score": 0.34, "box_xyxy": [10, 10, 50, 50]},
                    {"class_id": 1, "class_name": "TidakStandar", "score": 0.31, "box_xyxy": [80, 80, 120, 120]},
                ],
            },
            {
                "frame_stem": "f2",
                "camera_id": "bogor-kab-bappenda3",
                "split": "train",
                "image_path": "outputs/datasets/unlabeled_train/images/f2.png",
                "width": 640,
                "height": 480,
                "detections": [
                    {"class_id": 0, "class_name": "Standar", "score": 0.28, "box_xyxy": [20, 20, 60, 60]},
                ],
            },
        ],
    }
    pseudo_path.write_text(json.dumps(pseudo_payload), encoding="utf-8")

    # 1. Inisialisasi store dari NB06
    store = init_or_load_hitl_store(pseudo_path, store_path)
    assert store_path.exists()
    assert len(store["frames"]) == 2

    # 2. Simulasi aksi kurasi di f1: flip box 0 -> Standar (edited), hapus box 1, tambah 1 manual, mark reviewed
    f1 = store["frames"]["f1"]
    f1["boxes"][0]["class_name"] = "Standar"
    f1["boxes"][0]["source"] = "edited"
    f1["boxes"][1]["deleted"] = True
    f1["boxes"].append({"box_xyxy": [200, 200, 250, 250], "class_name": "TidakStandar", "score": 1.0, "source": "manual", "deleted": False})
    f1["reviewed"] = True
    save_hitl_store_atomic(store, store_path)

    # 3. Reload (resume) tidak boleh menimpa f1 yang sudah direview!
    reloaded = init_or_load_hitl_store(pseudo_path, store_path)
    assert reloaded["frames"]["f1"]["reviewed"] is True
    assert reloaded["frames"]["f1"]["boxes"][0]["class_name"] == "Standar"

    stats = summarise_hitl_store(reloaded)
    assert stats["reviewed_frames"] == 1
    assert stats["pending_frames"] == 1
    assert stats["deleted_boxes"] == 1
    assert stats["active_boxes_by_source"] == {"pseudo": 1, "edited": 1, "manual": 1}

    # 4. Export reviewed-only -> hanya f1 yang masuk
    exp_strict = export_curated_manifest(reloaded, curated_path, include_unreviewed_as_pseudo=False)
    assert exp_strict["summary"]["exported_frames"] == 1
    assert exp_strict["summary"]["boxes_by_class"] == {"Standar": 1, "TidakStandar": 1}

    # 5. Export hybrid -> f1 (reviewed) + f2 (unreviewed pseudo) masuk
    curated_hybrid_path = tmp_path / "curated_hybrid_manifest.json"
    exp_hybrid = export_curated_manifest(reloaded, curated_hybrid_path, include_unreviewed_as_pseudo=True)
    assert exp_hybrid["summary"]["exported_frames"] == 2
    assert exp_hybrid["summary"]["boxes_by_class"] == {"Standar": 2, "TidakStandar": 1}


def test_hitl_curator_app_review_hotkey_drag_click_and_label_toggle(tmp_path: Path) -> None:
    """Regresi bug Matplotlib 3.11 RectangleSelector ('_corner_order' saat tekan 'r' lalu klik) + toggle label."""
    from types import SimpleNamespace

    import matplotlib
    from PIL import Image

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.config import ProjectPaths
    from src.distill.hitl_curator import HitlCuratorApp

    img_dir = tmp_path / "imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    for stem in ("f1", "f2"):
        Image.new("RGB", (200, 150), (10, 10, 10)).save(img_dir / f"{stem}.png")

    pseudo_path = tmp_path / "pseudo_manifest.json"
    store_path = tmp_path / "hitl_store.json"
    pseudo_payload = {
        "status": "complete",
        "frames": [
            {
                "frame_stem": "f1",
                "camera_id": "bogor-kab-bappenda1",
                "split": "train",
                "image_path": "imgs/f1.png",
                "width": 200,
                "height": 150,
                "detections": [
                    {"class_id": 1, "class_name": "TidakStandar", "score": 0.35, "box_xyxy": [10, 10, 60, 60]},
                ],
            },
            {
                "frame_stem": "f2",
                "camera_id": "bogor-kab-bappenda3",
                "split": "train",
                "image_path": "imgs/f2.png",
                "width": 200,
                "height": 150,
                "detections": [
                    {"class_id": 0, "class_name": "Standar", "score": 0.29, "box_xyxy": [20, 20, 80, 80]},
                ],
            },
        ],
    }
    pseudo_path.write_text(json.dumps(pseudo_payload), encoding="utf-8")

    app = HitlCuratorApp(ProjectPaths(root=tmp_path), store_path, pseudo_path)
    try:
        assert len(app.ax.texts) == 1

        # Toggle label OFF via tombol & hotkey 'l' -> tidak ada text di atas bbox
        app.toggle_labels()
        assert app.show_labels is False
        assert len(app.ax.texts) == 0
        app._on_key_press(SimpleNamespace(key="l"))
        assert app.show_labels is True
        assert len(app.ax.texts) == 1

        # Tekan 'n' -> hanya pindah frame berikutnya TANPA menandai reviewed!
        app._on_key_press(SimpleNamespace(key="n"))
        assert app.store["frames"]["f1"]["reviewed"] is False
        assert app._current_entry()["frame_stem"] == "f2"
        app._on_key_press(SimpleNamespace(key="p"))
        assert app._current_entry()["frame_stem"] == "f1"

        # Tekan 'r' (review + next) lalu 'p' -> harus masih bisa traceback ke f1!
        app._on_key_press(SimpleNamespace(key="r"))
        assert app.store["frames"]["f1"]["reviewed"] is True
        assert app._current_entry()["frame_stem"] == "f2"
        app._on_key_press(SimpleNamespace(key="p"))
        assert app._current_entry()["frame_stem"] == "f1"
        app._on_key_press(SimpleNamespace(key="n"))
        assert app._current_entry()["frame_stem"] == "f2"

        # Simulasi klik di dalam box (20..80, 20..80)
        app._on_mouse_press(SimpleNamespace(button=1, inaxes=app.ax, xdata=40.0, ydata=40.0, x=100.0, y=100.0))
        app._on_mouse_release(SimpleNamespace(button=1, inaxes=app.ax, xdata=40.0, ydata=40.0, x=101.0, y=101.0))
        assert app.selected_box_idx == 0

        # Simulasi drag untuk membuat box manual baru
        app._on_mouse_press(SimpleNamespace(button=1, inaxes=app.ax, xdata=100.0, ydata=50.0, x=200.0, y=120.0))
        app._on_mouse_move(SimpleNamespace(button=1, inaxes=app.ax, xdata=160.0, ydata=110.0, x=280.0, y=200.0))
        app._on_mouse_release(SimpleNamespace(button=1, inaxes=app.ax, xdata=160.0, ydata=110.0, x=280.0, y=200.0))
        assert len(app.store["frames"]["f2"]["boxes"]) == 2
        assert app.store["frames"]["f2"]["boxes"][1]["source"] == "manual"
    finally:
        plt.close(app.fig)
