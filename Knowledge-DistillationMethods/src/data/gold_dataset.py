"""Loader kanonis anotasi manual (mapping otomatis ke 2-kelas aktif) dan eksportir dataset YOLO."""

from __future__ import annotations

import csv
import json
import os
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from src.artifact_safety import load_complete_manifest, refuse_partial_output_dir

from src.config import (
    CLASS_NAMES,
    CLASS_TO_ID,
    REFLECTION_ANNOTATION_CLASS,
    ProjectPaths,
    load_split_by_camera,
    map_raw_annotation_class,
    to_relative_posix,
)


@dataclass(frozen=True)
class GoldBox:
    class_name: str
    class_id: int
    box_xyxy: tuple[float, float, float, float]


@dataclass(frozen=True)
class GoldFrame:
    frame_stem: str
    camera_id: str
    split: str
    image_path: Path
    width: int
    height: int
    boxes: tuple[GoldBox, ...]
    # Koordinat pantulan cahaya dari anotasi mentah (tidak dilatih; khusus audit Reflection-FP).
    reflection_boxes: tuple[tuple[float, float, float, float], ...] = ()


def camera_id_from_stem(frame_stem: str) -> str:
    """Ekstrak `camera_id` dari format `atcs_<camera_id>_<YYYYMMDD>_<HHMMSS>_frame_<NNNNNN>`."""
    parts = frame_stem.split("_")
    if len(parts) < 2:
        raise ValueError(f"Format frame_stem tidak dikenal: {frame_stem!r}")
    return parts[1]


def frame_number_from_stem(frame_stem: str) -> int:
    """Ekstrak nomor frame integer dari akhiran `_frame_<NNNNNN>`."""
    marker = "_frame_"
    if marker not in frame_stem:
        raise ValueError(f"Nomor frame tidak ditemukan di stem: {frame_stem!r}")
    return int(frame_stem.split(marker)[-1])


def _load_single_store(
    store_dir: Path,
    allowed_splits: set[str],
    split_by_camera: dict[str, str],
) -> list[GoldFrame]:
    store_path = store_dir / "annotations.json"
    images_dir = store_dir / "images"
    if not store_path.exists():
        raise FileNotFoundError(f"Annotation store tidak ditemukan: {store_path}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Direktori gambar gold tidak ditemukan: {images_dir}")

    payload = json.loads(store_path.read_text(encoding="utf-8"))
    frames_map: dict = payload.get("frames", {})
    records: list[GoldFrame] = []

    for frame_stem in sorted(frames_map):
        entry = frames_map[frame_stem]
        if not entry.get("reviewed"):
            continue
        image_path = images_dir / f"{frame_stem}.png"
        if not image_path.exists():
            continue
        camera_id = camera_id_from_stem(frame_stem)
        split = split_by_camera.get(camera_id)
        if split is None:
            raise ValueError(f"Kamera {camera_id} tidak terdaftar di group_split.csv")
        if split not in allowed_splits:
            raise ValueError(
                f"Kebocoran split terdeteksi! Frame {frame_stem} (kamera {camera_id}, split {split}) "
                f"ditemukan di {store_dir}, padahal hanya mengizinkan {sorted(allowed_splits)}."
            )

        with Image.open(image_path) as img:
            width, height = img.size

        valid_boxes: list[GoldBox] = []
        reflection_boxes: list[tuple[float, float, float, float]] = []
        for raw_box in entry.get("boxes", []):
            if raw_box.get("deleted"):
                continue
            raw_class = raw_box.get("class_name", "")
            active_class = map_raw_annotation_class(raw_class)

            x1, y1, x2, y2 = [float(v) for v in raw_box["box"]]
            x1 = max(0.0, min(float(width), x1))
            y1 = max(0.0, min(float(height), y1))
            x2 = max(0.0, min(float(width), x2))
            y2 = max(0.0, min(float(height), y2))
            if x2 - x1 < 1.0 or y2 - y1 < 1.0:
                continue

            if active_class is None:
                if raw_class == REFLECTION_ANNOTATION_CLASS:
                    reflection_boxes.append((x1, y1, x2, y2))
                continue

            valid_boxes.append(
                GoldBox(
                    class_name=active_class,
                    class_id=CLASS_TO_ID[active_class],
                    box_xyxy=(x1, y1, x2, y2),
                )
            )

        records.append(
            GoldFrame(
                frame_stem=frame_stem,
                camera_id=camera_id,
                split=split,
                image_path=image_path,
                width=width,
                height=height,
                boxes=tuple(valid_boxes),
                reflection_boxes=tuple(reflection_boxes),
            )
        )
    return records


def load_all_gold_frames(paths: ProjectPaths | None = None) -> dict[str, list[GoldFrame]]:
    """Muat seluruh frame gold (train, val, test) dengan validasi anti-leakage lintas kamera."""
    paths = paths or ProjectPaths()
    split_by_camera = load_split_by_camera(paths.group_split_path)

    train_val_frames = _load_single_store(
        paths.gold_train_val_dir,
        allowed_splits={"train", "val"},
        split_by_camera=split_by_camera,
    )
    test_frames = _load_single_store(
        paths.gold_test_dir,
        allowed_splits={"test"},
        split_by_camera=split_by_camera,
    )

    by_split: dict[str, list[GoldFrame]] = {"train": [], "val": [], "test": []}
    for frame in train_val_frames + test_frames:
        by_split[frame.split].append(frame)

    assert_no_camera_or_frame_leakage(by_split)
    return by_split


def assert_no_camera_or_frame_leakage(by_split: dict[str, list[GoldFrame]]) -> None:
    """Pastikan tidak ada kamera maupun frame yang muncul di lebih dari satu split."""
    cameras_by_split = {
        split: {f.camera_id for f in frames} for split, frames in by_split.items()
    }
    stems_by_split = {
        split: {f.frame_stem for f in frames} for split, frames in by_split.items()
    }
    splits = ("train", "val", "test")
    for i, split_a in enumerate(splits):
        for split_b in splits[i + 1 :]:
            cam_overlap = cameras_by_split[split_a] & cameras_by_split[split_b]
            if cam_overlap:
                raise ValueError(
                    f"Kebocoran kamera antara {split_a} dan {split_b}: {sorted(cam_overlap)}"
                )
            stem_overlap = stems_by_split[split_a] & stems_by_split[split_b]
            if stem_overlap:
                raise ValueError(
                    f"Kebocoran frame antara {split_a} dan {split_b}: {len(stem_overlap)} frame"
                )


def load_curated_hitl_as_gold_frames(
    manifest_path: Path,
    project_root: Path,
    split_by_camera: dict[str, str] | None = None,
    *,
    allowed_splits: set[str] | None = None,
) -> list[GoldFrame]:
    """Muat `curated_pseudo_manifest.json` hasil NB06b/NB06d sebagai `GoldFrame`.

    Args:
        allowed_splits: Set split yang diizinkan. Default `{"train"}` (backward-compatible).
                        Untuk HITL v2, gunakan `{"train", "val"}`.
    """
    valid_splits = allowed_splits if allowed_splits is not None else {"train"}
    known_splits = {"train", "val", "test"}
    if not valid_splits or not valid_splits <= known_splits:
        raise ValueError(f"allowed_splits must be a non-empty subset of {known_splits}: {valid_splits}")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest HITL belum ada: {manifest_path}. Jalankan Cell Export di NB06b/NB06d.")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("status") != "complete":
        raise ValueError(f"Manifest HITL belum berstatus complete: {manifest_path}")
    split_map = split_by_camera or load_split_by_camera()

    frames: list[GoldFrame] = []
    for rec in payload.get("frames", []):
        stem = rec["frame_stem"]
        camera_id = rec["camera_id"]
        frame_split = rec.get("split", "train")
        cam_split = split_map.get(camera_id)
        if frame_split not in known_splits or cam_split not in known_splits:
            raise ValueError(f"Unknown HITL/camera split for {stem}: frame={frame_split!r}, camera={cam_split!r}")
        if frame_split != cam_split:
            raise ValueError(
                f"HITL split disagrees with camera split (anti-leakage): "
                f"{stem} ({camera_id}, frame={frame_split}, camera={cam_split})"
            )
        if frame_split not in valid_splits:
            continue
        image_path = project_root / rec["image_path"]
        if not image_path.exists():
            raise FileNotFoundError(f"Gambar frame HITL tidak ditemukan: {image_path}")
        width, height = int(rec["width"]), int(rec["height"])
        boxes: list[GoldBox] = []
        for det in rec.get("detections", []):
            cname = det["class_name"]
            if cname not in CLASS_TO_ID:
                raise ValueError(f"Kelas HITL tidak valid di {stem}: {cname!r}")
            x1, y1, x2, y2 = [float(v) for v in det["box_xyxy"]]
            x1, x2 = max(0.0, min(float(width), x1)), max(0.0, min(float(width), x2))
            y1, y2 = max(0.0, min(float(height), y1)), max(0.0, min(float(height), y2))
            if x2 - x1 < 1.0 or y2 - y1 < 1.0:
                continue
            boxes.append(GoldBox(class_name=cname, class_id=CLASS_TO_ID[cname], box_xyxy=(x1, y1, x2, y2)))
        if not boxes:
            continue
        frames.append(
            GoldFrame(
                frame_stem=stem,
                camera_id=camera_id,
                split=frame_split,
                image_path=image_path,
                width=width,
                height=height,
                boxes=tuple(boxes),
            )
        )
    return frames


def merge_gold_and_hitl_train(
    gold_train: list[GoldFrame], hitl_frames: list[GoldFrame]
) -> tuple[list[GoldFrame], dict]:
    """Gabungkan Gold train + frame HITL tanpa duplikasi stem (Gold diprioritaskan)."""
    gold_stems = {f.frame_stem for f in gold_train}
    extra = [f for f in hitl_frames if f.frame_stem not in gold_stems]
    merged = list(gold_train) + extra

    def _count(frames: list[GoldFrame]) -> dict[str, int]:
        counter = Counter(b.class_name for f in frames for b in f.boxes)
        return {name: int(counter[name]) for name in CLASS_NAMES}

    summary = {
        "gold_frames": len(gold_train),
        "hitl_frames_added": len(extra),
        "hitl_frames_skipped_duplicate": len(hitl_frames) - len(extra),
        "merged_frames": len(merged),
        "gold_boxes": _count(list(gold_train)),
        "hitl_boxes": _count(extra),
        "merged_boxes": _count(merged),
    }
    return merged, summary


def xyxy_to_yolo_line(box: GoldBox, width: int, height: int) -> str:
    x1, y1, x2, y2 = box.box_xyxy
    cx = ((x1 + x2) / 2.0) / width
    cy = ((y1 + y2) / 2.0) / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height
    return f"{box.class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def link_or_copy(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if src.resolve() == dst.resolve():
            return "same_file"
        raise FileExistsError(
            f"Refusing to replace existing dataset image: {dst}. "
            "Build into a new output_dir to preserve prior artifacts."
        )
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def write_yolo_data_yaml(dataset_dir: Path, yaml_path: Path | None = None) -> Path:
    """Tulis `data.yaml` 2-kelas (`Standar`, `TidakStandar`) untuk train, val, dan test."""
    target = yaml_path or (dataset_dir / "data.yaml")
    lines = [
        f"path: {dataset_dir.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        f"nc: {len(CLASS_NAMES)}",
        "names:",
        *[f"  {idx}: {name}" for idx, name in enumerate(CLASS_NAMES)],
    ]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def export_gold_yolo_dataset(
    by_split: dict[str, list[GoldFrame]],
    output_dir: Path,
    *,
    project_root: Path | None = None,
) -> dict:
    """Ekspor seluruh gold set (train, val, test) ke struktur YOLO 2-kelas yang bersih."""
    existing_manifest_path = output_dir / "dataset_manifest.json"
    existing = load_complete_manifest(existing_manifest_path)
    if existing is not None:
        return existing
    refuse_partial_output_dir(output_dir, existing_manifest_path)
    assert_no_camera_or_frame_leakage(by_split)
    root = project_root or ProjectPaths().root

    for split_name in ("train", "val", "test"):
        img_dir = output_dir / "images" / split_name
        lbl_dir = output_dir / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for stale in img_dir.glob("*.png"):
            stale.unlink()
        for stale in lbl_dir.glob("*.txt"):
            stale.unlink()
        (output_dir / "labels" / f"{split_name}.cache").unlink(missing_ok=True)

    summary_by_split: dict[str, dict] = {}
    audit_rows: list[dict] = []

    for split_name in ("train", "val", "test"):
        frames = by_split[split_name]
        class_counter: Counter[str] = Counter()
        camera_counter: Counter[str] = Counter()
        reflection_total = 0

        for frame in frames:
            dst_img = output_dir / "images" / split_name / f"{frame.frame_stem}.png"
            dst_lbl = output_dir / "labels" / split_name / f"{frame.frame_stem}.txt"
            link_or_copy(frame.image_path, dst_img)
            lines = [xyxy_to_yolo_line(box, frame.width, frame.height) for box in frame.boxes]
            dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

            camera_counter[frame.camera_id] += 1
            reflection_total += len(frame.reflection_boxes)
            for box in frame.boxes:
                class_counter[box.class_name] += 1

            audit_rows.append(
                {
                    "frame_stem": frame.frame_stem,
                    "camera_id": frame.camera_id,
                    "split": split_name,
                    "width": frame.width,
                    "height": frame.height,
                    "box_count": len(frame.boxes),
                    "reflection_background_boxes": len(frame.reflection_boxes),
                    "label_source": "human_gold",
                }
            )

        summary_by_split[split_name] = {
            "frames": len(frames),
            "cameras": dict(sorted(camera_counter.items())),
            "total_boxes": sum(class_counter.values()),
            "class_counts": {name: int(class_counter[name]) for name in CLASS_NAMES},
            "reflection_boxes_as_background": reflection_total,
        }

    yaml_path = write_yolo_data_yaml(output_dir)
    audit_csv = output_dir / "split_audit.csv"
    with audit_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "frame_stem",
                "camera_id",
                "split",
                "width",
                "height",
                "box_count",
                "reflection_background_boxes",
                "label_source",
            ],
        )
        writer.writeheader()
        writer.writerows(audit_rows)

    manifest = {
        "status": "complete",
        "class_names": list(CLASS_NAMES),
        "reflection_policy": "background_negative_with_eval_audit",
        "data_yaml": to_relative_posix(yaml_path, root),
        "split_audit_csv": to_relative_posix(audit_csv, root),
        "splits": summary_by_split,
    }
    (output_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest
