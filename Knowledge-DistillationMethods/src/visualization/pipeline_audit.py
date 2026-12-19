"""Read-only audit helpers for NB06f pipeline visualizations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.config import CLASS_NAMES, ProjectPaths
from src.data.gold_dataset import GoldFrame, load_all_gold_frames
from src.data.roi import load_roi_config, resolve_roi_polygon


COLORS = {0: (0, 210, 255), 1: (255, 80, 210)}


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def source_video_for(camera_id: str, paths: ProjectPaths) -> Path | None:
    return next(iter(sorted(paths.videos_dir.glob(f"*{camera_id}*.mp4"))), None)


def read_source_frame(camera_id: str, frame_index: int, paths: ProjectPaths) -> Image.Image:
    video = source_video_for(camera_id, paths)
    if video is None:
        raise FileNotFoundError(f"Video sumber untuk kamera {camera_id} tidak ditemukan")
    cap = cv2.VideoCapture(str(video))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, bgr = cap.read()
        if not ok or bgr is None:
            raise RuntimeError(f"Gagal membaca frame {frame_index} dari {video}")
        return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()


def map_crop_box_to_full_frame(
    box: tuple[float, float, float, float],
    camera_id: str,
    full_size: tuple[int, int],
    crop_size: tuple[int, int],
    paths: ProjectPaths,
) -> tuple[int, int, int, int]:
    """Map coordinates in the stored ROI image to the original video frame."""
    fw, fh = full_size
    cw, ch = crop_size
    rois = load_roi_config(paths.roi_config_path)
    polygon = resolve_roi_polygon(rois.get(camera_id), fw, fh)
    if polygon is None:
        left = top = 0
        roi_w, roi_h = fw, fh
    else:
        left = min(p[0] for p in polygon)
        top = min(p[1] for p in polygon)
        roi_w = max(p[0] for p in polygon) - left
        roi_h = max(p[1] for p in polygon) - top
    # Some Gold stores may contain the original frame rather than the ROI crop.
    if abs(cw - fw) <= 2 and abs(ch - fh) <= 2:
        left = top = 0
        roi_w, roi_h = fw, fh
    x1, y1, x2, y2 = box
    vals = (left + x1 * roi_w / max(cw, 1), top + y1 * roi_h / max(ch, 1),
            left + x2 * roi_w / max(cw, 1), top + y2 * roi_h / max(ch, 1))
    return tuple(int(round(v)) for v in vals)


def draw_full_frame_overlay(
    image: Image.Image,
    boxes: list[dict[str, Any]],
    camera_id: str,
    crop_size: tuple[int, int],
    paths: ProjectPaths,
    *,
    title: str,
) -> Image.Image:
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    scale = max(1, round(max(canvas.size) / 900))
    for det in boxes:
        cid = int(det.get("class_id", 0))
        coords = det.get("box_xyxy", det.get("bbox", ()))
        if len(coords) != 4:
            continue
        x1, y1, x2, y2 = map_crop_box_to_full_frame(
            tuple(map(float, coords)), camera_id, canvas.size, crop_size, paths
        )
        color = COLORS.get(cid, (255, 255, 255))
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2 * scale)
        name = det.get("class_name", CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else str(cid))
        score = det.get("score")
        label = str(name) + (f" {float(score):.2f}" if score is not None else "")
        draw.text((x1, max(0, y1 - 14 * scale)), label, fill=color, stroke_width=1, stroke_fill=(0, 0, 0))
    draw.rectangle((0, 0, min(canvas.width, 14 * len(title)), 28), fill=(0, 0, 0))
    draw.text((6, 5), title, fill=(255, 255, 255))
    return canvas


def export_manifest_overlays(
    manifest_path: Path,
    output_dir: Path,
    paths: ProjectPaths,
    *,
    default_split: str | None = None,
) -> dict[str, int]:
    """Export one full-frame image per manifest frame; never edits source artifacts."""
    payload = read_json(manifest_path)
    if payload is None:
        return {"frames": 0, "boxes": 0}
    out = output_dir
    out.mkdir(parents=True, exist_ok=True)
    count_boxes = 0
    count_frames = 0
    for rec in payload.get("frames", []):
        stem = rec.get("frame_stem", "")
        if "_frame_" not in stem:
            continue
        camera = rec.get("camera_id")
        index = int(stem.rsplit("_frame_", 1)[1])
        im_path = paths.root / rec.get("image_path", "")
        if not im_path.is_file():
            continue
        with Image.open(im_path) as im:
            crop_size = im.size
        try:
            full = read_source_frame(camera, index, paths)
            boxes = rec.get("detections", [])
            overlay = draw_full_frame_overlay(
                full, boxes, camera, crop_size, paths,
                title=f"{manifest_path.parent.name} | {rec.get('split', default_split or '?')} | {stem[-18:]}",
            )
            overlay.save(out / f"{stem}.jpg", quality=90)
            count_frames += 1
            count_boxes += len(boxes)
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            print(f"Skip overlay {stem}: {exc}")
    return {"frames": count_frames, "boxes": count_boxes}


def gold_to_records(by_split: dict[str, list[GoldFrame]]) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    for split, frames in by_split.items():
        result[split] = []
        for frame in frames:
            result[split].append({
                "frame_stem": frame.frame_stem, "camera_id": frame.camera_id,
                "split": split, "image_path": str(frame.image_path),
                "width": frame.width, "height": frame.height,
                "detections": [
                    {"class_id": b.class_id, "class_name": b.class_name,
                     "box_xyxy": list(b.box_xyxy), "score": None}
                    for b in frame.boxes
                ],
            })
    return result

