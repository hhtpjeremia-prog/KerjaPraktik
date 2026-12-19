"""Create a self-contained, immutable dataset and documentation bundle for the KP report.

The script reads the canonical shared dataset and annotation manifests. It never modifies
source videos, project datasets, or prior report files. A completed destination is reused;
an incomplete destination is preserved and a new target must be chosen manually.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from src.config import CLASS_NAMES, ProjectPaths  # noqa: E402
from src.data.gold_dataset import load_all_gold_frames  # noqa: E402
from src.data.roi import load_roi_config, resolve_roi_polygon  # noqa: E402


PATHS = ProjectPaths(ROOT)
SOURCE_DATASET = PATHS.outputs_dir / "datasets/shared_split_hitl_v2_1191_345_254"
SHARED_MANIFEST = SOURCE_DATASET / "shared_split_manifest.json"
DESTINATION = HERE / "datasets"
STAGING = HERE / "datasets.partial"

STAGE_DIRS = {
    "gold": "overlay anotasi pertama",
    "teacher_v1": "overlay FM pertama",
    "hitl_v1": "overlay koreksi pertama",
    "teacher_v2": "overlay FM kedua",
    "hitl_v2": "overlay koreksi kedua",
    "combined": "overlay gabungan",
}
STAGE_TITLES = {
    "gold": "Anotasi manual awal",
    "teacher_v1": "Proposal FM putaran 1",
    "hitl_v1": "Koreksi manusia putaran 1",
    "teacher_v2": "Proposal FM putaran 2",
    "hitl_v2": "Koreksi manusia putaran 2",
    "combined": "Dataset gabungan",
}
SPLITS = ("train", "val", "test")
CLASS_COLORS = {0: (0, 200, 83), 1: (255, 23, 68)}  # RGB: green / red


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def box_records_from_gold() -> list[dict[str, Any]]:
    gold = load_all_gold_frames(PATHS)
    rows: list[dict[str, Any]] = []
    for frame in gold["train"]:
        rows.append(
            {
                "stage": "gold",
                "split": "train",
                "frame_stem": frame.frame_stem,
                "camera_id": frame.camera_id,
                "crop_size": (frame.width, frame.height),
                "boxes": [
                    {"class_id": b.class_id, "box_xyxy": list(b.box_xyxy)}
                    for b in frame.boxes
                ],
            }
        )
    expected = {"train": 195, "val": 79, "test": 254}
    actual = {s: len(gold[s]) for s in SPLITS}
    if actual != expected:
        raise RuntimeError(f"Gold frame counts changed: {actual} != {expected}")
    return rows


def manifest_records(path: Path, stage: str) -> list[dict[str, Any]]:
    payload = read_json(path)
    rows = []
    for rec in payload.get("frames", []):
        split = str(rec.get("split", "train"))
        if split not in SPLITS:
            continue
        rows.append(
            {
                "stage": stage,
                "split": split,
                "frame_stem": rec["frame_stem"],
                "camera_id": rec["camera_id"],
                "crop_size": (int(rec["width"]), int(rec["height"])),
                "boxes": [
                    {"class_id": int(d["class_id"]), "box_xyxy": list(d["box_xyxy"])}
                    for d in rec.get("detections", [])
                ],
            }
        )
    return rows


def combined_records(shared: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for split in SPLITS:
        for source in shared["frame_sources"][split]:
            stem = source["frame_stem"]
            image_path = SOURCE_DATASET / "images" / split / f"{stem}.png"
            label_path = SOURCE_DATASET / "labels" / split / f"{stem}.txt"
            if not image_path.is_file() or not label_path.is_file():
                raise FileNotFoundError(f"Dataset source is incomplete: {stem}")
            with Image.open(image_path) as image:
                width, height = image.size
            boxes = []
            for line in label_path.read_text(encoding="utf-8").splitlines():
                values = line.split()
                if len(values) != 5:
                    raise ValueError(f"Malformed YOLO label in {label_path}: {line!r}")
                cid = int(values[0])
                cx, cy, bw, bh = map(float, values[1:])
                boxes.append(
                    {
                        "class_id": cid,
                        "box_xyxy": [
                            (cx - bw / 2) * width,
                            (cy - bh / 2) * height,
                            (cx + bw / 2) * width,
                            (cy + bh / 2) * height,
                        ],
                    }
                )
            rows.append(
                {
                    "stage": "combined",
                    "split": split,
                    "frame_stem": stem,
                    "camera_id": source["camera_id"],
                    "crop_size": (width, height),
                    "boxes": boxes,
                }
            )
    return rows


def frame_index(stem: str) -> int:
    return int(stem.rsplit("_frame_", 1)[1])


def load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        Path(r"C:\Windows\Fonts\arialbd.ttf"),
        Path(r"C:\Windows\Fonts\arial.ttf"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


def map_box_to_full_frame(
    box: list[float], camera_id: str, full_size: tuple[int, int], crop_size: tuple[int, int], rois: dict
) -> tuple[int, int, int, int]:
    fw, fh = full_size
    cw, ch = crop_size
    polygon = resolve_roi_polygon(rois.get(camera_id), fw, fh)
    if polygon is None or (abs(cw - fw) <= 2 and abs(ch - fh) <= 2):
        left, top, roi_w, roi_h = 0, 0, fw, fh
    else:
        left = min(pt[0] for pt in polygon)
        top = min(pt[1] for pt in polygon)
        roi_w = max(pt[0] for pt in polygon) - left
        roi_h = max(pt[1] for pt in polygon) - top
    x1, y1, x2, y2 = map(float, box)
    return tuple(
        int(round(v))
        for v in (
            left + x1 * roi_w / max(cw, 1),
            top + y1 * roi_h / max(ch, 1),
            left + x2 * roi_w / max(cw, 1),
            top + y2 * roi_h / max(ch, 1),
        )
    )


def draw_overlay(
    frame: np.ndarray,
    job: dict[str, Any],
    rois: dict,
) -> Image.Image:
    canvas = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    scale = max(1, round(max(canvas.size) / 700))
    font = load_font(max(12, 13 * scale))
    line_width = max(2, 2 * scale)
    for item in job["boxes"]:
        cid = int(item["class_id"])
        if cid not in CLASS_COLORS:
            continue
        x1, y1, x2, y2 = map_box_to_full_frame(
            list(map(float, item["box_xyxy"])),
            job["camera_id"],
            canvas.size,
            job["crop_size"],
            rois,
        )
        color = CLASS_COLORS[cid]
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)
        label = CLASS_NAMES[cid]
        text_box = draw.textbbox((0, 0), label, font=font, stroke_width=0)
        text_w, text_h = text_box[2] - text_box[0], text_box[3] - text_box[1]
        label_y = max(0, y1 - text_h - 4 * scale)
        draw.rectangle(
            (x1, label_y, x1 + text_w + 8 * scale, label_y + text_h + 4 * scale),
            fill=color,
        )
        draw.text((x1 + 4 * scale, label_y + 2 * scale), label, fill=(255, 255, 255), font=font)
    title = f"{STAGE_TITLES[job['stage']]}  |  {job['split'].upper()}"
    draw.rectangle((0, 0, canvas.width, max(24, 28 * scale)), fill=(18, 26, 36))
    draw.text((8, 5), title, fill=(255, 255, 255), font=font)
    return canvas


def make_flow_figure(path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch
    from matplotlib.path import Path as MplPath

    fig, ax = plt.subplots(figsize=(12.5, 7.6))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 7.6)
    ax.axis("off")

    steps = [
        (0.48, 4.65, 3.35, 1.62, "1. Akuisisi CCTV", "5 kamera · video malam"),
        (4.57, 4.65, 3.35, 1.62, "2. Sampling Frame", "temporal + acak-terstratifikasi\nseed tetap"),
        (8.66, 4.65, 3.35, 1.62, "3. ROI & Deduplikasi", "poligon per kamera\ndHash + SSIM"),
        (0.48, 2.02, 3.35, 1.62, "4. Anotasi Bertahap", "proposal FM → koreksi manusia\n+ kurasi event manual"),
        (4.57, 2.02, 3.35, 1.62, "5. Split Kamera", "train / validasi / test\ntanpa campur kamera"),
        (8.66, 2.02, 3.35, 1.62, "6. Dataset Final", "1.790 frame\nYOLO 2 kelas"),
    ]

    for x, y, w, h, title, desc in steps:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.08,rounding_size=0.16",
                linewidth=1.6,
                edgecolor="#285d78",
                facecolor="#edf5f8",
            )
        )
        ax.text(x + w / 2, y + 1.15, title, ha="center", va="center", fontsize=12.5, weight="bold", color="#102a43")
        ax.text(x + w / 2, y + 0.54, desc, ha="center", va="center", fontsize=10.5, color="#334e68", linespacing=1.35)

    for left, right in (steps[0], steps[1]), (steps[1], steps[2]), (steps[3], steps[4]), (steps[4], steps[5]):
        y_mid = left[1] + left[3] / 2
        x1 = left[0] + left[2] + 0.11
        x2 = right[0] - 0.11
        ax.add_patch(
            FancyArrowPatch(
                (x1, y_mid),
                (x2, y_mid),
                arrowstyle="-|>",
                mutation_scale=16,
                color="#486581",
                lw=2.0,
            )
        )

    # Orthogonal connector from Step 3 (row 1 right) down to Step 4 (row 2 left)
    x_s3 = steps[2][0] + steps[2][2] / 2
    y_s3_bottom = steps[2][1] - 0.10
    x_s4 = steps[3][0] + steps[3][2] / 2
    y_s4_top = steps[3][1] + steps[3][3] + 0.10
    y_mid_gap = (y_s3_bottom + y_s4_top) / 2
    connector = MplPath(
        [(x_s3, y_s3_bottom), (x_s3, y_mid_gap), (x_s4, y_mid_gap), (x_s4, y_s4_top + 0.12)],
        [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO, MplPath.LINETO],
    )
    ax.add_patch(PathPatch(connector, facecolor="none", edgecolor="#486581", lw=2.0, joinstyle="round"))
    ax.add_patch(
        FancyArrowPatch(
            (x_s4, y_s4_top + 0.18),
            (x_s4, y_s4_top),
            arrowstyle="-|>",
            mutation_scale=16,
            color="#486581",
            lw=2.0,
        )
    )

    ax.text(6.25, 7.12, "Alur Penyusunan Dataset Citra Lampu Kendaraan", ha="center", va="center", fontsize=17, weight="bold", color="#102a43")
    ax.text(
        6.25,
        0.86,
        "Kurasi manual dapat mempertahankan frame event yang ditolak oleh batas jarak temporal atau kemiripan;\n"
        "frame tersebut tetap ditinjau manusia sebelum masuk ke dataset final.",
        ha="center",
        va="center",
        fontsize=10.5,
        color="#334e68",
        linespacing=1.4,
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#fff8e8", edgecolor="#d7a747", linewidth=1.4),
    )
    fig.tight_layout()
    fig.savefig(path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def make_logic_flow_figure(path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon
    from matplotlib.path import Path as MplPath

    fig, ax = plt.subplots(figsize=(13, 9.2))
    ax.set_xlim(0, 13.0)
    ax.set_ylim(0, 9.2)
    ax.axis("off")

    def draw_band(x: float, y: float, w: float, h: float, title: str, fc: str, ec: str) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.04,rounding_size=0.16",
                linewidth=1.2,
                edgecolor=ec,
                facecolor=fc,
            )
        )
        ax.text(x + 0.22, y + h - 0.22, title, ha="left", va="center", fontsize=10.5, weight="bold", color="#1e4e68")

    def draw_box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        desc: str = "",
        fc: str = "#edf5f8",
        ec: str = "#285d78",
    ) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.04,rounding_size=0.12",
                linewidth=1.5,
                edgecolor=ec,
                facecolor=fc,
            )
        )
        if desc:
            ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=10.8, weight="bold", color="#102a43")
            ax.text(x + w / 2, y + h * 0.28, desc, ha="center", va="center", fontsize=9.2, color="#334e68", linespacing=1.3)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=10.8, weight="bold", color="#102a43")

    def draw_diamond(cx: float, cy: float, rx: float, ry: float, text: str) -> None:
        pts = [(cx, cy + ry), (cx + rx, cy), (cx, cy - ry), (cx - rx, cy)]
        ax.add_patch(Polygon(pts, closed=True, facecolor="#fff8e8", edgecolor="#c58b1f", linewidth=1.6))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=9.6, weight="bold", color="#4a3410", linespacing=1.25)

    def draw_label(x: float, y: float, text: str, color: str) -> None:
        ax.text(
            x,
            y,
            text,
            ha="center",
            va="center",
            fontsize=9.2,
            weight="bold",
            color=color,
            zorder=5,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=color, linewidth=0.9),
        )

    def draw_arrow(
        p1: tuple[float, float],
        p2: tuple[float, float],
        label: str | None = None,
        label_xy: tuple[float, float] | None = None,
        label_color: str = "#1f2933",
        color: str = "#486581",
    ) -> None:
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=14, color=color, lw=1.8, zorder=2))
        if label:
            lx, ly = label_xy if label_xy else ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)
            draw_label(lx, ly, label, label_color)

    def draw_ortho(
        points: list[tuple[float, float]],
        label: str | None = None,
        label_xy: tuple[float, float] | None = None,
        label_color: str = "#1f2933",
        color: str = "#486581",
    ) -> None:
        codes = [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1)
        ax.add_patch(PathPatch(MplPath(points, codes), facecolor="none", edgecolor=color, lw=1.8, joinstyle="round", zorder=2))
        ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=14, color=color, lw=1.8, zorder=2))
        if label and label_xy:
            draw_label(label_xy[0], label_xy[1], label, label_color)

    ax.text(6.5, 8.86, "Logika Keputusan & Alur Pemrosesan Pipeline Dataset", ha="center", va="center", fontsize=16.5, weight="bold", color="#102a43")

    # Band 1: Sampling & Deduplikasi
    draw_band(0.25, 5.34, 12.50, 3.16, "1. SAMPLING & DEDUPLIKASI", "#f7fafc", "#cbd5e1")
    draw_box(0.45, 7.22, 2.00, 0.88, "Video CCTV & ROI", "5 aliran ATCS\nPoligon ROI kamera")
    draw_diamond(4.55, 7.66, 1.48, 0.56, "Jarak temporal >= ambang\n& dHash/SSIM lolos?")
    draw_box(6.90, 7.26, 2.55, 0.80, "Masuk Pool Kandidat", "Lolos jarak & deduplikasi", fc="#e8f6ef", ec="#2b8a57")

    draw_diamond(4.55, 6.02, 1.42, 0.52, "Kurasi manual:\nmemuat kejadian langka?")
    draw_box(0.55, 5.64, 1.75, 0.76, "Dibuang", "Tidak dipakai", fc="#fdecec", ec="#c0392b")
    draw_box(6.90, 5.64, 2.55, 0.76, "Tetap Dipertahankan", "Masuk kurasi event manual", fc="#e8f6ef", ec="#2b8a57")
    draw_box(10.15, 6.38, 2.35, 0.90, "Pool Frame Terkurasi", "Siap tahap anotasi", fc="#e6f0fa", ec="#2b6cb0")

    draw_arrow((2.50, 7.66), (3.03, 7.66))
    draw_arrow((6.07, 7.66), (6.85, 7.66), label="Ya", label_xy=(6.46, 7.66), label_color="#1b7a43")
    draw_arrow((4.55, 7.08), (4.55, 6.57), label="Tidak", label_xy=(4.55, 6.84), label_color="#b42318")
    draw_arrow((3.10, 6.02), (2.35, 6.02), label="Tidak", label_xy=(2.74, 6.02), label_color="#b42318")
    draw_arrow((6.00, 6.02), (6.85, 6.02), label="Ya", label_xy=(6.43, 6.02), label_color="#1b7a43")
    draw_ortho([(9.50, 7.66), (9.82, 7.66), (9.82, 7.00), (10.11, 7.00)])
    draw_ortho([(9.50, 6.02), (9.82, 6.02), (9.82, 6.66), (10.11, 6.66)])

    # Band 2: Anotasi 3-Tahap
    draw_band(0.25, 3.18, 12.50, 1.88, "2. ANOTASI 3-TAHAP (GOLD + HITL)", "#f7fafc", "#cbd5e1")
    draw_box(0.50, 3.40, 3.50, 1.10, "Anotasi Manual Awal", "528 frame acuan (gold)\nLabel manual oleh anotator")
    draw_box(4.75, 3.40, 3.50, 1.10, "Model Grounding DINO", "Confidence >= tau & NMS\nProposal bounding box otomatis")
    draw_box(9.00, 3.40, 3.50, 1.10, "Koreksi Manual HITL", "Pertahankan / Geser / Ubah Kelas\nHapus / Tambah kotak")

    draw_ortho([(11.325, 6.33), (11.325, 5.19), (3.72, 5.19), (3.72, 4.55)])
    draw_arrow((4.05, 3.95), (4.70, 3.95))
    draw_arrow((8.30, 3.95), (8.95, 3.95))

    # Band 3: Split & Verifikasi
    draw_band(0.25, 0.22, 12.50, 2.66, "3. SPLIT KAMERA & VERIFIKASI", "#f7fafc", "#cbd5e1")
    draw_diamond(2.25, 1.50, 1.38, 0.62, "Kamera test?")
    draw_box(4.85, 1.68, 3.35, 0.82, "Murni Manual Tanpa HITL", "Bappenda 2 & PDAM 2 (254 frame gold)", fc="#f3ecfa", ec="#7b4397")
    draw_box(4.85, 0.46, 3.35, 0.82, "Train / Validasi", "Train: Bappenda 1 & 3 · Val: Pemda 2", fc="#edf5f8", ec="#285d78")
    draw_box(9.05, 0.96, 3.45, 1.08, "Ekspor .txt YOLO 2-Kelas\n& Verifikasi Integritas", "Standar (0), TidakStandar (1) · 1.790 frame", fc="#e8f6ef", ec="#1e6b43")

    draw_ortho([(10.75, 3.35), (10.75, 3.02), (3.72, 3.02), (3.72, 2.38), (2.25, 2.38), (2.25, 2.16)])
    draw_ortho([(3.67, 1.50), (3.98, 1.50), (3.98, 2.09), (4.80, 2.09)], label="Ya", label_xy=(4.36, 2.09), label_color="#1b7a43")
    draw_ortho([(3.67, 1.50), (3.98, 1.50), (3.98, 0.87), (4.80, 0.87)], label="Tidak", label_xy=(4.36, 0.87), label_color="#b42318")
    draw_ortho([(8.25, 2.09), (8.62, 2.09), (8.62, 1.68), (9.00, 1.68)])
    draw_ortho([(8.25, 0.87), (8.62, 0.87), (8.62, 1.32), (9.00, 1.32)])

    fig.tight_layout()
    fig.savefig(path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def make_camera_figure(path: Path, shared: dict[str, Any]) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon

    split_by_camera = {
        "bogor-kab-bappenda1": "train",
        "bogor-kab-bappenda3": "train",
        "bogor-kab-pemda2": "val",
        "bogor-kab-bappenda2": "test",
        "bogor-kab-pdam2": "test",
    }
    camera_labels = {
        "bogor-kab-bappenda1": "Simpang Bappenda 1",
        "bogor-kab-bappenda3": "Simpang Bappenda 3",
        "bogor-kab-pemda2": "Simpang Pemda 2",
        "bogor-kab-bappenda2": "Simpang Bappenda 2",
        "bogor-kab-pdam2": "Simpang PDAM 2",
    }
    split_colors = {"train": "#286a9b", "val": "#b88012", "test": "#8b5aa5"}
    gold = load_all_gold_frames(PATHS)
    sample_by_camera = {}
    for split in SPLITS:
        for frame in gold[split]:
            sample_by_camera.setdefault(frame.camera_id, frame)
    rois = load_roi_config(PATHS.roi_config_path)
    cameras = list(split_by_camera)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, camera in zip(axes.flat, cameras):
        sample = sample_by_camera[camera]
        index = frame_index(sample.frame_stem)
        video = next(PATHS.videos_dir.glob(f"*{camera}*.mp4"))
        cap = cv2.VideoCapture(str(video))
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, bgr = cap.read()
        cap.release()
        if not ok or bgr is None:
            raise RuntimeError(f"Cannot decode representative full frame: {sample.frame_stem}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        ax.imshow(rgb)
        polygon = resolve_roi_polygon(rois.get(camera), w, h)
        if polygon:
            ax.add_patch(MplPolygon(polygon, closed=True, facecolor="#35d07f", edgecolor="#00c853", alpha=0.22, linewidth=2.2))
            ax.plot([p[0] for p in polygon + [polygon[0]]], [p[1] for p in polygon + [polygon[0]]], color="#00c853", linewidth=2.3)
        split = split_by_camera[camera]
        ax.set_title(f"{camera_labels[camera]}\n{split.upper()} · {w} × {h}", color=split_colors[split], fontsize=12, weight="bold")
        ax.axis("off")
    ax = axes.flat[-1]
    ax.axis("off")
    ax.text(0.02, 0.95, "Fungsi setiap split", fontsize=14, weight="bold", transform=ax.transAxes)
    notes = [
        ("TRAIN · 2 kamera", "Bappenda 1 dan 3\nSumber pembelajaran; memberi dua aliran pandang."),
        ("VALIDASI · 1 kamera", "Pemda 2\nDipisahkan dari train untuk pemilihan model/parameter."),
        ("TEST · 2 kamera", "Bappenda 2 dan PDAM 2\nDitahan untuk evaluasi akhir; tidak menjadi data train."),
    ]
    y = 0.78
    for heading, body in notes:
        ax.text(0.02, y, heading, fontsize=11, weight="bold", color="#263238", transform=ax.transAxes)
        ax.text(0.02, y - 0.1, body, fontsize=10, color="#37474f", transform=ax.transAxes, linespacing=1.4)
        y -= 0.29
    ax.text(
        0.02, 0.03,
        "Pemisahan dilakukan menurut ID kamera, bukan secara acak per frame.\n"
        "Metadata koordinat Bappenda 1–3 berimpit; karena itu klaim generalisasi\n"
        "dibatasi pada aliran/kamera yang ditahan, bukan lokasi geografis independen.",
        fontsize=8.4, color="#6b3e2e", transform=ax.transAxes,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff4ee", edgecolor="#d6a08c"),
    )
    fig.suptitle("Lima Aliran CCTV, ROI, dan Penetapan Split", fontsize=17, weight="bold", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_stage_figure(path: Path, shared: dict[str, Any]) -> None:
    import matplotlib.pyplot as plt

    categories = ["Anotasi\nawal", "FM\nputaran 1", "Koreksi\nputaran 1", "FM\nputaran 2", "Koreksi\nputaran 2", "Dataset\nfinal"]
    stages = [
        {"train": 195, "val": 79, "test": 254},
        {"train": 278, "val": 0, "test": 0},
        {"train": 277, "val": 0, "test": 0},
        {"train": 726, "val": 266, "test": 0},
        {"train": 719, "val": 266, "test": 0},
        shared["split_frame_counts"],
    ]
    colors = {"train": "#357da1", "val": "#e0a52b", "test": "#8b5aa5"}
    fig, ax = plt.subplots(figsize=(13, 6.3))
    xs = np.arange(len(categories))
    bottoms = np.zeros(len(categories))
    for split in SPLITS:
        vals = np.array([row.get(split, 0) for row in stages])
        ax.bar(xs, vals, bottom=bottoms, color=colors[split], label=split.title(), width=0.66)
        for x, value, bottom in zip(xs, vals, bottoms):
            if value >= 50:
                ax.text(x, bottom + value / 2, f"{value:,}".replace(",", "."), ha="center", va="center", color="white", fontsize=9, weight="bold")
        bottoms += vals
    for x, total in zip(xs, bottoms):
        ax.text(x, total + 24, f"n={int(total):,}".replace(",", "."), ha="center", fontsize=9, weight="bold")
    ax.set_xticks(xs, categories)
    ax.set_ylabel("Jumlah frame")
    ax.set_title("Jumlah Frame pada Setiap Tahap Anotasi dan Agregasi", fontsize=15, weight="bold")
    ax.legend(ncol=3, loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.text(
        0.5, -0.18,
        "Jumlah antar-tahap tidak dijumlahkan karena proposal dan hasil koreksi merujuk frame yang sama. "
        "Anotasi awal pada overlay menampilkan 195 frame train sesuai cakupan visualisasi.",
        ha="center", va="top", transform=ax.transAxes, fontsize=8.8, color="#4b5563",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_box_figure(path: Path, shared: dict[str, Any]) -> None:
    import matplotlib.pyplot as plt

    names = ["Standar", "TidakStandar"]
    split_colors = {"train": "#357da1", "val": "#e0a52b", "test": "#8b5aa5"}
    x = np.arange(len(names))
    width = 0.23
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    for k, split in enumerate(SPLITS):
        vals = [shared["split_summaries"][split]["boxes"][name] for name in names]
        bars = ax.bar(x + (k - 1) * width, vals, width, label=split.title(), color=split_colors[split])
        ax.bar_label(bars, fmt=lambda value: f"{int(value):,}".replace(",", "."), padding=3, fontsize=9)
    ax.set_xticks(x, names)
    ax.set_ylabel("Jumlah bounding box")
    ax.set_title("Komposisi Bounding Box pada Dataset Final", fontsize=15, weight="bold")
    ax.legend(ncol=3)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def finalize_staging(shared: dict[str, Any]) -> dict[str, Any]:
    """Finish a previously preserved staging directory without regenerating its assets."""
    expected = {"train": 1191, "val": 345, "test": 254}
    stage_counts = {stage: {} for stage in STAGE_DIRS}
    for stage, folder in STAGE_DIRS.items():
        for split in SPLITS:
            path = STAGING / "overlay" / folder / split
            stage_counts[stage][split] = sum(p.is_file() for p in path.glob("*.jpg"))
    expected_stage = {
        "gold": {"train": 195, "val": 0, "test": 0},
        "teacher_v1": {"train": 278, "val": 0, "test": 0},
        "hitl_v1": {"train": 277, "val": 0, "test": 0},
        "teacher_v2": {"train": 726, "val": 266, "test": 0},
        "hitl_v2": {"train": 719, "val": 266, "test": 0},
        "combined": expected,
    }
    if stage_counts != expected_stage:
        raise RuntimeError(f"Partial overlay counts do not match source manifests: {stage_counts}")
    image_counts, label_counts = {}, {}
    for split in SPLITS:
        image_counts[split] = sum(p.is_file() for p in (STAGING / "images" / split).iterdir())
        label_counts[split] = sum(p.is_file() for p in (STAGING / "labels" / split).iterdir())
        if image_counts[split] != expected[split] or label_counts[split] != expected[split]:
            raise RuntimeError(f"Partial dataset counts do not match manifests for {split}")

    source_rows = [
        box_records_from_gold(),
        manifest_records(PATHS.pseudo_dir / "pseudo_manifest.json", "teacher_v1"),
        manifest_records(PATHS.pseudo_dir / "curated_pseudo_manifest.json", "hitl_v1"),
        manifest_records(PATHS.pseudo_hitl_v2_dir / "pseudo_manifest_hitl_v2.json", "teacher_v2"),
        manifest_records(PATHS.pseudo_hitl_v2_dir / "curated_pseudo_manifest_v2.json", "hitl_v2"),
        combined_records(shared),
    ]
    stage_box_counts = {stage: {split: 0 for split in SPLITS} for stage in STAGE_DIRS}
    for records in source_rows:
        for row in records:
            stage_box_counts[row["stage"]][row["split"]] += len(row["boxes"])

    figures = STAGING / "figures"
    figure_builders = [
        ("fig01_alur_dataset.png", lambda p: make_flow_figure(p)),
        ("fig01b_logika_pipeline.png", lambda p: make_logic_flow_figure(p)),
        ("fig02_kamera_roi_split.png", lambda p: make_camera_figure(p, shared)),
        ("fig03_jumlah_frame_tahapan.png", lambda p: make_stage_figure(p, shared)),
        ("fig04_distribusi_bbox_final.png", lambda p: make_box_figure(p, shared)),
    ]
    for name, builder in figure_builders:
        destination = figures / name
        if not destination.is_file():
            builder(destination)

    summary = {
        "status": "complete",
        "source_description": "Five public ATCS traffic-camera video streams recorded in Bogor on 2 October 2026; final shared, camera-grouped dataset.",
        "classes": [{"id": 0, "name": "Standar"}, {"id": 1, "name": "TidakStandar"}],
        "split_target_percent": {"train": 65, "val": 20, "test": 15},
        "split_actual": {
            split: {
                "frames": expected[split],
                "percent": round(100 * expected[split] / sum(expected.values()), 2),
                "boxes": shared["split_summaries"][split]["boxes"],
                "sources": dict(Counter(row["source"] for row in shared["frame_sources"][split])),
                "cameras": dict(Counter(row["camera_id"] for row in shared["frame_sources"][split])),
            }
            for split in SPLITS
        },
        "sampling": {
            "manual_curated_gold_frames": 528,
            "manual_event_override": "Operator-selected frame may bypass minimum temporal spacing and dHash proximity rejection; the frame is retained for human annotation.",
            "automatic_batches": [
                {"batch": "initial training pool", "minimum_gap_frames": 30, "dhash_reject_distance_lte": 4, "ssim_reject_value_gte": 0.92, "seeded_stratified": True},
                {"batch": "second training pool", "minimum_gap_frames": 6, "dhash_reject_distance_lte": 2, "ssim_reject_value_gte": 0.965, "seeded_stratified": True},
                {"batch": "validation pool", "minimum_gap_frames": 8, "dhash_reject_distance_lte": 2, "ssim_reject_value_gte": 0.95, "seeded_stratified": True},
            ],
            "ssim_input": "Grayscale ROI crops resized to 160 x 120; evaluated after dHash on the previous retained candidate.",
        },
        "stage_frame_counts": stage_counts,
        "stage_box_counts": stage_box_counts,
        "image_files": image_counts,
        "label_files": label_counts,
        "label_format": "One YOLO row per box: class_id x_center y_center width height; coordinates normalized to the ROI image dimensions.",
        "overlay_colors": {"Standar": "#00C853", "TidakStandar": "#FF1744"},
        "overlay_scope": "Full source frames with boxes mapped from ROI coordinates; documentation only.",
        "camera_split": {
            "train": ["Simpang Bappenda 1", "Simpang Bappenda 3"],
            "val": ["Simpang Pemda 2"],
            "test": ["Simpang Bappenda 2", "Simpang PDAM 2"],
            "test_policy": "Gold-only; no HITL v2 or automatic pseudo-labels are included.",
        },
        "figures": [f"figures/{name}" for name, _ in figure_builders],
    }
    manifest_path = STAGING / "dataset_bundle_manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"Preserving existing bundle manifest: {manifest_path}")
    manifest_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    readme = STAGING / "README.txt"
    if not readme.exists():
        readme.write_text(
            "DATASET DOKUMENTASI KERJA PRAKTEK\n\n"
            "Isi paket:\n"
            "- images/: citra crop ROI untuk split train, val, test.\n"
            "- labels/: anotasi YOLO untuk citra yang namanya sama.\n"
            "- overlay/: frame CCTV utuh dengan bounding box; untuk dokumentasi visual.\n"
            "- figures/: visual pipeline, ROI/split, tahapan anotasi, dan komposisi kelas.\n"
            "- data.yaml: konfigurasi dataset YOLO dua kelas.\n"
            "- dataset_bundle_manifest.json: jumlah, sumber split, kelas, dan parameter sampling.\n\n"
            "Format label: class_id x_center y_center width height, koordinat ternormalisasi.\n"
            "Warna overlay: Standar hijau (#00C853), TidakStandar merah (#FF1744).\n"
            "Frame test berisi ground truth manual dan tidak dicampur dengan train/validasi.\n",
            encoding="utf-8",
        )
    os.replace(STAGING, DESTINATION)
    print(f"[OK] Preserved staging assets finalized at: {DESTINATION}")
    return summary


def copy_dataset_files() -> dict[str, Any]:
    source_manifest = read_json(SHARED_MANIFEST)
    expected = {"train": 1191, "val": 345, "test": 254}
    if source_manifest.get("split_frame_counts") != expected:
        raise RuntimeError(f"Unexpected shared split sizes: {source_manifest.get('split_frame_counts')}")
    if source_manifest.get("pseudo_du2_included") is not False:
        raise RuntimeError("Final report dataset unexpectedly includes the later pseudo set.")
    if DESTINATION.exists():
        manifest = DESTINATION / "dataset_bundle_manifest.json"
        if manifest.is_file():
            print(f"[SKIP] Completed report dataset bundle already exists: {DESTINATION}")
            return read_json(manifest)
        raise FileExistsError(f"Preserving existing/incomplete destination: {DESTINATION}")
    if STAGING.exists():
        return finalize_staging(read_json(SHARED_MANIFEST))
    if not SOURCE_DATASET.is_dir():
        raise FileNotFoundError(f"Shared dataset not found: {SOURCE_DATASET}")

    STAGING.mkdir()
    for split in SPLITS:
        (STAGING / "images" / split).mkdir(parents=True)
        (STAGING / "labels" / split).mkdir(parents=True)
        for folder in STAGE_DIRS.values():
            (STAGING / "overlay" / folder / split).mkdir(parents=True)
    figures = STAGING / "figures"
    figures.mkdir()

    image_counts = {}
    label_counts = {}
    for split in SPLITS:
        for kind in ("images", "labels"):
            src = SOURCE_DATASET / kind / split
            dst = STAGING / kind / split
            for file in sorted(src.iterdir()):
                if file.is_file():
                    shutil.copy2(file, dst / file.name)
        image_counts[split] = sum(p.is_file() for p in (STAGING / "images" / split).iterdir())
        label_counts[split] = sum(p.is_file() for p in (STAGING / "labels" / split).iterdir())
        if image_counts[split] != expected[split] or label_counts[split] != expected[split]:
            raise RuntimeError(f"File count mismatch for {split}: images={image_counts[split]}, labels={label_counts[split]}")

    (STAGING / "data.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "nc: 2\nnames:\n  0: Standar\n  1: TidakStandar\n",
        encoding="utf-8",
    )
    shared = source_manifest
    jobs: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    stage_rows = [
        box_records_from_gold(),
        manifest_records(PATHS.pseudo_dir / "pseudo_manifest.json", "teacher_v1"),
        manifest_records(PATHS.pseudo_dir / "curated_pseudo_manifest.json", "hitl_v1"),
        manifest_records(PATHS.pseudo_hitl_v2_dir / "pseudo_manifest_hitl_v2.json", "teacher_v2"),
        manifest_records(PATHS.pseudo_hitl_v2_dir / "curated_pseudo_manifest_v2.json", "hitl_v2"),
        combined_records(shared),
    ]
    expected_stage = {
        "gold": {"train": 195, "val": 0, "test": 0},
        "teacher_v1": {"train": 278, "val": 0, "test": 0},
        "hitl_v1": {"train": 277, "val": 0, "test": 0},
        "teacher_v2": {"train": 726, "val": 266, "test": 0},
        "hitl_v2": {"train": 719, "val": 266, "test": 0},
        "combined": expected,
    }
    stage_counts: dict[str, dict[str, int]] = {s: {sp: 0 for sp in SPLITS} for s in STAGE_DIRS}
    stage_box_counts: dict[str, dict[str, int]] = {s: {sp: 0 for sp in SPLITS} for s in STAGE_DIRS}
    for rows in stage_rows:
        for row in rows:
            stage, split = row["stage"], row["split"]
            if row["camera_id"] not in {"bogor-kab-bappenda1", "bogor-kab-bappenda2", "bogor-kab-bappenda3", "bogor-kab-pdam2", "bogor-kab-pemda2"}:
                raise ValueError(f"Unknown camera in overlay source: {row['camera_id']}")
            index = frame_index(row["frame_stem"])
            jobs[(row["camera_id"], index)].append(row)
            stage_counts[stage][split] += 1
            stage_box_counts[stage][split] += len(row["boxes"])
    if stage_counts != expected_stage:
        raise RuntimeError(f"Overlay source counts differ from verified manifests: {stage_counts}")

    rois = load_roi_config(PATHS.roi_config_path)
    videos = {
        camera: next(PATHS.videos_dir.glob(f"*{camera}*.mp4"))
        for camera in expected_stage and sorted({cam for cam, _ in jobs})
    }
    total_jobs = len(jobs)
    done = 0
    for camera in sorted(videos):
        camera_jobs = sorted((idx, rows) for (cam, idx), rows in jobs.items() if cam == camera)
        cap = cv2.VideoCapture(str(videos[camera]))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open source video for {camera}")
        try:
            for index, rows in camera_jobs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise RuntimeError(f"Cannot decode {camera} frame {index}")
                for row in rows:
                    out = draw_overlay(frame, row, rois)
                    dest = STAGING / "overlay" / STAGE_DIRS[row["stage"]] / row["split"] / f"{row['frame_stem']}.jpg"
                    if dest.exists():
                        raise FileExistsError(dest)
                    out.save(dest, format="JPEG", quality=92, optimize=True)
                done += 1
                if done % 300 == 0 or done == total_jobs:
                    print(f"Overlay {done}/{total_jobs} unique frames", flush=True)
        finally:
            cap.release()

    make_flow_figure(figures / "fig01_alur_dataset.png")
    make_logic_flow_figure(figures / "fig01b_logika_pipeline.png")
    make_camera_figure(figures / "fig02_kamera_roi_split.png", shared)
    make_stage_figure(figures / "fig03_jumlah_frame_tahapan.png", shared)
    make_box_figure(figures / "fig04_distribusi_bbox_final.png", shared)

    summary = {
        "status": "complete",
        "source_description": "Five public ATCS traffic-camera video streams recorded in Bogor on 2 October 2026; final shared, camera-grouped dataset.",
        "classes": [{"id": 0, "name": "Standar"}, {"id": 1, "name": "TidakStandar"}],
        "split_target_percent": {"train": 65, "val": 20, "test": 15},
        "split_actual": {
            split: {
                "frames": expected[split],
                "percent": round(100 * expected[split] / sum(expected.values()), 2),
                "boxes": shared["split_summaries"][split]["boxes"],
                "sources": dict(Counter(row["source"] for row in shared["frame_sources"][split])),
                "cameras": dict(Counter(row["camera_id"] for row in shared["frame_sources"][split])),
            }
            for split in SPLITS
        },
        "sampling": {
            "manual_curated_gold_frames": 528,
            "manual_event_override": "Operator-selected frame may bypass minimum temporal spacing and dHash proximity rejection; the frame is retained for human annotation.",
            "automatic_batches": [
                {"batch": "initial training pool", "minimum_gap_frames": 30, "dhash_reject_distance_lte": 4, "ssim_reject_value_gte": 0.92, "seeded_stratified": True},
                {"batch": "second training pool", "minimum_gap_frames": 6, "dhash_reject_distance_lte": 2, "ssim_reject_value_gte": 0.965, "seeded_stratified": True},
                {"batch": "validation pool", "minimum_gap_frames": 8, "dhash_reject_distance_lte": 2, "ssim_reject_value_gte": 0.95, "seeded_stratified": True},
            ],
            "ssim_input": "Grayscale ROI crops resized to 160 x 120; evaluated after dHash on the previous retained candidate.",
        },
        "stage_frame_counts": stage_counts,
        "stage_box_counts": stage_box_counts,
        "image_files": image_counts,
        "label_files": label_counts,
        "label_format": "One YOLO row per box: class_id x_center y_center width height; coordinates normalized to the ROI image dimensions.",
        "overlay_colors": {"Standar": "#00C853", "TidakStandar": "#FF1744"},
        "overlay_scope": "Full source frames with boxes mapped from ROI coordinates; documentation only.",
        "camera_split": {
            "train": ["Simpang Bappenda 1", "Simpang Bappenda 3"],
            "val": ["Simpang Pemda 2"],
            "test": ["Simpang Bappenda 2", "Simpang PDAM 2"],
            "test_policy": "Gold-only; no HITL v2 or automatic pseudo-labels are included.",
        },
        "figures": [
            "figures/fig01_alur_dataset.png",
            "figures/fig01b_logika_pipeline.png",
            "figures/fig02_kamera_roi_split.png",
            "figures/fig03_jumlah_frame_tahapan.png",
            "figures/fig04_distribusi_bbox_final.png",
        ],
    }
    (STAGING / "dataset_bundle_manifest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (STAGING / "README.txt").write_text(
        "DATASET DOKUMENTASI KERJA PRAKTEK\n\n"
        "Isi paket:\n"
        "- images/: citra crop ROI untuk split train, val, test.\n"
        "- labels/: anotasi YOLO untuk citra yang namanya sama.\n"
        "- overlay/: frame CCTV utuh dengan bounding box; untuk dokumentasi visual.\n"
        "- figures/: visual pipeline, ROI/split, tahapan anotasi, dan komposisi kelas.\n"
        "- data.yaml: konfigurasi dataset YOLO dua kelas.\n"
        "- dataset_bundle_manifest.json: jumlah, sumber split, kelas, dan parameter sampling.\n\n"
        "Format label: class_id x_center y_center width height, koordinat ternormalisasi.\n"
        "Warna overlay: Standar hijau (#00C853), TidakStandar merah (#FF1744).\n"
        "Frame test tetap berisi ground truth manual dan tidak dicampur dengan train/validasi.\n",
        encoding="utf-8",
    )
    os.replace(STAGING, DESTINATION)
    print(f"[OK] Report dataset bundle created: {DESTINATION}")
    print(json.dumps(summary["stage_frame_counts"], indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    copy_dataset_files()
