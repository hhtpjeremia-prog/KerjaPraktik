#!/usr/bin/env python3
"""Build and sync lightweight CV proof & quantification artifacts into deploy_streamlit/artifacts/revisi_kp/."""

from __future__ import annotations

import csv
import json
import shutil
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
from ultralytics import YOLO

KD_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = KD_ROOT.parent
if str(KD_ROOT) not in sys.path:
    sys.path.insert(0, str(KD_ROOT))

from src.config import CLASS_NAMES, DINO_COMBINED_PROMPT, ProjectPaths  # noqa: E402
from src.data.gold_dataset import GoldFrame, load_all_gold_frames  # noqa: E402
from src.eval.compare_ablation import predict_yolo_on_frames  # noqa: E402
from src.eval.metrics import Detection, audit_reflection_false_positives  # noqa: E402
from src.teacher.grounding_dino import decode_dino_span_detections  # noqa: E402

REVISI_KP_DST = REPO_ROOT / "deploy_streamlit" / "artifacts" / "revisi_kp"
NB06_ARTIFACTS_DIR = REPO_ROOT / "deploy_streamlit" / "artifacts" / "nb06"
PRESENTASI_DIR = REPO_ROOT / "Laporan_KP_Jeremia" / "presentasi"
REQUIREMENTS_TXT = REPO_ROOT / "deploy_streamlit" / "requirements.txt"

CAMERAS_ORDER: tuple[tuple[str, str], ...] = (
    ("bogor-kab-bappenda1", "train"),
    ("bogor-kab-bappenda3", "train"),
    ("bogor-kab-pemda2", "val"),
    ("bogor-kab-bappenda2", "test"),
    ("bogor-kab-pdam2", "test"),
)

STUDENT_CHECKPOINTS: dict[str, dict[str, str]] = {
    "student_baseline": {
        "label": "Student Baseline",
        "relpath": "outputs/student_baseline_shared_hitl_v2_yolo11n_cosine_full60_v1/best.pt",
        "run_dir": "student_baseline_shared_hitl_v2_yolo11n_cosine_full60_v1/shared_hitl_v2_supervised_cosine_full60",
    },
    "student_distilled": {
        "label": "Response-Only KD",
        "relpath": "outputs/student_distilled_shared_hitl_v2_yolo11n_fullkd_cosine_full60_v1/best.pt",
        "run_dir": "student_distilled_shared_hitl_v2_yolo11n_fullkd_cosine_full60_v1/shared_hitl_v2_offline_dino_kd_full1191_cosine_full60",
    },
    "student_distilled_feature_only": {
        "label": "Feature-Only KD",
        "relpath": "outputs/student_distilled_feature_only_kd_yolo11n_v1/best.pt",
        "run_dir": "student_distilled_feature_only_kd_yolo11n_v1/shared_hitl_v2_feature_only_kd_full1191_cosine_full60",
    },
    "student_distilled_hybrid": {
        "label": "Hybrid Feature+Response KD",
        "relpath": "outputs/student_distilled_hybrid_feature_kd_yolo11n_v1/best.pt",
        "run_dir": "student_distilled_hybrid_feature_kd_yolo11n_v1/shared_hitl_v2_hybrid_feature_kd_full1191_cosine_full60",
    },
}

TEACHER_CKPT_REL = "outputs/teacher_dino_v3/best_checkpoint"
DATASET_REL = "outputs/datasets/shared_split_hitl_v2_1191_345_254"
PANEL_CONF = 0.25
SAMPLES_PER_CAMERA = 5
MAX_FIGURE_BYTES = 500_000

# Panel layout constants (~1400 x 760 px)
PANEL_COLS = 3
PANEL_ROWS = 2
TILE_W = 456
TILE_HEADER_H = 26
TILE_IMG_H = 326
TILE_H = TILE_HEADER_H + TILE_IMG_H
PANEL_GAP = 10
PANEL_PAD = 12
BANNER_H = 34
PANEL_W = PANEL_PAD * 2 + PANEL_COLS * TILE_W + (PANEL_COLS - 1) * PANEL_GAP  # 1412
PANEL_H = PANEL_PAD * 2 + BANNER_H + PANEL_ROWS * TILE_H + (PANEL_ROWS - 1) * PANEL_GAP  # 772

COLOR_BG = (15, 23, 42)
COLOR_TILE_BG = (20, 29, 49)
COLOR_HEADER = (17, 24, 39)
COLOR_TEXT = (241, 245, 249)
COLOR_MUTED = (148, 163, 184)
COLOR_STANDAR = (34, 197, 94)      # Green
COLOR_TIDAK_STANDAR = (239, 68, 68)  # Red


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/segoeui.ttf"]
        if bold
        else ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf"]
    )
    for font_path in candidates:
        if Path(font_path).is_file():
            try:
                return ImageFont.truetype(font_path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def step1_sync_missing_results_csv(paths: ProjectPaths) -> list[str]:
    """Copy results.csv for Feature-Only and Hybrid Feature+Response KD into artifacts/revisi_kp."""
    copied: list[str] = []
    for key in ("student_distilled_feature_only", "student_distilled_hybrid"):
        run_dir = STUDENT_CHECKPOINTS[key]["run_dir"]
        src = paths.outputs_dir / run_dir / "results.csv"
        dst = REVISI_KP_DST / run_dir / "results.csv"
        if not src.is_file():
            raise FileNotFoundError(f"Missing results.csv: {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.append(dst.relative_to(REVISI_KP_DST).as_posix())
    return copied


def step2_build_model_footprint(paths: ProjectPaths) -> dict[str, Any]:
    """Compute exact parameter counts, disk sizes, and package footprint comparison."""
    teacher_dir = KD_ROOT / TEACHER_CKPT_REL
    if not teacher_dir.is_dir():
        raise FileNotFoundError(f"Teacher checkpoint dir missing: {teacher_dir}")

    t_model = AutoModelForZeroShotObjectDetection.from_pretrained(teacher_dir)
    t_params_total = int(sum(p.numel() for p in t_model.parameters()))
    t_params_trainable = int(sum(p.numel() for p in t_model.parameters() if p.requires_grad))
    del t_model

    t_files = [p for p in teacher_dir.rglob("*") if p.is_file()]
    t_bytes = int(sum(p.stat().st_size for p in t_files))
    safetensors_path = teacher_dir / "model.safetensors"
    t_weights_bytes = int(safetensors_path.stat().st_size) if safetensors_path.is_file() else t_bytes
    t_cfg = json.loads((teacher_dir / "config.json").read_text(encoding="utf-8"))

    students: dict[str, Any] = {}
    for key, spec in STUDENT_CHECKPOINTS.items():
        ckpt = KD_ROOT / spec["relpath"]
        if not ckpt.is_file():
            raise FileNotFoundError(f"Student checkpoint missing: {ckpt}")
        ym = YOLO(str(ckpt))
        s_params = int(sum(p.numel() for p in ym.model.parameters()))
        s_bytes = int(ckpt.stat().st_size)
        del ym
        students[key] = {
            "label": spec["label"],
            "architecture": "YOLO11n (single-stage CNN)",
            "checkpoint": spec["relpath"],
            "params_total": s_params,
            "size_bytes": s_bytes,
            "size_mb_decimal": round(s_bytes / 1_000_000, 2),
            "size_mib": round(s_bytes / (1024 * 1024), 2),
            "param_compression_vs_teacher": round(t_params_total / s_params, 2),
            "disk_compression_vs_teacher": round(t_bytes / s_bytes, 2),
        }

    req_lines = [
        line.strip()
        for line in REQUIREMENTS_TXT.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]

    footprint = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "teacher": {
            "key": "teacher_v3",
            "label": "Teacher v3 (Grounding DINO-tiny)",
            "architecture": "Swin-Tiny vision backbone + BERT text encoder + DETR cross-modality decoder",
            "checkpoint_dir": TEACHER_CKPT_REL,
            "model_type": t_cfg.get("model_type", "grounding-dino"),
            "params_total": t_params_total,
            "params_trainable": t_params_trainable,
            "dir_size_bytes": t_bytes,
            "dir_size_mb_decimal": round(t_bytes / 1_000_000, 2),
            "dir_size_mib": round(t_bytes / (1024 * 1024), 2),
            "weights_safetensors_bytes": t_weights_bytes,
            "weights_safetensors_mb_decimal": round(t_weights_bytes / 1_000_000, 2),
        },
        "students": students,
        "summary_comparison": {
            "teacher_params": t_params_total,
            "student_params": next(iter(students.values()))["params_total"],
            "param_reduction_factor": round(t_params_total / next(iter(students.values()))["params_total"], 2),
            "param_reduction_pct": round(
                (1.0 - next(iter(students.values()))["params_total"] / t_params_total) * 100.0, 2
            ),
            "teacher_disk_mb_decimal": round(t_bytes / 1_000_000, 2),
            "student_disk_mb_decimal_range": [
                min(s["size_mb_decimal"] for s in students.values()),
                max(s["size_mb_decimal"] for s in students.values()),
            ],
            "disk_reduction_factor_avg": round(
                t_bytes / (sum(s["size_bytes"] for s in students.values()) / len(students)), 2
            ),
        },
        "inference_package_footprint": {
            "teacher_inference_stack": {
                "runtime": "PyTorch + CUDA + HuggingFace Transformers + timm (Swin-T + BERT)",
                "core_packages": ["torch", "torchvision", "transformers", "timm", "tokenizers", "safetensors"],
                "requires_gpu_for_realtime": True,
                "observed_gpu_fps_bytetrack": 3.63,
                "notes": "Heavy multimodal transformer stack (~690 MB weights + multi-GB PyTorch/CUDA runtime); impractical for real-time edge CCTV.",
            },
            "student_edge_stack": {
                "runtime": "Ultralytics YOLO11n or ONNX Runtime / TensorRT",
                "core_packages": ["ultralytics (or onnxruntime + opencv-python-headless)"],
                "requires_gpu_for_realtime": False,
                "observed_gpu_fps_bytetrack_range": [61.43, 91.21],
                "notes": "Single-stage CNN (~5.5 MB `.pt` weights, 2.61M params); runs real-time >=25 FPS CCTV stream and exports cleanly to ONNX.",
            },
            "cloud_streamlit_dashboard": {
                "runtime": "Pure Python visualization runtime (no PyTorch / CUDA / Ultralytics / Transformers)",
                "requirements_txt": req_lines,
                "torch_installed_on_cloud": False,
                "notes": "Streamlit Cloud serves precomputed JSON/CSV/JPEG artifacts using only streamlit, pandas, and pillow.",
            },
        },
    }
    _write_json(REVISI_KP_DST / "model_footprint.json", footprint)
    return footprint


def _read_yolo_gt_boxes(label_path: Path, width: int, height: int) -> list[Detection]:
    if not label_path.is_file():
        return []
    boxes: list[Detection] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid = int(float(parts[0]))
        cx, cy, bw, bh = map(float, parts[1:5])
        x1 = max(0.0, (cx - bw / 2.0) * width)
        y1 = max(0.0, (cy - bh / 2.0) * height)
        x2 = min(float(width), (cx + bw / 2.0) * width)
        y2 = min(float(height), (cy + bh / 2.0) * height)
        boxes.append(Detection(class_id=cid, score=1.0, box_xyxy=(x1, y1, x2, y2)))
    return boxes


def _select_diverse_frames_for_camera(
    dataset_dir: Path,
    camera_id: str,
    split: str,
    count: int = SAMPLES_PER_CAMERA,
) -> list[dict[str, Any]]:
    img_dir = dataset_dir / "images" / split
    lbl_dir = dataset_dir / "labels" / split
    prefix = f"atcs_{camera_id}_"
    candidates: list[dict[str, Any]] = []
    for img_path in sorted(img_dir.iterdir()):
        if not img_path.is_file() or not img_path.stem.startswith(prefix):
            continue
        with Image.open(img_path) as im:
            w, h = im.size
        gt = _read_yolo_gt_boxes(lbl_dir / f"{img_path.stem}.txt", w, h)
        s_cnt = sum(1 for b in gt if b.class_id == 0)
        ts_cnt = sum(1 for b in gt if b.class_id == 1)
        candidates.append(
            {
                "camera_id": camera_id,
                "split": split,
                "frame_stem": img_path.stem,
                "image_path": img_path,
                "width": w,
                "height": h,
                "gt_boxes": gt,
                "standar_count": s_cnt,
                "tidak_standar_count": ts_cnt,
            }
        )

    both_rich = [c for c in candidates if c["standar_count"] >= 1 and c["tidak_standar_count"] >= 1]
    pool = both_rich if len(both_rich) >= count else [c for c in candidates if (c["standar_count"] + c["tidak_standar_count"]) > 0]
    if len(pool) < count:
        pool = candidates

    indices = np.linspace(0, len(pool) - 1, min(count, len(pool)), dtype=int)
    selected: list[dict[str, Any]] = []
    used: set[int] = set()
    for idx in indices:
        i = int(idx)
        while i in used and i + 1 < len(pool):
            i += 1
        used.add(i)
        selected.append(pool[i])
    return selected


def _predict_dino_on_selected(
    teacher_dir: Path,
    samples: list[dict[str, Any]],
    conf: float,
) -> dict[str, list[Detection]]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(teacher_dir)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(teacher_dir).to(device).eval()
    preds: dict[str, list[Detection]] = {}
    with torch.inference_mode():
        for item in samples:
            with Image.open(item["image_path"]) as img:
                rgb = img.convert("RGB")
                inputs = processor(images=rgb, text=DINO_COMBINED_PROMPT, return_tensors="pt").to(device)
                outputs = model(**inputs)
                preds[item["frame_stem"]] = decode_dino_span_detections(
                    outputs.logits,
                    outputs.pred_boxes,
                    inputs["input_ids"],
                    image_width=item["width"],
                    image_height=item["height"],
                    score_threshold=conf,
                    nms_iou_threshold=0.55,
                )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return preds


def _predict_yolo_on_selected(
    weights_path: Path,
    samples: list[dict[str, Any]],
    conf: float,
) -> dict[str, list[Detection]]:
    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(weights_path))
    preds: dict[str, list[Detection]] = {}
    for item in samples:
        res = model.predict(
            str(item["image_path"]),
            imgsz=640,
            conf=conf,
            iou=0.60,
            device=device,
            verbose=False,
        )[0]
        dets: list[Detection] = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxys = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for box, score, cid in zip(xyxys, confs, clss):
                dets.append(
                    Detection(
                        class_id=int(cid),
                        score=float(score),
                        box_xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    )
                )
        preds[item["frame_stem"]] = dets
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return preds


def _render_panel_jpeg(
    sample: dict[str, Any],
    tiles: list[tuple[str, list[Detection], bool]],
    out_path: Path,
    font_title: ImageFont.ImageFont,
    font_small: ImageFont.ImageFont,
) -> None:
    canvas = Image.new("RGB", (PANEL_W, PANEL_H), COLOR_BG)
    draw = ImageDraw.Draw(canvas)

    banner_text = (
        f"Kamera: {sample['camera_id']} ({sample['split'].upper()})  |  "
        f"Frame: {sample['frame_stem']}  |  conf >= {PANEL_CONF:.2f}"
    )
    draw.text((PANEL_PAD, PANEL_PAD + 4), banner_text, fill=COLOR_TEXT, font=font_title)
    legend = "Hijau = Standar   |   Merah = TidakStandar"
    draw.text((PANEL_W - PANEL_PAD - 310, PANEL_PAD + 6), legend, fill=COLOR_MUTED, font=font_small)

    with Image.open(sample["image_path"]) as raw_im:
        src_rgb = raw_im.convert("RGB")
    src_w, src_h = src_rgb.size
    scale = min(TILE_W / float(src_w), TILE_IMG_H / float(src_h))
    disp_w = max(1, int(round(src_w * scale)))
    disp_h = max(1, int(round(src_h * scale)))
    resized = src_rgb.resize((disp_w, disp_h), Image.Resampling.LANCZOS)
    pad_x = (TILE_W - disp_w) // 2
    pad_y = (TILE_IMG_H - disp_h) // 2

    for idx, (title, boxes, is_gt) in enumerate(tiles):
        row = idx // PANEL_COLS
        col = idx % PANEL_COLS
        tx = PANEL_PAD + col * (TILE_W + PANEL_GAP)
        ty = PANEL_PAD + BANNER_H + row * (TILE_H + PANEL_GAP)

        draw.rectangle([tx, ty, tx + TILE_W - 1, ty + TILE_H - 1], fill=COLOR_TILE_BG)
        draw.rectangle([tx, ty, tx + TILE_W - 1, ty + TILE_HEADER_H - 1], fill=COLOR_HEADER)

        s_cnt = sum(1 for b in boxes if b.class_id == 0)
        ts_cnt = sum(1 for b in boxes if b.class_id == 1)
        draw.text((tx + 8, ty + 5), title, fill=COLOR_TEXT, font=font_small)
        count_txt = f"S:{s_cnt} | TS:{ts_cnt}"
        draw.text((tx + TILE_W - 86, ty + 5), count_txt, fill=COLOR_MUTED, font=font_small)

        img_x = tx + pad_x
        img_y = ty + TILE_HEADER_H + pad_y
        canvas.paste(resized, (img_x, img_y))

        for det in boxes:
            x1, y1, x2, y2 = det.box_xyxy
            dx1 = img_x + x1 * scale
            dy1 = img_y + y1 * scale
            dx2 = img_x + x2 * scale
            dy2 = img_y + y2 * scale
            color = COLOR_STANDAR if det.class_id == 0 else COLOR_TIDAK_STANDAR
            draw.rectangle([dx1, dy1, dx2, dy2], outline=color, width=2)
            tag = ("S" if det.class_id == 0 else "TS") if is_gt else f"{'S' if det.class_id == 0 else 'TS'} {det.score:.2f}"
            tag_y = max(ty + TILE_HEADER_H + 1, dy1 - 12)
            tag_w = 18 if is_gt else 44
            draw.rectangle([dx1, tag_y, min(tx + TILE_W - 2, dx1 + tag_w), tag_y + 11], fill=color)
            draw.text((dx1 + 2, tag_y), tag, fill=(10, 10, 10), font=font_small)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=85, optimize=True)


def step3_build_visual_panels(paths: ProjectPaths) -> dict[str, Any]:
    """Select 25 diverse frames (5 per camera), run real inference, render 2x3 JPEG panels."""
    dataset_dir = KD_ROOT / DATASET_REL
    panels_dir = REVISI_KP_DST / "cv_evidence" / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)

    selected_samples: list[dict[str, Any]] = []
    for camera_id, split in CAMERAS_ORDER:
        cam_samples = _select_diverse_frames_for_camera(dataset_dir, camera_id, split, SAMPLES_PER_CAMERA)
        for sample_idx, item in enumerate(cam_samples, start=1):
            item["sample_index"] = sample_idx
            selected_samples.append(item)

    teacher_preds = _predict_dino_on_selected(KD_ROOT / TEACHER_CKPT_REL, selected_samples, PANEL_CONF)
    student_preds: dict[str, dict[str, list[Detection]]] = {}
    for key, spec in STUDENT_CHECKPOINTS.items():
        student_preds[key] = _predict_yolo_on_selected(KD_ROOT / spec["relpath"], selected_samples, PANEL_CONF)

    font_title = _load_font(15, bold=True)
    font_small = _load_font(11, bold=False)

    manifest_rows: list[dict[str, Any]] = []
    for sample in selected_samples:
        stem = sample["frame_stem"]
        out_name = f"{sample['camera_id']}_sample_{sample['sample_index']:02d}.jpg"
        out_path = panels_dir / out_name

        tiles: list[tuple[str, list[Detection], bool]] = [
            ("1. Ground Truth (Manual HITL)", sample["gt_boxes"], True),
            ("2. Teacher v3 (Grounding DINO)", teacher_preds[stem], False),
            ("3. Student Baseline", student_preds["student_baseline"][stem], False),
            ("4. Response-Only KD", student_preds["student_distilled"][stem], False),
            ("5. Feature-Only KD", student_preds["student_distilled_feature_only"][stem], False),
            ("6. Hybrid Feature+Response KD", student_preds["student_distilled_hybrid"][stem], False),
        ]
        _render_panel_jpeg(sample, tiles, out_path, font_title, font_small)

        model_stats: dict[str, Any] = {}
        stat_keys = [
            ("ground_truth", sample["gt_boxes"]),
            ("teacher_v3", teacher_preds[stem]),
            ("student_baseline", student_preds["student_baseline"][stem]),
            ("student_distilled", student_preds["student_distilled"][stem]),
            ("student_distilled_feature_only", student_preds["student_distilled_feature_only"][stem]),
            ("student_distilled_hybrid", student_preds["student_distilled_hybrid"][stem]),
        ]
        for mkey, dets in stat_keys:
            s_c = sum(1 for d in dets if d.class_id == 0)
            ts_c = sum(1 for d in dets if d.class_id == 1)
            model_stats[mkey] = {
                "Standar": s_c,
                "TidakStandar": ts_c,
                "total": len(dets),
                "mean_conf": round(float(np.mean([d.score for d in dets])), 4) if dets else 0.0,
            }

        manifest_rows.append(
            {
                "camera_id": sample["camera_id"],
                "split": sample["split"],
                "sample_index": sample["sample_index"],
                "frame_stem": stem,
                "source_width": sample["width"],
                "source_height": sample["height"],
                "panel_relpath": f"cv_evidence/panels/{out_name}",
                "panel_size_bytes": int(out_path.stat().st_size),
                "counts": model_stats,
            }
        )

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "conf_threshold": PANEL_CONF,
        "panel_dimensions": {"width": PANEL_W, "height": PANEL_H, "layout": "2x3", "jpeg_quality": 85},
        "total_panels": len(manifest_rows),
        "cameras": [cam for cam, _ in CAMERAS_ORDER],
        "panels": manifest_rows,
    }
    _write_json(REVISI_KP_DST / "cv_evidence" / "panels_manifest.json", manifest)
    return manifest


def _copy_figure_under_limit(src: Path, dst: Path, max_bytes: int = MAX_FIGURE_BYTES) -> dict[str, Any]:
    if not src.is_file():
        raise FileNotFoundError(f"Figure not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    orig_bytes = src.stat().st_size
    if orig_bytes <= max_bytes:
        shutil.copy2(src, dst)
        with Image.open(dst) as im:
            return {"filename": dst.name, "size_bytes": int(dst.stat().st_size), "width": im.width, "height": im.height, "resized": False}

    with Image.open(src) as im:
        rgb = im.convert("RGB")
        for target_w in (1600, 1400, 1200, 1000):
            ratio = min(1.0, target_w / float(rgb.width))
            resized = rgb.resize((int(round(rgb.width * ratio)), int(round(rgb.height * ratio))), Image.Resampling.LANCZOS)
            resized.save(dst, format="PNG", optimize=True)
            if dst.stat().st_size <= max_bytes:
                return {"filename": dst.name, "size_bytes": int(dst.stat().st_size), "width": resized.width, "height": resized.height, "resized": True}
        quantized = resized.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        quantized.save(dst, format="PNG", optimize=True)
        return {"filename": dst.name, "size_bytes": int(dst.stat().st_size), "width": quantized.width, "height": quantized.height, "resized": True}


def _extract_model_cv_entry(label: str, entry: dict[str, Any], refl_override: dict[str, Any] | None = None) -> dict[str, Any]:
    overall = entry["test_metrics"]["overall"]
    per_class = {c["class_name"]: c for c in entry["test_metrics"]["per_class"]}
    refl = refl_override if refl_override is not None else entry.get("reflection_audit")
    return {
        "model": label,
        "val_thresholds": entry.get("val_thresholds"),
        "mAP50": overall["mAP50"],
        "precision_macro": overall["precision_macro"],
        "recall_macro": overall["recall_macro"],
        "f1_macro": overall["f1_macro"],
        "Standar_ap50": per_class["Standar"]["ap50"],
        "TidakStandar_ap50": per_class["TidakStandar"]["ap50"],
        "Standar_fp": per_class["Standar"]["fp"],
        "TidakStandar_fp": per_class["TidakStandar"]["fp"],
        "total_class_fp": int(per_class["Standar"]["fp"] + per_class["TidakStandar"]["fp"]),
        "reflection_audit": refl,
        "fps": entry.get("benchmark", {}).get("fps"),
    }


def step4_build_reflection_and_figures(paths: ProjectPaths) -> dict[str, Any]:
    """Copy/resize presentation CV figures and build reflection_and_cv_proof.json."""
    ev_dir = REVISI_KP_DST / "cv_evidence"
    fig_roi = _copy_figure_under_limit(PRESENTASI_DIR / "fig02_kamera_roi_split_v20.png", ev_dir / "fig02_kamera_roi_split_v20.png")
    fig_dedup = _copy_figure_under_limit(PRESENTASI_DIR / "fig_dhash_ssim_mechanism.png", ev_dir / "fig_dhash_ssim_mechanism.png")

    holdout_data = json.loads((paths.outputs_dir / "ablation/holdout_with_teacher_v3/ablation_summary.json").read_text(encoding="utf-8"))
    cosine_data = json.loads((paths.outputs_dir / "ablation/shared_split_hitl_v2_cosine_fullkd_20261201/evaluation_summary.json").read_text(encoding="utf-8"))
    feat_data = json.loads((paths.outputs_dir / "ablation/shared_split_hitl_v2_feature_only_kd/evaluation_summary.json").read_text(encoding="utf-8"))
    hyb_data = json.loads((paths.outputs_dir / "ablation/shared_split_hitl_v2_hybrid_feature_kd/evaluation_summary.json").read_text(encoding="utf-8"))

    # Compute exact reflection audit on cosine-full60 Student Baseline checkpoint (missing in saved JSON)
    gold = load_all_gold_frames(paths)
    test_frames: list[GoldFrame] = gold["test"]
    baseline_ckpt = KD_ROOT / STUDENT_CHECKPOINTS["student_baseline"]["relpath"]
    baseline_preds, _ = predict_yolo_on_frames(baseline_ckpt, test_frames)
    baseline_targets = {f.frame_stem: [(b.class_id, b.box_xyxy) for b in f.boxes] for f in test_frames}
    baseline_reflections = {f.frame_stem: list(f.reflection_boxes) for f in test_frames}
    baseline_refl_audit = audit_reflection_false_positives(
        baseline_preds,
        baseline_targets,
        baseline_reflections,
        score_thresholds=cosine_data["models"][0]["val_thresholds"],
    )

    teacher_v3_holdout = next(m for m in holdout_data if m["model_name"].startswith("Teacher v3"))
    teacher_v1_holdout = next(m for m in holdout_data if m["model_name"].startswith("Teacher v1"))
    teacher_v2_holdout = next(m for m in holdout_data if m["model_name"].startswith("Teacher v2"))

    models_5 = [
        _extract_model_cv_entry("Student Baseline", cosine_data["models"][0], refl_override=baseline_refl_audit),
        _extract_model_cv_entry("Response-Only KD", cosine_data["models"][1]),
        _extract_model_cv_entry("Feature-Only KD", feat_data["feature_only_evaluation"]),
        _extract_model_cv_entry("Hybrid Feature+Response KD", hyb_data["hybrid_evaluation"]),
        _extract_model_cv_entry("Teacher v3", teacher_v3_holdout),
    ]

    proof = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_frames": len(test_frames),
        "reflection_gt_boxes": 829,
        "figures": {
            "roi_split": {**fig_roi, "relpath": f"cv_evidence/{fig_roi['filename']}"},
            "dhash_ssim_dedup": {**fig_dedup, "relpath": f"cv_evidence/{fig_dedup['filename']}"},
        },
        "shared_split_5model_comparison": models_5,
        "teacher_v1_to_v3_progression": [
            _extract_model_cv_entry("Teacher v1 (Gold 195f)", teacher_v1_holdout),
            _extract_model_cv_entry("Teacher v2 (Gold + HITL v1)", teacher_v2_holdout),
            _extract_model_cv_entry("Teacher v3 (Gold + HITL v1/v2)", teacher_v3_holdout),
        ],
    }
    _write_json(ev_dir / "reflection_and_cv_proof.json", proof)
    return proof


def _read_csv_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def step5_build_quantification_all_sources(paths: ProjectPaths) -> dict[str, Any]:
    """Aggregate GT dataset, nb06 one-shot pseudo-labeling, nb09 ByteTrack, and nb10 stats."""
    dataset_dir = KD_ROOT / DATASET_REL
    manifest = json.loads((dataset_dir / "shared_split_manifest.json").read_text(encoding="utf-8"))

    per_camera_gt: dict[str, dict[str, Any]] = {}
    for cam, split in CAMERAS_ORDER:
        per_camera_gt[cam] = {"camera_id": cam, "split": split, "frames": 0, "Standar": 0, "TidakStandar": 0, "total_boxes": 0, "sources": defaultdict(int)}
    for split, entries in manifest["frame_sources"].items():
        for entry in entries:
            cam = entry["camera_id"]
            per_camera_gt[cam]["sources"][entry["source"]] += 1

    for split in ("train", "val", "test"):
        for img_path in sorted((dataset_dir / "images" / split).iterdir()):
            if not img_path.is_file():
                continue
            cam = img_path.stem.split("_")[1]
            lbl = dataset_dir / "labels" / split / f"{img_path.stem}.txt"
            s_c, ts_c = 0, 0
            if lbl.is_file():
                for line in lbl.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if not parts:
                        continue
                    cid = int(float(parts[0]))
                    if cid == 0:
                        s_c += 1
                    elif cid == 1:
                        ts_c += 1
            per_camera_gt[cam]["frames"] += 1
            per_camera_gt[cam]["Standar"] += s_c
            per_camera_gt[cam]["TidakStandar"] += ts_c
            per_camera_gt[cam]["total_boxes"] += s_c + ts_c

    for cam in per_camera_gt:
        per_camera_gt[cam]["sources"] = dict(per_camera_gt[cam]["sources"])

    total_frames = sum(v["frames"] for v in per_camera_gt.values())
    total_standar = sum(v["Standar"] for v in per_camera_gt.values())
    total_ts = sum(v["TidakStandar"] for v in per_camera_gt.values())

    nb06_summary = json.loads((NB06_ARTIFACTS_DIR / "counting_summary.json").read_text(encoding="utf-8"))
    nb06_by_video = _read_csv_rows(NB06_ARTIFACTS_DIR / "counting_by_video.csv")

    nb09_dir = paths.outputs_dir / "nb09_bytetrack"
    nb09_summary = json.loads((nb09_dir / "comparison_summary.json").read_text(encoding="utf-8"))
    nb09_by_video = {
        mkey: _read_csv_rows(nb09_dir / mkey / "counting_by_video.csv")
        for mkey in nb09_summary["models"]
    }

    nb10_stats = json.loads((paths.outputs_dir / "nb10_quantitative_stats/summary_stats.json").read_text(encoding="utf-8"))

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "ground_truth_dataset": {
            "total_frames": total_frames,
            "total_Standar": total_standar,
            "total_TidakStandar": total_ts,
            "total_boxes": total_standar + total_ts,
            "split_summaries": manifest["split_summaries"],
            "source_frame_counts": manifest["source_frame_counts"],
            "per_camera": list(per_camera_gt.values()),
        },
        "one_shot_pseudo_labeling_nb06": {
            "counted_splits": nb06_summary.get("counted_splits"),
            "frames_processed": nb06_summary.get("frames_processed"),
            "raw_detections": nb06_summary.get("raw_detections"),
            "thresholded_detections": nb06_summary.get("thresholded_detections"),
            "tracks_total": nb06_summary.get("tracks_total"),
            "vehicles_total": nb06_summary.get("vehicles_total"),
            "line_crossings_counted": nb06_summary.get("line_crossings_counted"),
            "bbox_per_frame_nonstandard_detections": nb06_summary.get("bbox_per_frame_nonstandard_detections"),
            "class_counts": nb06_summary.get("class_counts"),
            "event_class_counts": nb06_summary.get("event_class_counts"),
            "per_video": nb06_by_video,
        },
        "kd_bytetrack_models_nb09": {
            "models": nb09_summary["models"],
            "per_camera_crossings": nb09_summary["per_camera_crossings"],
            "student_vs_teacher_mimicry": nb09_summary["student_vs_teacher_mimicry"],
            "per_video_by_model": nb09_by_video,
        },
        "quantitative_stats_nb10": {
            "metadata": nb10_stats["metadata"],
            "overall": nb10_stats["overall"],
            "chi_square_across_cameras": nb10_stats["chi_square_across_cameras"],
            "per_camera": nb10_stats["per_camera"],
        },
    }
    _write_json(REVISI_KP_DST / "quantification_all_sources.json", payload)
    return payload


def main() -> None:
    paths = ProjectPaths(KD_ROOT)
    REVISI_KP_DST.mkdir(parents=True, exist_ok=True)

    print("[1/5] Syncing missing results.csv curves...")
    copied_csvs = step1_sync_missing_results_csv(paths)
    print(f"      Copied: {copied_csvs}")

    print("[2/5] Building model_footprint.json...")
    footprint = step2_build_model_footprint(paths)
    print(f"      Teacher params={footprint['teacher']['params_total']:,}, disk={footprint['teacher']['dir_size_mb_decimal']} MB")

    print("[3/5] Generating 25 visual comparison panels (5 cameras x 5 frames)...")
    panels = step3_build_visual_panels(paths)
    print(f"      Generated {panels['total_panels']} panels in cv_evidence/panels/")

    print("[4/5] Building cv_evidence/reflection_and_cv_proof.json & copying figures...")
    proof = step4_build_reflection_and_figures(paths)
    print(f"      Figures: {proof['figures']}")

    print("[5/5] Building quantification_all_sources.json...")
    quant = step5_build_quantification_all_sources(paths)
    gt = quant["ground_truth_dataset"]
    print(f"      GT: {gt['total_frames']} frames | S={gt['total_Standar']} | TS={gt['total_TidakStandar']} | All={gt['total_boxes']}")
    print("Done! All artifacts synced to:", REVISI_KP_DST)


if __name__ == "__main__":
    main()
