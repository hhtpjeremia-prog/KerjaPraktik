"""Filter pseudo-label presisi tinggi, class-cap balancing, dan pembuatan grid audit visual."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

from src.artifact_safety import load_complete_manifest, refuse_partial_output_dir, write_json_once
from src.config import CLASS_NAMES, DEFAULT_SEED, ProjectPaths, to_relative_posix
from src.data.gold_dataset import GoldFrame
from src.eval.metrics import Detection


def filter_and_balance_pseudo_detections(
    raw_predictions: dict[str, list[Detection]],
    *,
    per_class_thresholds: dict[str, float],
    gold_train_class_counts: dict[str, int],
    max_pseudo_to_gold_ratio: float = 3.0,
    min_boxes_per_frame: int = 1,
) -> tuple[dict[str, list[Detection]], dict]:
    """Filter pseudo-label dengan threshold presisi tinggi per kelas dan batas rasio kelas.

    Strategi class-cap:
    - Setiap deteksi wajib lolos `per_class_thresholds[class_name]`.
    - Untuk setiap kelas, jumlah pseudo-box dibatasi paling banyak
      `int(gold_train_class_counts[class_name] * max_pseudo_to_gold_ratio)` dengan mengambil
      deteksi ber-confidence TERTINGGI agar kelas dominan tidak menenggelamkan kelas minoritas.
    """
    candidates_by_class: dict[int, list[tuple[str, Detection]]] = {i: [] for i in range(len(CLASS_NAMES))}
    raw_total = 0
    passed_thresh_total = 0

    for stem, dets in raw_predictions.items():
        for det in dets:
            raw_total += 1
            cname = CLASS_NAMES[det.class_id]
            if det.score >= float(per_class_thresholds[cname]):
                passed_thresh_total += 1
                candidates_by_class[det.class_id].append((stem, det))

    kept_by_frame: dict[str, list[Detection]] = {}
    cap_report: dict[str, dict] = {}

    for cid, cname in enumerate(CLASS_NAMES):
        cands = candidates_by_class[cid]
        cands.sort(key=lambda item: item[1].score, reverse=True)
        gold_n = max(int(gold_train_class_counts.get(cname, 0)), 1)
        cap = int(round(gold_n * max_pseudo_to_gold_ratio))
        chosen = cands[:cap]
        for stem, det in chosen:
            kept_by_frame.setdefault(stem, []).append(det)
        cap_report[cname] = {
            "gold_train_boxes": int(gold_train_class_counts.get(cname, 0)),
            "threshold": float(per_class_thresholds[cname]),
            "passed_threshold": len(cands),
            "cap_limit": cap,
            "kept_pseudo_boxes": len(chosen),
        }

    # Hanya pertahankan frame yang punya minimal `min_boxes_per_frame` pseudo-box lolos filter
    # agar frame kosong palsu tidak memberi sinyal negatif keliru ke Student.
    filtered_by_frame = {
        stem: dets
        for stem, dets in sorted(kept_by_frame.items())
        if len(dets) >= min_boxes_per_frame
    }

    final_counts = Counter(
        CLASS_NAMES[d.class_id] for dets in filtered_by_frame.values() for d in dets
    )
    stats = {
        "input_frames": len(raw_predictions),
        "kept_frames": len(filtered_by_frame),
        "raw_boxes": raw_total,
        "boxes_after_threshold": passed_thresh_total,
        "boxes_after_class_cap": sum(final_counts.values()),
        "max_pseudo_to_gold_ratio": max_pseudo_to_gold_ratio,
        "per_class": cap_report,
        "final_class_counts": {name: int(final_counts[name]) for name in CLASS_NAMES},
    }
    return filtered_by_frame, stats


def render_audit_preview_grid(
    frame_records: list[dict],
    filtered_by_frame: dict[str, list[Detection]],
    output_path: Path,
    *,
    root_dir: Path,
    max_samples: int = 24,
    cols: int = 4,
    seed: int = DEFAULT_SEED,
) -> Path | None:
    """Buat 1 grid gambar sampel acak untuk audit visual cepat pseudo-label sebelum training Student."""
    if output_path.is_file():
        print(f"[SKIP] Preserving existing audit preview: {output_path}")
        return output_path
    eligible = [rec for rec in frame_records if rec["frame_stem"] in filtered_by_frame]
    if not eligible:
        return None
    rng = random.Random(seed)
    chosen = rng.sample(eligible, min(max_samples, len(eligible)))

    palette = {
        "Standar": (50, 190, 255),
        "TidakStandar": (255, 60, 60),
    }

    tile_w, tile_h = 360, 270
    rows = (len(chosen) + cols - 1) // cols
    grid = Image.new("RGB", (cols * tile_w, rows * tile_h), (20, 20, 20))

    for idx, rec in enumerate(chosen):
        img_path = root_dir / rec["image_path"]
        with Image.open(img_path) as src_img:
            canvas = src_img.convert("RGB")
        draw = ImageDraw.Draw(canvas)
        for det in filtered_by_frame[rec["frame_stem"]]:
            cname = CLASS_NAMES[det.class_id]
            color = palette.get(cname, (255, 255, 255))
            x1, y1, x2, y2 = det.box_xyxy
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
            draw.text((x1 + 2, max(0, y1 - 12)), f"{cname[:7]} {det.score:.2f}", fill=color)
        draw.rectangle([0, 0, canvas.size[0], 18], fill=(0, 0, 0))
        draw.text((4, 2), f"{rec['camera_id']} | {rec['frame_stem'][-12:]}", fill=(255, 255, 255))

        resized = canvas.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        r, c = divmod(idx, cols)
        grid.paste(resized, (c * tile_w, r * tile_h))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(output_path)
    return output_path


def save_pseudo_label_manifest(
    paths: ProjectPaths,
    unlabeled_manifest: dict,
    filtered_by_frame: dict[str, list[Detection]],
    calibration_report: dict,
    filter_stats: dict,
    preview_grid_path: Path | None,
    *,
    output_dir: Path | None = None,
    manifest_name: str = "pseudo_manifest.json",
) -> Path:
    """Simpan manifest pseudo-label terfilter (lengkap dengan probabilitas soft Teacher)."""
    out_dir = output_dir or paths.pseudo_dir
    manifest_path = out_dir / manifest_name
    existing = load_complete_manifest(manifest_path)
    if existing is not None:
        return manifest_path
    refuse_partial_output_dir(out_dir, manifest_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    rec_by_stem = {rec["frame_stem"]: rec for rec in unlabeled_manifest["frames"]}
    frames_payload = []
    for stem, dets in sorted(filtered_by_frame.items()):
        rec = rec_by_stem[stem]
        frames_payload.append(
            {
                "frame_stem": stem,
                "camera_id": rec["camera_id"],
                "split": "train",
                "image_path": rec["image_path"],
                "width": rec["width"],
                "height": rec["height"],
                "detections": [
                    {
                        "class_id": int(d.class_id),
                        "class_name": CLASS_NAMES[d.class_id],
                        "score": round(float(d.score), 5),
                        "box_xyxy": [round(float(v), 2) for v in d.box_xyxy],
                        "soft_probs": [round(float(p), 5) for p in d.class_probs] if d.class_probs else None,
                    }
                    for d in dets
                ],
            }
        )

    payload = {
        "status": "complete",
        "policy": "train_unlabeled_only_high_precision_class_balanced",
        "class_names": list(CLASS_NAMES),
        "calibration": calibration_report,
        "filter_stats": filter_stats,
        "audit_preview_grid": (
            to_relative_posix(preview_grid_path, paths.root) if preview_grid_path else None
        ),
        "frames": frames_payload,
    }
    write_json_once(manifest_path, payload)
    return manifest_path


def gold_class_counts(gold_train_frames: list[GoldFrame]) -> dict[str, int]:
    counter = Counter(box.class_name for frame in gold_train_frames for box in frame.boxes)
    return {name: int(counter[name]) for name in CLASS_NAMES}
