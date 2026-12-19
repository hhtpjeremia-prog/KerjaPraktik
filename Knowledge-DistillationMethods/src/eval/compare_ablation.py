"""Evaluasi terpadu & tabel ablasi multi-model (Teacher v1/v2, Student Baseline/HITL/Distilled) di Holdout Test."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import torch
from PIL import Image

from src.config import CLASS_NAMES, DINO_COMBINED_PROMPT
from src.data.gold_dataset import GoldFrame
from src.eval.metrics import Detection, evaluate_detections
from src.teacher.grounding_dino import decode_dino_span_detections


def predict_yolo_on_frames(
    weights_path: Path,
    frames: list[GoldFrame],
    *,
    imgsz: int = 640,
    conf_floor: float = 0.05,
    nms_iou: float = 0.60,
) -> tuple[dict[str, list[Detection]], dict]:
    """Jalankan inferensi YOLO11n pada daftar frame dan ukur FPS inferensi aktual."""
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(weights_path))
    model_names = [model.names[i] for i in sorted(model.names)]
    if tuple(model_names) != CLASS_NAMES:
        raise ValueError(f"Urutan kelas YOLO {model_names} != {list(CLASS_NAMES)}")

    # Warmup 3 frame agar pengukuran FPS adil.
    for warm_frame in frames[: min(3, len(frames))]:
        model.predict(str(warm_frame.image_path), imgsz=imgsz, conf=conf_floor, iou=nms_iou, device=device, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    predictions: dict[str, list[Detection]] = {}
    t0 = time.perf_counter()
    for frame in frames:
        res = model.predict(
            str(frame.image_path),
            imgsz=imgsz,
            conf=conf_floor,
            iou=nms_iou,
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
                        box_xyxy=(round(float(box[0]), 2), round(float(box[1]), 2), round(float(box[2]), 2), round(float(box[3]), 2)),
                    )
                )
        predictions[frame.frame_stem] = dets

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - t0, 1e-6)

    perf = {
        "frames": len(frames),
        "elapsed_seconds": round(elapsed, 3),
        "fps": round(len(frames) / elapsed, 2),
        "ms_per_frame": round((elapsed / max(len(frames), 1)) * 1000.0, 2),
        "model_size_mb": round(weights_path.stat().st_size / (1024 * 1024), 2),
    }
    return predictions, perf


@torch.inference_mode()
def predict_dino_with_benchmark(
    checkpoint_dir: Path,
    frames: list[GoldFrame],
    *,
    conf_floor: float = 0.05,
    nms_iou: float = 0.55,
) -> tuple[dict[str, list[Detection]], dict]:
    """Jalankan inferensi Teacher Grounding DINO pada daftar frame dan ukur FPS aktual."""
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(checkpoint_dir)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(checkpoint_dir).to(device).eval()

    # Warmup 2 frame
    for warm_frame in frames[: min(2, len(frames))]:
        with Image.open(warm_frame.image_path) as img:
            inputs = processor(images=img.convert("RGB"), text=DINO_COMBINED_PROMPT, return_tensors="pt").to(device)
            model(**inputs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    predictions: dict[str, list[Detection]] = {}
    t0 = time.perf_counter()
    for frame in frames:
        with Image.open(frame.image_path) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            inputs = processor(images=rgb, text=DINO_COMBINED_PROMPT, return_tensors="pt").to(device)
            outputs = model(**inputs)
            predictions[frame.frame_stem] = decode_dino_span_detections(
                outputs.logits,
                outputs.pred_boxes,
                inputs["input_ids"],
                image_width=w,
                image_height=h,
                score_threshold=conf_floor,
                nms_iou_threshold=nms_iou,
            )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - t0, 1e-6)

    size_bytes = sum(p.stat().st_size for p in checkpoint_dir.rglob("*") if p.is_file())
    perf = {
        "frames": len(frames),
        "elapsed_seconds": round(elapsed, 3),
        "fps": round(len(frames) / elapsed, 2),
        "ms_per_frame": round((elapsed / max(len(frames), 1)) * 1000.0, 2),
        "model_size_mb": round(size_bytes / (1024 * 1024), 2),
    }
    return predictions, perf


def calibrate_best_f1_thresholds(
    predictions_by_frame: dict[str, list[Detection]],
    val_targets: dict[str, list[tuple[int, tuple[float, float, float, float]]]],
) -> dict[str, float]:
    """Pilih operating threshold per kelas dengan F1 tertinggi di split `val`."""
    best_by_class: dict[str, tuple[float, float]] = {name: (-1.0, 0.25) for name in CLASS_NAMES}
    for step_idx in range(1, 18):
        thresh = round(step_idx * 0.05, 2)
        res = evaluate_detections(predictions_by_frame, val_targets, score_thresholds=thresh)
        for row in res["per_class"]:
            cname = row["class_name"]
            if row["f1"] > best_by_class[cname][0]:
                best_by_class[cname] = (row["f1"], thresh)
    return {name: best_by_class[name][1] for name in CLASS_NAMES}


def evaluate_single_model_on_holdout(
    model_name: str,
    train_data: str,
    kind: str,
    checkpoint: Path,
    val_frames: list[GoldFrame],
    test_frames: list[GoldFrame],
) -> dict | None:
    """Evaluasi satu baris ablasi: kalibrasi threshold di val, ukur di test + audit pantulan + FPS."""
    from src.eval.metrics import audit_reflection_false_positives

    if not checkpoint.exists():
        print(f"Lewati {model_name}: checkpoint belum ada ({checkpoint})")
        return None
    if kind not in {"yolo", "dino"}:
        raise ValueError(f"kind harus 'yolo' atau 'dino', bukan {kind!r}")
    predict = predict_yolo_on_frames if kind == "yolo" else predict_dino_with_benchmark
    val_targets = {f.frame_stem: [(b.class_id, b.box_xyxy) for b in f.boxes] for f in val_frames}
    test_targets = {f.frame_stem: [(b.class_id, b.box_xyxy) for b in f.boxes] for f in test_frames}
    test_reflections = {f.frame_stem: list(f.reflection_boxes) for f in test_frames}

    val_preds, _ = predict(checkpoint, val_frames)
    thresholds = calibrate_best_f1_thresholds(val_preds, val_targets)
    val_metrics = evaluate_detections(val_preds, val_targets, score_thresholds=thresholds)
    test_preds, perf = predict(checkpoint, test_frames)
    return {
        "model_name": model_name,
        "train_data": train_data,
        "val_thresholds": thresholds,
        "val_metrics": val_metrics,
        "test_metrics": evaluate_detections(test_preds, test_targets, score_thresholds=thresholds),
        "reflection_audit": audit_reflection_false_positives(
            test_preds, test_targets, test_reflections, score_thresholds=thresholds
        ),
        "benchmark": perf,
    }


def plot_ablation_comparison(results: list[dict], output_path: Path) -> Path:
    """Grafik batang ringkas ablasi (mAP@50, AP per kelas, FPS, Reflection-FP) untuk laporan & dashboard."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if output_path.is_file():
        print(f"[SKIP] Preserving existing ablation figure: {output_path}")
        return output_path
    names = [r["model_name"].replace(" (", "\n(") for r in results]
    xs = list(range(len(results)))
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.6))

    axes[0].bar(xs, [r["test_metrics"]["overall"]["mAP50"] for r in results], color="#2b8cbe")
    axes[0].set_title("mAP@50 (Test 254f)")

    width = 0.38
    for k, (cname, col) in enumerate(zip(CLASS_NAMES, ("#00a6d6", "#e34a33"))):
        vals = [
            {c["class_name"]: c["ap50"] for c in r["test_metrics"]["per_class"]}.get(cname, 0.0) for r in results
        ]
        axes[1].bar([x + (k - 0.5) * width for x in xs], vals, width, label=cname, color=col)
    axes[1].set_title("AP@50 per Kelas")
    axes[1].legend()

    axes[2].bar(xs, [r["benchmark"]["fps"] for r in results], color="#31a354")
    axes[2].set_title("FPS Inferensi")

    axes[3].bar(xs, [r.get("reflection_audit", {}).get("reflection_trigger_rate", 0.0) for r in results], color="#756bb1")
    axes[3].set_title("Reflection-FP Rate")

    for ax in axes:
        ax.set_xticks(xs)
        ax.set_xticklabels(names, fontsize=7)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
    return output_path


def write_ablation_outputs(results: list[dict], output_dir: Path) -> Path:
    """Tulis ringkasan ablasi dalam format JSON, CSV, dan tabel Markdown siap pakai di laporan KP."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "ablation_summary.json"
    csv_path = output_dir / "ablation_table.csv"
    report_path = output_dir / "ablation_report.md"
    present = [p.is_file() for p in (summary_path, csv_path, report_path)]
    if all(present):
        print(f"[SKIP] Preserving existing ablation report: {summary_path}")
        return report_path
    if any(present):
        raise RuntimeError(
            f"Partial ablation output exists in {output_dir}; existing files are preserved. "
            "Choose a new output_dir to generate another report."
        )
    summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    fieldnames = [
        "model_name",
        "train_data",
        "test_mAP50",
        "test_precision_macro",
        "test_recall_macro",
        "test_f1_macro",
        *[f"ap50_{c}" for c in CLASS_NAMES],
        "fp_on_reflection",
        "reflection_trigger_rate",
        "model_size_mb",
        "fps",
        "ms_per_frame",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for entry in results:
            ov = entry["test_metrics"]["overall"]
            pc = {r["class_name"]: r["ap50"] for r in entry["test_metrics"]["per_class"]}
            refl = entry.get("reflection_audit", {})
            perf = entry["benchmark"]
            writer.writerow(
                {
                    "model_name": entry["model_name"],
                    "train_data": entry["train_data"],
                    "test_mAP50": ov["mAP50"],
                    "test_precision_macro": ov["precision_macro"],
                    "test_recall_macro": ov["recall_macro"],
                    "test_f1_macro": ov["f1_macro"],
                    **{f"ap50_{c}": pc.get(c, 0.0) for c in CLASS_NAMES},
                    "fp_on_reflection": refl.get("fp_on_reflection", 0),
                    "reflection_trigger_rate": refl.get("reflection_trigger_rate", 0.0),
                    "model_size_mb": perf["model_size_mb"],
                    "fps": perf["fps"],
                    "ms_per_frame": perf["ms_per_frame"],
                }
            )

    md_lines = [
        f"# Tabel Perbandingan Ablasi — Holdout Test Set ({results[0]['test_metrics'].get('n_frames', 254) if results else 254} Frame, 2 Kelas)",
        "",
        "| Model | Data Latih | mAP@50 | Precision | Recall | F1 (Macro) | FP Pantulan | Ukuran (MB) | FPS |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for entry in results:
        ov = entry["test_metrics"]["overall"]
        refl = entry.get("reflection_audit", {})
        perf = entry["benchmark"]
        md_lines.append(
            f"| {entry['model_name']} | {entry['train_data']} | "
            f"{ov['mAP50']:.4f} | {ov['precision_macro']:.4f} | {ov['recall_macro']:.4f} | "
            f"{ov['f1_macro']:.4f} | {refl.get('fp_on_reflection', 0)} ({refl.get('reflection_trigger_rate', 0.0):.1%}) | "
            f"{perf['model_size_mb']:.2f} | {perf['fps']:.1f} |"
        )
    md_lines.extend(["", "## Rincian AP@50 per Kelas (Test Set)", ""])
    header = "| Model | " + " | ".join(CLASS_NAMES) + " |"
    sep = "|---|" + "|".join(["---:"] * len(CLASS_NAMES)) + "|"
    md_lines.extend([header, sep])
    for entry in results:
        pc = {r["class_name"]: r["ap50"] for r in entry["test_metrics"]["per_class"]}
        vals = " | ".join(f"{pc.get(c, 0.0):.4f}" for c in CLASS_NAMES)
        md_lines.append(f"| {entry['model_name']} | {vals} |")

    report_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report_path
