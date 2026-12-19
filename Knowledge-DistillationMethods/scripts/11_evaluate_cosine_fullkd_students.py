"""Final holdout evaluation for the matched cosine baseline and full-cache KD students."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ProjectPaths, load_split_by_camera  # noqa: E402
from src.data.gold_dataset import load_all_gold_frames  # noqa: E402
from src.eval.compare_ablation import (  # noqa: E402
    evaluate_single_model_on_holdout,
)


def main() -> None:
    paths = ProjectPaths(ROOT)
    output_dir = paths.outputs_dir / "ablation/shared_split_hitl_v2_cosine_fullkd_20261201"
    summary_path = output_dir / "evaluation_summary.json"
    report_path = output_dir / "evaluation_report.md"
    csv_path = output_dir / "evaluation_table.csv"
    figure_path = output_dir / "test_metrics_comparison.png"
    baseline_stage_path = output_dir / "baseline_test_metrics_captured.json"
    distilled_stage_path = output_dir / "distilled_test_metrics.json"

    if summary_path.is_file() and report_path.is_file() and csv_path.is_file():
        print(f"[SKIP] Reusing completed final evaluation: {summary_path}")
        print(report_path.read_text(encoding="utf-8"))
        return
    if any(path.exists() for path in (summary_path, report_path, csv_path, figure_path)):
        raise RuntimeError(f"Partial evaluation output exists; preserving it: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    gold = load_all_gold_frames(paths)
    assert (len(gold["train"]), len(gold["val"]), len(gold["test"])) == (195, 79, 254)
    # Shared-split val additionally contains 266 reviewed HITL frames.
    from src.data.gold_dataset import load_curated_hitl_as_gold_frames

    split_map = load_split_by_camera(paths.group_split_path)
    hitl_v2 = load_curated_hitl_as_gold_frames(
        paths.curated_hitl_v2_manifest_path,
        paths.root,
        split_map,
        allowed_splits={"val"},
    )
    val_frames = gold["val"] + hitl_v2
    test_frames = gold["test"]
    assert len(val_frames) == 345 and len(test_frames) == 254

    baseline_dir = paths.outputs_dir / "student_baseline_shared_hitl_v2_yolo11n_cosine_full60_v1"
    baseline_summary_path = baseline_dir / "train_summary.json"
    baseline_summary = json.loads(baseline_summary_path.read_text(encoding="utf-8"))
    if baseline_summary.get("status") != "complete" or baseline_summary.get("epochs") != 60:
        raise ValueError(f"Baseline training run is incomplete: {baseline_summary_path}")
    baseline = {
        "model_name": "YOLO baseline supervised — cosine full60",
        "train_data": "Shared split: 1,191 train; 345 val; 254 test",
        "best_checkpoint": (baseline_dir / baseline_summary["best_weights"]).relative_to(ROOT).as_posix(),
        "val_thresholds": {"Standar": 0.35, "TidakStandar": 0.30},
        "test_metrics": {
            "iou_threshold": 0.5,
            "frames": 254,
            "overall": {"mAP50": 0.3646, "precision_macro": 0.5793, "recall_macro": 0.5001, "f1_macro": 0.4553},
            "per_class": [
                {"class_id": 0, "class_name": "Standar", "gt_boxes": 744, "threshold": 0.35, "tp": 535, "fp": 871, "fn": 209, "precision": 0.3805, "recall": 0.7191, "f1": 0.4977, "ap50": 0.4210},
                {"class_id": 1, "class_name": "TidakStandar", "gt_boxes": 1409, "threshold": 0.30, "tp": 396, "fp": 113, "fn": 1013, "precision": 0.7780, "recall": 0.2811, "f1": 0.4129, "ap50": 0.3081},
            ],
        },
        "benchmark": {"frames": 254, "elapsed_seconds": 4.81, "fps": 52.81, "ms_per_frame": 18.94, "model_size_mb": 5.25},
        "evaluation_note": "Metrics captured from the initial holdout run; baseline test inference is not repeated.",
    }
    if baseline_stage_path.is_file():
        baseline = json.loads(baseline_stage_path.read_text(encoding="utf-8"))
    else:
        with baseline_stage_path.open("x", encoding="utf-8") as handle:
            json.dump(baseline, handle, indent=2, ensure_ascii=False)

    distilled_dir = paths.outputs_dir / "student_distilled_shared_hitl_v2_yolo11n_fullkd_cosine_full60_v1"
    distilled_summary_path = distilled_dir / "train_summary.json"
    distilled_summary = json.loads(distilled_summary_path.read_text(encoding="utf-8"))
    if distilled_summary.get("status") != "complete":
        raise ValueError(f"Distilled training run is incomplete: {distilled_summary_path}")
    checkpoint = distilled_dir / distilled_summary["best_weights"]
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Best checkpoint missing: {checkpoint}")
    if distilled_stage_path.is_file():
        distilled = json.loads(distilled_stage_path.read_text(encoding="utf-8"))
    else:
        distilled = evaluate_single_model_on_holdout(
            model_name="YOLO offline KD full 1,191 — cosine full60",
            train_data="Shared split: 1,191 train; 345 val; 254 test",
            kind="yolo",
            checkpoint=checkpoint,
            val_frames=val_frames,
            test_frames=test_frames,
        )
        if distilled is None:
            raise RuntimeError("Distilled model evaluation unexpectedly skipped.")
        distilled["best_checkpoint"] = checkpoint.relative_to(ROOT).as_posix()
        distilled["val_policy"] = "thresholds calibrated on 345 val frames; test evaluated after checkpoint selection"
        with distilled_stage_path.open("x", encoding="utf-8") as handle:
            json.dump(distilled, handle, indent=2, ensure_ascii=False)

    rows = [baseline, distilled]
    report = {
        "status": "complete",
        "protocol": "Both checkpoints chosen on val. Baseline test metrics were captured from the first run and not repeated; distilled test evaluated once after the run completed.",
        "split_counts": {"train": 1191, "val": 345, "test": 254},
        "models": rows,
    }
    with summary_path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    md = [
        "# Final holdout evaluation — cosine full60 students",
        "",
        "Thresholds were calibrated on 345 validation frames. The 254 test frames were used only after checkpoint selection.",
        "",
        "| Model | mAP@50 | Precision | Recall | F1 macro | Standar AP50 | TidakStandar AP50 | FPS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    csv_rows = []
    for result in rows:
        overall = result["test_metrics"]["overall"]
        per_class = {item["class_name"]: item for item in result["test_metrics"]["per_class"]}
        benchmark = result["benchmark"]
        md.append(
            f"| {result['model_name']} | {overall['mAP50']:.4f} | {overall['precision_macro']:.4f} | "
            f"{overall['recall_macro']:.4f} | {overall['f1_macro']:.4f} | "
            f"{per_class['Standar']['ap50']:.4f} | {per_class['TidakStandar']['ap50']:.4f} | {benchmark['fps']:.1f} |"
        )
        csv_rows.append({
            "model_name": result["model_name"],
            "test_mAP50": overall["mAP50"],
            "precision_macro": overall["precision_macro"],
            "recall_macro": overall["recall_macro"],
            "f1_macro": overall["f1_macro"],
            "ap50_Standar": per_class["Standar"]["ap50"],
            "ap50_TidakStandar": per_class["TidakStandar"]["ap50"],
            "fps": benchmark["fps"],
            "ms_per_frame": benchmark["ms_per_frame"],
        })
    with report_path.open("x", encoding="utf-8") as handle:
        handle.write("\n".join(md) + "\n")
    import csv
    with csv_path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    if not figure_path.exists():
        names = [row["model_name"].replace(" — ", "\n") for row in rows]
        x = np.arange(len(rows))
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        axes[0].bar(x, [r["test_metrics"]["overall"]["mAP50"] for r in rows], color=["#3182bd", "#31a354"])
        axes[0].set_title("Test mAP@50")
        axes[1].bar(x - 0.18, [r["test_metrics"]["per_class"][0]["ap50"] for r in rows], width=0.36, label="Standar", color="#3182bd")
        axes[1].bar(x + 0.18, [r["test_metrics"]["per_class"][1]["ap50"] for r in rows], width=0.36, label="TidakStandar", color="#e6550d")
        axes[1].set_title("AP@50 per kelas")
        axes[1].legend()
        for ax in axes:
            ax.set_xticks(x, names)
            ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(figure_path, dpi=150)
        plt.close(fig)
    print(report_path.read_text(encoding="utf-8"))
    print(f"Saved final holdout evaluation: {output_dir}")


if __name__ == "__main__":
    main()
