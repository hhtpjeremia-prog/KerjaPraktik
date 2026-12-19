"""Train controlled supervised baseline and full-train-cache offline-KD students."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ProjectPaths  # noqa: E402
from src.student.offline_dino_kd import OfflineKDTrainConfig, train_offline_dino_student  # noqa: E402
from src.student.yolo_trainer import YoloTrainConfig, train_yolo_student  # noqa: E402


def main() -> None:
    paths = ProjectPaths(ROOT)
    data_yaml = paths.outputs_dir / "datasets/shared_split_hitl_v2_1191_345_254/data.yaml"
    kd_manifest = paths.outputs_dir / "teacher_logits_v3_full_train_1191_345_254/prepared_yolo_kd_full_1191_v1/manifest.json"
    if not data_yaml.is_file() or not kd_manifest.is_file():
        raise FileNotFoundError("Shared split dataset or complete-train KD manifest is missing.")

    # Full cosine schedule after warmup: smoothly decays LR to 1% of the peak.
    # patience=0 disables early stop so the configured 60-epoch cosine tail completes;
    # each trainer still selects best.pt from val metrics.
    shared = {
        "epochs": 60,
        "imgsz": 640,
        "batch": 8,
        "patience": 0,
        "workers": 0,
        "seed": 20261127,
        "warmup_epochs": 3.0,
        "cos_lr": True,
        "lrf": 0.01,
    }

    baseline_dir = paths.outputs_dir / "student_baseline_shared_hitl_v2_yolo11n_cosine_full60_v1"
    baseline_run = "shared_hitl_v2_supervised_cosine_full60"
    baseline_cfg = YoloTrainConfig(
        **shared,
        gold_repeat_factor=1,
        mosaic=0.0,
        fliplr=0.0,
        flipud=0.0,
        degrees=0.0,
        translate=0.0,
        scale=0.0,
        shear=0.0,
        perspective=0.0,
        mixup=0.0,
        cutmix=0.0,
        copy_paste=0.0,
        multi_scale=0.0,
    )
    baseline_summary_path = baseline_dir / "train_summary.json"
    baseline_stable_best = baseline_dir / "best.pt"
    baseline_results = baseline_dir / baseline_run / "results.csv"
    if baseline_summary_path.is_file():
        baseline_summary = json.loads(baseline_summary_path.read_text(encoding="utf-8"))
        print(f"[SKIP] Reusing completed controlled baseline: {baseline_summary_path}")
    elif baseline_stable_best.is_file() and baseline_results.is_file():
        # Recover a run whose 60 epochs/checkpoint completed but notebook post-val was interrupted.
        from ultralytics import YOLO

        with baseline_results.open(encoding="utf-8-sig", newline="") as handle:
            completed_epochs = sum(1 for _ in csv.DictReader(handle))
        if completed_epochs != shared["epochs"]:
            raise RuntimeError(f"Baseline is partial ({completed_epochs}/60 epochs); preserving its output.")
        val_res = YOLO(str(baseline_stable_best)).val(
            data=str(data_yaml.resolve()), split="val", imgsz=shared["imgsz"],
            batch=shared["batch"], device=0, workers=0, verbose=False,
        )
        baseline_summary = {
            "status": "complete",
            "run_name": baseline_run,
            "weights_init": baseline_cfg.weights,
            "best_weights": baseline_stable_best.name,
            "model_size_mb": round(baseline_stable_best.stat().st_size / (1024 * 1024), 2),
            "epochs": completed_epochs,
            "epochs_configured": shared["epochs"],
            "imgsz": shared["imgsz"],
            "batch": shared["batch"],
            "lr_schedule": {"warmup_epochs": 3.0, "cos_lr": True, "lrf": 0.01},
            "val_overall": {
                "precision": round(float(val_res.box.mp), 4),
                "recall": round(float(val_res.box.mr), 4),
                "mAP50": round(float(val_res.box.map50), 4),
                "mAP50_95": round(float(val_res.box.map), 4),
            },
        }
        with baseline_summary_path.open("x", encoding="utf-8") as handle:
            json.dump(baseline_summary, handle, indent=2, ensure_ascii=False)
        print(f"[RECOVERED] Finalized completed 60-epoch baseline from saved best.pt: {baseline_summary_path}")
    else:
        print("Training controlled baseline with warmup + cosine LR...")
        baseline_summary = train_yolo_student(
            data_yaml, baseline_dir, run_name=baseline_run, config=baseline_cfg
        )
    print(json.dumps(baseline_summary, indent=2, ensure_ascii=False))

    distilled_dir = paths.outputs_dir / "student_distilled_shared_hitl_v2_yolo11n_fullkd_cosine_full60_v1"
    kd_cfg = OfflineKDTrainConfig(
        **shared,
        lambda_cls=0.5,
        lambda_box=1.5,
        temperature=2.0,
    )
    print("Training full-cache offline-KD student with matching warmup + cosine LR...")
    distilled_summary = train_offline_dino_student(
        data_yaml,
        distilled_dir,
        run_name="shared_hitl_v2_offline_dino_kd_full1191_cosine_full60",
        kd_manifest_path=kd_manifest,
        config=kd_cfg,
    )
    print(json.dumps(distilled_summary, indent=2, ensure_ascii=False))

    result = {
        "status": "complete",
        "shared_split": "train=1191,val=345,test=254",
        "schedule": {"warmup_epochs": 3.0, "cos_lr": True, "lrf": 0.01, "epochs": 60, "patience": 0},
        "baseline": baseline_summary,
        "distilled": distilled_summary,
    }
    print("\n=== CONTROLLED RUN SUMMARY ===")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
