"""Shared training-and-evaluation helpers for offline KD ablation scripts (scripts 14 & 15)."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import ProjectPaths, load_split_by_camera
from src.data.gold_dataset import GoldFrame, load_all_gold_frames, load_curated_hitl_as_gold_frames
from src.eval.compare_ablation import evaluate_single_model_on_holdout
from src.student.offline_dino_kd import OfflineKDTrainConfig, train_offline_dino_student


@dataclass(frozen=True)
class KDAblationSpec:
    """Configuration for one offline KD ablation training + holdout evaluation run."""

    slug: str
    model_name: str
    train_dir_name: str
    run_name: str
    output_dir_name: str
    eval_summary_key: str
    report_title: str
    kd_config: OfflineKDTrainConfig
    include_fps: bool = False
    hybrid_summary_relpath: str | None = None
    response_label: str = "Student Distilled (Response-Only)"
    hybrid_label: str = "Student Distilled Hybrid Feature+Response"
    teacher_label: str = "Teacher v3 (Grounding DINO-tiny)"


def yolo_split_map50_95(
    checkpoint: Path,
    data_yaml: Path,
    split: str,
    *,
    imgsz: int = 640,
    batch: int = 8,
) -> float:
    """Evaluate a YOLO checkpoint on a dataset split and return rounded mAP@50:95."""
    import torch
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    res = YOLO(str(checkpoint)).val(
        data=str(data_yaml.resolve()),
        split=split,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=0,
        verbose=False,
    )
    return round(float(res.box.map), 4)


def load_shared_hitl_v2_eval_splits(paths: ProjectPaths) -> tuple[list[GoldFrame], list[GoldFrame]]:
    """Load the locked shared-split validation (345 frames) and holdout test (254 frames)."""
    gold = load_all_gold_frames(paths)
    assert (len(gold["train"]), len(gold["val"]), len(gold["test"])) == (195, 79, 254)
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
    return val_frames, test_frames


def comparison_row_from_record(
    label: str,
    record: dict[str, Any],
    map50_95: float | None,
    *,
    include_fps: bool = False,
) -> dict[str, Any]:
    """Build a uniform split-test comparison row from an evaluation record."""
    overall = record["test_metrics"]["overall"]
    row: dict[str, Any] = {
        "model": label,
        "mAP50": overall["mAP50"],
        "mAP50_95": map50_95,
        "precision": overall["precision_macro"],
        "recall": overall["recall_macro"],
        "f1": overall["f1_macro"],
    }
    if include_fps:
        row["fps"] = record["benchmark"]["fps"]
    return row


def format_evaluation_report_md(
    title: str,
    eval_record: dict[str, Any],
    comparison_rows: list[dict[str, Any]],
    *,
    include_fps: bool = False,
) -> str:
    """Format the markdown evaluation report and split-test comparison table."""
    val_ov = eval_record["val_metrics"]["overall"]
    test_ov = eval_record["test_metrics"]["overall"]
    test_line = (
        f"- Split Test (Bappenda 2 & PDAM 2, 254f): mAP50={test_ov['mAP50']:.4f}, "
        f"mAP50-95(YOLO)={eval_record['test_map50_95_yolo']:.4f}, "
        f"Precision={test_ov['precision_macro']:.4f}, Recall={test_ov['recall_macro']:.4f}, "
        f"F1={test_ov['f1_macro']:.4f}"
    )
    if include_fps:
        test_line += f", FPS={eval_record['benchmark']['fps']:.2f}"

    lines = [
        f"# {title}",
        "",
        f"- Val (Pemda 2, 345f): mAP50={val_ov['mAP50']:.4f}, "
        f"mAP50-95(YOLO)={eval_record['val_map50_95_yolo']:.4f}, "
        f"Precision={val_ov['precision_macro']:.4f}, Recall={val_ov['recall_macro']:.4f}, "
        f"F1={val_ov['f1_macro']:.4f}",
        test_line,
        "",
        "## Split Test Comparison (Bappenda 2 & PDAM 2, 254 frames)",
        "",
    ]
    if include_fps:
        lines.extend(
            [
                "| Model | mAP50 | mAP50-95 | Precision | Recall | F1 | FPS |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
    else:
        lines.extend(
            [
                "| Model | mAP50 | mAP50-95 | Precision | Recall | F1 |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )

    for row in comparison_rows:
        map95_str = f"{row['mAP50_95']:.4f}" if row["mAP50_95"] is not None else "N/A"
        base_cols = (
            f"| {row['model']} | {row['mAP50']:.4f} | {map95_str} | "
            f"{row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} |"
        )
        if include_fps:
            lines.append(f"{base_cols} {row['fps']:.2f} |")
        else:
            lines.append(base_cols)
    return "\n".join(lines) + "\n"


def format_comparison_csv(comparison_rows: list[dict[str, Any]]) -> str:
    """Serialize split-test comparison rows to CSV text."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(comparison_rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(comparison_rows)
    return buf.getvalue()


def build_split_test_comparison(
    paths: ProjectPaths,
    spec: KDAblationSpec,
    eval_record: dict[str, Any],
    data_yaml: Path,
) -> list[dict[str, Any]]:
    """Assemble the ordered split-test comparison rows against reference baselines."""
    cosine_eval = json.loads(
        (paths.outputs_dir / "ablation/shared_split_hitl_v2_cosine_fullkd_20261201/evaluation_summary.json").read_text(
            encoding="utf-8"
        )
    )
    baseline_rec = cosine_eval["models"][0]
    response_rec = cosine_eval["models"][1]

    hybrid_rec: dict[str, Any] | None = None
    if spec.hybrid_summary_relpath is not None:
        hybrid_eval = json.loads((paths.outputs_dir / spec.hybrid_summary_relpath).read_text(encoding="utf-8"))
        hybrid_rec = hybrid_eval["hybrid_evaluation"]
        hybrid_cmp = {row["model"]: row for row in hybrid_eval["split_test_comparison"]}
        baseline_map50_95 = hybrid_cmp["Student Baseline"]["mAP50_95"]
        response_map50_95 = hybrid_cmp["Student Distilled (Response-Only)"]["mAP50_95"]
    else:
        baseline_ckpt = paths.root / baseline_rec["best_checkpoint"]
        response_ckpt = paths.root / response_rec["best_checkpoint"]
        baseline_map50_95 = yolo_split_map50_95(baseline_ckpt, data_yaml, split="test") if baseline_ckpt.is_file() else None
        response_map50_95 = yolo_split_map50_95(response_ckpt, data_yaml, split="test") if response_ckpt.is_file() else None

    teacher_ablation = json.loads(
        (paths.outputs_dir / "ablation/holdout_with_teacher_v3/ablation_summary.json").read_text(encoding="utf-8")
    )
    teacher_v3 = next(r for r in teacher_ablation if "Teacher v3" in r["model_name"])

    rows = [
        comparison_row_from_record("Student Baseline", baseline_rec, baseline_map50_95, include_fps=spec.include_fps),
        comparison_row_from_record(spec.response_label, response_rec, response_map50_95, include_fps=spec.include_fps),
        comparison_row_from_record(
            spec.model_name, eval_record, eval_record["test_map50_95_yolo"], include_fps=spec.include_fps
        ),
    ]
    if hybrid_rec is not None:
        rows.append(
            comparison_row_from_record(
                spec.hybrid_label, hybrid_rec, hybrid_rec["test_map50_95_yolo"], include_fps=spec.include_fps
            )
        )
    rows.append(comparison_row_from_record(spec.teacher_label, teacher_v3, None, include_fps=spec.include_fps))
    return rows


def run_kd_ablation_experiment(spec: KDAblationSpec, root: Path) -> Path:
    """Train an offline-KD student, evaluate on shared HITL v2 splits, and save write-once artifacts."""
    paths = ProjectPaths(root)
    data_yaml = paths.outputs_dir / "datasets/shared_split_hitl_v2_1191_345_254/data.yaml"
    kd_manifest = (
        paths.outputs_dir / "teacher_logits_v3_full_train_1191_345_254/prepared_yolo_kd_full_1191_v1/manifest.json"
    )
    feature_cache_dir = spec.kd_config.feature_cache_dir
    if not data_yaml.is_file() or not kd_manifest.is_file():
        raise FileNotFoundError("Shared split dataset or complete-train KD manifest is missing.")
    if feature_cache_dir is None or not (feature_cache_dir / "manifest.json").is_file():
        raise FileNotFoundError(f"Teacher feature cache manifest is missing: {feature_cache_dir}")

    train_dir = paths.outputs_dir / spec.train_dir_name
    train_summary = train_offline_dino_student(
        data_yaml,
        train_dir,
        run_name=spec.run_name,
        kd_manifest_path=kd_manifest,
        config=spec.kd_config,
    )
    checkpoint = train_dir / train_summary["best_weights"]
    if not checkpoint.is_file():
        raise FileNotFoundError(f"{spec.slug} best checkpoint missing: {checkpoint}")

    output_dir = paths.outputs_dir / spec.output_dir_name
    summary_path = output_dir / "evaluation_summary.json"
    report_path = output_dir / "evaluation_report.md"
    csv_path = output_dir / "evaluation_table.csv"

    if summary_path.is_file() and report_path.is_file() and csv_path.is_file():
        print(f"[SKIP] Reusing completed {spec.slug} evaluation: {summary_path}")
        print(report_path.read_text(encoding="utf-8"))
        return output_dir
    if any(p.exists() for p in (summary_path, report_path, csv_path)):
        raise RuntimeError(f"Partial {spec.slug} evaluation output exists; preserving it: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    val_frames, test_frames = load_shared_hitl_v2_eval_splits(paths)
    eval_record = evaluate_single_model_on_holdout(
        model_name=spec.model_name,
        train_data="Shared split: 1,191 train; 345 val; 254 test",
        kind="yolo",
        checkpoint=checkpoint,
        val_frames=val_frames,
        test_frames=test_frames,
    )
    if eval_record is None:
        raise RuntimeError(f"{spec.slug} model evaluation unexpectedly skipped.")
    eval_record["best_checkpoint"] = checkpoint.relative_to(root).as_posix()
    eval_record["val_policy"] = "thresholds calibrated on 345 val frames (Pemda 2); test evaluated after checkpoint selection"
    eval_record["val_map50_95_yolo"] = round(float(train_summary["metrics"]["metrics/mAP50-95(B)"]), 4)
    eval_record["test_map50_95_yolo"] = yolo_split_map50_95(checkpoint, data_yaml, split="test")

    comparison_rows = build_split_test_comparison(paths, spec, eval_record, data_yaml)
    summary = {
        "status": "complete",
        "split_counts": {"train": 1191, "val": 345, "test": 254},
        "train_summary": train_summary,
        spec.eval_summary_key: eval_record,
        "split_test_comparison": comparison_rows,
    }
    with summary_path.open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    report_md = format_evaluation_report_md(
        spec.report_title, eval_record, comparison_rows, include_fps=spec.include_fps
    )
    with report_path.open("x", encoding="utf-8") as handle:
        handle.write(report_md)

    with csv_path.open("x", encoding="utf-8", newline="") as handle:
        handle.write(format_comparison_csv(comparison_rows))

    print(report_md)
    print(f"Saved {spec.slug} evaluation: {output_dir}")
    return output_dir
