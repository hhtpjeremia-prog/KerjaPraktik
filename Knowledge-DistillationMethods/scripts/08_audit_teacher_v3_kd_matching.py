"""Audit Teacher v3 cache completeness and match its train predictions to labels."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CLASS_NAMES, DINO_COMBINED_PROMPT, ProjectPaths  # noqa: E402
from src.data.gold_dataset import load_all_gold_frames  # noqa: E402
from src.teacher.grounding_dino import apply_class_agnostic_nms  # noqa: E402
from src.eval.metrics import Detection  # noqa: E402
from transformers.models.grounding_dino.modeling_grounding_dino import build_label_maps  # noqa: E402


paths = ProjectPaths(ROOT)
shared_path = paths.outputs_dir / "datasets/shared_split_hitl_v2_1191_345_254/shared_split_manifest.json"
raw_path = paths.outputs_dir / "teacher_logits_v3_full_train_1191_345_254/manifest.json"
hitl_kd_path = paths.outputs_dir / "teacher_logits_v3/prepared_yolo_kd_d02f08d22f35/manifest.json"
report_path = paths.outputs_dir / "teacher_logits_v3_full_train_1191_345_254/matching_audit_v2_20261201.json"
CONFIDENCE_FLOOR = 0.20
MATCH_IOU = 0.50


def load_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "complete":
        raise RuntimeError(f"Incomplete manifest: {path}")
    return payload


def iou_xyxy(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if not len(boxes):
        return np.zeros(0, dtype=np.float32)
    lo = np.maximum(box[:2], boxes[:, :2])
    hi = np.minimum(box[2:], boxes[:, 2:])
    inter = np.prod(np.clip(hi - lo, 0, None), axis=1)
    area_a = np.prod(np.clip(box[2:] - box[:2], 0, None))
    area_b = np.prod(np.clip(boxes[:, 2:] - boxes[:, :2], 0, None), axis=1)
    return inter / np.maximum(area_a + area_b - inter, 1e-9)


shared, raw, hitl_kd = map(load_json, (shared_path, raw_path, hitl_kd_path))
assert raw["prompt"] == DINO_COMBINED_PROMPT and raw["class_names"] == list(CLASS_NAMES)
expected_train = {row["frame_stem"] for row in shared["frame_sources"]["train"]}
expected_gold = {row["frame_stem"] for row in shared["frame_sources"]["train"] if row["source"] == "gold"}
expected_val_test = {
    row["frame_stem"]
    for split in ("val", "test")
    for row in shared["frame_sources"][split]
}
raw_by_stem = {row["frame_stem"]: row for row in raw["frames"]}
assert len(raw_by_stem) == raw["frame_count"] == 1191
assert set(raw_by_stem) == expected_train
assert not (set(raw_by_stem) & expected_val_test)
assert hitl_kd["frame_count"] == 996

missing_files = [
    rec["teacher_target_path"]
    for rec in raw["frames"]
    if not (ROOT / rec["teacher_target_path"]).is_file()
]
if missing_files:
    raise FileNotFoundError(f"Raw logits missing files: {missing_files[:5]}")

gold_frames = {
    frame.frame_stem: frame
    for frame in load_all_gold_frames(paths)["train"]
    if frame.frame_stem in expected_gold
}
assert set(gold_frames) == expected_gold and len(gold_frames) == 195

gold_summary = {
    "frames": 195,
    "frames_with_positive_kd_targets": 0,
    "frames_without_positive_kd_targets": 0,
    "gt_boxes": 0,
    "gt_boxes_covered_by_correct_class_teacher_box": 0,
    "gt_boxes_without_correct_teacher_match": 0,
    "teacher_queries_above_confidence": 0,
    "correct_class_iou_matches_before_nms": 0,
    "correct_class_iou_matches_after_nms": 0,
    "class_conflicts_iou_ge_0_50": 0,
    "unmatched_queries": 0,
    "invalid_or_too_small_boxes": 0,
    "per_class": {
        name: {"gt_boxes": 0, "covered_gt_boxes": 0, "uncovered_gt_boxes": 0, "positive_targets": 0}
        for name in CLASS_NAMES
    },
}
bad_tensors = []

for stem in sorted(expected_gold):
    rec = raw_by_stem[stem]
    frame = gold_frames[stem]
    target = torch.load(ROOT / rec["teacher_target_path"], map_location="cpu", weights_only=True)
    logits = target["logits"].float()
    boxes = target["pred_boxes"].float()
    input_ids = target["input_ids"].long()
    if logits.shape[0] != 900 or boxes.shape != (900, 4) or tuple(target["orig_size_wh"].tolist()) != (frame.width, frame.height):
        bad_tensors.append(stem)
        continue
    if torch.isnan(logits).any() or not torch.isfinite(boxes).all():
        bad_tensors.append(stem)
        continue

    label_map = build_label_maps(logits.unsqueeze(0), input_ids.unsqueeze(0))[0].float()
    class_masks = [label_map[class_id].bool() for class_id in range(len(CLASS_NAMES))]
    if label_map.shape[0] != len(CLASS_NAMES) or any(not mask.any() for mask in class_masks):
        bad_tensors.append(stem)
        continue
    class_probs = torch.stack([logits[:, mask].sigmoid().mean(dim=1) for mask in class_masks], dim=1)
    scores, classes = class_probs.max(dim=1)
    gt_boxes = np.asarray([box.box_xyxy for box in frame.boxes], dtype=np.float32).reshape(-1, 4)
    gt_classes = np.asarray([box.class_id for box in frame.boxes], dtype=np.int64)
    gold_summary["gt_boxes"] += len(gt_boxes)
    for gt_cid in gt_classes:
        gold_summary["per_class"][CLASS_NAMES[int(gt_cid)]]["gt_boxes"] += 1

    candidates: list[Detection] = []
    matched_gt: set[int] = set()
    for query_idx in torch.where(scores >= CONFIDENCE_FLOOR)[0].tolist():
        gold_summary["teacher_queries_above_confidence"] += 1
        cx, cy, bw, bh = [float(value) for value in boxes[query_idx]]
        pred_box = np.asarray([
            max(0.0, min(frame.width, (cx - bw / 2) * frame.width)),
            max(0.0, min(frame.height, (cy - bh / 2) * frame.height)),
            max(0.0, min(frame.width, (cx + bw / 2) * frame.width)),
            max(0.0, min(frame.height, (cy + bh / 2) * frame.height)),
        ], dtype=np.float32)
        if pred_box[2] - pred_box[0] < 2 or pred_box[3] - pred_box[1] < 2:
            gold_summary["invalid_or_too_small_boxes"] += 1
            continue
        ious = iou_xyxy(pred_box, gt_boxes)
        if not len(ious) or float(ious.max()) < MATCH_IOU:
            gold_summary["unmatched_queries"] += 1
            continue
        gt_idx = int(ious.argmax())
        pred_class = int(classes[query_idx])
        if pred_class != int(gt_classes[gt_idx]):
            gold_summary["class_conflicts_iou_ge_0_50"] += 1
            continue
        gold_summary["correct_class_iou_matches_before_nms"] += 1
        matched_gt.add(gt_idx)
        candidates.append(Detection(
            class_id=pred_class,
            score=float(scores[query_idx]),
            box_xyxy=tuple(float(value) for value in pred_box),
        ))

    selected = apply_class_agnostic_nms(candidates, iou_threshold=0.55)
    gold_summary["correct_class_iou_matches_after_nms"] += len(selected)
    for det in selected:
        gold_summary["per_class"][CLASS_NAMES[det.class_id]]["positive_targets"] += 1
    covered_after_nms = set()
    for det in selected:
        ious = iou_xyxy(np.asarray(det.box_xyxy, dtype=np.float32), gt_boxes)
        if len(ious) and float(ious.max()) >= MATCH_IOU:
            gt_idx = int(ious.argmax())
            if int(gt_classes[gt_idx]) == det.class_id:
                covered_after_nms.add(gt_idx)
    gold_summary["frames_with_positive_kd_targets"] += bool(selected)
    gold_summary["frames_without_positive_kd_targets"] += not bool(selected)
    for gt_idx, gt_cid in enumerate(gt_classes):
        if gt_idx in covered_after_nms:
            gold_summary["gt_boxes_covered_by_correct_class_teacher_box"] += 1
            gold_summary["per_class"][CLASS_NAMES[int(gt_cid)]]["covered_gt_boxes"] += 1

for class_summary in gold_summary["per_class"].values():
    class_summary["uncovered_gt_boxes"] = class_summary["gt_boxes"] - class_summary["covered_gt_boxes"]
    gold_summary["gt_boxes_without_correct_teacher_match"] += class_summary["uncovered_gt_boxes"]

hitl_target_frames = hitl_kd["frames"]
hitl_raw_stems = {stem for stem in raw_by_stem if stem not in expected_gold}
hitl_kd_stems = {frame["frame_stem"] for frame in hitl_target_frames}
hitl_summary = {
    "raw_hitl_frames": len(hitl_raw_stems),
    "prepared_hitl_frames": len(hitl_kd_stems),
    "raw_hitl_frames_without_prepared_frame_record": len(hitl_raw_stems - hitl_kd_stems),
    "prepared_frames_without_raw_logits": len(hitl_kd_stems - hitl_raw_stems),
    "frames_with_no_kd_targets": sum(not frame.get("targets") for frame in hitl_target_frames),
    "positive_targets": hitl_kd["totals"]["positive"],
    "explicit_deleted_negative_targets": hitl_kd["totals"]["human_deleted_negative"],
    "unmatched_or_conflict_queries": hitl_kd["totals"]["unmatched_or_conflict"],
}

if bad_tensors:
    raise RuntimeError(f"Malformed Gold raw tensors ({len(bad_tensors)}), first: {bad_tensors[:5]}")
if hitl_summary["raw_hitl_frames_without_prepared_frame_record"] or hitl_summary["prepared_frames_without_raw_logits"]:
    raise RuntimeError(f"HITL raw/prepared frame coverage mismatch: {hitl_summary}")

report = {
    "status": "complete",
    "raw_cache_manifest": raw_path.relative_to(ROOT).as_posix(),
    "hitl_prepared_manifest": hitl_kd_path.relative_to(ROOT).as_posix(),
    "rules": {"confidence_floor": CONFIDENCE_FLOOR, "human_match_iou": MATCH_IOU, "nms_iou": 0.55},
    "cache_completeness": {
        "expected_train_frames": 1191,
        "raw_train_frames": len(raw_by_stem),
        "raw_tensor_files_missing": len(missing_files),
        "val_test_frames_in_raw_cache": len(set(raw_by_stem) & expected_val_test),
        "gold_train_frames": len(expected_gold),
        "gold_train_frames_audited": len(gold_frames),
    },
    "gold_match_audit": gold_summary,
    "hitl_prepared_coverage": hitl_summary,
}
if report_path.exists():
    raise FileExistsError(f"Audit report already exists; preserving: {report_path}")
with report_path.open("x", encoding="utf-8") as handle:
    json.dump(report, handle, indent=2, ensure_ascii=False)
print(json.dumps(report, indent=2, ensure_ascii=False))
print(f"Saved audit: {report_path}")
