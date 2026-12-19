"""Prepare write-once KD targets for all 1,191 shared-split train frames."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers.models.grounding_dino.modeling_grounding_dino import build_label_maps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CLASS_NAMES, DINO_COMBINED_PROMPT, ProjectPaths  # noqa: E402
from src.data.gold_dataset import load_all_gold_frames  # noqa: E402
from src.teacher.grounding_dino import apply_class_agnostic_nms  # noqa: E402
from src.eval.metrics import Detection  # noqa: E402


paths = ProjectPaths(ROOT)
split_manifest_path = paths.outputs_dir / "datasets/shared_split_hitl_v2_1191_345_254/shared_split_manifest.json"
raw_manifest_path = paths.outputs_dir / "teacher_logits_v3_full_train_1191_345_254/manifest.json"
hitl_manifest_path = paths.outputs_dir / "teacher_logits_v3/prepared_yolo_kd_d02f08d22f35/manifest.json"
output_dir = paths.outputs_dir / "teacher_logits_v3_full_train_1191_345_254/prepared_yolo_kd_full_1191_v1"
output_manifest_path = output_dir / "manifest.json"
confidence_floor = 0.20
human_match_iou = 0.50
nms_iou = 0.55


def read_complete(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("status") != "complete":
        raise ValueError(f"Manifest is not complete: {path}")
    return data


def box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if not len(boxes):
        return np.zeros((0,), dtype=np.float32)
    lo, hi = np.maximum(box[:2], boxes[:, :2]), np.minimum(box[2:], boxes[:, 2:])
    inter = np.prod(np.clip(hi - lo, 0, None), axis=1)
    area_a = np.prod(np.clip(box[2:] - box[:2], 0, None))
    area_b = np.prod(np.clip(boxes[:, 2:] - boxes[:, :2], 0, None), axis=1)
    return inter / np.maximum(area_a + area_b - inter, 1e-9)


if output_manifest_path.is_file():
    ready = read_complete(output_manifest_path)
    assert ready["frame_count"] == 1191
    print(f"[SKIP] Reusing immutable full-train KD targets: {output_manifest_path}")
    raise SystemExit(0)

split_manifest = read_complete(split_manifest_path)
raw_manifest = read_complete(raw_manifest_path)
hitl_manifest = read_complete(hitl_manifest_path)
assert raw_manifest["prompt"] == DINO_COMBINED_PROMPT
assert raw_manifest["class_names"] == list(CLASS_NAMES)
assert hitl_manifest["class_names"] == list(CLASS_NAMES)

train_sources = split_manifest["frame_sources"]["train"]
expected_train = {row["frame_stem"] for row in train_sources}
source_by_stem = {row["frame_stem"]: row["source"] for row in train_sources}
val_test_stems = {
    row["frame_stem"] for split in ("val", "test") for row in split_manifest["frame_sources"][split]
}
raw_by_stem = {row["frame_stem"]: row for row in raw_manifest["frames"]}
raw_hitl = read_complete(paths.outputs_dir / "teacher_logits_v3/manifest.json")
raw_hitl_stems = {row["frame_stem"] for row in raw_hitl["frames"]}
gold_stems = {stem for stem, source in source_by_stem.items() if source == "gold"}
assert len(expected_train) == 1191 and len(gold_stems) == 195
assert set(raw_by_stem) == expected_train and not (set(raw_by_stem) & val_test_stems)
assert raw_hitl_stems == {stem for stem, source in source_by_stem.items() if source in {"hitl_v1", "hitl_v2"}}

hitl_frames = {row["frame_stem"]: row for row in hitl_manifest["frames"]}
assert set(hitl_frames) == raw_hitl_stems and len(hitl_frames) == 996
gold_by_stem = {
    frame.frame_stem: frame
    for frame in load_all_gold_frames(paths)["train"]
    if frame.frame_stem in gold_stems
}
assert set(gold_by_stem) == gold_stems

totals = {
    "positive": int(hitl_manifest["totals"]["positive"]),
    "human_deleted_negative": int(hitl_manifest["totals"]["human_deleted_negative"]),
    "unmatched_or_conflict": int(hitl_manifest["totals"]["unmatched_or_conflict"]),
    "gold_positive": 0,
    "gold_class_conflict": 0,
    "gold_unmatched": 0,
    "gold_frames_without_positive_target": 0,
}
combined_frames = list(hitl_manifest["frames"])
raw_root = ROOT

for stem in sorted(gold_stems):
    frame = gold_by_stem[stem]
    raw_rec = raw_by_stem[stem]
    target_path = raw_root / raw_rec["teacher_target_path"]
    target = torch.load(target_path, map_location="cpu", weights_only=True)
    logits = target["logits"].float()
    pred_boxes = target["pred_boxes"].float()
    input_ids = target["input_ids"].long()
    label_map = build_label_maps(logits.unsqueeze(0), input_ids.unsqueeze(0))[0].float()
    span_masks = [label_map[i].bool() for i in range(len(CLASS_NAMES))]
    if label_map.shape[0] != len(CLASS_NAMES) or any(not mask.any() for mask in span_masks):
        raise ValueError(f"Invalid prompt token spans for Gold frame {stem}")
    class_logits = torch.stack([logits[:, mask].mean(dim=1) for mask in span_masks], dim=1)
    class_probs = torch.stack([logits[:, mask].sigmoid().mean(dim=1) for mask in span_masks], dim=1)
    scores, classes = class_probs.max(dim=1)
    gt_boxes = np.asarray([box.box_xyxy for box in frame.boxes], dtype=np.float32).reshape(-1, 4)
    gt_classes = np.asarray([box.class_id for box in frame.boxes], dtype=np.int64)
    candidates: list[dict[str, Any]] = []
    n_above_floor = 0

    for query_idx in torch.where(scores >= confidence_floor)[0].tolist():
        n_above_floor += 1
        cx, cy, bw, bh = [float(value) for value in pred_boxes[query_idx]]
        pred_box = np.asarray([
            max(0.0, min(frame.width, (cx - bw / 2) * frame.width)),
            max(0.0, min(frame.height, (cy - bh / 2) * frame.height)),
            max(0.0, min(frame.width, (cx + bw / 2) * frame.width)),
            max(0.0, min(frame.height, (cy + bh / 2) * frame.height)),
        ], dtype=np.float32)
        if pred_box[2] - pred_box[0] < 2 or pred_box[3] - pred_box[1] < 2:
            totals["gold_unmatched"] += 1
            continue
        ious = box_iou(pred_box, gt_boxes)
        if not len(ious) or float(ious.max()) < human_match_iou:
            totals["gold_unmatched"] += 1
            continue
        gt_idx = int(ious.argmax())
        class_id = int(classes[query_idx])
        if class_id != int(gt_classes[gt_idx]):
            totals["gold_class_conflict"] += 1
            continue
        candidates.append({
            "query_idx": int(query_idx),
            "kind": "positive",
            "box_xyxy": pred_box.tolist(),
            "class_logits": class_logits[query_idx].tolist(),
            "class_probs": class_probs[query_idx].tolist(),
            "score": float(scores[query_idx]),
            "_detection": Detection(
                class_id=class_id,
                score=float(scores[query_idx]),
                box_xyxy=tuple(float(v) for v in pred_box),
            ),
        })

    kept = apply_class_agnostic_nms([item["_detection"] for item in candidates], iou_threshold=nms_iou)
    keep_keys = {(det.class_id, det.box_xyxy, det.score) for det in kept}
    targets = []
    for item in candidates:
        det = item.pop("_detection")
        if (det.class_id, det.box_xyxy, det.score) in keep_keys:
            targets.append(item)
            totals["gold_positive"] += 1
    targets.sort(key=lambda row: row["score"], reverse=True)
    if not targets:
        totals["gold_frames_without_positive_target"] += 1
    combined_frames.append({
        "frame_stem": stem,
        "camera_id": frame.camera_id,
        "split": "train",
        "source": "gold",
        "image_path": frame.image_path.resolve().relative_to(ROOT).as_posix(),
        "image_size_wh": [frame.width, frame.height],
        "reviewed": True,
        "rejected": False,
        "active_human_box_count": len(frame.boxes),
        "deleted_human_box_count": 0,
        "queries_above_confidence_floor": n_above_floor,
        "targets": targets,
    })

combined_stems = {row["frame_stem"] for row in combined_frames}
assert len(combined_frames) == 1191 and combined_stems == expected_train
assert all(row.get("split") == "train" for row in combined_frames)
if any(row.get("source") == "gold" for row in hitl_manifest["frames"]):
    raise ValueError("Unexpected Gold rows in HITL-only prepared manifest.")

output_dir.mkdir(parents=True, exist_ok=True)
manifest = {
    "status": "complete",
    "format": "grounding_dino_span_soft_targets_human_provenance_v3_full_train",
    "source_manifest": raw_manifest_path.relative_to(ROOT).as_posix(),
    "source_split_manifest": split_manifest_path.relative_to(ROOT).as_posix(),
    "hitl_prepared_manifest": hitl_manifest_path.relative_to(ROOT).as_posix(),
    "class_names": list(CLASS_NAMES),
    "confidence_floor": confidence_floor,
    "human_match_iou": human_match_iou,
    "nms_iou": nms_iou,
    "matching_policy": "HITL positives require reviewed active box and class agreement; HITL negatives require explicit deletion; Gold positives require Gold box and class agreement; unmatched/conflicting queries ignored.",
    "target_scope": {"train": 1191, "val": 0, "test": 0},
    "frame_count": len(combined_frames),
    "totals": totals,
    "frames": combined_frames,
}
with output_manifest_path.open("x", encoding="utf-8") as handle:
    json.dump(manifest, handle, indent=2, ensure_ascii=False)
print(f"Prepared KD manifest: {output_manifest_path}")
print(json.dumps({"frame_count": len(combined_frames), "totals": totals}, indent=2))
