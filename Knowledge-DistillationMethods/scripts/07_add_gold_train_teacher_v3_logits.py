"""Cache Teacher v3 raw logits for the 195 Gold train frames and assemble full-train index.

All outputs are versioned and write-once. Existing HITL cache files are referenced,
not copied or modified. Val and test frames are rejected before inference.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CLASS_NAMES, DINO_COMBINED_PROMPT, ProjectPaths  # noqa: E402
from src.data.gold_dataset import load_all_gold_frames  # noqa: E402


paths = ProjectPaths(ROOT)
shared_manifest_path = paths.outputs_dir / "datasets/shared_split_hitl_v2_1191_345_254/shared_split_manifest.json"
hitl_manifest_path = paths.outputs_dir / "teacher_logits_v3/manifest.json"
checkpoint = paths.outputs_dir / "teacher_dino_v3/best_checkpoint"
addition_dir = paths.outputs_dir / "teacher_logits_v3_gold_train_20261201"
addition_manifest_path = addition_dir / "manifest.json"
addition_tensor_dir = addition_dir / "frames"
combined_dir = paths.outputs_dir / "teacher_logits_v3_full_train_1191_345_254"
combined_manifest_path = combined_dir / "manifest.json"


def read_complete(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "complete":
        raise RuntimeError(f"Manifest incomplete: {path}")
    return payload


def save_json_once(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


shared = read_complete(shared_manifest_path)
hitl = read_complete(hitl_manifest_path)
assert shared["split_frame_counts"] == {"train": 1191, "val": 345, "test": 254}
assert hitl["prompt"] == DINO_COMBINED_PROMPT
assert hitl["class_names"] == list(CLASS_NAMES)
assert hitl["frame_count"] == 996
assert all(row["split"] == "train" for row in hitl["frames"])

sources = shared["frame_sources"]
gold_stems = {row["frame_stem"] for row in sources["train"] if row["source"] == "gold"}
val_stems = {row["frame_stem"] for row in sources["val"]}
test_stems = {row["frame_stem"] for row in sources["test"]}
hitl_stems = {row["frame_stem"] for row in hitl["frames"]}
assert len(gold_stems) == 195
assert len(hitl_stems) == 996
assert not (gold_stems & hitl_stems)
assert not ((gold_stems | hitl_stems) & (val_stems | test_stems))

if combined_manifest_path.is_file():
    combined = read_complete(combined_manifest_path)
    assert combined["frame_count"] == 1191
    assert {row["frame_stem"] for row in combined["frames"]} == gold_stems | hitl_stems
    print(f"[SKIP] Reusing complete combined cache: {combined_manifest_path}")
    raise SystemExit(0)

gold_by_stem = {
    frame.frame_stem: frame
    for frame in load_all_gold_frames(paths)["train"]
    if frame.frame_stem in gold_stems
}
if set(gold_by_stem) != gold_stems:
    raise RuntimeError(f"Gold train manifest mismatch: expected {len(gold_stems)}, loaded {len(gold_by_stem)}")
if not checkpoint.is_dir():
    raise FileNotFoundError(f"Teacher v3 checkpoint not found: {checkpoint}")

addition_dir.mkdir(parents=True, exist_ok=True)
addition_tensor_dir.mkdir(parents=True, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
if addition_manifest_path.is_file():
    addition = read_complete(addition_manifest_path)
    assert {row["frame_stem"] for row in addition["frames"]} == gold_stems
    print(f"[SKIP] Reusing complete Gold logits cache: {addition_manifest_path}")
else:
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    processor.image_processor.size = {"shortest_edge": 480, "longest_edge": 640}
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        checkpoint, local_files_only=True
    ).to(device).eval()
    existing_gold_files = {path.stem for path in addition_tensor_dir.glob("*.pt")}
    if existing_gold_files - gold_stems:
        raise RuntimeError("Gold cache folder contains unexpected tensor files; preserved without modification.")

    records = []
    with torch.inference_mode():
        for index, stem in enumerate(sorted(gold_stems), start=1):
            frame = gold_by_stem[stem]
            tensor_path = addition_tensor_dir / f"{stem}.pt"
            with Image.open(frame.image_path) as source:
                image = source.convert("RGB")
                width, height = image.size
                if (width, height) != (frame.width, frame.height):
                    raise ValueError(f"Image dimensions changed for {stem}")
                inputs = processor(images=image, text=DINO_COMBINED_PROMPT, return_tensors="pt").to(device)
                outputs = model(**inputs)
                target = {
                    "logits": outputs.logits[0].detach().float().cpu(),
                    "pred_boxes": outputs.pred_boxes[0].detach().float().cpu(),
                    "input_ids": inputs["input_ids"][0].detach().cpu(),
                    "orig_size_wh": torch.tensor([width, height], dtype=torch.int32),
                }
            if tensor_path.exists():
                cached = torch.load(tensor_path, map_location="cpu", weights_only=True)
                if tuple(cached["logits"].shape) != tuple(target["logits"].shape):
                    raise ValueError(f"Existing partial tensor has incompatible shape: {tensor_path}")
            else:
                with tensor_path.open("xb") as handle:
                    torch.save(target, handle)
            records.append({
                "frame_stem": stem,
                "camera_id": frame.camera_id,
                "split": "train",
                "source": "gold",
                "image_path": frame.image_path.resolve().relative_to(ROOT).as_posix(),
                "orig_size_wh": [width, height],
                "teacher_target_path": tensor_path.relative_to(ROOT).as_posix(),
            })
            if index % 25 == 0 or index == len(gold_stems):
                print(f"Teacher v3 Gold train logits: {index}/{len(gold_stems)} ({device})")
    addition = {
        "status": "complete",
        "format": "grounding_dino_raw_logits_v1",
        "teacher_checkpoint": "teacher_dino_v3/best_checkpoint",
        "prompt": DINO_COMBINED_PROMPT,
        "class_names": list(CLASS_NAMES),
        "source": "gold_train_only_from_shared_split_hitl_v2",
        "source_split_manifest": shared_manifest_path.relative_to(ROOT).as_posix(),
        "frame_count": len(records),
        "frames": records,
    }
    save_json_once(addition_manifest_path, addition)

if addition["frame_count"] != 195 or any(row["split"] != "train" for row in addition["frames"]):
    raise RuntimeError("Gold cache validation failed; refusing to assemble combined manifest.")

combined_frames = list(hitl["frames"]) + list(addition["frames"])
combined_stems = [row["frame_stem"] for row in combined_frames]
if len(combined_stems) != 1191 or len(set(combined_stems)) != 1191:
    raise RuntimeError(f"Combined cache expected 1191 unique train frames, found {len(set(combined_stems))}")
combined_dir.mkdir(parents=True, exist_ok=True)
combined = {
    "status": "complete",
    "format": "grounding_dino_raw_logits_v1",
    "teacher_checkpoint": "teacher_dino_v3/best_checkpoint",
    "prompt": DINO_COMBINED_PROMPT,
    "class_names": list(CLASS_NAMES),
    "source": "shared_split_train_gold_plus_reviewed_hitl",
    "source_manifests": [
        hitl_manifest_path.relative_to(ROOT).as_posix(),
        addition_manifest_path.relative_to(ROOT).as_posix(),
    ],
    "split_counts": {"train": 1191, "val": 0, "test": 0},
    "excluded_split_counts": {"val": 345, "test": 254},
    "frame_count": len(combined_frames),
    "frames": combined_frames,
}
save_json_once(combined_manifest_path, combined)
print(f"Gold addition manifest: {addition_manifest_path}")
print(f"Combined train manifest: {combined_manifest_path}")
print("Validated frame counts: 996 HITL + 195 Gold = 1191 train; val/test cache = 0")
