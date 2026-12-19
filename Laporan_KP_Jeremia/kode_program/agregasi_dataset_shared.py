import csv
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from IPython.display import Markdown, display

cwd = Path.cwd().resolve()
PROJECT_ROOT = next((p for p in (cwd, *cwd.parents) if (p / "src" / "config.py").is_file()), cwd)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.artifact_safety import refuse_partial_output_dir, write_json_once
from src.config import CLASS_NAMES, ProjectPaths, load_split_by_camera, to_relative_posix
from src.data.gold_dataset import (
    assert_no_camera_or_frame_leakage,
    link_or_copy,
    load_all_gold_frames,
    load_curated_hitl_as_gold_frames,
    write_yolo_data_yaml,
    xyxy_to_yolo_line,
)

paths = ProjectPaths(PROJECT_ROOT)
dataset_dir = paths.outputs_dir / "datasets" / "shared_split_hitl_v2_1191_345_254"
dataset_manifest_path = dataset_dir / "shared_split_manifest.json"

gold = load_all_gold_frames(paths)
split_by_camera = load_split_by_camera(paths.group_split_path)
hitl_v1_train = load_curated_hitl_as_gold_frames(
    paths.curated_hitl_manifest_path, paths.root, split_by_camera, allowed_splits={"train"}
)
hitl_v2 = load_curated_hitl_as_gold_frames(
    paths.curated_hitl_v2_manifest_path, paths.root, split_by_camera, allowed_splits={"train", "val"}
)
hitl_v2_train = [frame for frame in hitl_v2 if frame.split == "train"]
hitl_v2_val = [frame for frame in hitl_v2 if frame.split == "val"]

frames_by_split = {
    "train": gold["train"] + hitl_v1_train + hitl_v2_train,
    "val": gold["val"] + hitl_v2_val,
    "test": gold["test"],
}
expected_counts = {"train": 1191, "val": 345, "test": 254}
assert {key: len(value) for key, value in frames_by_split.items()} == expected_counts
assert_no_camera_or_frame_leakage(frames_by_split)
assert len(hitl_v1_train) == 277 and len(hitl_v2_train) == 719 and len(hitl_v2_val) == 266

source_counts = {
    "train": {"gold": len(gold["train"]), "hitl_v1": len(hitl_v1_train), "hitl_v2": len(hitl_v2_train)},
    "val": {"gold": len(gold["val"]), "hitl_v1": 0, "hitl_v2": len(hitl_v2_val)},
    "test": {"gold": len(gold["test"]), "hitl_v1": 0, "hitl_v2": 0},
}

def frame_summary(frames):
    boxes = Counter(box.class_name for frame in frames for box in frame.boxes)
    return {"frames": len(frames), "boxes": {name: boxes[name] for name in CLASS_NAMES}}

if dataset_manifest_path.is_file():
    dataset_manifest = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
    assert dataset_manifest.get("status") == "complete"
    assert dataset_manifest.get("split_frame_counts") == expected_counts
    print(f"[SKIP] Reusing complete dataset: {dataset_manifest_path}")
else:
    if dataset_dir.exists() and any(dataset_dir.iterdir()):
        # Resume only when every expected image and label already exists and matches.
        for split_name, frames in frames_by_split.items():
            image_dir = dataset_dir / "images" / split_name
            label_dir = dataset_dir / "labels" / split_name
            expected_images = {f.frame_stem + (f.image_path.suffix.lower() or ".png") for f in frames}
            expected_labels = {f.frame_stem + ".txt" for f in frames}
            actual_images = {p.name for p in image_dir.iterdir() if p.is_file()} if image_dir.is_dir() else set()
            actual_labels = {p.name for p in label_dir.iterdir() if p.is_file()} if label_dir.is_dir() else set()
            assert actual_images == expected_images, f"Partial image set preserved: {split_name}"
            assert actual_labels == expected_labels, f"Partial label set preserved: {split_name}"
            for frame in frames:
                expected_text = "\n".join(xyxy_to_yolo_line(box, frame.width, frame.height) for box in frame.boxes) + "\n"
                assert (label_dir / f"{frame.frame_stem}.txt").read_text(encoding="utf-8") == expected_text
        assert (dataset_dir / "data.yaml").is_file(), "Dataset YAML missing; preserve this partial output and choose a new directory."
        print("[SKIP] Existing files match the full expected split; finalizing the write-once manifest.")
    else:
        refuse_partial_output_dir(dataset_dir, dataset_manifest_path)
        for split_name, frames in frames_by_split.items():
            image_dir = dataset_dir / "images" / split_name
            label_dir = dataset_dir / "labels" / split_name
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)
            for frame in frames:
                stem = frame.frame_stem
                suffix = frame.image_path.suffix.lower() or ".png"
                link_or_copy(frame.image_path, image_dir / f"{stem}{suffix}")
                lines = [xyxy_to_yolo_line(box, frame.width, frame.height) for box in frame.boxes]
                (label_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        write_yolo_data_yaml(dataset_dir)
    data_yaml = dataset_dir / "data.yaml"
    dataset_manifest = {
        "status": "complete",
        "schema_version": 1,
        "class_names": list(CLASS_NAMES),
        "data_yaml": to_relative_posix(data_yaml, paths.root),
        "split_frame_counts": expected_counts,
        "source_frame_counts": source_counts,
        "split_summaries": {split_name: frame_summary(items) for split_name, items in frames_by_split.items()},
        "pseudo_du2_included": False,
        "test_policy": "gold_test_only; evaluate final checkpoint only",
        "frame_sources": {
            split_name: [{"frame_stem": f.frame_stem, "source": "gold" if f in gold[split_name] else ("hitl_v1" if f in hitl_v1_train else "hitl_v2"), "camera_id": f.camera_id}
                         for f in items]
            for split_name, items in frames_by_split.items()
        },
    }
    write_json_once(dataset_manifest_path, dataset_manifest)
    print(f"Created dataset: {dataset_dir}")

display(pd.DataFrame([
    {"split": split_name, **source_counts[split_name], "total": expected_counts[split_name], **frame_summary(frames_by_split[split_name])}
    for split_name in ("train", "val", "test")
]))
print("YOLO data config:", dataset_dir / "data.yaml")