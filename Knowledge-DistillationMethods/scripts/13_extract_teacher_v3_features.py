"""Extract 640x640 letterbox-aligned multi-scale Teacher v3 features for 1,191 Train images.

Saves per-frame float16 CPU tensors {"p3": (256, 80, 80), "p4": (256, 40, 40), "p5": (256, 20, 20)}
to outputs/teacher_features_v3_1191/feats/<stem>.pt and writes manifest.json upon completion.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
from ultralytics.data.augment import LetterBox

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EXPECTED_SHAPES = {
    "p3": (256, 80, 80),
    "p4": (256, 40, 40),
    "p5": (256, 20, 20),
}
EXPECTED_NUM_FRAMES = 1191


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to run feature extraction.")
    device = torch.device("cuda")

    checkpoint_dir = ROOT / "outputs/teacher_dino_v3/best_checkpoint"
    images_dir = ROOT / "outputs/datasets/shared_split_hitl_v2_1191_345_254/images/train"
    out_dir = ROOT / "outputs/teacher_features_v3_1191"
    feats_dir = out_dir / "feats"
    manifest_path = out_dir / "manifest.json"

    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"Teacher checkpoint not found: {checkpoint_dir}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Train images directory not found: {images_dir}")

    image_paths = sorted(p for p in images_dir.iterdir() if p.is_file())
    if len(image_paths) != EXPECTED_NUM_FRAMES:
        raise RuntimeError(f"Expected {EXPECTED_NUM_FRAMES} train images, found {len(image_paths)}")

    feats_dir.mkdir(parents=True, exist_ok=True)

    # Match _letterbox_xyxy in src/student/offline_dino_kd.py (YOLO11n 640x640 center=True, pad=114)
    letterbox = LetterBox(
        new_shape=(640, 640),
        auto=False,
        scale_fill=False,
        scaleup=True,
        center=True,
        padding_value=114,
    )

    processor = AutoProcessor.from_pretrained(checkpoint_dir, local_files_only=True)
    dino = (
        AutoModelForZeroShotObjectDetection.from_pretrained(checkpoint_dir, local_files_only=True)
        .to(device)
        .eval()
    )

    pixel_mask = torch.ones((1, 640, 640), dtype=torch.long, device=device)
    verified_first = False
    extracted = 0
    skipped = 0
    t0 = time.perf_counter()

    with torch.inference_mode():
        for idx, img_path in enumerate(image_paths, start=1):
            out_file = feats_dir / f"{img_path.stem}.pt"
            if out_file.is_file():
                skipped += 1
                if not verified_first:
                    cached = torch.load(out_file, map_location="cpu", weights_only=True)
                    for k, expected_shape in EXPECTED_SHAPES.items():
                        assert tuple(cached[k].shape) == expected_shape, f"{k}: {cached[k].shape}"
                        assert cached[k].dtype == torch.float16, f"{k}: {cached[k].dtype}"
                    verified_first = True
                continue

            with Image.open(img_path) as im:
                rgb = np.asarray(im.convert("RGB"))
            lb_img = letterbox(image=rgb)
            inputs = processor(
                images=Image.fromarray(lb_img),
                do_resize=False,
                do_pad=False,
                return_tensors="pt",
            )
            pixel_values = inputs["pixel_values"].to(device)
            assert tuple(pixel_values.shape) == (1, 3, 640, 640), f"Unexpected pixel_values: {pixel_values.shape}"

            vision_features, _ = dino.model.backbone(pixel_values, pixel_mask)
            feats = {
                f"p{i + 3}": dino.model.input_proj_vision[i](vision_features[i][0])[0]
                .detach()
                .to(torch.float16)
                .cpu()
                for i in (0, 1, 2)
            }

            if not verified_first:
                for k, expected_shape in EXPECTED_SHAPES.items():
                    assert tuple(feats[k].shape) == expected_shape, f"{k}: {feats[k].shape}"
                    assert feats[k].dtype == torch.float16, f"{k}: {feats[k].dtype}"
                verified_first = True
                print(
                    f"[Verified first image {img_path.name}] "
                    + ", ".join(f"{k}={tuple(v.shape)} ({v.dtype})" for k, v in feats.items()),
                    flush=True,
                )

            tmp_file = out_file.with_suffix(".pt.tmp")
            torch.save(feats, tmp_file)
            tmp_file.replace(out_file)
            extracted += 1

            if idx % 100 == 0 or idx == len(image_paths):
                elapsed = time.perf_counter() - t0
                print(
                    f"[{idx}/{len(image_paths)}] extracted={extracted}, skipped={skipped}, elapsed={elapsed:.1f}s",
                    flush=True,
                )

    pt_files = list(feats_dir.glob("*.pt"))
    if len(pt_files) != EXPECTED_NUM_FRAMES:
        raise RuntimeError(f"Expected {EXPECTED_NUM_FRAMES} .pt files in {feats_dir}, found {len(pt_files)}")

    manifest = {
        "status": "complete",
        "num_frames": len(pt_files),
        "shapes": {k: list(v) for k, v in EXPECTED_SHAPES.items()},
        "dtype": "float16",
        "checkpoint": "outputs/teacher_dino_v3/best_checkpoint",
        "images_dir": "outputs/datasets/shared_split_hitl_v2_1191_345_254/images/train",
        "feats_dir": "outputs/teacher_features_v3_1191/feats",
    }
    tmp_manifest = manifest_path.with_suffix(".json.tmp")
    tmp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp_manifest.replace(manifest_path)

    total_time = time.perf_counter() - t0
    print(f"Done in {total_time:.2f}s. Manifest saved to {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
