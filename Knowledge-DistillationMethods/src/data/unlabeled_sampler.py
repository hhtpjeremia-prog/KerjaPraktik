"""Ekstraksi pool frame unlabeled (D_U) dari video kamera split `train` dan/atau `val`."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.config import (
    DEDUP_HAMMING_THRESHOLD,
    DEFAULT_SEED,
    UNLABELED_MIN_FRAME_GAP,
    ProjectPaths,
    load_split_by_camera,
    to_relative_posix,
)
from src.artifact_safety import refuse_partial_output_dir
from src.data.gold_dataset import GoldFrame, camera_id_from_stem, frame_number_from_stem
from src.data.roi import build_roi_crop, compute_ssim, difference_hash, hamming_distance, load_roi_config


def _reuse_completed_manifest(out_dir: Path) -> dict | None:
    """Reruns reuse a completed sample set instead of deleting/replacing its images."""
    manifest_path = out_dir / "unlabeled_manifest.json"
    if not manifest_path.is_file():
        refuse_partial_output_dir(out_dir, manifest_path)
        return None
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("status") != "complete":
        raise RuntimeError(
            f"Sampling output exists but is incomplete: {manifest_path}. "
            "Keep it for audit and choose a new output_dir for a fresh sampling run."
        )
    print(f"[SKIP] Reusing immutable sampling output: {manifest_path}")
    return payload


def sample_unlabeled_train_frames(
    paths: ProjectPaths,
    gold_train_frames: list[GoldFrame],
    *,
    target_frames: int = 600,
    min_frame_gap: int = UNLABELED_MIN_FRAME_GAP,
    dedup_hamming: int = DEDUP_HAMMING_THRESHOLD,
    dedup_ssim_threshold: float = 0.92,
    protected_stems: set[str] | None = None,
    seed: int = DEFAULT_SEED,
    output_dir: Path | None = None,
    extra_blocked_stems: set[str] | None = None,
) -> dict:
    """Ambil crop ROI unlabeled HANYA dari video split `train` dengan filter dHash + SSIM.

    - Frame pada `protected_stems` (kejadian penting yang wajib dipelajari model, khusus split `train`)
      tidak pernah dibuang oleh dHash/SSIM dedup.
    """
    protected = set(protected_stems or ())
    split_by_camera = load_split_by_camera(paths.group_split_path)
    roi_config = load_roi_config(paths.roi_config_path)

    # Kumpulkan nomor frame gold yang sudah ada per kamera untuk menjaga jarak temporal.
    gold_frames_by_camera: dict[str, list[int]] = defaultdict(list)
    gold_stems: set[str] = set()
    for gf in gold_train_frames:
        gold_stems.add(gf.frame_stem)
        gold_frames_by_camera[gf.camera_id].append(frame_number_from_stem(gf.frame_stem))
    # Frame batch sebelumnya (mis. D_U1/HITL) ikut diblokir agar batch baru 100% disjoint.
    for blocked_stem in extra_blocked_stems or ():
        gold_stems.add(blocked_stem)
        gold_frames_by_camera[camera_id_from_stem(blocked_stem)].append(frame_number_from_stem(blocked_stem))

    train_videos = []
    for video_path in sorted(paths.videos_dir.glob("*.mp4")):
        camera_id = camera_id_from_stem(video_path.stem)
        if split_by_camera.get(camera_id) == "train":
            train_videos.append((camera_id, video_path))
    if not train_videos:
        raise FileNotFoundError(f"Tidak ada video kamera split `train` di {paths.videos_dir}")

    # Hitung kandidat frame terpisah minimal `min_frame_gap` dari frame gold dan sesamanya.
    candidates_by_camera: dict[str, list[tuple[Path, int]]] = {}
    for camera_id, video_path in train_videos:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Gagal membuka video: {video_path}")
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        blocked = gold_frames_by_camera[camera_id]
        pool: list[tuple[Path, int]] = []
        last_picked: int | None = None
        for idx in range(0, total_frames, min_frame_gap):
            if any(abs(idx - b) < min_frame_gap for b in blocked):
                continue
            if last_picked is not None and idx - last_picked < min_frame_gap:
                continue
            pool.append((video_path, idx))
            last_picked = idx
        candidates_by_camera[camera_id] = pool

    total_capacity = sum(len(v) for v in candidates_by_camera.values())
    effective_target = min(target_frames, total_capacity)
    if effective_target <= 0:
        raise RuntimeError("Kapasitas kandidat unlabeled train kosong.")

    # Alokasi proporsional antar kamera train dengan stratifikasi temporal.
    rng = random.Random(seed)
    selected_jobs: list[tuple[str, Path, int]] = []
    quotas = {
        cam: effective_target * len(pool) // total_capacity
        for cam, pool in candidates_by_camera.items()
    }
    remainder = effective_target - sum(quotas.values())
    for cam in sorted(
        candidates_by_camera,
        key=lambda c: (-(len(candidates_by_camera[c]) % total_capacity), c),
    )[:remainder]:
        quotas[cam] += 1

    for cam, pool in sorted(candidates_by_camera.items()):
        quota = quotas[cam]
        if quota <= 0:
            continue
        strata = np.array_split(np.arange(len(pool)), quota)
        for stratum in strata:
            chosen_idx = int(rng.choice(stratum.tolist()))
            video_path, frame_idx = pool[chosen_idx]
            selected_jobs.append((cam, video_path, frame_idx))

    out_dir = output_dir or paths.unlabeled_dir
    existing = _reuse_completed_manifest(out_dir)
    if existing is not None:
        return existing
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for stale in img_dir.glob("*.png"):
        stale.unlink()

    jobs_by_video: dict[Path, list[tuple[str, int]]] = defaultdict(list)
    for cam, video_path, frame_idx in selected_jobs:
        jobs_by_video[video_path].append((cam, frame_idx))

    saved_records: list[dict] = []
    skipped_near_dup_dhash = 0
    skipped_near_dup_ssim = 0

    for video_path, items in sorted(jobs_by_video.items()):
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Gagal membuka video: {video_path}")
        last_hash: int | None = None
        last_gray: np.ndarray | None = None
        for cam, frame_idx in sorted(items, key=lambda x: x[1]):
            stem = f"{video_path.stem}_frame_{frame_idx:06d}"
            if stem in gold_stems:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            crop_img, offset_x, offset_y, scale = build_roi_crop(
                Image.fromarray(rgb), roi_config.get(cam)
            )
            gray = np.asarray(crop_img.convert("L"), dtype=np.uint8)
            hval = difference_hash(gray)
            is_protected = stem in protected
            if not is_protected and last_hash is not None:
                if hamming_distance(hval, last_hash) <= dedup_hamming:
                    skipped_near_dup_dhash += 1
                    continue
                if last_gray is not None and compute_ssim(gray, last_gray) >= dedup_ssim_threshold:
                    skipped_near_dup_ssim += 1
                    continue
            last_hash = hval
            last_gray = gray

            dst_img = img_dir / f"{stem}.png"
            crop_img.save(dst_img)
            saved_records.append(
                {
                    "frame_stem": stem,
                    "camera_id": cam,
                    "split": "train",
                    "frame_index": frame_idx,
                    "protected": is_protected,
                    "image_path": to_relative_posix(dst_img, paths.root),
                    "width": crop_img.size[0],
                    "height": crop_img.size[1],
                    "offset_x": offset_x,
                    "offset_y": offset_y,
                    "scale": round(float(scale), 6),
                }
            )
        cap.release()

    manifest = {
        "status": "complete",
        "split": "train_unlabeled_only",
        "seed": seed,
        "min_frame_gap": min_frame_gap,
        "dedup_hamming_threshold": dedup_hamming,
        "dedup_ssim_threshold": dedup_ssim_threshold,
        "skipped_near_duplicates": skipped_near_dup_dhash + skipped_near_dup_ssim,
        "skipped_by_dhash": skipped_near_dup_dhash,
        "skipped_by_ssim": skipped_near_dup_ssim,
        "protected_frames_kept": sum(1 for r in saved_records if r["protected"]),
        "total_frames": len(saved_records),
        "frames_by_camera": {
            cam: sum(1 for r in saved_records if r["camera_id"] == cam)
            for cam in sorted({r["camera_id"] for r in saved_records})
        },
        "frames": saved_records,
    }
    (out_dir / "unlabeled_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def sample_unlabeled_val_frames(
    paths: ProjectPaths,
    gold_val_frames: list[GoldFrame],
    *,
    target_frames: int = 300,
    min_frame_gap: int = UNLABELED_MIN_FRAME_GAP,
    dedup_hamming: int = DEDUP_HAMMING_THRESHOLD,
    dedup_ssim_threshold: float = 0.92,
    seed: int = DEFAULT_SEED,
    output_dir: Path | None = None,
    extra_blocked_stems: set[str] | None = None,
) -> dict:
    """Ambil crop ROI unlabeled HANYA dari video split `val` dengan filter dHash + SSIM.

    Fungsi ini paralel dengan `sample_unlabeled_train_frames` tapi HANYA memproses
    kamera split `val` (mis. `pemda2`) untuk ekspansi val set di HITL v2.
    """
    split_by_camera = load_split_by_camera(paths.group_split_path)
    roi_config = load_roi_config(paths.roi_config_path)

    # Kumpulkan frame gold val yang sudah ada (untuk menjaga jarak temporal).
    gold_frames_by_camera: dict[str, list[int]] = defaultdict(list)
    gold_stems: set[str] = set()
    for gf in gold_val_frames:
        gold_stems.add(gf.frame_stem)
        gold_frames_by_camera[gf.camera_id].append(frame_number_from_stem(gf.frame_stem))
    # Frame dari batch sebelumnya ikut diblokir.
    for blocked_stem in extra_blocked_stems or ():
        gold_stems.add(blocked_stem)
        cam_id = camera_id_from_stem(blocked_stem)
        if split_by_camera.get(cam_id) == "val":
            gold_frames_by_camera[cam_id].append(frame_number_from_stem(blocked_stem))

    val_videos = []
    for video_path in sorted(paths.videos_dir.glob("*.mp4")):
        camera_id = camera_id_from_stem(video_path.stem)
        if split_by_camera.get(camera_id) == "val":
            val_videos.append((camera_id, video_path))
    if not val_videos:
        raise FileNotFoundError(f"Tidak ada video kamera split `val` di {paths.videos_dir}")

    # Hitung kandidat frame terpisah minimal `min_frame_gap` dari frame gold dan sesamanya.
    candidates_by_camera: dict[str, list[tuple[Path, int]]] = {}
    for camera_id, video_path in val_videos:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Gagal membuka video: {video_path}")
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        blocked = gold_frames_by_camera[camera_id]
        pool: list[tuple[Path, int]] = []
        last_picked: int | None = None
        for idx in range(0, total_frames, min_frame_gap):
            if any(abs(idx - b) < min_frame_gap for b in blocked):
                continue
            if last_picked is not None and idx - last_picked < min_frame_gap:
                continue
            pool.append((video_path, idx))
            last_picked = idx
        candidates_by_camera[camera_id] = pool

    total_capacity = sum(len(v) for v in candidates_by_camera.values())
    effective_target = min(target_frames, total_capacity)
    if effective_target <= 0:
        raise RuntimeError("Kapasitas kandidat unlabeled val kosong.")

    # Alokasi proporsional antar kamera val (biasanya hanya pemda2).
    rng = random.Random(seed)
    selected_jobs: list[tuple[str, Path, int]] = []
    quotas = {
        cam: effective_target * len(pool) // total_capacity
        for cam, pool in candidates_by_camera.items()
    }
    remainder = effective_target - sum(quotas.values())
    for cam in sorted(
        candidates_by_camera,
        key=lambda c: (-(len(candidates_by_camera[c]) % total_capacity), c),
    )[:remainder]:
        quotas[cam] += 1

    for cam, pool in sorted(candidates_by_camera.items()):
        quota = quotas[cam]
        if quota <= 0:
            continue
        strata = np.array_split(np.arange(len(pool)), quota)
        for stratum in strata:
            chosen_idx = int(rng.choice(stratum.tolist()))
            video_path, frame_idx = pool[chosen_idx]
            selected_jobs.append((cam, video_path, frame_idx))

    out_dir = output_dir or paths.unlabeled_val_r2_dir
    existing = _reuse_completed_manifest(out_dir)
    if existing is not None:
        return existing
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for stale in img_dir.glob("*.png"):
        stale.unlink()

    jobs_by_video: dict[Path, list[tuple[str, int]]] = defaultdict(list)
    for cam, video_path, frame_idx in selected_jobs:
        jobs_by_video[video_path].append((cam, frame_idx))

    saved_records: list[dict] = []
    skipped_near_dup_dhash = 0
    skipped_near_dup_ssim = 0

    for video_path, items in sorted(jobs_by_video.items()):
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Gagal membuka video: {video_path}")
        last_hash: int | None = None
        last_gray: np.ndarray | None = None
        for cam, frame_idx in sorted(items, key=lambda x: x[1]):
            stem = f"{video_path.stem}_frame_{frame_idx:06d}"
            if stem in gold_stems:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            crop_img, offset_x, offset_y, scale = build_roi_crop(
                Image.fromarray(rgb), roi_config.get(cam)
            )
            gray = np.asarray(crop_img.convert("L"), dtype=np.uint8)
            hval = difference_hash(gray)
            if last_hash is not None:
                if hamming_distance(hval, last_hash) <= dedup_hamming:
                    skipped_near_dup_dhash += 1
                    continue
                if last_gray is not None and compute_ssim(gray, last_gray) >= dedup_ssim_threshold:
                    skipped_near_dup_ssim += 1
                    continue
            last_hash = hval
            last_gray = gray

            dst_img = img_dir / f"{stem}.png"
            crop_img.save(dst_img)
            saved_records.append(
                {
                    "frame_stem": stem,
                    "camera_id": cam,
                    "split": "val",
                    "frame_index": frame_idx,
                    "protected": False,
                    "image_path": to_relative_posix(dst_img, paths.root),
                    "width": crop_img.size[0],
                    "height": crop_img.size[1],
                    "offset_x": offset_x,
                    "offset_y": offset_y,
                    "scale": round(float(scale), 6),
                }
            )
        cap.release()

    manifest = {
        "status": "complete",
        "split": "val_unlabeled_only",
        "seed": seed,
        "min_frame_gap": min_frame_gap,
        "dedup_hamming_threshold": dedup_hamming,
        "dedup_ssim_threshold": dedup_ssim_threshold,
        "skipped_near_duplicates": skipped_near_dup_dhash + skipped_near_dup_ssim,
        "skipped_by_dhash": skipped_near_dup_dhash,
        "skipped_by_ssim": skipped_near_dup_ssim,
        "protected_frames_kept": 0,
        "total_frames": len(saved_records),
        "frames_by_camera": {
            cam: sum(1 for r in saved_records if r["camera_id"] == cam)
            for cam in sorted({r["camera_id"] for r in saved_records})
        },
        "frames": saved_records,
    }
    (out_dir / "unlabeled_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest
