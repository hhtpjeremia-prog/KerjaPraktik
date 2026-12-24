#!/usr/bin/env python3
"""Encode all 50 stride=1 (25 fps) revisi_kp overlay MP4s for fast web streaming and upload to HF."""

from __future__ import annotations

import concurrent.futures
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import imageio_ffmpeg
from huggingface_hub import HfApi

REPO_ID = "Olannnn/bogor-headlight-overlays"
MODELS = (
    "teacher_v3",
    "student_baseline",
    "student_distilled",
    "student_distilled_feature_only",
    "student_distilled_hybrid",
)
SRC_ROOT = Path(r"C:\Users\Public\LocalProjects\KerjaPraktek\Knowledge-DistillationMethods\outputs\nb09_bytetrack")
STAGE_ROOT = Path(r"C:\Users\Public\LocalProjects\KerjaPraktek\Knowledge-DistillationMethods\tmp_hf_25fps")
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
MAX_WORKERS = 4
UPLOAD_CHUNK = 2


def encode_one(job: tuple[Path, Path, str]) -> tuple[str, int, int]:
    src, dst, rel = job
    dst.parent.mkdir(parents=True, exist_ok=True)
    orig_bytes = src.stat().st_size
    if dst.exists() and dst.stat().st_size > 1_000_000:
        return rel, orig_bytes, dst.stat().st_size
    cmd = [
        FFMPEG,
        "-y",
        "-i", str(src),
        "-c:v", "libx264",
        "-preset", "fast",
        "-g", "50",
        "-keyint_min", "25",
        "-sc_threshold", "0",
        "-b:v", "220k",
        "-maxrate", "350k",
        "-bufsize", "700k",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-an",
        str(dst),
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0 or not dst.exists() or dst.stat().st_size < 100_000:
        raise RuntimeError(f"ffmpeg failed for {rel}: {res.stderr[-400:]}")
    return rel, orig_bytes, dst.stat().st_size


def upload_chunk(api: HfApi, chunk: list[tuple[Path, str]], chunk_idx: int, total_chunks: int) -> str:
    # Build a tiny temporary folder with only this chunk's files to avoid HF timeouts
    chunk_dir = STAGE_ROOT / f"_chunk_{chunk_idx:02d}"
    if chunk_dir.exists():
        shutil.rmtree(chunk_dir)
    try:
        for local_file, rel_hf in chunk:
            target = chunk_dir / rel_hf
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(local_file, target)
        for attempt in range(1, 4):
            try:
                info = api.upload_folder(
                    repo_id=REPO_ID,
                    repo_type="dataset",
                    folder_path=str(chunk_dir),
                    commit_message=f"chore(video): 25fps stride=1 faststart chunk {chunk_idx}/{total_chunks}",
                )
                return str(info.commit_url)
            except Exception as exc:
                if attempt == 3:
                    raise
                print(f"[RETRY {attempt}] chunk {chunk_idx}: {exc}", flush=True)
                time.sleep(8 * attempt)
    finally:
        if chunk_dir.exists():
            shutil.rmtree(chunk_dir, ignore_errors=True)
    raise RuntimeError("unreachable")


def main() -> None:
    jobs: list[tuple[Path, Path, str]] = []
    for model in MODELS:
        ov_dir = SRC_ROOT / model / "overlays"
        for src in sorted(ov_dir.glob("*overlay*.mp4")):
            if "_raw" in src.name:
                continue
            rel = f"revisi_kp/{model}/{src.name}"
            dst = STAGE_ROOT / rel
            jobs.append((src, dst, rel))

    print(f"[PLAN] {len(jobs)} MP4 files (25 fps, -g 50, ~220k CBR/VBR, faststart)", flush=True)
    if len(jobs) != 50:
        print(f"[WARN] Expected 50 files, found {len(jobs)}", flush=True)

    orig_total = 0
    comp_total = 0
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for idx, (rel, o_b, c_b) in enumerate(ex.map(encode_one, jobs), 1):
            orig_total += o_b
            comp_total += c_b
            if idx % 5 == 0 or idx == len(jobs):
                print(f"[ENC {idx:02d}/{len(jobs)}] {rel} -> {c_b/1e6:.1f} MB (was {o_b/1e6:.1f} MB)", flush=True)

    print(
        f"[ENC DONE] {orig_total/1e6:.1f} MB -> {comp_total/1e6:.1f} MB in {time.perf_counter()-t0:.0f}s",
        flush=True,
    )

    api = HfApi()
    uploads = [(dst, rel) for _, dst, rel in jobs]
    chunks = [uploads[i : i + UPLOAD_CHUNK] for i in range(0, len(uploads), UPLOAD_CHUNK)]
    commit_urls: list[str] = []
    for c_idx, chunk in enumerate(chunks, 1):
        url = upload_chunk(api, chunk, c_idx, len(chunks))
        commit_urls.append(url)
        print(f"[UP {c_idx:02d}/{len(chunks)}] {url}", flush=True)

    print(f"[DONE] Uploaded {len(uploads)} files in {len(commit_urls)} commits.", flush=True)
    if commit_urls:
        print(f"[LAST COMMIT] {commit_urls[-1]}", flush=True)
    shutil.rmtree(STAGE_ROOT, ignore_errors=True)


if __name__ == "__main__":
    main()
