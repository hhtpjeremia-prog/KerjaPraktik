from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

import concurrent.futures
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg
from huggingface_hub import HfApi

REPO_ID = "Olannnn/bogor-headlight-overlays"
REPO_TYPE = "dataset"

KD_ROOT = Path(r"C:\Users\Public\LocalProjects\KerjaPraktek\Knowledge-DistillationMethods")
PL_OVERLAYS_ROOT = Path(
    r"C:\Users\Public\LocalProjects\KerjaPraktek\pseudo-labelingMethods\output\nb06\overlays_browser"
)
STAGING_ROOT = KD_ROOT / "tmp_hf_web_mp4"

KD_MODELS = (
    "teacher_v3",
    "student_baseline",
    "student_distilled",
    "student_distilled_feature_only",
    "student_distilled_hybrid",
)


@dataclass(frozen=True)
class VideoTask:
    src: Path
    dst: Path
    hf_path: str


def collect_tasks() -> list[VideoTask]:
    tasks: list[VideoTask] = []

    for model in KD_MODELS:
        src_dir = KD_ROOT / "outputs" / "nb09_bytetrack" / model / "overlays"
        files = sorted(src_dir.glob("*.mp4"))
        if len(files) != 10:
            raise RuntimeError(f"Expected 10 MP4 files in {src_dir}, found {len(files)}")
        for src in files:
            hf_rel = f"revisi_kp/{model}/{src.name}"
            tasks.append(VideoTask(src=src, dst=STAGING_ROOT / hf_rel, hf_path=hf_rel))

    root_files = sorted(PL_OVERLAYS_ROOT.glob("atcs_*.mp4"))
    if len(root_files) != 5:
        raise RuntimeError(f"Expected 5 root atcs_*.mp4 files in {PL_OVERLAYS_ROOT}, found {len(root_files)}")
    for src in root_files:
        hf_rel = src.name
        tasks.append(VideoTask(src=src, dst=STAGING_ROOT / hf_rel, hf_path=hf_rel))

    wm_dir = PL_OVERLAYS_ROOT / "without_mask"
    wm_files = sorted(wm_dir.glob("atcs_*_without_mask.mp4"))
    if len(wm_files) != 5:
        raise RuntimeError(f"Expected 5 without_mask MP4 files in {wm_dir}, found {len(wm_files)}")
    for src in wm_files:
        hf_rel = f"without_mask/{src.name}"
        tasks.append(VideoTask(src=src, dst=STAGING_ROOT / hf_rel, hf_path=hf_rel))

    if len(tasks) != 60:
        raise RuntimeError(f"Expected 60 total tasks, got {len(tasks)}")
    return tasks


def compress_one(ffmpeg_exe: str, task: VideoTask) -> tuple[VideoTask, int, int, bool]:
    if task.src.resolve() == task.dst.resolve():
        raise ValueError(f"Refusing to overwrite source file: {task.src}")
    if task.dst.exists() and task.dst.stat().st_size > 0:
        return task, task.src.stat().st_size, task.dst.stat().st_size, True

    task.dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = task.dst.with_suffix(".tmp.mp4")
    if tmp_dst.exists():
        tmp_dst.unlink()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(task.src),
        "-vf",
        "scale='min(1280,iw)':-2",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "28",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(tmp_dst),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        tmp_dst.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg failed for {task.src} (exit {res.returncode}):\n{res.stderr[-1000:]}")
    if not tmp_dst.exists() or tmp_dst.stat().st_size == 0:
        tmp_dst.unlink(missing_ok=True)
        raise RuntimeError(f"Compressed file missing or empty: {tmp_dst}")
    tmp_dst.replace(task.dst)
    return task, task.src.stat().st_size, task.dst.stat().st_size, False


def upload_folder_with_retry(
    api: HfApi,
    *,
    label: str,
    folder_path: Path,
    path_in_repo: str,
    patterns: list[str],
    max_attempts: int = 4,
) -> str:
    for attempt in range(1, max_attempts + 1):
        try:
            info = api.upload_folder(
                folder_path=str(folder_path),
                path_in_repo=path_in_repo,
                repo_id=REPO_ID,
                repo_type=REPO_TYPE,
                allow_patterns=patterns,
                commit_message=f"Upload web-compressed MP4 overlays ({label})",
            )
            return info.commit_url
        except Exception as exc:
            if attempt == max_attempts:
                raise
            wait_s = 5 * attempt
            print(f"Retry {attempt}/{max_attempts - 1} for '{label}' in {wait_s}s after error: {exc}", flush=True)
            time.sleep(wait_s)
    raise RuntimeError("Unreachable")


def main() -> None:
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    tasks = collect_tasks()
    print(f"Collected {len(tasks)} videos. Using ffmpeg: {ffmpeg_exe}", flush=True)

    STAGING_ROOT.mkdir(parents=True, exist_ok=True)

    total_orig_bytes = 0
    total_comp_bytes = 0
    local_sizes: dict[str, int] = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(compress_one, ffmpeg_exe, t) for t in tasks]
        for idx, fut in enumerate(concurrent.futures.as_completed(futures), start=1):
            task, orig_b, comp_b, skipped = fut.result()
            total_orig_bytes += orig_b
            total_comp_bytes += comp_b
            local_sizes[task.hf_path] = comp_b
            tag = " [cached]" if skipped else ""
            print(
                f"[{idx:02d}/{len(tasks)}]{tag} {task.hf_path}: "
                f"{orig_b / (1024 * 1024):.2f} MB -> {comp_b / (1024 * 1024):.2f} MB",
                flush=True,
            )

    orig_mb = total_orig_bytes / (1024 * 1024)
    comp_mb = total_comp_bytes / (1024 * 1024)
    print(f"\nCompression complete: {len(tasks)} files | {orig_mb:.2f} MB -> {comp_mb:.2f} MB", flush=True)

    api = HfApi()
    folder_groups: list[tuple[str, Path, str, list[str]]] = [
        (
            f"revisi_kp/{model}",
            STAGING_ROOT / "revisi_kp" / model,
            f"revisi_kp/{model}",
            sorted(p.name for p in (STAGING_ROOT / "revisi_kp" / model).glob("*.mp4")),
        )
        for model in KD_MODELS
    ]
    folder_groups.append(
        ("root", STAGING_ROOT, "", sorted(p.name for p in STAGING_ROOT.glob("atcs_*.mp4")))
    )
    folder_groups.append(
        (
            "without_mask",
            STAGING_ROOT / "without_mask",
            "without_mask",
            sorted(p.name for p in (STAGING_ROOT / "without_mask").glob("*.mp4")),
        )
    )

    chunk_size = 2
    commit_urls: list[str] = []
    for label, folder_path, path_in_repo, filenames in folder_groups:
        for i in range(0, len(filenames), chunk_size):
            batch = filenames[i : i + chunk_size]
            batch_label = f"{label} [{i + 1}-{i + len(batch)}/{len(filenames)}]"
            print(
                f"Uploading {batch_label} -> {REPO_ID}/{path_in_repo or '<root>'} ({', '.join(batch)}) ...",
                flush=True,
            )
            commit_url = upload_folder_with_retry(
                api,
                label=batch_label,
                folder_path=folder_path,
                path_in_repo=path_in_repo,
                patterns=batch,
            )
            commit_urls.append(commit_url)
            print(f"Uploaded {batch_label}: {commit_url}", flush=True)

    print("\nVerifying bogor-kab-bappenda2_overlay.mp4 sizes on Hugging Face...", flush=True)
    tree = list(api.list_repo_tree(REPO_ID, repo_type=REPO_TYPE, recursive=True))
    matched = [
        item for item in tree if hasattr(item, "size") and item.path.endswith("bogor-kab-bappenda2_overlay.mp4")
    ]
    if not matched:
        raise RuntimeError("No bogor-kab-bappenda2_overlay.mp4 found on Hugging Face after upload!")
    for item in sorted(matched, key=lambda x: x.path):
        expected = local_sizes.get(item.path)
        print(
            f"HF verify: {item.path} = {item.size} bytes ({item.size / (1024 * 1024):.2f} MB)"
            + (f" [local={expected}]" if expected is not None else ""),
            flush=True,
        )
        if expected is not None and item.size != expected:
            raise RuntimeError(f"Size mismatch for {item.path}: HF={item.size} vs local={expected}")

    shutil.rmtree(STAGING_ROOT)
    print(f"\nCleaned up staging directory: {STAGING_ROOT}", flush=True)
    print(f"SUMMARY_FILES={len(tasks)}")
    print(f"SUMMARY_ORIG_MB={orig_mb:.2f}")
    print(f"SUMMARY_COMP_MB={comp_mb:.2f}")
    for url in commit_urls:
        print(f"COMMIT_URL={url}")


if __name__ == "__main__":
    main()
