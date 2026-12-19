"""Inferensi video CCTV ringan memakai HANYA Student YOLO11n (tanpa SAM2/ResNet/tracking berat)."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.artifact_safety import refuse_partial_output_dir
from src.config import CLASS_NAMES, to_relative_posix
from src.data.gold_dataset import camera_id_from_stem
from src.data.roi import build_roi_crop

# BGR untuk OpenCV
CLASS_COLORS_BGR = {"Standar": (214, 166, 0), "TidakStandar": (48, 59, 255)}


def _to_h264(src: Path, dst: Path) -> bool:
    """Konversi ke H.264 bila ffmpeg tersedia; kembalikan True jika berhasil."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(dst)]
    return subprocess.run(cmd, check=False).returncode == 0 and dst.exists()


def run_video_demo_inference(
    weights_path: Path,
    video_path: Path,
    roi_entry: dict | None,
    output_dir: Path,
    *,
    thresholds: dict[str, float],
    project_root: Path,
    max_seconds: float | None = 30.0,
    stride: int = 2,
    max_incident_crops: int = 12,
    min_crop_gap_frames: int = 30,
    imgsz: int = 640,
) -> dict:
    """Jalankan YOLO11n pada crop ROI video, tulis video overlay + crop insiden TidakStandar + statistik."""
    from ultralytics import YOLO

    camera_id = camera_id_from_stem(video_path.stem)
    cam_dir = output_dir / camera_id
    manifest_path = cam_dir / "demo_manifest.json"
    if manifest_path.is_file():
        print(f"[SKIP] Reusing completed video demo: {manifest_path}")
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    refuse_partial_output_dir(cam_dir, manifest_path)
    crop_dir = cam_dir / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weights_path))
    names = [model.names[i] for i in sorted(model.names)]
    if tuple(names) != CLASS_NAMES:
        raise ValueError(f"Urutan kelas YOLO {names} != {list(CLASS_NAMES)}")
    conf_floor = min(thresholds.values())

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka video: {video_path}")
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    limit = total if max_seconds is None else min(total, int(max_seconds * fps_src))
    out_fps = max(fps_src / max(stride, 1), 1.0)

    raw_path = cam_dir / "overlay_raw.mp4"
    writer = None
    counts = {name: 0 for name in CLASS_NAMES}
    frames_done = 0
    incidents: list[dict] = []
    last_crop_frame = -10**9
    infer_time = 0.0

    idx = 0
    while idx < limit:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx % stride != 0:
            idx += 1
            continue
        crop, _, _, _ = build_roi_crop(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), roi_entry)
        canvas = cv2.cvtColor(np.asarray(crop), cv2.COLOR_RGB2BGR)
        t0 = time.perf_counter()
        res = model.predict(canvas, imgsz=imgsz, conf=conf_floor, verbose=False)[0]
        infer_time += time.perf_counter() - t0

        frame_dets = {name: 0 for name in CLASS_NAMES}
        best_nonstd = None
        if res.boxes is not None and len(res.boxes) > 0:
            for box, score, cid in zip(
                res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.boxes.cls.cpu().numpy().astype(int)
            ):
                cname = CLASS_NAMES[cid]
                if score < thresholds[cname]:
                    continue
                x1, y1, x2, y2 = [int(v) for v in box]
                cv2.rectangle(canvas, (x1, y1), (x2, y2), CLASS_COLORS_BGR[cname], 2)
                cv2.putText(canvas, f"{cname[:4]} {score:.2f}", (x1, max(12, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, CLASS_COLORS_BGR[cname], 1, cv2.LINE_AA)
                frame_dets[cname] += 1
                if cname == "TidakStandar" and (best_nonstd is None or score > best_nonstd[0]):
                    best_nonstd = (float(score), (x1, y1, x2, y2))
        for cname in CLASS_NAMES:
            counts[cname] += frame_dets[cname]
        cv2.putText(canvas, f"{camera_id} | Std={frame_dets['Standar']} NonStd={frame_dets['TidakStandar']}",
                    (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        if (
            best_nonstd is not None
            and len(incidents) < max_incident_crops
            and idx - last_crop_frame >= min_crop_gap_frames
        ):
            score, (x1, y1, x2, y2) = best_nonstd
            pad = 8
            patch = canvas[max(0, y1 - pad): y2 + pad, max(0, x1 - pad): x2 + pad]
            if patch.size:
                crop_path = crop_dir / f"{video_path.stem}_f{idx:06d}.png"
                cv2.imwrite(str(crop_path), patch)
                incidents.append({
                    "frame_index": idx,
                    "score": round(score, 4),
                    "crop_path": to_relative_posix(crop_path, project_root),
                })
                last_crop_frame = idx

        if writer is None:
            h, w = canvas.shape[:2]
            writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))
        writer.write(canvas)
        frames_done += 1
        idx += 1
    cap.release()
    if writer is not None:
        writer.release()
    if frames_done == 0:
        raise RuntimeError(f"Tidak ada frame yang diproses dari {video_path}")

    final_path = cam_dir / "overlay.mp4"
    h264 = _to_h264(raw_path, final_path)
    if not h264:
        shutil.copy2(raw_path, final_path)

    manifest = {
        "camera_id": camera_id,
        "video": to_relative_posix(video_path, project_root),
        "weights": to_relative_posix(weights_path, project_root),
        "thresholds": thresholds,
        "frames_processed": frames_done,
        "stride": stride,
        "detections_total": counts,
        "inference_fps": round(frames_done / max(infer_time, 1e-6), 2),
        "overlay_video": to_relative_posix(final_path, project_root),
        "overlay_h264": bool(h264),
        "incident_crops": incidents,
    }
    with manifest_path.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
    return manifest
