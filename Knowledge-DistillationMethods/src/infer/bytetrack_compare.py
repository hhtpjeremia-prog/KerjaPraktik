"""Offline ByteTrack + counting line + overlay/timeline comparison pipeline."""

from __future__ import annotations

import csv
import io
import json
import shutil
import subprocess
import time
import types
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np
from PIL import Image

from src.config import (
    CLASS_NAMES,
    DINO_COMBINED_PROMPT,
    PROJECT_ROOT,
    ProjectPaths,
    load_split_by_camera,
    to_relative_posix,
)
from src.data.gold_dataset import camera_id_from_stem
from src.data.roi import build_roi_crop, load_roi_config, resolve_roi_polygon
from src.teacher.grounding_dino import decode_dino_span_detections

CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "Standar": (214, 166, 0),
    "TidakStandar": (48, 59, 255),
}
LINE_COLOR_BGR: tuple[int, int, int] = (0, 220, 255)
ROI_OUTLINE_BGR: tuple[int, int, int] = (139, 116, 100)  # #64748B
DEFAULT_THRESHOLDS: dict[str, float] = {"Standar": 0.25, "TidakStandar": 0.25}


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    checkpoint: str
    model_type: str  # "dino" | "yolo"


MODEL_SPECS: dict[str, ModelSpec] = {
    "teacher_v3": ModelSpec(
        key="teacher_v3",
        label="Teacher v3 (Grounding DINO-tiny)",
        checkpoint="outputs/teacher_dino_v3/best_checkpoint",
        model_type="dino",
    ),
    "student_baseline": ModelSpec(
        key="student_baseline",
        label="Student Baseline (YOLO11n)",
        checkpoint="outputs/student_baseline_shared_hitl_v2_yolo11n_cosine_full60_v1/best.pt",
        model_type="yolo",
    ),
    "student_distilled": ModelSpec(
        key="student_distilled",
        label="Student Distilled — Response-Only KD (YOLO11n)",
        checkpoint="outputs/student_distilled_shared_hitl_v2_yolo11n_fullkd_cosine_full60_v1/best.pt",
        model_type="yolo",
    ),
    "student_distilled_feature_only": ModelSpec(
        key="student_distilled_feature_only",
        label="Student Distilled — Feature-Only KD (YOLO11n)",
        checkpoint="outputs/student_distilled_feature_only_kd_yolo11n_v1/best.pt",
        model_type="yolo",
    ),
    "student_distilled_hybrid": ModelSpec(
        key="student_distilled_hybrid",
        label="Student Distilled — Hybrid Feature+Response KD (YOLO11n)",
        checkpoint="outputs/student_distilled_hybrid_feature_kd_yolo11n_v1/best.pt",
        model_type="yolo",
    ),
}

BY_VIDEO_COLUMNS: tuple[str, ...] = (
    "video_stem",
    "camera_id",
    "split",
    "crossings_counted",
    "Standar",
    "TidakStandar",
    "tracks_total",
    "frames_processed",
    "fps",
    "duration_seconds",
    "inference_fps",
    "ms_per_frame",
)

TIMELINE_COLUMNS: tuple[str, ...] = (
    "video_stem",
    "camera_id",
    "split",
    "track_id",
    "class_name",
    "score",
    "mean_track_score",
    "crossing_frame",
    "timestamp_seconds",
    "crossing_direction",
    "line_y",
    "frame_x1",
    "frame_y1",
    "frame_x2",
    "frame_y2",
)


@dataclass(frozen=True)
class CountingLine:
    y: float
    x1: float
    x2: float
    y_ratio: float
    hysteresis: float

    def to_dict(self) -> dict[str, float]:
        return {
            "y": round(self.y, 2),
            "x1": round(self.x1, 2),
            "x2": round(self.x2, 2),
            "y_ratio": round(self.y_ratio, 4),
            "hysteresis": round(self.hysteresis, 2),
        }


class DetectionsBatch:
    """Lightweight detection container matching Ultralytics BYTETracker.update() contract."""

    def __init__(self, xyxy: Any, conf: Any, cls: Any) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(cls, dtype=np.float32).reshape(-1)
        if len(self.xyxy) > 0:
            w = self.xyxy[:, 2] - self.xyxy[:, 0]
            h = self.xyxy[:, 3] - self.xyxy[:, 1]
            cx = self.xyxy[:, 0] + 0.5 * w
            cy = self.xyxy[:, 1] + 0.5 * h
            self.xywh = np.stack([cx, cy, w, h], axis=1).astype(np.float32)
        else:
            self.xywh = np.zeros((0, 4), dtype=np.float32)

    @classmethod
    def empty(cls) -> "DetectionsBatch":
        return cls(
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )

    def __len__(self) -> int:
        return int(len(self.conf))

    def __getitem__(self, mask: Any) -> "DetectionsBatch":
        return DetectionsBatch(self.xyxy[mask], self.conf[mask], self.cls[mask])


def _safe_relpath(path: Path, root: Path) -> str:
    try:
        return to_relative_posix(path, root)
    except ValueError:
        return path.resolve().as_posix()


def _atomic_write_text(path: Path, content: str, *, newline: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8", newline=newline) as handle:
            handle.write(content)
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def map_boxes_to_full_frame(
    xyxy: np.ndarray,
    *,
    offset_x: int,
    offset_y: int,
    scale: float,
    full_w: int,
    full_h: int,
) -> np.ndarray:
    """Map crop-space xyxy boxes back to clamped full-frame pixel coordinates."""
    arr = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
    if len(arr) == 0:
        return arr
    inv_scale = 1.0 / scale if scale > 0 else 1.0
    mapped = np.empty_like(arr, dtype=np.float32)
    mapped[:, 0] = np.clip(offset_x + arr[:, 0] * inv_scale, 0.0, float(full_w))
    mapped[:, 1] = np.clip(offset_y + arr[:, 1] * inv_scale, 0.0, float(full_h))
    mapped[:, 2] = np.clip(offset_x + arr[:, 2] * inv_scale, 0.0, float(full_w))
    mapped[:, 3] = np.clip(offset_y + arr[:, 3] * inv_scale, 0.0, float(full_h))
    return mapped


def compute_counting_line(
    roi_entry: dict | None,
    frame_width: int,
    frame_height: int,
    *,
    y_ratio: float = 0.72,
) -> CountingLine:
    """Compute horizontal counting line in full-frame coordinates, clipped to ROI polygon."""
    line_y = float(frame_height) * float(y_ratio)
    hysteresis = max(3.0, float(frame_height) * 0.015)

    polygon = resolve_roi_polygon(roi_entry, frame_width, frame_height)
    x_min, x_max = 0.0, float(frame_width)
    if polygon is not None:
        xs: list[float] = []
        n = len(polygon)
        for i in range(n):
            x1, y1 = float(polygon[i][0]), float(polygon[i][1])
            x2, y2 = float(polygon[(i + 1) % n][0]), float(polygon[(i + 1) % n][1])
            if (y1 <= line_y < y2) or (y2 <= line_y < y1):
                x_hit = x1 + (line_y - y1) * (x2 - x1) / (y2 - y1)
                xs.append(x_hit)
        if len(xs) >= 2:
            cand_x1 = max(0.0, min(float(frame_width), min(xs)))
            cand_x2 = max(0.0, min(float(frame_width), max(xs)))
            if cand_x2 > cand_x1:
                x_min, x_max = cand_x1, cand_x2

    return CountingLine(
        y=line_y,
        x1=x_min,
        x2=x_max,
        y_ratio=y_ratio,
        hysteresis=hysteresis,
    )


def create_bytetrack_tracker(
    *,
    track_high_thresh: float = 0.05,
    track_low_thresh: float = 0.02,
    new_track_thresh: float = 0.05,
    track_buffer: int = 30,
    match_thresh: float = 0.80,
    fuse_score: bool = True,
):
    """Instantiate Ultralytics BYTETracker with unified parameters."""
    from ultralytics.trackers.byte_tracker import BYTETracker

    args = types.SimpleNamespace(
        track_high_thresh=track_high_thresh,
        track_low_thresh=track_low_thresh,
        new_track_thresh=new_track_thresh,
        track_buffer=track_buffer,
        match_thresh=match_thresh,
        fuse_score=fuse_score,
    )
    return BYTETracker(args)


def resolve_track_class(
    observations: Sequence[dict[str, Any]],
    *,
    min_track_hits: int = 3,
) -> tuple[str, float] | None:
    """Resolve majority class (tie-break by mean score) requiring min_track_hits."""
    if len(observations) < min_track_hits:
        return None
    counts: Counter[int] = Counter()
    scores_by_cls: dict[int, list[float]] = defaultdict(list)
    all_scores: list[float] = []
    for obs in observations:
        cid = int(obs["class_id"])
        score = float(obs["score"])
        counts[cid] += 1
        scores_by_cls[cid].append(score)
        all_scores.append(score)

    best_cid = max(
        counts.keys(),
        key=lambda cid: (counts[cid], sum(scores_by_cls[cid]) / len(scores_by_cls[cid]), -cid),
    )
    mean_score = sum(all_scores) / len(all_scores)
    return CLASS_NAMES[best_cid], float(mean_score)


def detect_center_line_crossing(
    observations: Sequence[dict[str, Any]],
    line: CountingLine,
) -> dict[str, Any] | None:
    """Detect at most one center-point line crossing using hysteresis band around line.y."""
    last_side: int | None = None
    for obs in sorted(observations, key=lambda item: int(item["frame_idx"])):
        x1, y1, x2, y2 = [float(v) for v in obs["box_xyxy"]]
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)

        if cy <= line.y - line.hysteresis:
            side = -1
        elif cy >= line.y + line.hysteresis:
            side = 1
        else:
            side = 0

        if side == 0:
            continue
        if last_side is not None and side != last_side:
            if line.x1 <= cx <= line.x2:
                return {
                    "crossing_frame": int(obs["frame_idx"]),
                    "crossing_direction": "down" if side > last_side else "up",
                    "score": float(obs["score"]),
                    "box_xyxy": (x1, y1, x2, y2),
                }
        last_side = side
    return None


def load_detector(
    spec: ModelSpec,
    *,
    project_root: Path = PROJECT_ROOT,
    conf_floor: float = 0.05,
    imgsz: int = 640,
) -> Callable[[Image.Image, np.ndarray], DetectionsBatch]:
    """Load YOLO or Grounding DINO model once and return a unified per-frame detector."""
    ckpt = project_root / spec.checkpoint
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found for {spec.key}: {ckpt}")

    if spec.model_type == "yolo":
        from ultralytics import YOLO

        model = YOLO(str(ckpt))
        names = tuple(model.names[i] for i in sorted(model.names))
        if names != CLASS_NAMES:
            raise ValueError(f"YOLO class order {names} != {CLASS_NAMES}")

        def _predict_yolo(_crop_pil: Image.Image, canvas_bgr: np.ndarray) -> DetectionsBatch:
            res = model.predict(canvas_bgr, imgsz=imgsz, conf=conf_floor, verbose=False)[0]
            if res.boxes is None or len(res.boxes) == 0:
                return DetectionsBatch.empty()
            return DetectionsBatch(
                res.boxes.xyxy.cpu().numpy(),
                res.boxes.conf.cpu().numpy(),
                res.boxes.cls.cpu().numpy(),
            )

        return _predict_yolo

    if spec.model_type == "dino":
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        device = "cuda" if torch.cuda.is_available() else "cpu"
        processor = AutoProcessor.from_pretrained(str(ckpt))
        model = AutoModelForZeroShotObjectDetection.from_pretrained(str(ckpt)).to(device).eval()

        def _predict_dino(crop_pil: Image.Image, _canvas_bgr: np.ndarray) -> DetectionsBatch:
            w, h = crop_pil.size
            with torch.inference_mode():
                inputs = processor(images=crop_pil, text=DINO_COMBINED_PROMPT, return_tensors="pt").to(device)
                outputs = model(**inputs)
                dets = decode_dino_span_detections(
                    outputs.logits,
                    outputs.pred_boxes,
                    inputs["input_ids"],
                    image_width=w,
                    image_height=h,
                    score_threshold=conf_floor,
                    nms_iou_threshold=0.55,
                )
            if not dets:
                return DetectionsBatch.empty()
            return DetectionsBatch(
                [d.box_xyxy for d in dets],
                [d.score for d in dets],
                [d.class_id for d in dets],
            )

        return _predict_dino

    raise ValueError(f"Unsupported model_type: {spec.model_type!r}")


def _encode_h264_or_fallback(raw_mp4: Path, final_mp4: Path) -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        try:
            import imageio_ffmpeg

            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg = None
    if ffmpeg:
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(raw_mp4),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(final_mp4),
        ]
        if subprocess.run(cmd, check=False).returncode == 0 and final_mp4.is_file():
            raw_mp4.unlink(missing_ok=True)
            return True
    shutil.move(str(raw_mp4), str(final_mp4))
    return False


def process_video_with_bytetrack(
    video_path: Path,
    detector: Callable[[Image.Image, np.ndarray], DetectionsBatch],
    roi_entry: dict | None,
    *,
    split_name: str,
    model_key: str,
    output_model_dir: Path,
    project_root: Path = PROJECT_ROOT,
    thresholds: dict[str, float] | None = None,
    conf_floor: float = 0.05,
    stride: int = 2,
    max_seconds: float | None = None,
    y_ratio: float = 0.72,
    min_track_hits: int = 3,
    write_overlay: bool = True,
) -> dict[str, Any]:
    """Run two-pass ByteTrack counting, overlay rendering, and event crop extraction for one video."""
    if stride < 1:
        raise ValueError("stride must be >= 1")
    thresh = dict(thresholds or DEFAULT_THRESHOLDS)
    camera_id = camera_id_from_stem(video_path.stem)
    high_thresh = max(conf_floor, min(thresh.values(), default=conf_floor))
    tracker = create_bytetrack_tracker(
        track_high_thresh=high_thresh,
        track_low_thresh=conf_floor,
        new_track_thresh=high_thresh,
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open video: {video_path}")

    try:
        fps_src = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        effective_max_seconds = None if (max_seconds is None or max_seconds <= 0) else float(max_seconds)
        limit = (
            total_frames
            if effective_max_seconds is None
            else min(total_frames, int(round(effective_max_seconds * fps_src)))
        )
        out_fps = max(fps_src / max(stride, 1), 1.0)

        counting_line: CountingLine | None = None
        roi_polygon: list[list[int]] | None = None
        frame_tracks: dict[int, list[dict[str, Any]]] = {}
        track_obs: dict[int, list[dict[str, Any]]] = defaultdict(list)
        bbox_counts = {name: 0 for name in CLASS_NAMES}
        raw_detections = 0
        frames_processed = 0
        infer_elapsed_s = 0.0
        last_frame_idx = 0

        idx = 0
        while idx < limit:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx % stride != 0:
                idx += 1
                continue

            full_h, full_w = bgr.shape[:2]
            if counting_line is None:
                counting_line = compute_counting_line(
                    roi_entry,
                    full_w,
                    full_h,
                    y_ratio=y_ratio,
                )
                roi_polygon = resolve_roi_polygon(roi_entry, full_w, full_h)

            rgb_pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            crop_pil, offset_x, offset_y, scale = build_roi_crop(rgb_pil, roi_entry)
            canvas_bgr = cv2.cvtColor(np.asarray(crop_pil), cv2.COLOR_RGB2BGR)

            t0 = time.perf_counter()
            det_batch = detector(crop_pil, canvas_bgr)
            infer_elapsed_s += time.perf_counter() - t0

            full_xyxy = map_boxes_to_full_frame(
                det_batch.xyxy,
                offset_x=offset_x,
                offset_y=offset_y,
                scale=scale,
                full_w=full_w,
                full_h=full_h,
            )
            full_det_batch = DetectionsBatch(full_xyxy, det_batch.conf, det_batch.cls)

            raw_detections += len(full_det_batch)
            for score, cid in zip(full_det_batch.conf, full_det_batch.cls):
                cname = CLASS_NAMES[int(cid)]
                if float(score) >= thresh[cname]:
                    bbox_counts[cname] += 1

            tracked = tracker.update(full_det_batch, bgr)
            frame_items: list[dict[str, Any]] = []
            if tracked.ndim == 2 and len(tracked) > 0:
                for row in tracked:
                    x1, y1, x2, y2, tid, score, cid = row[:7]
                    tid_i = int(tid)
                    cid_i = int(cid)
                    obs = {
                        "frame_idx": idx,
                        "box_xyxy": (float(x1), float(y1), float(x2), float(y2)),
                        "score": float(score),
                        "class_id": cid_i,
                    }
                    track_obs[tid_i].append(obs)
                    frame_items.append({"track_id": tid_i, **obs})
            frame_tracks[idx] = frame_items
            frames_processed += 1
            last_frame_idx = idx
            idx += 1
    finally:
        cap.release()

    if frames_processed == 0 or counting_line is None:
        raise RuntimeError(f"No frames processed from video: {video_path}")

    resolved_tracks: dict[int, tuple[str, float]] = {}
    rejected_tracks: set[int] = set()
    timeline_events: list[dict[str, Any]] = []
    event_crops_by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for tid in sorted(track_obs):
        resolved = resolve_track_class(track_obs[tid], min_track_hits=min_track_hits)
        if resolved is None:
            continue
        cname, mean_score = resolved
        if mean_score < thresh[cname]:
            rejected_tracks.add(tid)
            continue
        resolved_tracks[tid] = (cname, mean_score)
        if cname != "TidakStandar":
            continue
        crossing = detect_center_line_crossing(track_obs[tid], counting_line)
        if crossing is None:
            continue
        cframe = int(crossing["crossing_frame"])
        ts = round(cframe / fps_src, 3)
        fx1, fy1, fx2, fy2 = [round(float(v), 2) for v in crossing["box_xyxy"]]
        timeline_events.append(
            {
                "video_stem": video_path.stem,
                "camera_id": camera_id,
                "split": split_name,
                "track_id": tid,
                "class_name": cname,
                "score": round(float(crossing["score"]), 4),
                "mean_track_score": round(mean_score, 4),
                "crossing_frame": cframe,
                "timestamp_seconds": ts,
                "crossing_direction": crossing["crossing_direction"],
                "line_y": round(counting_line.y, 2),
                "frame_x1": fx1,
                "frame_y1": fy1,
                "frame_x2": fx2,
                "frame_y2": fy2,
            }
        )
        event_crops_by_frame[cframe].append(
            {
                "track_id": tid,
                "class_name": cname,
                "score": round(float(crossing["score"]), 4),
                "mean_score": round(mean_score, 4),
                "crossing_frame": cframe,
                "timestamp_seconds": ts,
                "crossing_direction": crossing["crossing_direction"],
                "box_xyxy": crossing["box_xyxy"],
            }
        )

    timeline_events.sort(key=lambda r: (r["crossing_frame"], r["track_id"]))
    crossings_by_frame: Counter[int] = Counter(ev["crossing_frame"] for ev in timeline_events)

    overlay_dir = output_model_dir / "overlays"
    crops_dir = output_model_dir / "event_crops"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    final_overlay_path = overlay_dir / f"{camera_id}_overlay.mp4"
    raw_overlay_path = overlay_dir / f"{camera_id}_overlay_raw.mp4"
    final_with_standar_path = overlay_dir / f"{camera_id}_overlay_with_standar.mp4"
    raw_with_standar_path = overlay_dir / f"{camera_id}_overlay_with_standar_raw.mp4"
    overlay_h264 = False
    overlay_with_standar_h264 = False
    event_clip_entries: list[dict[str, Any]] = []

    if write_overlay or event_crops_by_frame:
        cap2 = cv2.VideoCapture(str(video_path))
        writer = None
        writer_with_standar = None
        try:
            cum_crossings = 0
            idx = 0
            while idx <= last_frame_idx:
                ok, bgr = cap2.read()
                if not ok:
                    break
                if idx % stride != 0:
                    idx += 1
                    continue

                canvas = bgr.copy()
                h, w = canvas.shape[:2]

                if roi_polygon is not None:
                    pts = np.asarray(roi_polygon, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.polylines(
                        canvas,
                        [pts],
                        isClosed=True,
                        color=ROI_OUTLINE_BGR,
                        thickness=1,
                        lineType=cv2.LINE_AA,
                    )

                cv2.line(
                    canvas,
                    (int(round(counting_line.x1)), int(round(counting_line.y))),
                    (int(round(counting_line.x2)), int(round(counting_line.y))),
                    LINE_COLOR_BGR,
                    2,
                )

                canvas_with_standar = canvas.copy() if write_overlay else None

                for item in frame_tracks.get(idx, []):
                    tid = item["track_id"]
                    if tid in rejected_tracks:
                        continue
                    cname = resolved_tracks[tid][0] if tid in resolved_tracks else CLASS_NAMES[item["class_id"]]
                    score = float(item["score"])
                    if score < thresh[cname] and tid not in resolved_tracks:
                        continue
                    x1, y1, x2, y2 = [int(round(v)) for v in item["box_xyxy"]]
                    color = CLASS_COLORS_BGR[cname]
                    label = f"T{tid} {cname[:4]} {score:.2f}"
                    targets = []
                    if cname == "TidakStandar":
                        targets.append(canvas)
                    if canvas_with_standar is not None:
                        targets.append(canvas_with_standar)
                    for target in targets:
                        cv2.rectangle(target, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(
                            target,
                            label,
                            (x1, max(12, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.42,
                            color,
                            1,
                            cv2.LINE_AA,
                        )

                cum_crossings += crossings_by_frame.get(idx, 0)
                hud_text = f"{model_key} | {camera_id} | Cross={cum_crossings}"
                for target in (
                    (canvas, canvas_with_standar) if canvas_with_standar is not None else (canvas,)
                ):
                    cv2.putText(
                        target,
                        hud_text,
                        (6, 18),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )

                for ev in event_crops_by_frame.get(idx, []):
                    bx1, by1, bx2, by2 = [int(round(v)) for v in ev["box_xyxy"]]
                    pad = 12
                    patch = canvas[max(0, by1 - pad) : min(h, by2 + pad), max(0, bx1 - pad) : min(w, bx2 + pad)]
                    if patch.size == 0:
                        continue
                    crop_path = crops_dir / f"{camera_id}_t{ev['track_id']}.png"
                    cv2.imwrite(str(crop_path), patch)
                    event_clip_entries.append(
                        {
                            "camera_id": camera_id,
                            "video_stem": video_path.stem,
                            "split": split_name,
                            "track_id": ev["track_id"],
                            "class_name": ev["class_name"],
                            "score": ev["score"],
                            "mean_score": ev["mean_score"],
                            "crossing_frame": ev["crossing_frame"],
                            "timestamp_seconds": ev["timestamp_seconds"],
                            "crossing_direction": ev["crossing_direction"],
                            "crop_path": _safe_relpath(crop_path, project_root),
                        }
                    )

                if write_overlay:
                    if writer is None:
                        writer = cv2.VideoWriter(
                            str(raw_overlay_path),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            out_fps,
                            (w, h),
                        )
                    if writer_with_standar is None:
                        writer_with_standar = cv2.VideoWriter(
                            str(raw_with_standar_path),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            out_fps,
                            (w, h),
                        )
                    writer.write(canvas)
                    writer_with_standar.write(canvas_with_standar)
                idx += 1
        finally:
            cap2.release()
            if writer is not None:
                writer.release()
            if writer_with_standar is not None:
                writer_with_standar.release()

        if writer is not None:
            overlay_h264 = _encode_h264_or_fallback(raw_overlay_path, final_overlay_path)
        if writer_with_standar is not None:
            overlay_with_standar_h264 = _encode_h264_or_fallback(
                raw_with_standar_path, final_with_standar_path
            )

    duration_seconds = round(limit / fps_src, 3)
    inference_fps = round(frames_processed / max(infer_elapsed_s, 1e-9), 2)
    ms_per_frame = round((infer_elapsed_s * 1000.0) / max(frames_processed, 1), 2)
    video_row = {
        "video_stem": video_path.stem,
        "camera_id": camera_id,
        "split": split_name,
        "crossings_counted": len(timeline_events),
        "Standar": bbox_counts["Standar"],
        "TidakStandar": bbox_counts["TidakStandar"],
        "tracks_total": len(track_obs),
        "frames_processed": frames_processed,
        "fps": round(fps_src, 3),
        "duration_seconds": duration_seconds,
        "inference_fps": inference_fps,
        "ms_per_frame": ms_per_frame,
    }
    overlay_entry = {
        "camera_id": camera_id,
        "video_stem": video_path.stem,
        "split": split_name,
        "overlay_path": _safe_relpath(final_overlay_path, project_root) if write_overlay else None,
        "overlay_path_with_standar": (
            _safe_relpath(final_with_standar_path, project_root) if write_overlay else None
        ),
        "overlay_h264": bool(overlay_h264 and overlay_with_standar_h264),
        "fps": round(out_fps, 3),
        "duration_seconds": duration_seconds,
        "counting_line": counting_line.to_dict(),
    }

    result = {
        "video_row": video_row,
        "timeline_events": timeline_events,
        "overlay_entry": overlay_entry,
        "event_clip_entries": event_clip_entries,
        "raw_detections": raw_detections,
    }
    cache_dir = output_model_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(cache_dir / f"{camera_id}.json", result)
    return result


def _write_csv(path: Path, columns: Sequence[str], rows: Sequence[dict[str, Any]]) -> None:
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(columns))
    writer.writeheader()
    for row in rows:
        writer.writerow({col: row.get(col, "") for col in columns})
    _atomic_write_text(path, buf.getvalue(), newline="")


def write_model_artifacts(
    output_model_dir: Path,
    spec: ModelSpec,
    video_results: Sequence[dict[str, Any]],
    *,
    thresholds: dict[str, float],
    counted_splits: tuple[str, ...] = ("test",),
) -> dict[str, Any]:
    """Write per-model JSON and CSV artifacts and return counting_summary payload."""
    output_model_dir.mkdir(parents=True, exist_ok=True)
    video_rows = [r["video_row"] for r in video_results]
    timeline_rows = [ev for r in video_results for ev in r["timeline_events"]]
    overlay_rows = [r["overlay_entry"] for r in video_results]
    event_clip_rows = [c for r in video_results for c in r["event_clip_entries"]]

    counted_set = set(counted_splits)
    counted_videos = [r for r in video_rows if r["split"] in counted_set]
    by_split: Counter[str] = Counter()
    by_camera: dict[str, int] = {}
    for row in video_rows:
        by_split[row["split"]] += int(row["crossings_counted"])
        by_camera[row["camera_id"]] = int(row["crossings_counted"])

    line_crossings_counted = sum(int(r["crossings_counted"]) for r in counted_videos)
    line_crossings_all = sum(int(r["crossings_counted"]) for r in video_rows)
    class_counts = {
        name: sum(int(r[name]) for r in video_rows) for name in CLASS_NAMES
    }
    fps_vals = [float(r["inference_fps"]) for r in video_rows if r.get("inference_fps") is not None]
    ms_vals = [float(r["ms_per_frame"]) for r in video_rows if r.get("ms_per_frame") is not None]
    mean_inference_fps = round(sum(fps_vals) / len(fps_vals), 2) if fps_vals else None
    mean_ms_per_frame = round(sum(ms_vals) / len(ms_vals), 2) if ms_vals else None

    summary = {
        "model_key": spec.key,
        "model_label": spec.label,
        "counted_splits": list(counted_splits),
        "line_crossings_counted": line_crossings_counted,
        "line_crossings_all_videos": line_crossings_all,
        "videos_counted": len(counted_videos),
        "videos_found": len(video_rows),
        "frames_processed": sum(int(r["frames_processed"]) for r in video_rows),
        "tracks_total": sum(int(r["tracks_total"]) for r in video_rows),
        "raw_detections": sum(int(r["raw_detections"]) for r in video_results),
        "mean_inference_fps": mean_inference_fps,
        "mean_ms_per_frame": mean_ms_per_frame,
        "selected_thresholds": dict(thresholds),
        "class_counts": class_counts,
        "counting_totals": {
            "test": line_crossings_counted,
            "all_videos": line_crossings_all,
            "by_split": dict(by_split),
            "by_camera": by_camera,
        },
    }

    _write_csv(output_model_dir / "counting_by_video.csv", BY_VIDEO_COLUMNS, video_rows)
    _write_csv(output_model_dir / "counting_timeline.csv", TIMELINE_COLUMNS, timeline_rows)
    _atomic_write_json(output_model_dir / "overlay_manifest.json", overlay_rows)
    _atomic_write_json(output_model_dir / "event_clip_manifest.json", event_clip_rows)
    _atomic_write_json(output_model_dir / "counting_summary.json", summary)
    return summary


def _load_timeline_csv(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return [
            {
                **row,
                "track_id": int(row["track_id"]),
                "crossing_frame": int(row["crossing_frame"]),
                "timestamp_seconds": float(row["timestamp_seconds"]),
            }
            for row in csv.DictReader(handle)
        ]


def _compute_temporal_agreement(
    teacher_events: Sequence[dict[str, Any]],
    student_events: Sequence[dict[str, Any]],
    *,
    tolerance_seconds: float = 2.0,
) -> dict[str, Any]:
    """One-to-one greedy temporal matching of crossing events per camera within tolerance."""
    t_by_cam: dict[str, list[float]] = defaultdict(list)
    s_by_cam: dict[str, list[float]] = defaultdict(list)
    for ev in teacher_events:
        t_by_cam[ev["camera_id"]].append(float(ev["timestamp_seconds"]))
    for ev in student_events:
        s_by_cam[ev["camera_id"]].append(float(ev["timestamp_seconds"]))

    matched = 0
    for cam in sorted(set(t_by_cam) | set(s_by_cam)):
        t_times = sorted(t_by_cam[cam])
        s_times = sorted(s_by_cam[cam])
        used = [False] * len(s_times)
        for tt in t_times:
            best_idx = -1
            best_dt = tolerance_seconds + 1e-9
            for j, st in enumerate(s_times):
                if used[j]:
                    continue
                dt = abs(tt - st)
                if dt <= tolerance_seconds and dt < best_dt:
                    best_dt = dt
                    best_idx = j
            if best_idx >= 0:
                used[best_idx] = True
                matched += 1

    n_t = len(teacher_events)
    n_s = len(student_events)
    recall = matched / n_t if n_t else (1.0 if n_s == 0 else 0.0)
    precision = matched / n_s if n_s else (1.0 if n_t == 0 else 0.0)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tolerance_seconds": tolerance_seconds,
        "teacher_events": n_t,
        "student_events": n_s,
        "matched_events": matched,
        "temporal_recall": round(recall, 4),
        "temporal_precision": round(precision, 4),
        "temporal_f1": round(f1, 4),
    }


def build_comparison_summary(
    output_root: Path,
    model_keys: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build side-by-side comparison_summary.json across available models."""
    keys = list(model_keys or MODEL_SPECS.keys())
    summaries: dict[str, dict[str, Any]] = {}
    timelines: dict[str, list[dict[str, Any]]] = {}

    for key in keys:
        summary_path = output_root / key / "counting_summary.json"
        if summary_path.is_file():
            summaries[key] = json.loads(summary_path.read_text(encoding="utf-8"))
            timelines[key] = _load_timeline_csv(output_root / key / "counting_timeline.csv")

    cameras = sorted(
        {
            cam
            for s in summaries.values()
            for cam in s.get("counting_totals", {}).get("by_camera", {}).keys()
        }
    )

    per_camera: dict[str, dict[str, int]] = {}
    for cam in cameras:
        per_camera[cam] = {
            key: int(s.get("counting_totals", {}).get("by_camera", {}).get(cam, 0))
            for key, s in summaries.items()
        }

    mimicry: dict[str, Any] = {}
    if "teacher_v3" in summaries:
        t_by_cam = summaries["teacher_v3"].get("counting_totals", {}).get("by_camera", {})
        for s_key in summaries:
            if s_key == "teacher_v3":
                continue
            s_by_cam = summaries[s_key].get("counting_totals", {}).get("by_camera", {})
            abs_deltas = {
                cam: abs(int(s_by_cam.get(cam, 0)) - int(t_by_cam.get(cam, 0)))
                for cam in cameras
            }
            signed_deltas = {
                cam: int(s_by_cam.get(cam, 0)) - int(t_by_cam.get(cam, 0))
                for cam in cameras
            }
            mae = sum(abs_deltas.values()) / max(len(cameras), 1)
            mimicry[s_key] = {
                "count_mae_vs_teacher": round(mae, 4),
                "signed_delta_by_camera": signed_deltas,
                "abs_delta_by_camera": abs_deltas,
                "temporal_agreement": _compute_temporal_agreement(
                    timelines.get("teacher_v3", []),
                    timelines.get(s_key, []),
                ),
            }

    payload = {
        "models": {
            key: {
                "model_label": MODEL_SPECS[key].label if key in MODEL_SPECS else s["model_label"],
                "line_crossings_counted_test": s["line_crossings_counted"],
                "line_crossings_all_videos": s["line_crossings_all_videos"],
                "tracks_total": s["tracks_total"],
                "raw_detections": s["raw_detections"],
                "frames_processed": s["frames_processed"],
                "inference_fps": s.get("mean_inference_fps"),
                "ms_per_frame": s.get("mean_ms_per_frame"),
                "class_counts": s["class_counts"],
            }
            for key, s in summaries.items()
        },
        "per_camera_crossings": per_camera,
        "student_vs_teacher_mimicry": mimicry,
    }
    _atomic_write_json(output_root / "comparison_summary.json", payload)
    return payload


def run_bytetrack_comparison(
    *,
    models: Sequence[str] | None = None,
    cameras: Sequence[str] | None = None,
    max_seconds: float | None = None,
    stride: int = 2,
    thresholds: dict[str, float] | None = None,
    conf_floor: float = 0.05,
    force: bool = False,
    project_root: Path = PROJECT_ROOT,
    output_root: Path | None = None,
) -> dict[str, Any]:
    """Run offline ByteTrack comparison across selected models and camera videos."""
    if stride < 1:
        raise ValueError("stride must be >= 1")
    effective_max_seconds = None if (max_seconds is None or max_seconds <= 0) else float(max_seconds)
    paths = ProjectPaths(project_root)
    out_root = output_root or (paths.outputs_dir / "nb09_bytetrack")
    selected_models = list(models or MODEL_SPECS.keys())
    for key in selected_models:
        if key not in MODEL_SPECS:
            raise ValueError(f"Unknown model key {key!r}; expected one of {list(MODEL_SPECS)}")

    roi_cfg = load_roi_config(paths.roi_config_path)
    split_map = load_split_by_camera(paths.group_split_path)

    all_videos = sorted(paths.videos_dir.glob("*.mp4"))
    camera_filter = set(cameras) if cameras else None
    videos = [
        vp for vp in all_videos
        if camera_filter is None or camera_id_from_stem(vp.stem) in camera_filter
    ]
    if not videos:
        raise FileNotFoundError(f"No matching .mp4 videos found in {paths.videos_dir}")

    used_thresholds = dict(thresholds or DEFAULT_THRESHOLDS)
    for key in selected_models:
        spec = MODEL_SPECS[key]
        model_dir = out_root / key
        marker = model_dir / "counting_summary.json"
        if force and model_dir.exists():
            shutil.rmtree(model_dir)
        elif marker.is_file():
            print(f"[SKIP] Reusing completed ByteTrack outputs: {marker}")
            continue

        detector = None
        video_results = []
        for vp in videos:
            cam_id = camera_id_from_stem(vp.stem)
            split_name = split_map.get(cam_id, "unknown")
            roi_entry = roi_cfg.get(cam_id)
            overlay_path = model_dir / "overlays" / f"{cam_id}_overlay.mp4"
            overlay_with_standar_path = model_dir / "overlays" / f"{cam_id}_overlay_with_standar.mp4"
            cache_path = model_dir / "cache" / f"{cam_id}.json"
            if (
                not force
                and overlay_path.is_file()
                and overlay_path.stat().st_size > 0
                and overlay_with_standar_path.is_file()
                and overlay_with_standar_path.stat().st_size > 0
                and cache_path.is_file()
            ):
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if cached.get("overlay_entry", {}).get("overlay_path_with_standar"):
                    print(f"[{key}] [SKIP] Reusing cached video result: {cache_path}")
                    video_results.append(cached)
                    continue

            if detector is None:
                detector = load_detector(spec, project_root=project_root, conf_floor=conf_floor)
            print(f"[{key}] Processing {vp.name} (camera={cam_id}, split={split_name})...")
            res = process_video_with_bytetrack(
                vp,
                detector,
                roi_entry,
                split_name=split_name,
                model_key=key,
                output_model_dir=model_dir,
                project_root=project_root,
                thresholds=used_thresholds,
                conf_floor=conf_floor,
                stride=stride,
                max_seconds=effective_max_seconds,
            )
            video_results.append(res)
        write_model_artifacts(model_dir, spec, video_results, thresholds=used_thresholds)

    return build_comparison_summary(out_root, list(MODEL_SPECS.keys()))
