"""Resolver URL/path video lokal & cloud, encoding crop base64, serta serializer event timeline."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pandas as pd

from config import (
    APP_ROOT,
    KD_CLASS_LABELS,
    MAX_CROP_FILE_BYTES,
    MAX_TOTAL_CROP_BYTES,
    ONE_SHOT_CLASS_LABELS,
    PROJECT_ROOT,
    RAW_VIDEO_FILENAMES,
)
from services.formatters import pick_nonempty_value, safe_float
from services.kd_data import (
    DEFAULT_REVISI_KP_ARTIFACTS,
    LOCAL_REVISI_KP_OUTPUTS,
    LOCAL_REVISI_KP_ROOT,
    resolve_revisi_kp_root,
)
from services.media_server import LocalVideoServer
from services.one_shot_data import resolve_nb06_root

_MIME_BY_SUFFIX: dict[str, str] = {
    ".png": "image/png",
    ".webp": "image/webp",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}


def build_remote_video_url(base_url: str, relpath: object) -> str | None:
    """Bangun URL streaming Hugging Face yang sudah di-escape dari path relatif manifest."""
    if relpath is None or pd.isna(relpath):
        return None
    text = str(relpath).strip().replace("\\", "/").lstrip("/")
    if not text or text.lower() == "nan":
        return None
    if text.startswith("overlays_browser/"):
        text = text[len("overlays_browser/") :]
    encoded = "/".join(quote(part, safe="") for part in text.split("/"))
    return f"{base_url}/{encoded}"


def resolve_raw_video_url(
    camera_id: str,
    video_base_url: str | None,
    media_server: LocalVideoServer,
) -> str:
    """Ambil URL video mentah (raw) untuk popup peta, baik cloud maupun lokal."""
    if video_base_url:
        return build_remote_video_url(video_base_url, f"raw/{camera_id}.mp4") or ""
    fname = RAW_VIDEO_FILENAMES.get(camera_id, "")
    if not fname:
        return ""
    local_path = PROJECT_ROOT / "data" / "raw" / "videos" / fname
    if local_path.is_file():
        return media_server.register(local_path)
    return ""


def resolve_one_shot_path(raw_path: object) -> Path | None:
    """Cari file artefak One-Shot (video/crop) di folder deployment atau output lokal."""
    text = pick_nonempty_value(raw_path)
    if not text:
        return None
    candidate = Path(text.replace("\\", "/"))
    if candidate.is_absolute():
        return candidate
    for base in (
        APP_ROOT,
        resolve_nb06_root(),
        PROJECT_ROOT / "pseudo-labelingMethods" / "output" / "nb06",
        PROJECT_ROOT / "output" / "nb06",
    ):
        full = base / candidate
        if full.exists():
            return full
    return APP_ROOT / candidate


def resolve_kd_video_path(
    video_row: pd.Series,
    model_key: str,
    camera_id: str,
    *,
    with_standar: bool = False,
) -> Path | None:
    """Cari video overlay lokal untuk metode Offline Distillation."""
    rel_key = "video_relpath_with_standar" if with_standar else "video_relpath"
    path_key = "overlay_path_with_standar" if with_standar else "overlay_path"
    suffix = "_overlay_with_standar.mp4" if with_standar else "_overlay.mp4"

    relpath = (pick_nonempty_value(video_row.get(rel_key)) or "").replace("\\", "/").lstrip("/")
    overlay_raw = (pick_nonempty_value(video_row.get(path_key)) or "").replace("\\", "/")

    candidates: list[Path] = []
    if relpath:
        candidates.append(DEFAULT_REVISI_KP_ARTIFACTS / relpath)
        if relpath.startswith("revisi_kp/"):
            candidates.append(DEFAULT_REVISI_KP_ARTIFACTS / relpath[len("revisi_kp/") :])
    if overlay_raw:
        p = Path(overlay_raw)
        if p.is_absolute():
            candidates.append(p)
        else:
            candidates.extend((APP_ROOT / p, LOCAL_REVISI_KP_ROOT / p))
    candidates.append(
        LOCAL_REVISI_KP_OUTPUTS / "nb09_bytetrack" / model_key / "overlays" / f"{camera_id}{suffix}"
    )
    return next((c for c in candidates if c.is_file()), None)


def resolve_kd_crop_path(raw_path: object) -> Path | None:
    """Cari gambar crop event lokal untuk metode Offline Distillation."""
    text = pick_nonempty_value(raw_path)
    if not text:
        return None
    normalized = text.replace("\\", "/")
    candidate = Path(normalized)
    if candidate.is_absolute():
        return candidate if candidate.is_file() else None
    check_paths: list[Path] = [APP_ROOT / normalized]
    if normalized.startswith("artifacts/revisi_kp/"):
        sub = normalized[len("artifacts/revisi_kp/") :]
        check_paths.extend((LOCAL_REVISI_KP_OUTPUTS / sub, resolve_revisi_kp_root() / sub))
    elif normalized.startswith("outputs/"):
        check_paths.extend(
            (LOCAL_REVISI_KP_ROOT / normalized, DEFAULT_REVISI_KP_ARTIFACTS / normalized[len("outputs/") :])
        )
    else:
        check_paths.append(resolve_revisi_kp_root() / normalized)
    return next((p for p in check_paths if p.is_file()), check_paths[0])


def resolve_kd_artifact(rel_path: str) -> Path | None:
    """Cari file gambar/JSON bukti evaluasi di artefak KD deployment atau folder lokal."""
    candidates = (
        DEFAULT_REVISI_KP_ARTIFACTS / rel_path,
        resolve_revisi_kp_root() / rel_path,
        LOCAL_REVISI_KP_OUTPUTS / rel_path,
    )
    return next((c for c in candidates if c.exists()), None)


def encode_crop_data_uri(
    path: Path | None,
    *,
    max_file_bytes: int = MAX_CROP_FILE_BYTES,
) -> tuple[str, int]:
    """Encode gambar crop kecil ke base64 data URI agar tampil instan di modal pemutar."""
    if path is None or not path.is_file():
        return "", 0
    try:
        raw = path.read_bytes()
    except OSError:
        return "", 0
    if not raw or len(raw) > max_file_bytes:
        return "", 0
    mime = _MIME_BY_SUFFIX.get(path.suffix.lower(), "image/jpeg")
    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{encoded}", len(raw)


def serialize_one_shot_events(
    video_timeline: pd.DataFrame,
    fps: float,
    *,
    event_clip_manifest: list[dict[str, Any]] | None = None,
    video_stem: str = "",
) -> list[dict[str, Any]]:
    """Ubah baris timeline One-Shot menjadi JSON event lengkap dengan crop mask/non-mask."""
    if video_timeline.empty:
        return []
    crop_by_vehicle: dict[int, tuple[str, str]] = {}
    for item in event_clip_manifest or ():
        item_stem = str(item.get("video_stem", ""))
        if video_stem and item_stem and item_stem != video_stem:
            continue
        vid = item.get("vehicle_id")
        if vid is None:
            continue
        raw_with = pick_nonempty_value(item.get("crop_path_with_mask")) or ""
        raw_without = pick_nonempty_value(item.get("crop_path_without_mask"), item.get("crop_path")) or ""
        crop_by_vehicle[int(vid)] = (raw_with, raw_without)

    frame_col = "crossing_frame" if "crossing_frame" in video_timeline.columns else "frame_index"
    ordered = video_timeline.sort_values([frame_col, "vehicle_id"])
    events: list[dict[str, Any]] = []
    total_bytes = 0
    for _, row in ordered.iterrows():
        frame_idx = int(row[frame_col])
        ts_val = (
            float(row["timestamp_seconds"])
            if "timestamp_seconds" in row and pd.notna(row["timestamp_seconds"])
            else frame_idx / max(fps, 1e-6)
        )
        cls_name = str(row["class_name"])
        vehicle_id = int(row["vehicle_id"]) if "vehicle_id" in row and pd.notna(row["vehicle_id"]) else 0
        raw_with, raw_without = crop_by_vehicle.get(vehicle_id, ("", ""))

        crop_with_uri = ""
        if raw_with and total_bytes < MAX_TOTAL_CROP_BYTES:
            uri, nbytes = encode_crop_data_uri(resolve_one_shot_path(raw_with))
            if uri and total_bytes + nbytes <= MAX_TOTAL_CROP_BYTES:
                crop_with_uri = uri
                total_bytes += nbytes

        crop_without_uri = ""
        if raw_without and total_bytes < MAX_TOTAL_CROP_BYTES:
            uri, nbytes = encode_crop_data_uri(resolve_one_shot_path(raw_without))
            if uri and total_bytes + nbytes <= MAX_TOTAL_CROP_BYTES:
                crop_without_uri = uri
                total_bytes += nbytes

        events.append(
            {
                "vehicle_id": vehicle_id,
                "track_id": int(row["track_id"]) if "track_id" in row and pd.notna(row["track_id"]) else 0,
                "class_name": cls_name,
                "class_label": ONE_SHOT_CLASS_LABELS.get(cls_name, cls_name),
                "frame": frame_idx,
                "ts": round(ts_val, 3),
                "direction": str(row.get("crossing_direction", "down")),
                "score": round(float(row.get("score", 0.0)) * 100.0, 1),
                "cropWithMask": crop_with_uri,
                "cropWithoutMask": crop_without_uri,
            }
        )
    return events


def serialize_kd_events(
    video_timeline: pd.DataFrame,
    fps: float,
    *,
    event_clip_manifest: list[dict[str, Any]] | None = None,
    camera_id: str = "",
    video_stem: str = "",
) -> list[dict[str, Any]]:
    """Ubah baris timeline Offline Distillation menjadi JSON event beserta URI foto crop."""
    if video_timeline.empty:
        return []
    safe_fps = safe_float(fps, 25.0)
    if safe_fps <= 0.0:
        safe_fps = 25.0

    crop_by_track: dict[int, str] = {}
    for item in event_clip_manifest or ():
        item_cam = str(item.get("camera_id", ""))
        item_stem = str(item.get("video_stem", ""))
        if video_stem and item_stem and item_stem != video_stem:
            continue
        if camera_id and item_cam and item_cam != camera_id:
            continue
        tid = item.get("track_id")
        raw_crop = item.get("crop_path")
        if tid is not None and raw_crop:
            crop_by_track[int(tid)] = str(raw_crop)

    frame_col = "crossing_frame" if "crossing_frame" in video_timeline.columns else "frame_index"
    sort_cols = [c for c in (frame_col, "track_id") if c in video_timeline.columns]
    ordered = video_timeline.sort_values(sort_cols) if sort_cols else video_timeline
    events: list[dict[str, Any]] = []
    total_bytes = 0
    for _, row in ordered.iterrows():
        frame_idx = int(row[frame_col]) if frame_col in row and pd.notna(row[frame_col]) else 0
        fallback_ts = frame_idx / max(safe_fps, 1e-6)
        if "timestamp_seconds" in row and pd.notna(row["timestamp_seconds"]):
            ts_val = safe_float(row["timestamp_seconds"], fallback_ts)
        elif "ts" in row and pd.notna(row["ts"]):
            ts_val = safe_float(row["ts"], fallback_ts)
        else:
            ts_val = fallback_ts
        class_name = pick_nonempty_value(row.get("class_name")) or "TidakStandar"
        direction = pick_nonempty_value(row.get("crossing_direction"), row.get("direction")) or "down"
        track_id = int(row["track_id"]) if "track_id" in row and pd.notna(row["track_id"]) else 0
        crop_uri = ""
        if track_id in crop_by_track and total_bytes < MAX_TOTAL_CROP_BYTES:
            uri, nbytes = encode_crop_data_uri(resolve_kd_crop_path(crop_by_track[track_id]))
            if uri and total_bytes + nbytes <= MAX_TOTAL_CROP_BYTES:
                crop_uri = uri
                total_bytes += nbytes
        events.append(
            {
                "track_id": track_id,
                "class_name": class_name,
                "class_label": KD_CLASS_LABELS.get(class_name, class_name),
                "frame": frame_idx,
                "ts": round(ts_val, 3),
                "direction": direction,
                "score": round(safe_float(row.get("score"), 0.0) * 100.0, 1),
                "cropDataUri": crop_uri,
            }
        )
    return events
