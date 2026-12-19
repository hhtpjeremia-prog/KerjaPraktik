#!/usr/bin/env python3
"""Run 2-class ByteTrack across 5 ATCS CCTV videos and compute statistical tests."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import stats
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import CLASS_NAMES, DEFAULT_SPLIT_BY_CAMERA, MAX_CROP_SIDE  # noqa: E402
from src.data.gold_dataset import camera_id_from_stem  # noqa: E402
from src.data.roi import load_roi_config, resolve_roi_polygon  # noqa: E402

DEFAULT_WEIGHTS = (
    REPO_ROOT
    / "outputs"
    / "student_distilled_shared_hitl_v2_yolo11n_fullkd_cosine_full60_v1"
    / "best.pt"
)
DEFAULT_ROI_CONFIG = REPO_ROOT / "data" / "config" / "roi_config.json"
DEFAULT_VIDEOS_DIR = REPO_ROOT / "data" / "raw" / "videos"
DEFAULT_OUT_DIR = REPO_ROOT / "outputs" / "nb10_quantitative_stats"

ORDERED_VIDEOS: tuple[tuple[str, str], ...] = (
    ("atcs_bogor-kab-bappenda1_20261002_185759.mp4", "train"),
    ("atcs_bogor-kab-bappenda3_20261002_191842.mp4", "train"),
    ("atcs_bogor-kab-pemda2_20261002_193906.mp4", "val"),
    ("atcs_bogor-kab-bappenda2_20261002_190817.mp4", "test"),
    ("atcs_bogor-kab-pdam2_20261002_192854.mp4", "test"),
)


def build_roi_mask_spec(
    roi_entry: dict[str, Any] | None,
    frame_width: int,
    frame_height: int,
    max_side: int = MAX_CROP_SIDE,
) -> dict[str, Any]:
    """Precompute exact crop box, polygon mask, and resize target matching build_roi_crop."""
    polygon = resolve_roi_polygon(roi_entry, frame_width, frame_height)
    if polygon is not None:
        xs = [pt[0] for pt in polygon]
        ys = [pt[1] for pt in polygon]
        x1, y1 = max(0, min(xs)), max(0, min(ys))
        x2, y2 = min(frame_width, max(xs)), min(frame_height, max(ys))
        if x2 <= x1 or y2 <= y1:
            x1, y1, x2, y2 = 0, 0, frame_width, frame_height
            mask_u8 = None
        else:
            local_pts = [(pt[0] - x1, pt[1] - y1) for pt in polygon]
            mask_img = Image.new("L", (x2 - x1, y2 - y1), 0)
            ImageDraw.Draw(mask_img).polygon(local_pts, fill=255)
            mask_u8 = (np.asarray(mask_img) > 0).astype(np.uint8)[:, :, None]
    else:
        x1, y1, x2, y2 = 0, 0, frame_width, frame_height
        mask_u8 = None

    crop_w = x2 - x1
    crop_h = y2 - y1
    if max(crop_w, crop_h) > max_side:
        scale = max_side / float(max(crop_w, crop_h))
        out_w = max(1, int(round(crop_w * scale)))
        out_h = max(1, int(round(crop_h * scale)))
    else:
        out_w, out_h = crop_w, crop_h

    return {
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "mask_u8": mask_u8,
        "out_w": out_w,
        "out_h": out_h,
        "needs_resize": (out_w != crop_w or out_h != crop_h),
    }


def apply_roi_mask(bgr: np.ndarray, spec: dict[str, Any]) -> np.ndarray:
    """Apply precomputed ROI crop and polygon mask to a BGR frame."""
    crop = bgr[spec["y1"] : spec["y2"], spec["x1"] : spec["x2"]]
    if spec["mask_u8"] is not None:
        crop = crop * spec["mask_u8"]
    if spec["needs_resize"]:
        crop = cv2.resize(crop, (spec["out_w"], spec["out_h"]), interpolation=cv2.INTER_AREA)
    return crop


def resolve_majority_class(
    class_ids: list[int],
    scores: list[float],
) -> tuple[str, float, int, int]:
    """Return (majority_class, mean_conf, standar_obs, tidak_standar_obs)."""
    counts: Counter[int] = Counter(class_ids)
    scores_by_cls: dict[int, list[float]] = defaultdict(list)
    for cid, sc in zip(class_ids, scores):
        scores_by_cls[cid].append(sc)

    best_cid = max(
        counts.keys(),
        key=lambda cid: (counts[cid], sum(scores_by_cls[cid]) / len(scores_by_cls[cid]), -cid),
    )
    mean_conf = float(sum(scores) / len(scores))
    return CLASS_NAMES[best_cid], mean_conf, counts.get(0, 0), counts.get(1, 0)


def compute_gate_speed(
    y_positions: list[float],
    timestamps: list[float],
    h_roi: float,
    low_ratio: float = 0.35,
    high_ratio: float = 0.70,
) -> float | None:
    """Compute normalized vertical speed across middle zone [0.35*H_roi, 0.70*H_roi]."""
    y_lo = low_ratio * h_roi
    y_hi = high_ratio * h_roi
    zone_indices = [i for i, y in enumerate(y_positions) if y_lo <= y <= y_hi]
    if len(zone_indices) < 2:
        return None
    i0, i1 = zone_indices[0], zone_indices[-1]
    dt = timestamps[i1] - timestamps[i0]
    dy = abs(y_positions[i1] - y_positions[i0])
    if dt < 0.24 or dy < 0.12 * h_roi:
        return None
    return float(dy / (h_roi * dt))


def wilson_ci(k: int, n: int, confidence: float = 0.95) -> dict[str, float]:
    """Compute Wilson score confidence interval for binomial proportion k / n."""
    if n <= 0:
        return {"p": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    z = float(stats.norm.ppf(0.5 + confidence / 2.0))
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))) / denom
    return {
        "p": round(p, 6),
        "ci_low": round(max(0.0, center - half), 6),
        "ci_high": round(min(1.0, center + half), 6),
    }


def summarize_numeric(values: list[float]) -> dict[str, float | int | None]:
    """Compute n, median, q25, q75, IQR, mean, std for a numeric sample."""
    if not values:
        return {
            "n": 0,
            "median": None,
            "q25": None,
            "q75": None,
            "iqr": None,
            "mean": None,
            "std": None,
        }
    arr = np.asarray(values, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "n": int(arr.size),
        "median": round(float(med), 6),
        "q25": round(float(q25), 6),
        "q75": round(float(q75), 6),
        "iqr": round(float(q75 - q25), 6),
        "mean": round(float(arr.mean()), 6),
        "std": round(float(arr.std(ddof=1)) if arr.size > 1 else 0.0, 6),
    }


def run_mann_whitney(
    tidak_standar_vals: list[float],
    standar_vals: list[float],
) -> dict[str, Any]:
    """Run two-sided Mann-Whitney U test (TidakStandar vs Standar) with rank-biserial r."""
    n1 = len(tidak_standar_vals)
    n2 = len(standar_vals)
    ts_summary = summarize_numeric(tidak_standar_vals)
    st_summary = summarize_numeric(standar_vals)
    if n1 == 0 or n2 == 0:
        return {
            "u_statistic": None,
            "p_value": None,
            "rank_biserial_r": None,
            "TidakStandar": ts_summary,
            "Standar": st_summary,
        }
    res = stats.mannwhitneyu(tidak_standar_vals, standar_vals, alternative="two-sided")
    u_stat = float(res.statistic)
    r_rb = (2.0 * u_stat) / (n1 * n2) - 1.0
    return {
        "u_statistic": round(u_stat, 4),
        "p_value": float(res.pvalue),
        "rank_biserial_r": round(float(r_rb), 6),
        "TidakStandar": ts_summary,
        "Standar": st_summary,
    }


def process_video(
    model: YOLO,
    video_path: Path,
    split_name: str,
    roi_cfg: dict[str, Any],
    *,
    stride: int = 2,
    min_track_hits: int = 3,
    imgsz: int = 640,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run ByteTrack on one ROI-masked video and aggregate per-track metrics."""
    camera_id = camera_id_from_stem(video_path.stem)
    roi_entry = roi_cfg.get(camera_id)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    try:
        fps_src = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_seconds = total_frames / fps_src if fps_src > 0 else 0.0

        roi_spec: dict[str, Any] | None = None
        track_obs: dict[int, list[dict[str, Any]]] = defaultdict(list)
        frames_processed = 0
        t_start = time.perf_counter()

        frame_idx = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if frame_idx % stride != 0:
                frame_idx += 1
                continue

            if roi_spec is None:
                full_h, full_w = bgr.shape[:2]
                roi_spec = build_roi_mask_spec(roi_entry, full_w, full_h)

            crop_bgr = apply_roi_mask(bgr, roi_spec)
            res = model.track(
                crop_bgr,
                tracker="bytetrack.yaml",
                persist=(frames_processed > 0),
                imgsz=imgsz,
                verbose=False,
            )[0]

            if res.boxes is not None and res.boxes.id is not None and len(res.boxes) > 0:
                xyxy_arr = res.boxes.xyxy.cpu().numpy()
                ids_arr = res.boxes.id.int().cpu().tolist()
                cls_arr = res.boxes.cls.int().cpu().tolist()
                conf_arr = res.boxes.conf.cpu().tolist()
                t_sec = frame_idx / fps_src

                for box, tid, cid, conf in zip(xyxy_arr, ids_arr, cls_arr, conf_arr):
                    cx = 0.5 * float(box[0] + box[2])
                    cy = 0.5 * float(box[1] + box[3])
                    track_obs[int(tid)].append(
                        {
                            "frame_idx": frame_idx,
                            "t": t_sec,
                            "cx": cx,
                            "cy": cy,
                            "cid": int(cid),
                            "conf": float(conf),
                        }
                    )

            frames_processed += 1
            frame_idx += 1
    finally:
        cap.release()

    elapsed_s = time.perf_counter() - t_start
    if roi_spec is None or frames_processed == 0:
        raise RuntimeError(f"No frames processed for {video_path}")

    h_roi = float(roi_spec["out_h"])
    w_roi = float(roi_spec["out_w"])

    # Filter tracks with >= min_track_hits observations and build per-frame active sets
    valid_tracks: dict[int, list[dict[str, Any]]] = {}
    frame_active_tids: dict[int, set[int]] = defaultdict(set)

    for tid, obs_list in track_obs.items():
        if len(obs_list) < min_track_hits:
            continue
        obs_sorted = sorted(obs_list, key=lambda o: o["frame_idx"])
        valid_tracks[tid] = obs_sorted
        for obs in obs_sorted:
            frame_active_tids[obs["frame_idx"]].add(tid)

    track_rows: list[dict[str, Any]] = []
    for tid in sorted(valid_tracks.keys()):
        obs_sorted = valid_tracks[tid]
        cids = [o["cid"] for o in obs_sorted]
        confs = [o["conf"] for o in obs_sorted]
        cname, mean_conf, n_standar_obs, n_ts_obs = resolve_majority_class(cids, confs)

        ts_list = [o["t"] for o in obs_sorted]
        xs = [o["cx"] for o in obs_sorted]
        ys = [o["cy"] for o in obs_sorted]
        first_t = ts_list[0]
        last_t = ts_list[-1]
        duration_s = last_t - first_t

        other_counts = [
            max(0, len(frame_active_tids[o["frame_idx"]]) - 1) for o in obs_sorted
        ]
        exposure_mean = float(np.mean(other_counts))
        exposure_max = int(np.max(other_counts))

        y_disp_abs = abs(ys[-1] - ys[0])
        y_disp_norm = y_disp_abs / h_roi if h_roi > 0 else 0.0
        is_moving = (y_disp_abs >= 0.12 * h_roi) and (duration_s >= 0.24)
        speed_norm_per_s = (
            float(y_disp_abs / (h_roi * duration_s))
            if (is_moving and h_roi > 0 and duration_s > 0)
            else None
        )
        gate_speed = compute_gate_speed(ys, ts_list, h_roi) if is_moving else None

        track_rows.append(
            {
                "video_stem": video_path.stem,
                "camera_id": camera_id,
                "split": split_name,
                "track_id": tid,
                "class_name": cname,
                "n_obs": len(obs_sorted),
                "standar_obs": n_standar_obs,
                "tidak_standar_obs": n_ts_obs,
                "mean_conf": round(mean_conf, 4),
                "first_t": round(first_t, 4),
                "last_t": round(last_t, 4),
                "duration_s": round(duration_s, 4),
                "roi_width": int(w_roi),
                "roi_height": int(h_roi),
                "x_start": round(xs[0], 2),
                "x_end": round(xs[-1], 2),
                "y_start": round(ys[0], 2),
                "y_end": round(ys[-1], 2),
                "y_disp_norm": round(y_disp_norm, 6),
                "is_moving": int(is_moving),
                "speed_norm_per_s": round(speed_norm_per_s, 6) if speed_norm_per_s is not None else "",
                "gate_speed_norm_per_s": round(gate_speed, 6) if gate_speed is not None else "",
                "exposure_mean": round(exposure_mean, 6),
                "exposure_max": exposure_max,
                "x_positions": json.dumps([round(v, 1) for v in xs]),
                "y_positions": json.dumps([round(v, 1) for v in ys]),
            }
        )

    cam_meta = {
        "video_stem": video_path.stem,
        "camera_id": camera_id,
        "split": split_name,
        "roi_width": int(w_roi),
        "roi_height": int(h_roi),
        "fps": round(fps_src, 3),
        "total_frames": total_frames,
        "frames_processed": frames_processed,
        "duration_seconds": round(duration_seconds, 3),
        "duration_minutes": round(duration_seconds / 60.0, 6),
        "inference_wall_seconds": round(elapsed_s, 2),
        "inference_fps": round(frames_processed / elapsed_s, 2) if elapsed_s > 0 else 0.0,
        "tracks_raw": len(track_obs),
        "tracks_valid": len(track_rows),
    }
    return track_rows, cam_meta


def build_summary_stats(
    all_tracks: list[dict[str, Any]],
    cam_metas: list[dict[str, Any]],
    *,
    weights_path: Path,
    roi_config_path: Path,
    stride: int,
    min_track_hits: int,
) -> dict[str, Any]:
    """Compute Chi-square, Wilson CIs, Mann-Whitney U tests, arrival rates, and priority rank."""
    tracks_by_cam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in all_tracks:
        tracks_by_cam[row["camera_id"]].append(row)

    per_camera: dict[str, Any] = {}
    cameras_order = [m["camera_id"] for m in cam_metas]
    contingency_rows: list[list[int]] = []

    for meta in cam_metas:
        cam_id = meta["camera_id"]
        rows = tracks_by_cam[cam_id]
        st_rows = [r for r in rows if r["class_name"] == "Standar"]
        ts_rows = [r for r in rows if r["class_name"] == "TidakStandar"]
        n_st = len(st_rows)
        n_ts = len(ts_rows)
        n_tot = len(rows)
        dur_min = meta["duration_minutes"]

        contingency_rows.append([n_st, n_ts])

        exp_mw = run_mann_whitney(
            [float(r["exposure_mean"]) for r in ts_rows],
            [float(r["exposure_mean"]) for r in st_rows],
        )
        spd_ts = [float(r["speed_norm_per_s"]) for r in ts_rows if r["speed_norm_per_s"] != ""]
        spd_st = [float(r["speed_norm_per_s"]) for r in st_rows if r["speed_norm_per_s"] != ""]
        spd_mw = run_mann_whitney(spd_ts, spd_st)

        gate_ts = [float(r["gate_speed_norm_per_s"]) for r in ts_rows if r["gate_speed_norm_per_s"] != ""]
        gate_st = [float(r["gate_speed_norm_per_s"]) for r in st_rows if r["gate_speed_norm_per_s"] != ""]
        gate_mw = run_mann_whitney(gate_ts, gate_st)

        per_camera[cam_id] = {
            **meta,
            "Standar": n_st,
            "TidakStandar": n_ts,
            "tidak_standar_share": round(n_ts / n_tot, 6) if n_tot > 0 else 0.0,
            "tidak_standar_wilson_ci95": wilson_ci(n_ts, n_tot, 0.95),
            "arrival_rate_per_min": {
                "Standar": round(n_st / dur_min, 4) if dur_min > 0 else 0.0,
                "TidakStandar": round(n_ts / dur_min, 4) if dur_min > 0 else 0.0,
                "total": round(n_tot / dur_min, 4) if dur_min > 0 else 0.0,
            },
            "exposure_mean_overall": summarize_numeric([float(r["exposure_mean"]) for r in rows]),
            "exposure_mean_mann_whitney": exp_mw,
            "moving_tracks": {
                "Standar": len(spd_st),
                "TidakStandar": len(spd_ts),
                "total": len(spd_st) + len(spd_ts),
            },
            "speed_norm_per_s_mann_whitney": spd_mw,
            "gate_speed_norm_per_s_mann_whitney": gate_mw,
        }

    # Chi-Square Test of Independence across 5 cameras (Standar vs TidakStandar)
    table = np.asarray(contingency_rows, dtype=np.int64)
    chi2, chi2_p, dof, expected = stats.chi2_contingency(table, correction=False)
    n_grand = int(table.sum())
    cramers_v = float(math.sqrt(chi2 / (n_grand * (min(table.shape) - 1)))) if n_grand > 0 else 0.0

    # Overall pooled stats
    all_st = [r for r in all_tracks if r["class_name"] == "Standar"]
    all_ts = [r for r in all_tracks if r["class_name"] == "TidakStandar"]
    tot_dur_sec = sum(m["duration_seconds"] for m in cam_metas)
    tot_dur_min = tot_dur_sec / 60.0

    overall_exp_mw = run_mann_whitney(
        [float(r["exposure_mean"]) for r in all_ts],
        [float(r["exposure_mean"]) for r in all_st],
    )
    overall_exp_max_mw = run_mann_whitney(
        [float(r["exposure_max"]) for r in all_ts],
        [float(r["exposure_max"]) for r in all_st],
    )
    overall_spd_mw = run_mann_whitney(
        [float(r["speed_norm_per_s"]) for r in all_ts if r["speed_norm_per_s"] != ""],
        [float(r["speed_norm_per_s"]) for r in all_st if r["speed_norm_per_s"] != ""],
    )
    overall_gate_mw = run_mann_whitney(
        [float(r["gate_speed_norm_per_s"]) for r in all_ts if r["gate_speed_norm_per_s"] != ""],
        [float(r["gate_speed_norm_per_s"]) for r in all_st if r["gate_speed_norm_per_s"] != ""],
    )

    # Survey Priority Ranking combining TidakStandar share, TidakStandar rate/min, and exposure density
    raw_metrics = []
    for cam_id in cameras_order:
        c = per_camera[cam_id]
        exp_ts_mean = c["exposure_mean_mann_whitney"]["TidakStandar"]["mean"] or 0.0
        raw_metrics.append(
            {
                "camera_id": cam_id,
                "split": c["split"],
                "tidak_standar_share": c["tidak_standar_share"],
                "tidak_standar_per_min": c["arrival_rate_per_min"]["TidakStandar"],
                "tidak_standar_exposure_mean": exp_ts_mean,
                "overall_exposure_mean": c["exposure_mean_overall"]["mean"] or 0.0,
            }
        )

    def _minmax(vals: list[float]) -> list[float]:
        lo, hi = min(vals), max(vals)
        if hi <= lo:
            return [0.0 for _ in vals]
        return [(v - lo) / (hi - lo) for v in vals]

    norm_share = _minmax([m["tidak_standar_share"] for m in raw_metrics])
    norm_rate = _minmax([m["tidak_standar_per_min"] for m in raw_metrics])
    norm_exp = _minmax([m["tidak_standar_exposure_mean"] for m in raw_metrics])

    # Rank each metric descending (1 = highest)
    def _ranks_desc(vals: list[float]) -> list[int]:
        order = sorted(range(len(vals)), key=lambda i: vals[i], reverse=True)
        ranks = [0] * len(vals)
        for r_idx, i in enumerate(order, start=1):
            ranks[i] = r_idx
        return ranks

    r_share = _ranks_desc([m["tidak_standar_share"] for m in raw_metrics])
    r_rate = _ranks_desc([m["tidak_standar_per_min"] for m in raw_metrics])
    r_exp = _ranks_desc([m["tidak_standar_exposure_mean"] for m in raw_metrics])

    ranking = []
    for idx, m in enumerate(raw_metrics):
        comp_score = (norm_share[idx] + norm_rate[idx] + norm_exp[idx]) / 3.0
        mean_rank = (r_share[idx] + r_rate[idx] + r_exp[idx]) / 3.0
        ranking.append(
            {
                **m,
                "norm_share": round(norm_share[idx], 4),
                "norm_rate": round(norm_rate[idx], 4),
                "norm_exposure": round(norm_exp[idx], 4),
                "composite_priority_score": round(comp_score, 4),
                "mean_rank": round(mean_rank, 2),
            }
        )
    ranking.sort(key=lambda item: (-item["composite_priority_score"], item["mean_rank"]))
    for rank_i, item in enumerate(ranking, start=1):
        item["priority_rank"] = rank_i

    return {
        "metadata": {
            "weights_path": str(weights_path),
            "roi_config_path": str(roi_config_path),
            "stride": stride,
            "min_track_hits": min_track_hits,
            "moving_track_criteria": "abs(y_end - y_start) >= 0.12 * H_roi and duration_s >= 0.24",
            "virtual_gate_zone": "[0.35 * H_roi, 0.70 * H_roi]",
            "n_videos": len(cam_metas),
            "total_frames_processed": sum(m["frames_processed"] for m in cam_metas),
            "total_duration_seconds": round(tot_dur_sec, 3),
            "total_duration_minutes": round(tot_dur_min, 4),
            "total_tracks_raw": sum(m["tracks_raw"] for m in cam_metas),
            "total_tracks_valid": len(all_tracks),
        },
        "overall": {
            "tracks_total": len(all_tracks),
            "Standar": len(all_st),
            "TidakStandar": len(all_ts),
            "tidak_standar_share": round(len(all_ts) / len(all_tracks), 6) if all_tracks else 0.0,
            "tidak_standar_wilson_ci95": wilson_ci(len(all_ts), len(all_tracks), 0.95),
            "arrival_rate_per_min": {
                "Standar": round(len(all_st) / tot_dur_min, 4) if tot_dur_min > 0 else 0.0,
                "TidakStandar": round(len(all_ts) / tot_dur_min, 4) if tot_dur_min > 0 else 0.0,
                "total": round(len(all_tracks) / tot_dur_min, 4) if tot_dur_min > 0 else 0.0,
            },
            "exposure_mean_mann_whitney": overall_exp_mw,
            "exposure_max_mann_whitney": overall_exp_max_mw,
            "moving_tracks": {
                "Standar": overall_spd_mw["Standar"]["n"],
                "TidakStandar": overall_spd_mw["TidakStandar"]["n"],
                "total": (overall_spd_mw["Standar"]["n"] or 0)
                + (overall_spd_mw["TidakStandar"]["n"] or 0),
            },
            "speed_norm_per_s_mann_whitney": overall_spd_mw,
            "gate_speed_norm_per_s_mann_whitney": overall_gate_mw,
        },
        "chi_square_across_cameras": {
            "cameras_order": cameras_order,
            "contingency_table_standar_vs_tidak_standar": table.tolist(),
            "chi2": round(float(chi2), 4),
            "dof": int(dof),
            "p_value": float(chi2_p),
            "cramers_v": round(cramers_v, 6),
            "min_expected_freq": round(float(expected.min()), 2),
        },
        "per_camera": per_camera,
        "survey_priority_ranking": ranking,
    }


def write_tracks_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write per-track aggregated metrics to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "video_stem",
        "camera_id",
        "split",
        "track_id",
        "class_name",
        "n_obs",
        "standar_obs",
        "tidak_standar_obs",
        "mean_conf",
        "first_t",
        "last_t",
        "duration_s",
        "roi_width",
        "roi_height",
        "x_start",
        "x_end",
        "y_start",
        "y_end",
        "y_disp_norm",
        "is_moving",
        "speed_norm_per_s",
        "gate_speed_norm_per_s",
        "exposure_mean",
        "exposure_max",
        "x_positions",
        "y_positions",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--roi-config", type=Path, default=DEFAULT_ROI_CONFIG)
    parser.add_argument("--videos-dir", type=Path, default=DEFAULT_VIDEOS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--min-track-hits", type=int, default=3)
    parser.add_argument("--imgsz", type=int, default=640)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.weights.is_file():
        raise FileNotFoundError(f"Model weights not found: {args.weights}")

    roi_cfg = load_roi_config(args.roi_config)
    model = YOLO(str(args.weights))
    names = tuple(model.names[i] for i in sorted(model.names))
    if names != CLASS_NAMES:
        raise ValueError(f"Unexpected model class names {names} != {CLASS_NAMES}")

    all_tracks: list[dict[str, Any]] = []
    cam_metas: list[dict[str, Any]] = []

    for filename, split_name in ORDERED_VIDEOS:
        video_path = args.videos_dir / filename
        if not video_path.is_file():
            raise FileNotFoundError(f"Video not found: {video_path}")
        cam_id = camera_id_from_stem(video_path.stem)
        expected_split = DEFAULT_SPLIT_BY_CAMERA.get(cam_id)
        if expected_split and expected_split != split_name:
            raise ValueError(f"Split mismatch for {cam_id}: {split_name} != {expected_split}")

        print(f"[RUN] {cam_id} ({split_name}) ...", flush=True)
        rows, meta = process_video(
            model,
            video_path,
            split_name,
            roi_cfg,
            stride=args.stride,
            min_track_hits=args.min_track_hits,
            imgsz=args.imgsz,
        )
        all_tracks.extend(rows)
        cam_metas.append(meta)
        print(
            f"[DONE] {cam_id}: frames={meta['frames_processed']}, "
            f"tracks_raw={meta['tracks_raw']}, tracks_valid={meta['tracks_valid']}, "
            f"fps={meta['inference_fps']}",
            flush=True,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "tracks_summary.csv"
    json_path = args.out_dir / "summary_stats.json"

    write_tracks_csv(csv_path, all_tracks)
    summary = build_summary_stats(
        all_tracks,
        cam_metas,
        weights_path=args.weights,
        roi_config_path=args.roi_config,
        stride=args.stride,
        min_track_hits=args.min_track_hits,
    )
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== SUMMARY_STATS ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
