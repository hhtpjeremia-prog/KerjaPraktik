"""Salin artefak ringan (~13 MB) secara read-only dari output/ ke deploy_streamlit/artifacts/
dan ubah semua path absolut Windows menjadi path relatif POSIX untuk Linux Streamlit Cloud."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

DEPLOY_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_OUTPUT = PROJECT_ROOT / "pseudo-labelingMethods" / "output"
DST_ARTIFACTS = DEPLOY_ROOT / "artifacts"
DEFAULT_REVISI_KP_ROOT = PROJECT_ROOT / "Knowledge-DistillationMethods"
REVISI_KP_MODELS = (
    "teacher_v3",
    "student_baseline",
    "student_distilled",
    "student_distilled_feature_only",
    "student_distilled_hybrid",
)
REVISI_KP_CURVE_SUBPATHS = (
    Path("student_baseline_shared_hitl_v2_yolo11n_cosine_full60_v1")
    / "shared_hitl_v2_supervised_cosine_full60"
    / "results.csv",
    Path("student_distilled_shared_hitl_v2_yolo11n_fullkd_cosine_full60_v1")
    / "shared_hitl_v2_offline_dino_kd_full1191_cosine_full60"
    / "results.csv",
    Path("student_distilled_feature_only_kd_yolo11n_v1")
    / "shared_hitl_v2_feature_only_kd_full1191_cosine_full60"
    / "results.csv",
    Path("student_distilled_hybrid_feature_kd_yolo11n_v1")
    / "shared_hitl_v2_hybrid_feature_kd_full1191_cosine_full60"
    / "results.csv",
    Path("teacher_dino_v3") / "train_progress.jsonl",
)


def _copy_file(src: Path, dst: Path) -> None:
    if not src.is_file():
        print(f"[SKIP] tidak ditemukan: {src}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _copy_tree(src: Path, dst: Path) -> int:
    if not src.is_dir():
        print(f"[SKIP] folder tidak ditemukan: {src}")
        return 0
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    return sum(1 for p in dst.rglob("*") if p.is_file())


def _extract_overlay_relpath(raw: str | None) -> str | None:
    if not raw:
        return None
    norm = str(raw).replace("\\", "/")
    marker = "overlays_browser/"
    idx = norm.lower().find(marker)
    if idx != -1:
        return norm[idx + len(marker) :]
    return Path(norm).name


def _extract_crop_relpath(raw: str | None) -> str | None:
    if not raw:
        return None
    norm = str(raw).replace("\\", "/")
    for marker in ("event_crops_with_mask/", "event_crops/"):
        idx = norm.lower().find(marker)
        if idx != -1:
            return f"artifacts/nb06/{norm[idx:]}"
    return None


def _extract_revisi_kp_crop_relpath(raw: str | None, model_key: str) -> str | None:
    if not raw:
        return None
    norm = str(raw).replace("\\", "/")
    marker = "event_crops/"
    idx = norm.lower().find(marker)
    filename = norm[idx + len(marker) :] if idx != -1 else Path(norm).name
    if not filename:
        return None
    return f"artifacts/revisi_kp/nb09_bytetrack/{model_key}/event_crops/{filename}"


def sync_revisi_kp_artifacts(revisi_kp_root: Path = DEFAULT_REVISI_KP_ROOT) -> None:
    """Salin artefak ringan Revisi-KP (~1 MB) ke deploy_streamlit/artifacts/revisi_kp/ tanpa MP4."""
    src_outputs = revisi_kp_root / "outputs"
    if not src_outputs.is_dir():
        print(f"[SKIP] folder Revisi-KP outputs tidak ditemukan: {src_outputs}")
        return

    rk_dst = DST_ARTIFACTS / "revisi_kp"
    bt_src = src_outputs / "nb09_bytetrack"
    bt_dst = rk_dst / "nb09_bytetrack"
    bt_dst.mkdir(parents=True, exist_ok=True)

    _copy_file(bt_src / "comparison_summary.json", bt_dst / "comparison_summary.json")

    total_rk_crops = 0
    for model_key in REVISI_KP_MODELS:
        model_src = bt_src / model_key
        model_dst = bt_dst / model_key
        model_dst.mkdir(parents=True, exist_ok=True)

        for fname in (
            "counting_summary.json",
            "counting_by_video.csv",
            "counting_timeline.csv",
        ):
            _copy_file(model_src / fname, model_dst / fname)

        overlay_src = model_src / "overlay_manifest.json"
        if overlay_src.is_file():
            items = json.loads(overlay_src.read_text(encoding="utf-8"))
            cleaned_overlays = []
            for item in items:
                camera_id = str(item["camera_id"])
                video_relpath = f"revisi_kp/{model_key}/{camera_id}_overlay.mp4"
                standar_disk_path = (
                    model_src / "overlays" / f"{camera_id}_overlay_with_standar.mp4"
                )
                has_standar = (
                    bool(str(item.get("overlay_path_with_standar") or "").strip())
                    or standar_disk_path.is_file()
                )
                entry = {
                    **item,
                    "video_relpath": video_relpath,
                    "overlay_path": f"outputs/nb09_bytetrack/{model_key}/overlays/{camera_id}_overlay.mp4",
                }
                if has_standar:
                    entry["video_relpath_with_standar"] = (
                        f"revisi_kp/{model_key}/{camera_id}_overlay_with_standar.mp4"
                    )
                    entry["overlay_path_with_standar"] = (
                        f"outputs/nb09_bytetrack/{model_key}/overlays/{camera_id}_overlay_with_standar.mp4"
                    )
                else:
                    entry.pop("video_relpath_with_standar", None)
                    entry.pop("overlay_path_with_standar", None)
                cleaned_overlays.append(entry)
            (model_dst / "overlay_manifest.json").write_text(
                json.dumps(cleaned_overlays, indent=2, ensure_ascii=False), encoding="utf-8"
            )

        event_src = model_src / "event_clip_manifest.json"
        if event_src.is_file():
            events = json.loads(event_src.read_text(encoding="utf-8"))
            cleaned_events = []
            for ev in events:
                cleaned_events.append(
                    {
                        **ev,
                        "crop_path": _extract_revisi_kp_crop_relpath(ev.get("crop_path"), model_key),
                    }
                )
            (model_dst / "event_clip_manifest.json").write_text(
                json.dumps(cleaned_events, indent=2, ensure_ascii=False), encoding="utf-8"
            )

        total_rk_crops += _copy_tree(model_src / "event_crops", model_dst / "event_crops")

    ablation_src = src_outputs / "ablation"
    ablation_dst = rk_dst / "ablation"
    if ablation_src.is_dir():
        for csv_path in sorted(ablation_src.rglob("*.csv")):
            rel_csv = csv_path.relative_to(ablation_src)
            _copy_file(csv_path, ablation_dst / rel_csv)

    for rel_curve in REVISI_KP_CURVE_SUBPATHS:
        _copy_file(src_outputs / rel_curve, rk_dst / rel_curve)

    rk_bytes = sum(p.stat().st_size for p in rk_dst.rglob("*") if p.is_file())
    print(f"Copied Revisi-KP crops: {total_rk_crops}")
    print(f"Total deploy_streamlit/artifacts/revisi_kp size: {rk_bytes / (1024 * 1024):.2f} MB")


def sync_newstyle_artifacts() -> None:
    nb06_src = SRC_OUTPUT / "nb06"
    nb06_dst = DST_ARTIFACTS / "nb06"
    nb06_dst.mkdir(parents=True, exist_ok=True)

    # 1. File ringan NB06
    for fname in (
        "counting_summary.json",
        "counting_by_video.csv",
        "counting_timeline.csv",
    ):
        _copy_file(nb06_src / fname, nb06_dst / fname)

    # 2. Normalisasi overlay_manifest.json -> POSIX relpath untuk HF Dataset & fallback lokal
    overlay_src = nb06_src / "overlay_manifest.json"
    if overlay_src.is_file():
        items = json.loads(overlay_src.read_text(encoding="utf-8"))
        cleaned = []
        for item in items:
            with_rel = _extract_overlay_relpath(
                item.get("overlay_path_with_mask") or item.get("overlay_path")
            )
            without_rel = _extract_overlay_relpath(item.get("overlay_path_without_mask"))
            cleaned.append(
                {
                    "video_stem": item["video_stem"],
                    "camera_id": item["camera_id"],
                    "split": item["split"],
                    "fps": item.get("fps", 25.0),
                    "frames_processed": item.get("frames_processed", 0),
                    "duration_seconds": item.get("duration_seconds", 0.0),
                    "counting_line": item.get("counting_line", {}),
                    "segmentation_overlay": item.get("segmentation_overlay", {}),
                    "codec": item.get("codec", "H.264 (libx264)"),
                    "video_relpath_with_mask": with_rel,
                    "video_relpath_without_mask": without_rel,
                    "overlay_path_with_mask": f"overlays_browser/{with_rel}" if with_rel else None,
                    "overlay_path_without_mask": f"overlays_browser/{without_rel}" if without_rel else None,
                }
            )
        (nb06_dst / "overlay_manifest.json").write_text(
            json.dumps(cleaned, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # 3. Normalisasi event_clip_manifest.json -> hapus path clip 12GB, simpan path crop relatif POSIX
    event_src = nb06_src / "event_clip_manifest.json"
    if event_src.is_file():
        events = json.loads(event_src.read_text(encoding="utf-8"))
        cleaned_events = []
        for ev in events:
            if ev.get("class_name") not in {"MobilTidakStandar", "MotorTidakStandar"}:
                continue
            crop_with = _extract_crop_relpath(ev.get("crop_path_with_mask"))
            crop_without = _extract_crop_relpath(
                ev.get("crop_path_without_mask") or ev.get("crop_path")
            )
            cleaned_events.append(
                {
                    "video_stem": ev.get("video_stem"),
                    "camera_id": ev.get("camera_id"),
                    "vehicle_id": ev.get("vehicle_id"),
                    "class_name": ev.get("class_name"),
                    "timestamp_seconds": ev.get("timestamp_seconds", 0.0),
                    "first_frame": ev.get("first_frame", 0),
                    "last_frame": ev.get("last_frame", 0),
                    "mean_score": ev.get("mean_score", 0.0),
                    "crop_path": crop_without,
                    "crop_path_with_mask": crop_with,
                    "crop_path_without_mask": crop_without,
                }
            )
        (nb06_dst / "event_clip_manifest.json").write_text(
            json.dumps(cleaned_events, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # 4. Salin folder event_crops & event_crops_with_mask (~5.8 MB)
    n1 = _copy_tree(nb06_src / "event_crops", nb06_dst / "event_crops")
    n2 = _copy_tree(nb06_src / "event_crops_with_mask", nb06_dst / "event_crops_with_mask")

    # 5. Salin metrik validasi & holdout test (< 1 MB)
    _copy_file(SRC_OUTPUT / "nb04" / "val_metrics.json", DST_ARTIFACTS / "nb04" / "val_metrics.json")
    runs_dir = SRC_OUTPUT / "nb04" / "runs"
    if runs_dir.is_dir():
        results_csvs = sorted(runs_dir.glob("*/results.csv"))
        if results_csvs:
            latest = results_csvs[-1]
            _copy_file(latest, DST_ARTIFACTS / "nb04" / "runs" / latest.parent.name / "results.csv")
    _copy_file(SRC_OUTPUT / "nb05" / "test_metrics.json", DST_ARTIFACTS / "nb05" / "test_metrics.json")
    _copy_file(
        SRC_OUTPUT / "ground_truth" / "annotation_summary.json",
        DST_ARTIFACTS / "ground_truth" / "annotation_summary.json",
    )
    _copy_file(
        SRC_OUTPUT / "attribute_classifier" / "training_history.csv",
        DST_ARTIFACTS / "attribute_classifier" / "training_history.csv",
    )
    _copy_file(
        SRC_OUTPUT / "attribute_classifier" / "metrics.json",
        DST_ARTIFACTS / "attribute_classifier" / "metrics.json",
    )

    total_bytes = sum(p.stat().st_size for p in DST_ARTIFACTS.rglob("*") if p.is_file())
    print(f"Copied crops: {n1} + {n2}")
    print(f"Total deploy_streamlit/artifacts size: {total_bytes / (1024 * 1024):.2f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sinkronkan artefak ringan NewStyle & Revisi-KP.")
    parser.add_argument(
        "--revisi-kp-root",
        type=Path,
        default=DEFAULT_REVISI_KP_ROOT,
        help="Path root proyek Revisi-KP lokal.",
    )
    args = parser.parse_args()
    sync_newstyle_artifacts()
    sync_revisi_kp_artifacts(args.revisi_kp_root)


if __name__ == "__main__":
    main()
