"""Unit tests for pure-Python dashboard data loader (app/data.py)."""

from __future__ import annotations

import csv
import http.client
import json
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import pytest

from app.data import (
    CAMERA_LABELS,
    CAMERA_STATUS_COUNTED,
    CAMERA_STATUS_NO_VIDEO,
    COMPARISON_TABLE_COLUMNS,
    COUNTING_BY_VIDEO_FILENAME,
    COUNTING_SUMMARY_FILENAME,
    COUNTING_TIMELINE_FILENAME,
    EVENT_CLIP_MANIFEST_FILENAME,
    MODEL_LABELS,
    MODEL_ORDER,
    NOT_AVAILABLE_LABEL,
    OVERLAY_MANIFEST_FILENAME,
    STATE_EMPTY,
    STATE_ERROR,
    STATE_PARTIAL,
    STATE_READY,
    build_bytetrack_comparison_table,
    build_camera_comparison_table,
    build_camera_status_table,
    build_camera_table,
    build_fps_comparison_table,
    build_mimicry_comparison_table,
    format_camera_label,
    format_count,
    format_signed_delta,
    load_dashboard_bundle,
    load_model_snapshot,
)
from app.media_server import LocalVideoServer
from src.config import CLASS_NAMES, DEFAULT_SPLIT_BY_CAMERA


def _write_model_artifacts(
    model_dir: Path,
    model_key: str,
    *,
    video_rows: list[dict] | None = None,
    counted_splits: list[str] | None = None,
    class_counts: dict[str, int] | None = None,
    mean_inference_fps: float | None = None,
    include_optionals: bool = True,
) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    splits = ["test"] if counted_splits is None else counted_splits
    rows = video_rows if video_rows is not None else [
        {
            "video_stem": "bogor-kab-bappenda2_001",
            "camera_id": "bogor-kab-bappenda2",
            "split": "test",
            "crossings_counted": 5,
            "Standar": 40,
            "TidakStandar": 12,
            "tracks_total": 9,
            "frames_processed": 300,
            "fps": 15.0,
            "duration_seconds": 20.0,
        },
        {
            "video_stem": "bogor-kab-pdam2_001",
            "camera_id": "bogor-kab-pdam2",
            "split": "test",
            "crossings_counted": 3,
            "Standar": 20,
            "TidakStandar": 8,
            "tracks_total": 6,
            "frames_processed": 300,
            "fps": 15.0,
            "duration_seconds": 20.0,
        },
    ]

    columns = [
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
    ]
    with (model_dir / COUNTING_BY_VIDEO_FILENAME).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    by_split: dict[str, int] = {}
    by_camera: dict[str, int] = {}
    for row in rows:
        by_split[row["split"]] = by_split.get(row["split"], 0) + int(row["crossings_counted"])
        by_camera[row["camera_id"]] = int(row["crossings_counted"])

    counted_total = sum(int(r["crossings_counted"]) for r in rows if r["split"] in set(splits))
    all_total = sum(int(r["crossings_counted"]) for r in rows)
    computed_class_counts = class_counts if class_counts is not None else {
        name: sum(int(r[name]) for r in rows) for name in CLASS_NAMES
    }

    summary = {
        "model_key": model_key,
        "model_label": MODEL_LABELS[model_key],
        "counted_splits": splits,
        "line_crossings_counted": counted_total,
        "line_crossings_all_videos": all_total,
        "videos_counted": sum(1 for r in rows if r["split"] in set(splits)),
        "videos_found": len(rows),
        "frames_processed": sum(int(r["frames_processed"]) for r in rows),
        "tracks_total": sum(int(r["tracks_total"]) for r in rows),
        "raw_detections": sum(computed_class_counts.values()),
        "selected_thresholds": {"Standar": 0.25, "TidakStandar": 0.25},
        "class_counts": computed_class_counts,
        "counting_totals": {
            "test": counted_total,
            "all_videos": all_total,
            "by_split": by_split,
            "by_camera": by_camera,
        },
    }
    if mean_inference_fps is not None:
        summary["mean_inference_fps"] = mean_inference_fps
    (model_dir / COUNTING_SUMMARY_FILENAME).write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    if include_optionals:
        (model_dir / COUNTING_TIMELINE_FILENAME).write_text(
            "video_stem,camera_id,split,track_id,class_name,score,mean_track_score,crossing_frame,timestamp_seconds,crossing_direction,line_y,frame_x1,frame_y1,frame_x2,frame_y2\n"
            "bogor-kab-bappenda2_001,bogor-kab-bappenda2,test,1,TidakStandar,0.85,0.82,12,0.8,down,180.0,10,20,30,40\n",
            encoding="utf-8",
        )
        (model_dir / OVERLAY_MANIFEST_FILENAME).write_text(
            json.dumps([{"camera_id": "bogor-kab-bappenda2", "overlay_path": "a.mp4"}]),
            encoding="utf-8",
        )
        (model_dir / EVENT_CLIP_MANIFEST_FILENAME).write_text(
            json.dumps([{"camera_id": "bogor-kab-bappenda2", "track_id": 1}]),
            encoding="utf-8",
        )


def test_pure_python_imports() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    code = (
        "import sys, app.data, app.media_server; "
        "assert not any(m in sys.modules for m in ('streamlit', 'torch', 'cv2'))"
    )
    subprocess.run([sys.executable, "-c", code], cwd=str(repo_root), check=True)


def test_format_signed_delta() -> None:
    assert format_signed_delta(None) == NOT_AVAILABLE_LABEL
    assert format_signed_delta(0) == "0"
    assert format_signed_delta(5) == "+5"
    assert format_signed_delta(-1400) == "-1.4k"


def test_format_count() -> None:
    assert format_count(None) == NOT_AVAILABLE_LABEL
    assert format_count(float("nan")) == NOT_AVAILABLE_LABEL
    assert format_count(float("inf")) == NOT_AVAILABLE_LABEL
    assert format_count(pd.NA) == NOT_AVAILABLE_LABEL
    assert format_count(0) == "0"
    assert format_count(999) == "999"
    assert format_count(1000) == "1k"
    assert format_count(1400) == "1.4k"
    assert format_count(38000) == "38k"
    assert format_count(1_500_000) == "1.5M"
    assert format_count("custom") == "custom"


def test_load_model_snapshot_states(tmp_path: Path) -> None:
    empty_dir = tmp_path / "teacher_v3"
    snap_empty = load_model_snapshot(empty_dir)
    assert snap_empty.state == STATE_EMPTY
    assert len(snap_empty.missing_artifacts) == 2

    partial_dir = tmp_path / "student_baseline"
    partial_dir.mkdir()
    (partial_dir / COUNTING_SUMMARY_FILENAME).write_text("{}", encoding="utf-8")
    snap_partial = load_model_snapshot(partial_dir)
    assert snap_partial.state == STATE_PARTIAL
    assert snap_partial.missing_artifacts == (COUNTING_BY_VIDEO_FILENAME,)

    bad_json_dir = tmp_path / "bad_json"
    bad_json_dir.mkdir()
    (bad_json_dir / COUNTING_SUMMARY_FILENAME).write_text("{broken", encoding="utf-8")
    (bad_json_dir / COUNTING_BY_VIDEO_FILENAME).write_text("video_stem\n", encoding="utf-8")
    snap_bad_json = load_model_snapshot(bad_json_dir)
    assert snap_bad_json.state == STATE_ERROR
    assert snap_bad_json.error_message

    bad_tax_dir = tmp_path / "bad_tax"
    _write_model_artifacts(
        bad_tax_dir,
        "teacher_v3",
        class_counts={"MobilStandar": 1},
    )
    snap_bad_tax = load_model_snapshot(bad_tax_dir)
    assert snap_bad_tax.state == STATE_ERROR
    assert "taksonomi" in (snap_bad_tax.error_message or "").lower()

    ready_dir = tmp_path / "student_distilled"
    _write_model_artifacts(ready_dir, "student_distilled")
    snap_ready = load_model_snapshot(ready_dir)
    assert snap_ready.state == STATE_READY
    assert snap_ready.summary is not None
    assert snap_ready.camera_table is not None
    assert len(snap_ready.camera_table) == 2
    assert snap_ready.timeline_frame is not None
    assert len(snap_ready.timeline_frame) == 1
    assert snap_ready.overlay_manifest is not None
    assert snap_ready.event_clip_manifest is not None


def test_build_camera_status_table() -> None:
    per_video = pd.DataFrame(
        [
            {
                "video_stem": "bogor-kab-bappenda2_001",
                "camera_id": "bogor-kab-bappenda2",
                "crossings_counted": 4,
                "Standar": 10,
                "TidakStandar": 2,
                "tracks_total": 5,
            }
        ]
    )
    cam_table = build_camera_table(per_video)
    status_df = build_camera_status_table(cam_table, ["test"])
    assert len(status_df) == len(DEFAULT_SPLIT_BY_CAMERA)

    status_map = dict(zip(status_df["camera_id"], status_df["status"]))
    assert status_map["bogor-kab-bappenda2"] == CAMERA_STATUS_COUNTED
    assert status_map["bogor-kab-pdam2"] == CAMERA_STATUS_NO_VIDEO
    assert status_map["bogor-kab-bappenda1"] == "di luar split hitung (train)"
    assert status_map["bogor-kab-bappenda3"] == "di luar split hitung (train)"
    assert status_map["bogor-kab-pemda2"] == "di luar split hitung (val)"


def test_load_dashboard_bundle_empty_partial_error_and_ready(tmp_path: Path) -> None:
    outputs_root = tmp_path / "outputs"
    bytetrack_root = outputs_root / "nb09_bytetrack"
    ablation_root = outputs_root / "ablation"

    empty_bundle = load_dashboard_bundle(bytetrack_root, ablation_root, outputs_root)
    assert empty_bundle.state == STATE_EMPTY
    assert empty_bundle.ablation_table is None
    assert empty_bundle.cosine_eval_table is None
    assert empty_bundle.training_curves == {}

    # Partial: only teacher_v3 ready
    _write_model_artifacts(bytetrack_root / "teacher_v3", "teacher_v3")
    partial_bundle = load_dashboard_bundle(bytetrack_root, ablation_root, outputs_root)
    assert partial_bundle.state == STATE_PARTIAL
    partial_table = build_bytetrack_comparison_table(partial_bundle)
    assert list(partial_table.columns) == list(COMPARISON_TABLE_COLUMNS)
    assert "FPS Inferensi" in COMPARISON_TABLE_COLUMNS
    assert partial_table.loc[0, "Crossing Test (Resmi)"] == "8"
    assert partial_table.loc[0, "FPS Inferensi"] == NOT_AVAILABLE_LABEL
    assert partial_table.loc[1, "Crossing Test (Resmi)"] == NOT_AVAILABLE_LABEL
    assert partial_table.loc[2, "Selisih vs Teacher v3"] == NOT_AVAILABLE_LABEL

    # Ready: all 3 models + optional ablation/cosine/training curves
    _write_model_artifacts(
        bytetrack_root / "student_baseline",
        "student_baseline",
        video_rows=[
            {
                "video_stem": "bogor-kab-bappenda2_001",
                "camera_id": "bogor-kab-bappenda2",
                "split": "test",
                "crossings_counted": 0,
                "Standar": 1200,
                "TidakStandar": 0,
                "tracks_total": 4,
                "frames_processed": 300,
                "fps": 15.0,
                "duration_seconds": 20.0,
            },
            {
                "video_stem": "bogor-kab-bappenda1_001",
                "camera_id": "bogor-kab-bappenda1",
                "split": "train",
                "crossings_counted": 7,
                "Standar": 200,
                "TidakStandar": 0,
                "tracks_total": 6,
                "frames_processed": 300,
                "fps": 15.0,
                "duration_seconds": 20.0,
            },
        ],
    )
    _write_model_artifacts(
        bytetrack_root / "student_distilled",
        "student_distilled",
        mean_inference_fps=42.54,
        video_rows=[
            {
                "video_stem": "bogor-kab-bappenda2_001",
                "camera_id": "bogor-kab-bappenda2",
                "split": "test",
                "crossings_counted": 6,
                "Standar": 50,
                "TidakStandar": 10,
                "tracks_total": 8,
                "frames_processed": 300,
                "fps": 15.0,
                "duration_seconds": 20.0,
            },
            {
                "video_stem": "bogor-kab-pdam2_001",
                "camera_id": "bogor-kab-pdam2",
                "split": "test",
                "crossings_counted": 4,
                "Standar": 30,
                "TidakStandar": 5,
                "tracks_total": 5,
                "frames_processed": 300,
                "fps": 15.0,
                "duration_seconds": 20.0,
            },
        ],
    )
    (bytetrack_root / "comparison_summary.json").write_text(
        json.dumps({"models": {}}), encoding="utf-8"
    )

    holdout_csv = ablation_root / "holdout_with_teacher_v3" / "ablation_table.csv"
    holdout_csv.parent.mkdir(parents=True, exist_ok=True)
    holdout_csv.write_text("model_name,test_mAP50\nTeacher v3,0.45\n", encoding="utf-8")

    cosine_csv = ablation_root / "shared_split_hitl_v2_cosine_full60_20261201" / "evaluation_table.csv"
    cosine_csv.parent.mkdir(parents=True, exist_ok=True)
    cosine_csv.write_text("model_name,test_mAP50\nYOLO baseline,0.36\n", encoding="utf-8")

    base_curve = (
        outputs_root
        / "student_baseline_shared_hitl_v2_yolo11n_cosine_full60_v1"
        / "shared_hitl_v2_supervised_cosine_full60"
        / "results.csv"
    )
    base_curve.parent.mkdir(parents=True, exist_ok=True)
    base_curve.write_text("epoch,metrics/mAP50(B)\n1,0.58\n", encoding="utf-8")

    teacher_curve = outputs_root / "teacher_dino_v3" / "train_progress.jsonl"
    teacher_curve.parent.mkdir(parents=True, exist_ok=True)
    teacher_curve.write_text(
        json.dumps({"epoch": 1, "train_loss": 10.1, "val_mAP50": 0.52}) + "\n",
        encoding="utf-8",
    )

    ready_bundle = load_dashboard_bundle(bytetrack_root, ablation_root, outputs_root)
    assert ready_bundle.state == STATE_READY
    assert ready_bundle.comparison_summary == {"models": {}}
    assert ready_bundle.ablation_table is not None
    assert ready_bundle.cosine_eval_table is not None
    assert set(ready_bundle.training_curves) == {"student_baseline", "teacher_v3"}

    comp_df = build_bytetrack_comparison_table(ready_bundle)
    assert list(comp_df.columns) == list(COMPARISON_TABLE_COLUMNS)
    assert len(comp_df) == len(MODEL_ORDER)
    assert comp_df.loc[0, "Selisih vs Teacher v3"] == "0 (acuan)"
    assert comp_df.loc[1, "Crossing Test (Resmi)"] == "0"
    assert comp_df.loc[1, "Deteksi TidakStandar"] == "0"
    assert comp_df.loc[1, "Deteksi Standar"] == "1.4k"
    assert comp_df.loc[1, "Selisih vs Teacher v3"] == "-8"
    assert comp_df.loc[2, "Selisih vs Teacher v3"] == "+2"
    assert comp_df.loc[0, "FPS Inferensi"] == NOT_AVAILABLE_LABEL
    assert comp_df.loc[2, "FPS Inferensi"] == "42.5"

    cam_df = build_camera_comparison_table(ready_bundle)
    assert len(cam_df) == len(DEFAULT_SPLIT_BY_CAMERA)
    assert set(cam_df["camera_id"]) == set(DEFAULT_SPLIT_BY_CAMERA)
    cam_status = dict(zip(cam_df["camera_id"], cam_df["status"]))
    assert cam_status["bogor-kab-bappenda2"] == CAMERA_STATUS_COUNTED
    assert cam_status["bogor-kab-pdam2"] == CAMERA_STATUS_COUNTED
    assert cam_status["bogor-kab-bappenda1"] == "di luar split hitung (train)"
    assert cam_status["bogor-kab-pemda2"] == "di luar split hitung (val)"
    bap1_row = cam_df.loc[cam_df["camera_id"] == "bogor-kab-bappenda1"].iloc[0]
    assert bap1_row[MODEL_LABELS["student_baseline"]] == 7
    assert pd.isna(bap1_row[MODEL_LABELS["teacher_v3"]])

    # Error: corrupt comparison_summary.json bubbles up to bundle state=error
    (bytetrack_root / "comparison_summary.json").write_text("{corrupt", encoding="utf-8")
    error_bundle = load_dashboard_bundle(bytetrack_root, ablation_root, outputs_root)
    assert error_bundle.state == STATE_ERROR
    assert error_bundle.error_message


def test_local_video_server_http_responses(tmp_path: Path) -> None:
    sample_file = tmp_path / "sample.mp4"
    payload = b"0123456789abcdefghijklmnopqrstuvwxyz"
    sample_file.write_bytes(payload)

    server = LocalVideoServer()
    try:
        video_url = server.register(sample_file)
        parsed = urlparse(video_url)

        # 200 OK full content
        conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
        conn.request("GET", parsed.path)
        resp_200 = conn.getresponse()
        body_200 = resp_200.read()
        assert resp_200.status == 200
        assert body_200 == payload
        conn.close()

        # 206 Partial Content
        conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
        conn.request("GET", parsed.path, headers={"Range": "bytes=4-11"})
        resp_206 = conn.getresponse()
        body_206 = resp_206.read()
        assert resp_206.status == 206
        assert resp_206.getheader("Content-Range") == f"bytes 4-11/{len(payload)}"
        assert body_206 == payload[4:12]
        conn.close()

        # 404 Not Found
        conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
        conn.request("GET", "/video/nonexistent.mp4")
        resp_404 = conn.getresponse()
        resp_404.read()
        assert resp_404.status == 404
        conn.close()

        # 416 Range Not Satisfiable
        conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
        conn.request("GET", parsed.path, headers={"Range": "bytes=999-1000"})
        resp_416 = conn.getresponse()
        resp_416.read()
        assert resp_416.status == 416
        assert resp_416.getheader("Content-Range") == f"bytes */{len(payload)}"
        conn.close()
    finally:
        server._server.shutdown()
        server._server.server_close()


def test_serialize_timeline_events_and_playback_html_sanitization(tmp_path: Path) -> None:
    from app.dashboard import _build_crop_lookup, _serialize_timeline_events, build_realtime_playback_html

    crop_png = tmp_path / "crop_t8.png"
    # Minimal valid PNG signature + bytes
    crop_png.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")

    timeline_df = pd.DataFrame(
        [
            {
                "video_stem": "bogor-kab-bappenda2_001",
                "camera_id": "bogor-kab-bappenda2",
                "track_id": 7,
                "class_name": "TidakStandar<script>",
                "crossing_frame": 50,
                "timestamp_seconds": float("nan"),
                "crossing_direction": "down",
                "score": float("nan"),
            },
            {
                "video_stem": "bogor-kab-bappenda2_001",
                "camera_id": "bogor-kab-bappenda2",
                "track_id": 8,
                "class_name": "TidakStandar",
                "crossing_frame": 25,
                "timestamp_seconds": 1.0,
                "crossing_direction": "up",
                "score": 0.91,
            },
        ]
    )

    crop_lookup = _build_crop_lookup(
        [
            {
                "camera_id": "bogor-kab-bappenda2",
                "video_stem": "bogor-kab-bappenda2_001",
                "track_id": 8,
                "crop_path": str(crop_png),
            }
        ]
    )

    events = _serialize_timeline_events(timeline_df, float("nan"), crop_lookup=crop_lookup)
    assert len(events) == 2
    assert events[0]["track_id"] == 8
    assert events[0]["score"] == 91.0
    assert events[0]["crop_data_uri"].startswith("data:image/png;base64,")
    assert events[1]["track_id"] == 7
    assert events[1]["ts"] == 2.0  # frame 50 / fallback 25.0 fps
    assert events[1]["score"] == 0.0
    assert events[1]["crop_data_uri"] == ""

    html_output = build_realtime_playback_html(
        video_url="http://127.0.0.1:9999/video/abc.mp4",
        model_label="Student Distilled",
        camera_id="bogor-kab-bappenda2",
        video_stem="bogor-kab-bappenda2_001",
        fps=float("nan"),
        duration_seconds=float("nan"),
        events=events,
        inference_fps=62.71,
        ms_per_frame=15.95,
        show_standar=True,
    )
    assert "innerHTML" not in html_output
    assert "document.createElement" in html_output
    assert "textContent" in html_output
    assert "cancelAnimationFrame" in html_output
    assert "video.pause()" in html_output
    assert "showCropPreview" in html_output
    assert "cropPreviewCard" in html_output
    assert "Inferensi: 62.7 FPS (15.9 ms/frame)" in html_output
    assert "Video: 25.0 fps (offline)" in html_output
    assert "Bappenda 2 — Lokasi Uji Model" in html_output
    assert "BBox biru = Standar (aktif)" in html_output
    assert '"fps": 25.0' in html_output
    assert '"duration": 0.0' in html_output
    assert "</script>" not in html_output.split("const DATA = ")[1].split(";")[0]


def test_camera_labels_and_fps_mimicry_tables(tmp_path: Path) -> None:
    assert set(CAMERA_LABELS) == set(DEFAULT_SPLIT_BY_CAMERA)
    assert format_camera_label("bogor-kab-bappenda2") == "Bappenda 2 — Lokasi Uji Model"
    assert format_camera_label("bogor-kab-pdam2") == "PDAM 2 — Lokasi Uji Model"
    assert format_camera_label("unknown-cam") == "unknown-cam"
    assert format_camera_label(None) == NOT_AVAILABLE_LABEL

    outputs_root = tmp_path / "outputs"
    bytetrack_root = outputs_root / "nb09_bytetrack"
    ablation_root = outputs_root / "ablation"
    _write_model_artifacts(bytetrack_root / "teacher_v3", "teacher_v3", mean_inference_fps=3.5)
    _write_model_artifacts(bytetrack_root / "student_baseline", "student_baseline", mean_inference_fps=70.0)
    _write_model_artifacts(bytetrack_root / "student_distilled", "student_distilled", mean_inference_fps=62.5)
    (bytetrack_root / "comparison_summary.json").write_text(
        json.dumps(
            {
                "models": {},
                "student_vs_teacher_mimicry": {
                    "student_baseline": {
                        "count_mae_vs_teacher": 29.0,
                        "temporal_agreement": {
                            "tolerance_seconds": 2.0,
                            "teacher_events": 100,
                            "student_events": 90,
                            "matched_events": 75,
                            "temporal_precision": 0.8333,
                            "temporal_recall": 0.75,
                            "temporal_f1": 0.7895,
                        },
                    },
                    "student_distilled": {
                        "count_mae_vs_teacher": 21.5,
                        "temporal_agreement": {
                            "tolerance_seconds": 2.0,
                            "teacher_events": 100,
                            "student_events": 88,
                            "matched_events": 79,
                            "temporal_precision": 0.8977,
                            "temporal_recall": 0.79,
                            "temporal_f1": 0.8404,
                        },
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    bundle = load_dashboard_bundle(bytetrack_root, ablation_root, outputs_root)
    fps_df = build_fps_comparison_table(bundle)
    assert list(fps_df["model_key"]) == list(MODEL_ORDER)
    assert fps_df.loc[0, "Speedup vs Teacher"] == pytest.approx(1.0)
    assert fps_df.loc[1, "Speedup vs Teacher"] == pytest.approx(20.0)
    assert fps_df.loc[2, "ms/frame"] == pytest.approx(16.0)

    mimicry_df = build_mimicry_comparison_table(bundle)
    assert list(mimicry_df["model_key"]) == ["student_baseline", "student_distilled"]
    assert mimicry_df.loc[0, "Count MAE"] == pytest.approx(29.0)
    assert mimicry_df.loc[1, "Temporal Precision"] == pytest.approx(0.8977)
    assert mimicry_df.loc[1, "Temporal Recall"] == pytest.approx(0.79)
    assert mimicry_df.loc[1, "Temporal F1"] == pytest.approx(0.8404)
