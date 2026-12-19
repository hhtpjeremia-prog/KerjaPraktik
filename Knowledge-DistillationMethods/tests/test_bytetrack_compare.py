"""Unit tests for offline ByteTrack + counting line + comparison pipeline."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.infer.bytetrack_compare import (
    BY_VIDEO_COLUMNS,
    MODEL_SPECS,
    TIMELINE_COLUMNS,
    CountingLine,
    DetectionsBatch,
    _atomic_write_json,
    _atomic_write_text,
    build_comparison_summary,
    compute_counting_line,
    create_bytetrack_tracker,
    detect_center_line_crossing,
    map_boxes_to_full_frame,
    process_video_with_bytetrack,
    resolve_track_class,
    run_bytetrack_comparison,
    write_model_artifacts,
)


def test_compute_counting_line_clipping_and_fallback() -> None:
    # Polygon spanning x=[100..500], y=[100..400] on 640x480 full frame
    roi_entry = {"polygon": [[100, 100], [500, 100], [450, 400], [150, 400]]}
    line = compute_counting_line(roi_entry, 640, 480, y_ratio=0.72)
    assert line.y == pytest.approx(480 * 0.72)
    assert line.hysteresis == pytest.approx(max(3.0, 480 * 0.015))
    # At y=345.6, left edge interpolates (100,100)->(150,400) -> ~140.93, right edge (500,100)->(450,400) -> ~459.07
    assert 100.0 < line.x1 < line.x2 < 500.0

    # Fallback when roi_entry is None or polygon misses y_ratio
    fallback = compute_counting_line(None, 640, 480, y_ratio=0.72)
    assert fallback.x1 == pytest.approx(0.0)
    assert fallback.x2 == pytest.approx(640.0)
    assert fallback.hysteresis == pytest.approx(max(3.0, 480 * 0.015))

    empty_intersect = compute_counting_line(
        {"polygon": [[10, 10], [100, 10], [100, 50], [10, 50]]},
        640,
        480,
        y_ratio=0.72,
    )
    assert (empty_intersect.x1, empty_intersect.x2) == (0.0, 640.0)


def test_detect_center_line_crossing_hysteresis_and_single_count() -> None:
    line = CountingLine(y=100.0, x1=20.0, x2=200.0, y_ratio=0.5, hysteresis=5.0)

    # Jitter only inside hysteresis band [95, 105] -> no crossing
    jitter_obs = [
        {"frame_idx": 0, "box_xyxy": (90, 86, 110, 106), "score": 0.8},   # cy=96
        {"frame_idx": 2, "box_xyxy": (90, 94, 110, 114), "score": 0.8},   # cy=104
        {"frame_idx": 4, "box_xyxy": (90, 88, 110, 108), "score": 0.8},   # cy=98
    ]
    assert detect_center_line_crossing(jitter_obs, line) is None

    # Outside x bounds -> no crossing
    outside_x_obs = [
        {"frame_idx": 0, "box_xyxy": (0, 70, 10, 90), "score": 0.8},     # cx=5, cy=80
        {"frame_idx": 2, "box_xyxy": (0, 110, 10, 130), "score": 0.8},   # cx=5, cy=120
    ]
    assert detect_center_line_crossing(outside_x_obs, line) is None

    # Crosses down at frame 4, then later crosses back up -> single crossing returned
    multi_obs = [
        {"frame_idx": 0, "box_xyxy": (80, 70, 120, 90), "score": 0.7},    # cy=80 (-1)
        {"frame_idx": 2, "box_xyxy": (80, 92, 120, 112), "score": 0.75},  # cy=102 (deadband)
        {"frame_idx": 4, "box_xyxy": (80, 106, 120, 126), "score": 0.9},  # cy=116 (+1 -> down)
        {"frame_idx": 6, "box_xyxy": (80, 70, 120, 90), "score": 0.85},   # cy=80 (-1)
    ]
    crossing = detect_center_line_crossing(multi_obs, line)
    assert crossing is not None
    assert crossing["crossing_frame"] == 4
    assert crossing["crossing_direction"] == "down"
    assert crossing["score"] == pytest.approx(0.9)

    # Upward crossing
    up_obs = [
        {"frame_idx": 0, "box_xyxy": (80, 110, 120, 130), "score": 0.6},
        {"frame_idx": 2, "box_xyxy": (80, 70, 120, 90), "score": 0.8},
    ]
    up_crossing = detect_center_line_crossing(up_obs, line)
    assert up_crossing is not None
    assert up_crossing["crossing_direction"] == "up"


def test_bytetrack_wrapper_and_majority_resolution() -> None:
    tracker = create_bytetrack_tracker()
    img = np.zeros((240, 320, 3), dtype=np.uint8)

    # Empty batch does not raise
    empty_out = tracker.update(DetectionsBatch.empty(), img)
    assert len(empty_out) == 0

    # Moving object across 5 frames (overlapping consecutive detections)
    track_ids = set()
    for step in range(5):
        y1 = 80 + step * 8
        batch = DetectionsBatch([[100, y1, 140, y1 + 30]], [0.85], [1])
        out = tracker.update(batch, img)
        if out.ndim == 2 and len(out) > 0:
            track_ids.add(int(out[0, 4]))
    assert len(track_ids) == 1

    # Majority class + tie-break by mean score + min_track_hits
    assert resolve_track_class([{"class_id": 1, "score": 0.9}] * 2, min_track_hits=3) is None
    resolved = resolve_track_class(
        [
            {"class_id": 0, "score": 0.9},
            {"class_id": 0, "score": 0.8},
            {"class_id": 1, "score": 0.6},
            {"class_id": 1, "score": 0.7},
        ],
        min_track_hits=3,
    )
    assert resolved is not None
    assert resolved[0] == "Standar"


def test_video_pipeline_and_artifact_schemas(tmp_path: Path) -> None:
    # Create a tiny synthetic 16-frame video for a test camera
    video_path = tmp_path / "atcs_bogor-kab-bappenda2_20261002_190817.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for _ in range(16):
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()

    # Synthetic detector: moves one TidakStandar box smoothly across y=0.72*240=172.8
    frame_counter = {"i": 0}

    def fake_detector(_crop_pil, _canvas_bgr) -> DetectionsBatch:
        i = frame_counter["i"]
        frame_counter["i"] += 1
        cy = 140 + i * 10  # 140, 150, 160, 170, 180, 190, 200, 210
        return DetectionsBatch([[140, cy - 20, 180, cy + 20]], [0.88], [1])

    out_root = tmp_path / "outputs" / "nb09_bytetrack"
    teacher_dir = out_root / "teacher_v3"
    res = process_video_with_bytetrack(
        video_path,
        fake_detector,
        None,
        split_name="test",
        model_key="teacher_v3",
        output_model_dir=teacher_dir,
        project_root=tmp_path,
        stride=2,
        max_seconds=5.0,
    )
    summary = write_model_artifacts(
        teacher_dir,
        MODEL_SPECS["teacher_v3"],
        [res],
        thresholds={"Standar": 0.25, "TidakStandar": 0.25},
    )

    assert summary["model_key"] == "teacher_v3"
    assert summary["counted_splits"] == ["test"]
    assert summary["line_crossings_counted"] == 1
    assert summary["line_crossings_all_videos"] == 1
    assert summary["videos_counted"] == 1
    assert summary["frames_processed"] == 8

    # Check CSV columns
    with (teacher_dir / "counting_by_video.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == BY_VIDEO_COLUMNS
        rows = list(reader)
        assert len(rows) == 1 and rows[0]["crossings_counted"] == "1"
        assert float(rows[0]["inference_fps"]) > 0.0
        assert float(rows[0]["ms_per_frame"]) >= 0.0

    assert summary["mean_inference_fps"] > 0.0

    with (teacher_dir / "counting_timeline.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == TIMELINE_COLUMNS
        trows = list(reader)
        assert len(trows) == 1 and trows[0]["class_name"] == "TidakStandar"

    overlay_manifest = json.loads((teacher_dir / "overlay_manifest.json").read_text(encoding="utf-8"))
    assert len(overlay_manifest) == 1
    overlay_path = tmp_path / overlay_manifest[0]["overlay_path"]
    assert overlay_path.is_file()
    assert overlay_manifest[0]["overlay_path_with_standar"].endswith("_overlay_with_standar.mp4")
    overlay_with_standar_path = tmp_path / overlay_manifest[0]["overlay_path_with_standar"]
    assert overlay_with_standar_path.is_file()

    # Valid TidakStandar box on frame 0 ([140, 120, 180, 160]) appears in both overlays
    for path in (overlay_path, overlay_with_standar_path):
        cap = cv2.VideoCapture(str(path))
        ok, frame = cap.read()
        cap.release()
        assert ok
        assert int(frame[120:155, 140:180].max()) > 0

    event_manifest = json.loads((teacher_dir / "event_clip_manifest.json").read_text(encoding="utf-8"))
    assert len(event_manifest) == 1
    assert (tmp_path / event_manifest[0]["crop_path"]).is_file()

    # Add a distilled student artifact and check comparison_summary.json
    distilled_dir = out_root / "student_distilled"
    write_model_artifacts(
        distilled_dir,
        MODEL_SPECS["student_distilled"],
        [res],
        thresholds={"Standar": 0.25, "TidakStandar": 0.25},
    )
    comp = build_comparison_summary(out_root)
    assert "teacher_v3" in comp["models"]
    assert "student_distilled" in comp["models"]
    assert comp["models"]["teacher_v3"]["inference_fps"] > 0.0
    assert comp["models"]["teacher_v3"]["ms_per_frame"] >= 0.0
    assert comp["student_vs_teacher_mimicry"]["student_distilled"]["count_mae_vs_teacher"] == 0.0
    assert comp["student_vs_teacher_mimicry"]["student_distilled"]["temporal_agreement"]["temporal_f1"] == 1.0


def _make_dummy_video(path: Path, frames: int = 16, size: tuple[int, int] = (320, 240)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    for _ in range(frames):
        writer.write(np.zeros((h, w, 3), dtype=np.uint8))
    writer.release()


def test_standar_and_low_mean_score_tracks_excluded_from_crossings_and_overlay(tmp_path: Path) -> None:
    video_path = tmp_path / "atcs_bogor-kab-bappenda2_20261002_190817.mp4"
    _make_dummy_video(video_path)

    frame_counter = {"i": 0}

    def fake_detector(_crop_pil, _canvas_bgr) -> DetectionsBatch:
        i = frame_counter["i"]
        frame_counter["i"] += 1
        cy = 140 + i * 10
        # Track 1: Standar (cls=0) with high score; Track 2: TidakStandar (cls=1) starts at 0.30 then 0.08 -> mean < 0.25
        low_score = 0.30 if i == 0 else 0.08
        return DetectionsBatch(
            [[40, cy - 20, 80, cy + 20], [140, cy - 20, 180, cy + 20]],
            [0.90, low_score],
            [0, 1],
        )

    out_dir = tmp_path / "out" / "teacher_v3"
    res = process_video_with_bytetrack(
        video_path,
        fake_detector,
        None,
        split_name="test",
        model_key="teacher_v3",
        output_model_dir=out_dir,
        project_root=tmp_path,
        stride=2,
        max_seconds=5.0,
        write_overlay=True,
    )

    assert res["video_row"]["tracks_total"] == 2
    assert res["video_row"]["crossings_counted"] == 0
    assert res["timeline_events"] == []
    assert res["event_clip_entries"] == []

    # Verify low-mean-score TidakStandar (x=[140..180]) and Standar (x=[40..80]) were NOT drawn on default overlay
    overlay_path = tmp_path / res["overlay_entry"]["overlay_path"]
    cap = cv2.VideoCapture(str(overlay_path))
    ok, frame = cap.read()
    cap.release()
    assert ok
    # Only the cyan counting line (y~173) or top HUD should be non-black; both box regions must stay black
    assert int(frame[120:155, 140:180].max()) == 0
    assert int(frame[120:155, 40:80].max()) == 0

    # Verify Standar (x=[40..80]) IS drawn on with_standar overlay, while low-mean-score TidakStandar stays hidden
    with_standar_path = tmp_path / res["overlay_entry"]["overlay_path_with_standar"]
    cap_ws = cv2.VideoCapture(str(with_standar_path))
    ok_ws, frame_ws = cap_ws.read()
    cap_ws.release()
    assert ok_ws
    assert int(frame_ws[120:155, 40:80].max()) > 0
    assert int(frame_ws[120:155, 140:180].max()) == 0


def test_stride_lt_one_raises_value_error(tmp_path: Path) -> None:
    video_path = tmp_path / "dummy.mp4"
    with pytest.raises(ValueError, match="stride must be >= 1"):
        process_video_with_bytetrack(
            video_path,
            lambda *_args: DetectionsBatch.empty(),
            None,
            split_name="test",
            model_key="teacher_v3",
            output_model_dir=tmp_path / "out",
            stride=0,
        )

    with pytest.raises(ValueError, match="stride must be >= 1"):
        run_bytetrack_comparison(
            models=["teacher_v3"],
            stride=0,
            project_root=tmp_path,
            output_root=tmp_path / "out",
        )


def test_atomic_writes_and_skip_completed_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "data.json"
    _atomic_write_json(target, {"v": 1})
    assert json.loads(target.read_text(encoding="utf-8")) == {"v": 1}
    assert not target.with_name(f".{target.name}.tmp").exists()

    # Simulate failure during replace -> original preserved, no .tmp leftover
    def boom(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        _atomic_write_text(target, "corrupted")
    monkeypatch.undo()

    assert json.loads(target.read_text(encoding="utf-8")) == {"v": 1}
    assert not target.with_name(f".{target.name}.tmp").exists()

    # Skip behavior in run_bytetrack_comparison when counting_summary.json exists
    _atomic_write_json(tmp_path / "data" / "config" / "roi_config.json", {})
    videos_dir = tmp_path / "data" / "raw" / "videos"
    _make_dummy_video(videos_dir / "atcs_bogor-kab-bappenda2_20261002_190817.mp4", frames=4)

    out_root = tmp_path / "outputs" / "nb09_bytetrack"
    completed_dir = out_root / "teacher_v3"
    completed_summary = {
        "model_key": "teacher_v3",
        "model_label": MODEL_SPECS["teacher_v3"].label,
        "line_crossings_counted": 3,
        "line_crossings_all_videos": 3,
        "tracks_total": 4,
        "raw_detections": 20,
        "frames_processed": 2,
        "class_counts": {"Standar": 1, "TidakStandar": 3},
        "counting_totals": {"by_camera": {"bogor-kab-bappenda2": 3}},
    }
    _atomic_write_json(completed_dir / "counting_summary.json", completed_summary)

    monkeypatch.setattr(
        "src.infer.bytetrack_compare.load_detector",
        lambda *_args, **_kwargs: pytest.fail("load_detector should not be called for completed model"),
    )
    comp = run_bytetrack_comparison(
        models=["teacher_v3"],
        project_root=tmp_path,
        output_root=out_root,
        force=False,
    )
    assert comp["models"]["teacher_v3"]["line_crossings_counted_test"] == 3
    assert (out_root / "comparison_summary.json").is_file()
    assert not (out_root / ".comparison_summary.json.tmp").exists()


def test_map_boxes_to_full_frame_and_full_frame_overlay(tmp_path: Path) -> None:
    mapped = map_boxes_to_full_frame(
        np.array([[10.0, 20.0, 60.0, 80.0], [-200.0, 500.0, 1000.0, 900.0]], dtype=np.float32),
        offset_x=100,
        offset_y=50,
        scale=0.5,
        full_w=800,
        full_h=600,
    )
    np.testing.assert_allclose(mapped[0], [120.0, 90.0, 220.0, 210.0], atol=1e-4)
    np.testing.assert_allclose(mapped[1], [0.0, 600.0, 800.0, 600.0], atol=1e-4)

    # Full-frame 1280x960 video with ROI [200..1000, 100..900] -> 800x800 cropped & scaled by 0.8 to 640x640
    video_path = tmp_path / "atcs_bogor-kab-bappenda2_20261002_190817.mp4"
    _make_dummy_video(video_path, frames=16, size=(1280, 960))
    roi_entry = {"polygon": [[200, 100], [1000, 100], [1000, 900], [200, 900]]}

    # Counting line is at full-frame y = 0.72 * 960 = 691.2 -> crop y = (691.2 - 100) * 0.8 = 472.96
    frame_counter = {"i": 0}

    def fake_detector(crop_pil, _canvas_bgr) -> DetectionsBatch:
        assert crop_pil.size == (640, 640)
        i = frame_counter["i"]
        frame_counter["i"] += 1
        cy_crop = 430.0 + i * 16.0  # crosses 472.96 smoothly
        return DetectionsBatch([[280.0, cy_crop - 24.0, 360.0, cy_crop + 24.0]], [0.9], [1])

    out_dir = tmp_path / "outputs" / "nb09_bytetrack" / "teacher_v3"
    res = process_video_with_bytetrack(
        video_path,
        fake_detector,
        roi_entry,
        split_name="test",
        model_key="teacher_v3",
        output_model_dir=out_dir,
        project_root=tmp_path,
        stride=2,
        max_seconds=None,
    )

    assert len(res["timeline_events"]) == 1
    ev = res["timeline_events"][0]
    assert ev["line_y"] == pytest.approx(691.2, abs=0.2)
    # Crop x=[280..360] at offset_x=200, scale=0.8 -> full x=[550..650]
    assert ev["frame_x1"] == pytest.approx(550.0, abs=1.0)
    assert ev["frame_x2"] == pytest.approx(650.0, abs=1.0)
    assert ev["frame_y1"] > 600.0

    # Overlay video must have full original dimensions (1280x960), not 640x640
    overlay_path = tmp_path / res["overlay_entry"]["overlay_path"]
    cap = cv2.VideoCapture(str(overlay_path))
    ok, frame = cap.read()
    cap.release()
    assert ok
    assert frame.shape[:2] == (960, 1280)

    # Per-video atomic cache exists with no .tmp leftover
    cache_path = out_dir / "cache" / "bogor-kab-bappenda2.json"
    assert cache_path.is_file()
    assert not cache_path.with_name(f".{cache_path.name}.tmp").exists()


def test_per_video_resume_cache_and_max_seconds_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _atomic_write_json(tmp_path / "data" / "config" / "roi_config.json", {})
    videos_dir = tmp_path / "data" / "raw" / "videos"
    _make_dummy_video(videos_dir / "atcs_bogor-kab-bappenda2_20261002_190817.mp4", frames=8)
    _make_dummy_video(videos_dir / "atcs_bogor-kab-pdam2_20261002_190817.mp4", frames=8)

    calls: list[int] = []

    def fake_load_detector(*_args, **_kwargs):
        def _det(_crop_pil, _canvas_bgr) -> DetectionsBatch:
            calls.append(1)
            return DetectionsBatch.empty()

        return _det

    monkeypatch.setattr("src.infer.bytetrack_compare.load_detector", fake_load_detector)

    out_root = tmp_path / "outputs" / "nb09_bytetrack"
    # max_seconds=0 -> full video (8 frames at stride=2 -> 4 frames per video = 8 calls)
    comp = run_bytetrack_comparison(
        models=["teacher_v3"],
        max_seconds=0,
        stride=2,
        project_root=tmp_path,
        output_root=out_root,
    )
    assert comp["models"]["teacher_v3"]["frames_processed"] == 8
    assert len(calls) == 8

    # Simulate interruption after bogor-kab-bappenda2 finished: remove summary and pdam2 outputs
    model_dir = out_root / "teacher_v3"
    (model_dir / "counting_summary.json").unlink()
    (model_dir / "overlays" / "bogor-kab-pdam2_overlay.mp4").unlink()
    (model_dir / "overlays" / "bogor-kab-pdam2_overlay_with_standar.mp4").unlink()
    (model_dir / "cache" / "bogor-kab-pdam2.json").unlink()

    calls.clear()
    comp_resumed = run_bytetrack_comparison(
        models=["teacher_v3"],
        max_seconds=None,
        stride=2,
        project_root=tmp_path,
        output_root=out_root,
        force=False,
    )
    # Only pdam2 (4 frames) should have run; bappenda2 was reused from cache
    assert len(calls) == 4
    assert comp_resumed["models"]["teacher_v3"]["frames_processed"] == 8

    # Missing _overlay_with_standar.mp4 alone also triggers re-run for that camera when force=False
    (model_dir / "counting_summary.json").unlink()
    (model_dir / "overlays" / "bogor-kab-bappenda2_overlay_with_standar.mp4").unlink()
    calls.clear()
    run_bytetrack_comparison(
        models=["teacher_v3"],
        max_seconds=None,
        stride=2,
        project_root=tmp_path,
        output_root=out_root,
        force=False,
    )
    assert len(calls) == 4

    # 0-byte _overlay_with_standar.mp4 also triggers re-run for that camera when force=False
    (model_dir / "counting_summary.json").unlink()
    (model_dir / "overlays" / "bogor-kab-bappenda2_overlay_with_standar.mp4").write_bytes(b"")
    calls.clear()
    run_bytetrack_comparison(
        models=["teacher_v3"],
        max_seconds=None,
        stride=2,
        project_root=tmp_path,
        output_root=out_root,
        force=False,
    )
    assert len(calls) == 4

    # Cached JSON lacking overlay_path_with_standar also triggers re-run for that camera
    (model_dir / "counting_summary.json").unlink()
    cache_file = model_dir / "cache" / "bogor-kab-bappenda2.json"
    cached_payload = json.loads(cache_file.read_text(encoding="utf-8"))
    cached_payload["overlay_entry"].pop("overlay_path_with_standar", None)
    _atomic_write_json(cache_file, cached_payload)
    calls.clear()
    run_bytetrack_comparison(
        models=["teacher_v3"],
        max_seconds=None,
        stride=2,
        project_root=tmp_path,
        output_root=out_root,
        force=False,
    )
    assert len(calls) == 4

    # force=True re-runs both videos
    calls.clear()
    run_bytetrack_comparison(
        models=["teacher_v3"],
        max_seconds=None,
        stride=2,
        project_root=tmp_path,
        output_root=out_root,
        force=True,
    )
    assert len(calls) == 8


def test_pass2_releases_writers_when_write_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video_path = tmp_path / "atcs_bogor-kab-bappenda2_20261002_190817.mp4"
    _make_dummy_video(video_path, frames=4)

    created_writers = []

    class FakeWriter:
        def __init__(self, fail_on_write: bool) -> None:
            self.fail_on_write = fail_on_write
            self.release_calls = 0

        def write(self, _frame) -> None:
            if self.fail_on_write:
                raise RuntimeError("simulated writer.write failure")

        def release(self) -> None:
            self.release_calls += 1

    def fake_video_writer(*_args, **_kwargs):
        writer = FakeWriter(fail_on_write=len(created_writers) == 0)
        created_writers.append(writer)
        return writer

    monkeypatch.setattr("src.infer.bytetrack_compare.cv2.VideoWriter", fake_video_writer)

    with pytest.raises(RuntimeError, match="simulated writer.write failure"):
        process_video_with_bytetrack(
            video_path,
            lambda *_args: DetectionsBatch.empty(),
            None,
            split_name="test",
            model_key="teacher_v3",
            output_model_dir=tmp_path / "out" / "teacher_v3",
            project_root=tmp_path,
            stride=2,
            write_overlay=True,
        )

    assert len(created_writers) == 2
    assert created_writers[0].release_calls == 1
    assert created_writers[1].release_calls == 1
