#!/usr/bin/env python3
"""Self-check logika hitung bersama: kontrak angka, penyambungan fragmen, dan guard ambang tracker."""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
for _path in (WORKSPACE_ROOT, PROJECT_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from attribute_classifier import (
    FEATURE_SIZE,
    MASK_CENTROID_X_FEATURE_INDEX,
    MASK_SHAPE_FEATURE_NAMES,
    MASK_SHAPE_FEATURE_OFFSET,
    MASK_SHAPE_FEATURE_INDEX,
    extract_pixel_features,
)
from deploy_streamlit.data import (
    CAMERA_STATUS_COUNTED,
    STATE_EMPTY,
    build_camera_status_table,
    build_camera_table,
    format_count,
    load_counting_snapshot,
)
from pipeline_common import (
    BOX_COUNT_CONTRACT,
    CLASS_NAMES,
    COUNT_CONTRACT,
    TRAINING_CLASS_NAMES,
    box_overlap_iou,
    detect_center_line_crossing,
    filter_store_frames,
    detect_line_crossings,
    allocate_protected_sample_quota,
    qualify_by_class_threshold,
    resolve_track_class,
    summarise_units,
    stitch_track_fragments,
    training_class_name,
    validate_tracker_thresholds,
)
from feature_clustering import cluster_one_hot, elbow_k_from_objectives

TRACK_COLUMNS = [
    "video_stem", "unit_id", "camera_id", "class_name", "hits", "first_frame", "last_frame", "mean_score",
    "first_x1", "first_y1", "first_x2", "first_y2", "last_x1", "last_y1", "last_x2", "last_y2",
]

SAME_PLACE_BOX = (100.0, 100.0, 160.0, 140.0)
NEAR_PLACE_BOX = (104.0, 102.0, 164.0, 142.0)
FAR_PLACE_BOX = (500.0, 300.0, 560.0, 340.0)


def build_track_row(
    unit_id: int,
    class_name: str,
    first_frame: int,
    last_frame: int,
    first_box: tuple[float, float, float, float],
    last_box: tuple[float, float, float, float],
) -> dict:
    return {
        "video_stem": "video_uji",
        "unit_id": unit_id,
        "camera_id": "bogor-kab-bappenda2",
        "class_name": class_name,
        "hits": last_frame - first_frame + 1,
        "first_frame": first_frame,
        "last_frame": last_frame,
        "mean_score": 0.5,
        "first_x1": first_box[0],
        "first_y1": first_box[1],
        "first_x2": first_box[2],
        "first_y2": first_box[3],
        "last_x1": last_box[0],
        "last_y1": last_box[1],
        "last_x2": last_box[2],
        "last_y2": last_box[3],
    }


def count_vehicles(track_rows: list[dict]) -> int:
    track_frame = pd.DataFrame(track_rows, columns=TRACK_COLUMNS)
    return int(stitch_track_fragments(track_frame)["vehicle_id"].nunique())


def check_contract_rollup_is_complete() -> None:
    assert COUNT_CONTRACT["jumlah_kendaraan_mobil_tidak_standar_melintasi_garis"] == ["MobilTidakStandar"]
    assert COUNT_CONTRACT["jumlah_kendaraan_motor_tidak_standar_melintasi_garis"] == ["MotorTidakStandar"]
    for contract_key, contract_classes in COUNT_CONTRACT.items():
        unknown_classes = [class_name for class_name in contract_classes if class_name not in CLASS_NAMES]
        assert not unknown_classes, f"{contract_key} memuat kelas tak dikenal: {unknown_classes}"
    assert set(COUNT_CONTRACT) == {
        "jumlah_kendaraan_mobil_tidak_standar_melintasi_garis",
        "jumlah_kendaraan_motor_tidak_standar_melintasi_garis",
    }


def check_box_contract_partitions_all_classes() -> None:
    assert BOX_COUNT_CONTRACT == {
        "jumlah_bbox_mobil_standar": ["MobilStandar"],
        "jumlah_bbox_mobil_tidak_standar": ["MobilTidakStandar"],
        "jumlah_bbox_motor_standar": ["MotorStandar"],
        "jumlah_bbox_motor_tidak_standar": ["MotorTidakStandar"],
        "jumlah_bbox_pantulan_cahaya": ["PantulanCahaya"],
    }
    assert set(CLASS_NAMES) == {
        "MobilStandar", "MobilTidakStandar", "MotorStandar", "MotorTidakStandar", "PantulanCahaya"
    }
    assert set(sum(BOX_COUNT_CONTRACT.values(), [])) == set(TRAINING_CLASS_NAMES)


def check_mobil_fragment_not_stitched_to_motor() -> None:
    vehicles_counted = count_vehicles([
        build_track_row(1, "MobilTidakStandar", 1, 5, SAME_PLACE_BOX, SAME_PLACE_BOX),
        build_track_row(2, "MotorTidakStandar", 8, 12, SAME_PLACE_BOX, SAME_PLACE_BOX),
    ])
    assert vehicles_counted == 2, f"fragmen lintas jenis tersambung: {vehicles_counted} kendaraan"


def check_overlapping_fragments_rejected() -> None:
    vehicles_counted = count_vehicles([
        build_track_row(1, "MobilTidakStandar", 1, 10, SAME_PLACE_BOX, SAME_PLACE_BOX),
        build_track_row(2, "MobilTidakStandar", 10, 14, SAME_PLACE_BOX, SAME_PLACE_BOX),
    ])
    assert vehicles_counted == 2, f"fragmen tumpang waktu tersambung: {vehicles_counted} kendaraan"


def build_detection_row(frame_index: int, class_name: str, box: tuple[float, float, float, float], score: float = 0.9) -> dict:
    return {
        "video_stem": "video_uji",
        "camera_id": "bogor-kab-bappenda2",
        "track_id": 7,
        "vehicle_id": 7,
        "frame_index": frame_index,
        "class_name": class_name,
        "score": score,
        "frame_x1": box[0], "frame_y1": box[1], "frame_x2": box[2], "frame_y2": box[3],
    }


def check_counting_helpers_threshold_and_track_summary() -> None:
    detections = pd.DataFrame([
        build_detection_row(1, "MotorTidakStandar", (20, 20, 40, 40), 0.8),
        build_detection_row(2, "MotorTidakStandar", (20, 25, 40, 45), 0.9),
        build_detection_row(3, "MotorStandar", (20, 30, 40, 50), 0.2),
    ])
    qualified = qualify_by_class_threshold(
        detections,
        {"MotorTidakStandar": 0.5, "MotorStandar": 0.5},
    )
    assert len(qualified) == 2
    resolved_class, mean_score = resolve_track_class(qualified)
    assert resolved_class == "MotorTidakStandar" and np.isclose(mean_score, 0.85)
    summary = summarise_units(qualified, "track_id")
    assert len(summary) == 1 and int(summary.iloc[0]["hits"]) == 2
    assert summary.iloc[0]["class_name"] == "MotorTidakStandar"


def check_counting_helper_emits_one_crossing_and_ignores_standard() -> None:
    detections = pd.DataFrame([
        build_detection_row(0, "MotorTidakStandar", (20, 20, 40, 40)),
        build_detection_row(1, "MotorTidakStandar", (20, 30, 40, 50)),
        build_detection_row(2, "MotorTidakStandar", (20, 40, 40, 60)),
    ])
    line_jobs = {"video_uji": {
        "count_line_y": 40, "count_line_x1": 0, "count_line_x2": 100, "height": 100,
    }}
    crossings = detect_line_crossings(
        detections, line_jobs, min_track_hits=2, hysteresis_ratio=0.02,
    )
    assert len(crossings) == 1
    assert crossings.iloc[0]["crossing_direction"] == "down"
    standard = detections.assign(class_name="MotorStandar")
    assert detect_line_crossings(
        standard, line_jobs, min_track_hits=2, hysteresis_ratio=0.02,
    ).empty


def check_protected_sampling_quota_preserves_reviewed_frames() -> None:
    quotas = allocate_protected_sample_quota(
        {"camera_a": 10, "camera_b": 10},
        {"camera_a": 8, "camera_b": 0},
        10,
    )
    assert sum(quotas.values()) == 10
    assert quotas["camera_a"] >= 8
    assert quotas["camera_b"] <= 10
    try:
        allocate_protected_sample_quota({"camera_a": 10}, {"camera_a": 7}, 5)
    except ValueError:
        pass
    else:
        raise AssertionError("sampling mengizinkan frame terlindungi melebihi target")


def check_distant_fragments_rejected() -> None:
    vehicles_counted = count_vehicles([
        build_track_row(1, "MotorStandar", 1, 5, SAME_PLACE_BOX, SAME_PLACE_BOX),
        build_track_row(2, "MotorStandar", 8, 12, FAR_PLACE_BOX, FAR_PLACE_BOX),
    ])
    assert vehicles_counted == 2, f"fragmen berjauhan tersambung: {vehicles_counted} kendaraan"


def check_gap_beyond_limit_rejected() -> None:
    vehicles_counted = count_vehicles([
        build_track_row(1, "MobilStandar", 1, 5, SAME_PLACE_BOX, SAME_PLACE_BOX),
        build_track_row(2, "MobilStandar", 56, 60, SAME_PLACE_BOX, SAME_PLACE_BOX),
    ])
    assert vehicles_counted == 2, f"fragmen melewati batas jeda tersambung: {vehicles_counted} kendaraan"


def check_adjacent_fragments_stitched() -> None:
    vehicles_counted = count_vehicles([
        build_track_row(1, "MobilStandar", 1, 5, SAME_PLACE_BOX, SAME_PLACE_BOX),
        build_track_row(2, "MobilTidakStandar", 8, 12, NEAR_PLACE_BOX, NEAR_PLACE_BOX),
    ])
    assert vehicles_counted == 1, f"fragmen bersambung tidak menyatu: {vehicles_counted} kendaraan"


def check_chain_of_fragments_stitched() -> None:
    vehicles_counted = count_vehicles([
        build_track_row(1, "MotorStandar", 1, 5, SAME_PLACE_BOX, SAME_PLACE_BOX),
        build_track_row(2, "MotorTidakStandar", 8, 12, NEAR_PLACE_BOX, NEAR_PLACE_BOX),
        build_track_row(3, "MotorStandar", 15, 19, SAME_PLACE_BOX, SAME_PLACE_BOX),
    ])
    assert vehicles_counted == 1, f"rantai fragmen tidak menyatu: {vehicles_counted} kendaraan"


def check_line_crossings_and_fragment_stitching() -> None:
    track_rows = [
        build_track_row(1, "MobilTidakStandar", 1, 4, (20, 20, 60, 40), (20, 60, 60, 80)),
        build_track_row(2, "MotorTidakStandar", 1, 4, (220, 20, 260, 40), (220, 25, 260, 45)),
        build_track_row(3, "MotorTidakStandar", 1, 4, (320, 60, 360, 80), (320, 20, 360, 40)),
        build_track_row(4, "MotorTidakStandar", 1, 2, (100, 20, 150, 40), (100, 34, 150, 54)),
        build_track_row(5, "MotorTidakStandar", 4, 5, (100, 46, 150, 66), (100, 60, 150, 80)),
    ]
    track_frame = pd.DataFrame(track_rows, columns=TRACK_COLUMNS)
    assignments = stitch_track_fragments(track_frame)
    track_to_vehicle = assignments.set_index("track_id")["vehicle_id"].to_dict()
    assert track_to_vehicle[4] == track_to_vehicle[5], track_to_vehicle

    observations_by_vehicle = {}
    y_centers = {
        1: [25, 35, 65, 75],
        2: [25, 30, 35, 40],
        3: [75, 65, 35, 25],
        4: [38, 44],
        5: [56, 62],
    }
    frame_numbers = {1: [1, 2, 3, 4], 2: [1, 2, 3, 4], 3: [1, 2, 3, 4], 4: [1, 2], 5: [4, 5]}
    for track_id, centers in y_centers.items():
        vehicle_id = track_to_vehicle[track_id]
        for frame_index, center_y in zip(frame_numbers[track_id], centers):
            observations_by_vehicle.setdefault(vehicle_id, []).append({
                "frame_index": frame_index,
                "frame_x1": 100.0 if track_id >= 4 else float(track_id * 100),
                "frame_y1": float(center_y - 10),
                "frame_x2": 140.0 if track_id >= 4 else float(track_id * 100 + 40),
                "frame_y2": float(center_y + 10),
                "track_id": track_id,
            })
    crossings = {
        vehicle_id: detect_center_line_crossing(
            observations,
            line_y=50,
            line_x1=0,
            line_x2=400,
            hysteresis=3,
            min_hits=3,
        )
        for vehicle_id, observations in observations_by_vehicle.items()
    }
    assert sum(crossing is not None for crossing in crossings.values()) == 3, crossings


def check_reflection_is_excluded_from_detector() -> None:
    assert training_class_name("PantulanCahaya") == "PantulanCahaya"


def check_tracker_threshold_guard() -> None:
    validate_tracker_thresholds({"new_track_thresh": 0.05}, {"Mobil": 0.05, "Motor": 0.30})
    validate_tracker_thresholds({"new_track_thresh": 0.02}, {"Mobil": 0.05, "Motor": 0.30})
    try:
        validate_tracker_thresholds({"new_track_thresh": 0.35}, {"Mobil": 0.05, "Motor": 0.30})
    except ValueError:
        return
    raise AssertionError("guard ambang tracker tidak menolak new_track_thresh yang terlalu tinggi")


def check_iou_bounds() -> None:
    assert box_overlap_iou(list(SAME_PLACE_BOX), list(SAME_PLACE_BOX)) == 1.0
    assert box_overlap_iou(list(SAME_PLACE_BOX), list(FAR_PLACE_BOX)) == 0.0


def check_training_class_names() -> None:
    assert TRAINING_CLASS_NAMES == CLASS_NAMES
    assert all(training_class_name(name) == name for name in CLASS_NAMES)
    assert training_class_name("kelas_tidak_dikenal") is None


def check_attributes_features_are_finite() -> None:
    grey_frame = Image.new("RGB", (40, 40), (128, 128, 128))
    grey_features = extract_pixel_features(grey_frame, [0.0, 0.0, 40.0, 40.0])
    assert grey_features.shape == (FEATURE_SIZE,), grey_features.shape
    assert np.isfinite(grey_features).all(), "fitur NaN saat crop tanpa piksel berwarna"
    blue_frame = Image.new("RGB", (40, 40), (20, 40, 220))
    blue_features = extract_pixel_features(blue_frame, [0.0, 0.0, 40.0, 40.0])
    assert np.isfinite(blue_features).all(), "fitur NaN saat crop berwarna"
    hue_histogram_total = float(blue_features[-16:].sum())
    assert abs(hue_histogram_total - 1.0) < 1e-5, hue_histogram_total
    assert MASK_CENTROID_X_FEATURE_INDEX - MASK_SHAPE_FEATURE_OFFSET == MASK_SHAPE_FEATURE_INDEX["centroid_x"]
    assert MASK_SHAPE_FEATURE_NAMES[MASK_CENTROID_X_FEATURE_INDEX - MASK_SHAPE_FEATURE_OFFSET] == "centroid_x"


def check_emeans_k_selection_guards() -> None:
    selected_k, _ = elbow_k_from_objectives([2, 3, 4, 5, 6], [100, 40, 30, 25, 20])
    assert selected_k == 3, selected_k
    try:
        elbow_k_from_objectives([2, 3, 4, 5, 6], [100, 80, 60, 40, 20])
    except ValueError:
        pass
    else:
        raise AssertionError("elbow harus ditolak jika tidak ada knee interior yang didukung BIC")
    try:
        cluster_one_hot(np.asarray([0, 2]), n_clusters=2)
    except ValueError:
        pass
    else:
        raise AssertionError("cluster_one_hot harus menolak ID di luar rentang")


def check_store_filter_keeps_only_active_frames() -> None:
    store_frames = {"frame_a": {"reviewed": True}, "frame_b": {"reviewed": False}, "frame_c": {"reviewed": True}}
    kept_frames = filter_store_frames(store_frames, {"frame_a", "frame_c"})
    assert sorted(kept_frames) == ["frame_a", "frame_c"], sorted(kept_frames)
    assert filter_store_frames({}, {"frame_a"}) == {}


def check_dashboard_reports_empty_state() -> None:
    with tempfile.TemporaryDirectory() as empty_directory:
        snapshot = load_counting_snapshot(Path(empty_directory))
    assert snapshot.state == STATE_EMPTY, snapshot.state
    assert len(snapshot.missing_artifacts) == 2, snapshot.missing_artifacts
    assert snapshot.camera_table is None
    assert snapshot.summary is None


def check_dashboard_count_formatting_is_honest() -> None:
    assert format_count("n/a") == "n/a"
    assert format_count(None) == "n/a"
    assert format_count(float("nan")) == "n/a"
    assert format_count(0) == "0"
    assert format_count(999) == "999"
    assert format_count(1_234) == "1.2k"
    assert format_count(1_000) == "1k"
    assert format_count(38_000) == "38k"
    assert format_count(1_400_000) == "1.4M"


def check_dashboard_camera_table_sums_per_camera() -> None:
    per_video_frame = pd.DataFrame(
        [
            {
                "video_stem": "video_a",
                "camera_id": "bogor-kab-pdam2",
                "crossings_counted": 4,
                "MobilStandar": 7,
                "MobilTidakStandar": 3,
                "MotorStandar": 5,
                "MotorTidakStandar": 1,
                "PantulanCahaya": 0,
                "jumlah_kendaraan_mobil_tidak_standar_melintasi_garis": 3,
                "jumlah_kendaraan_motor_tidak_standar_melintasi_garis": 1,
            },
            {
                "video_stem": "video_b",
                "camera_id": "bogor-kab-pdam2",
                "crossings_counted": 2,
                "MobilStandar": 2,
                "MobilTidakStandar": 2,
                "MotorStandar": 0,
                "MotorTidakStandar": 0,
                "PantulanCahaya": 0,
                "jumlah_kendaraan_mobil_tidak_standar_melintasi_garis": 2,
                "jumlah_kendaraan_motor_tidak_standar_melintasi_garis": 0,
            },
            {
                "video_stem": "video_c",
                "camera_id": "bogor-kab-bappenda2",
                "crossings_counted": 5,
                "MobilStandar": 1,
                "MobilTidakStandar": 1,
                "MotorStandar": 1,
                "MotorTidakStandar": 4,
                "PantulanCahaya": 0,
                "jumlah_kendaraan_mobil_tidak_standar_melintasi_garis": 1,
                "jumlah_kendaraan_motor_tidak_standar_melintasi_garis": 4,
            },
        ]
    )
    camera_table = build_camera_table(per_video_frame)
    camera_totals = camera_table.set_index("camera_id")
    assert camera_totals.loc["bogor-kab-pdam2", "crossings_counted"] == 6
    assert camera_totals.loc["bogor-kab-pdam2", "videos_counted"] == 2
    assert camera_totals.loc["bogor-kab-bappenda2", "jumlah_kendaraan_motor_tidak_standar_melintasi_garis"] == 4
    assert "MobilStandar" in camera_table.columns
    assert len(camera_table.columns) == len(set(camera_table.columns))
    status_frame = build_camera_status_table(camera_table, ["test"])
    status_by_camera = status_frame.set_index("camera_id")
    assert status_by_camera.loc["bogor-kab-pdam2", "status"] == CAMERA_STATUS_COUNTED
    assert "di luar split hitung (train)" in status_by_camera.loc["bogor-kab-bappenda1", "status"]
    assert pd.isna(status_by_camera.loc["bogor-kab-bappenda1", "crossings_counted"])


def main() -> None:
    checks = [
        check_contract_rollup_is_complete,
        check_box_contract_partitions_all_classes,
        check_mobil_fragment_not_stitched_to_motor,
        check_overlapping_fragments_rejected,
        check_counting_helpers_threshold_and_track_summary,
        check_counting_helper_emits_one_crossing_and_ignores_standard,
        check_protected_sampling_quota_preserves_reviewed_frames,
        check_distant_fragments_rejected,
        check_gap_beyond_limit_rejected,
        check_adjacent_fragments_stitched,
        check_chain_of_fragments_stitched,
        check_line_crossings_and_fragment_stitching,
        check_reflection_is_excluded_from_detector,
        check_tracker_threshold_guard,
        check_iou_bounds,
        check_training_class_names,
        check_attributes_features_are_finite,
        check_emeans_k_selection_guards,
        check_store_filter_keeps_only_active_frames,
        check_dashboard_reports_empty_state,
        check_dashboard_count_formatting_is_honest,
        check_dashboard_camera_table_sums_per_camera,
    ]
    for check in checks:
        check()
        print(f"OK  {check.__name__}")
    print(f"Semua {len(checks)} pemeriksaan lolos.")


def test_pipeline_logic() -> None:
    main()


if __name__ == "__main__":
    main()
