"""Muat artefak ByteTrack, ablasi, dan kurva latih Revisi-KP tanpa dependensi Streamlit/PyTorch/OpenCV."""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CLASS_NAMES, DEFAULT_SPLIT_BY_CAMERA  # noqa: E402

DEFAULT_OUTPUTS_ROOT = PROJECT_ROOT / "outputs"
DEFAULT_BYTETRACK_ROOT = DEFAULT_OUTPUTS_ROOT / "nb09_bytetrack"
DEFAULT_ABLATION_ROOT = DEFAULT_OUTPUTS_ROOT / "ablation"
DEFAULT_QUANT_ROOT = DEFAULT_OUTPUTS_ROOT / "nb10_quantitative_stats"
BYTETRACK_ROOT_ENV_VAR = "NB09_BYTETRACK_ROOT"

MODEL_ORDER: tuple[str, ...] = ("teacher_v3", "student_baseline", "student_distilled")
MODEL_LABELS: dict[str, str] = {
    "teacher_v3": "Teacher v3 (Grounding DINO-tiny)",
    "student_baseline": "Student Baseline (YOLO11n)",
    "student_distilled": "Student Distilled (YOLO11n)",
}
CAMERA_LABELS: dict[str, str] = {
    "bogor-kab-bappenda1": "Bappenda 1",
    "bogor-kab-bappenda2": "Bappenda 2 — Lokasi Uji Model",
    "bogor-kab-bappenda3": "Bappenda 3",
    "bogor-kab-pdam2": "PDAM 2 — Lokasi Uji Model",
    "bogor-kab-pemda2": "Pemda 2",
}

COUNTING_SUMMARY_FILENAME = "counting_summary.json"
COUNTING_BY_VIDEO_FILENAME = "counting_by_video.csv"
COUNTING_TIMELINE_FILENAME = "counting_timeline.csv"
OVERLAY_MANIFEST_FILENAME = "overlay_manifest.json"
EVENT_CLIP_MANIFEST_FILENAME = "event_clip_manifest.json"
COMPARISON_SUMMARY_FILENAME = "comparison_summary.json"
EXPECTED_ARTIFACT_NAMES: tuple[str, ...] = (
    COUNTING_SUMMARY_FILENAME,
    COUNTING_BY_VIDEO_FILENAME,
)

CAMERA_ID_COLUMN = "camera_id"
VIDEO_STEM_COLUMN = "video_stem"
SPLIT_COLUMN = "split"
STATUS_COLUMN = "status"
CROSSINGS_COUNTED_COLUMN = "crossings_counted"
VIDEOS_COUNTED_COLUMN = "videos_counted"
TRACKS_TOTAL_COLUMN = "tracks_total"

BY_VIDEO_FALLBACK_COLUMNS: tuple[str, ...] = (
    VIDEO_STEM_COLUMN,
    CAMERA_ID_COLUMN,
    SPLIT_COLUMN,
    CROSSINGS_COUNTED_COLUMN,
    *CLASS_NAMES,
    TRACKS_TOTAL_COLUMN,
    "frames_processed",
    "fps",
    "duration_seconds",
    "inference_fps",
    "ms_per_frame",
)

STATE_READY = "ready"
STATE_EMPTY = "empty"
STATE_PARTIAL = "partial"
STATE_ERROR = "error"

CAMERA_STATUS_COUNTED = "dihitung"
CAMERA_STATUS_NO_VIDEO = "tidak ada video"
CAMERA_STATUS_OUTSIDE = "di luar split hitung"

NOT_AVAILABLE_LABEL = "n/a"
THOUSAND_SEPARATOR = "."
THOUSAND_SUFFIXES: tuple[tuple[float, str], ...] = ((1_000_000.0, "M"), (1_000.0, "k"))
SUFFIX_DECIMAL_PLACES = 1

HOLDOUT_ABLATION_SUBPATH = Path("holdout_with_teacher_v3") / "ablation_table.csv"
COSINE_EVAL_SUBPATHS: tuple[Path, ...] = (
    Path("shared_split_hitl_v2_cosine_full60_20261201") / "evaluation_table.csv",
    Path("shared_split_hitl_v2_cosine_fullkd_20261201") / "evaluation_table.csv",
)
TRAINING_CURVE_SUBPATHS: dict[str, Path] = {
    "student_baseline": (
        Path("student_baseline_shared_hitl_v2_yolo11n_cosine_full60_v1")
        / "shared_hitl_v2_supervised_cosine_full60"
        / "results.csv"
    ),
    "student_distilled": (
        Path("student_distilled_shared_hitl_v2_yolo11n_fullkd_cosine_full60_v1")
        / "shared_hitl_v2_offline_dino_kd_full1191_cosine_full60"
        / "results.csv"
    ),
    "teacher_v3": Path("teacher_dino_v3") / "train_progress.jsonl",
}

COMPARISON_TABLE_COLUMNS: tuple[str, ...] = (
    "Model",
    "Crossing Test (Resmi)",
    "Crossing Semua Kamera",
    "Track Total",
    "Deteksi TidakStandar",
    "Deteksi Standar",
    "Selisih vs Teacher v3",
    "FPS Inferensi",
)


@dataclass(frozen=True)
class CountingSnapshot:
    """Satu pembacaan artefak ByteTrack per model beserta status kelengkapannya."""

    state: str
    model_key: str | None = None
    summary: dict[str, Any] | None = None
    per_video_frame: pd.DataFrame | None = None
    camera_table: pd.DataFrame | None = None
    timeline_frame: pd.DataFrame | None = None
    overlay_manifest: list[dict[str, Any]] | None = None
    event_clip_manifest: list[dict[str, Any]] | None = None
    missing_artifacts: tuple[str, ...] = ()
    error_message: str | None = None


@dataclass(frozen=True)
class DashboardBundle:
    """Bundel lengkap artefak dashboard perbandingan model, ablasi, dan kurva latih."""

    state: str
    models: dict[str, CountingSnapshot] = field(default_factory=dict)
    comparison_summary: dict[str, Any] | None = None
    ablation_table: pd.DataFrame | None = None
    cosine_eval_table: pd.DataFrame | None = None
    training_curves: dict[str, pd.DataFrame] = field(default_factory=dict)
    quantitative_stats: dict[str, Any] | None = None
    quantitative_tracks: pd.DataFrame | None = None
    error_message: str | None = None


def resolve_bytetrack_root() -> Path:
    """Direktori artefak ByteTrack aktif; dapat diarahkan lewat env NB09_BYTETRACK_ROOT."""
    override_root = os.environ.get(BYTETRACK_ROOT_ENV_VAR)
    return Path(override_root) if override_root else DEFAULT_BYTETRACK_ROOT


def missing_artifact_names(model_root: Path) -> tuple[str, ...]:
    """Nama artefak wajib yang belum ada di direktori artefak satu model."""
    return tuple(
        artifact_name
        for artifact_name in EXPECTED_ARTIFACT_NAMES
        if not (model_root / artifact_name).is_file()
    )


def trim_trailing_zeros(formatted_value: str) -> str:
    """Buang nol dan titik desimal yang tidak menambah informasi."""
    trimmed_value = formatted_value.rstrip("0").rstrip(".")
    return trimmed_value or "0"


def format_count(value: int | float | str | None) -> str:
    """Format angka gaya produk: 1.4k, 38k, n/a. Nol tetap nol, n/a tidak pernah jadi nol."""
    if isinstance(value, str):
        return value
    if value is None or pd.isna(value):
        return NOT_AVAILABLE_LABEL
    numeric_value = float(value)
    if math.isnan(numeric_value) or math.isinf(numeric_value):
        return NOT_AVAILABLE_LABEL
    for threshold, suffix in THOUSAND_SUFFIXES:
        if abs(numeric_value) >= threshold:
            scaled_value = f"{numeric_value / threshold:.{SUFFIX_DECIMAL_PLACES}f}"
            return trim_trailing_zeros(scaled_value) + suffix
    return f"{int(numeric_value):,}".replace(",", THOUSAND_SEPARATOR)


def format_signed_delta(delta: int | None) -> str:
    """Format selisih bertanda (+2, -8, 0, atau n/a jika kosong)."""
    if delta is None or pd.isna(delta):
        return NOT_AVAILABLE_LABEL
    if delta == 0:
        return "0"
    prefix = "+" if delta > 0 else "-"
    return f"{prefix}{format_count(abs(delta))}"


def format_fps(value: int | float | str | None) -> str:
    """Format FPS inferensi (1 desimal, atau n/a jika kosong/tidak valid)."""
    if isinstance(value, str):
        return value
    if value is None or pd.isna(value):
        return NOT_AVAILABLE_LABEL
    numeric_value = float(value)
    if math.isnan(numeric_value) or math.isinf(numeric_value):
        return NOT_AVAILABLE_LABEL
    return f"{numeric_value:.1f}"


def format_camera_label(camera_id: str | None) -> str:
    """Kembalikan label ramah pembaca untuk ID kamera CCTV."""
    if camera_id is None:
        return NOT_AVAILABLE_LABEL
    key = str(camera_id).strip()
    if not key or key.lower() == "nan":
        return NOT_AVAILABLE_LABEL
    return CAMERA_LABELS.get(key, key)


def build_camera_table(per_video_frame: pd.DataFrame) -> pd.DataFrame:
    """Jumlahkan hitungan per titik CCTV dari tabel per video."""
    if per_video_frame.empty:
        columns = [
            CAMERA_ID_COLUMN,
            *[
                col
                for col in (CROSSINGS_COUNTED_COLUMN, *CLASS_NAMES, TRACKS_TOTAL_COLUMN)
                if col in per_video_frame.columns
            ],
            VIDEOS_COUNTED_COLUMN,
        ]
        return pd.DataFrame(columns=columns)

    video_counts = (
        per_video_frame.groupby(CAMERA_ID_COLUMN, sort=True)[VIDEO_STEM_COLUMN]
        .nunique()
        .rename(VIDEOS_COUNTED_COLUMN)
        .reset_index()
    )
    measured_columns = [
        column_name
        for column_name in (CROSSINGS_COUNTED_COLUMN, *CLASS_NAMES, TRACKS_TOTAL_COLUMN)
        if column_name in per_video_frame.columns
    ]
    if not measured_columns:
        return video_counts

    numeric_frame = per_video_frame[[CAMERA_ID_COLUMN, *measured_columns]].copy()
    for column_name in measured_columns:
        numeric_frame[column_name] = (
            pd.to_numeric(numeric_frame[column_name], errors="coerce").fillna(0).astype(int)
        )
    camera_table = (
        numeric_frame.groupby(CAMERA_ID_COLUMN, sort=True)[measured_columns].sum().reset_index()
    )
    return camera_table.merge(video_counts, on=CAMERA_ID_COLUMN, how="left")


def camera_status(
    camera_id: str,
    split_name: str,
    counted_camera_ids: set[str],
    counted_splits: Sequence[str],
) -> str:
    """Status satu titik CCTV terhadap split yang dihitung."""
    if camera_id in counted_camera_ids:
        return CAMERA_STATUS_COUNTED
    if split_name in counted_splits:
        return CAMERA_STATUS_NO_VIDEO
    return f"{CAMERA_STATUS_OUTSIDE} ({split_name})"


def build_camera_status_table(
    camera_table: pd.DataFrame | None,
    counted_splits: Sequence[str],
) -> pd.DataFrame:
    """Daftar semua titik CCTV yang dikenal pipeline beserta status penghitungannya."""
    counted_camera_ids = (
        set()
        if camera_table is None or camera_table.empty
        else set(camera_table[CAMERA_ID_COLUMN])
    )
    status_rows = [
        {
            CAMERA_ID_COLUMN: camera_id,
            SPLIT_COLUMN: split_name,
            STATUS_COLUMN: camera_status(camera_id, split_name, counted_camera_ids, counted_splits),
        }
        for camera_id, split_name in sorted(DEFAULT_SPLIT_BY_CAMERA.items())
    ]
    status_frame = pd.DataFrame(status_rows)
    if camera_table is None:
        return status_frame
    return status_frame.merge(camera_table, on=CAMERA_ID_COLUMN, how="left")


def _read_csv_safe(path: Path, fallback_columns: Sequence[str] = ()) -> pd.DataFrame:
    try:
        frame = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=list(fallback_columns))
    frame.columns = [str(col).strip() for col in frame.columns]
    return frame


def load_model_snapshot(model_root: Path) -> CountingSnapshot:
    """Baca artefak ByteTrack satu model menjadi snapshot beserta status kelengkapannya."""
    model_key = model_root.name
    missing_artifacts = missing_artifact_names(model_root)
    if len(missing_artifacts) == len(EXPECTED_ARTIFACT_NAMES):
        return CountingSnapshot(
            state=STATE_EMPTY,
            model_key=model_key,
            missing_artifacts=missing_artifacts,
        )
    if missing_artifacts:
        return CountingSnapshot(
            state=STATE_PARTIAL,
            model_key=model_key,
            missing_artifacts=missing_artifacts,
        )

    try:
        summary_payload = json.loads(
            (model_root / COUNTING_SUMMARY_FILENAME).read_text(encoding="utf-8")
        )
        if not isinstance(summary_payload, dict):
            raise ValueError("counting_summary.json harus berupa objek JSON.")
        per_video_frame = _read_csv_safe(
            model_root / COUNTING_BY_VIDEO_FILENAME,
            fallback_columns=BY_VIDEO_FALLBACK_COLUMNS,
        )
    except (OSError, ValueError) as artifact_error:
        return CountingSnapshot(
            state=STATE_ERROR,
            model_key=model_key,
            missing_artifacts=missing_artifacts,
            error_message=str(artifact_error),
        )

    class_counts = summary_payload.get("class_counts")
    if not isinstance(class_counts, dict) or set(class_counts) != set(CLASS_NAMES):
        return CountingSnapshot(
            state=STATE_ERROR,
            model_key=model_key,
            error_message="Artefak model memakai taksonomi lama/tidak lengkap; jalankan ulang evaluasi.",
        )

    counting_totals = summary_payload.get("counting_totals")
    if not isinstance(counting_totals, dict) or not {"test", "all_videos", "by_camera"}.issubset(
        counting_totals
    ):
        return CountingSnapshot(
            state=STATE_ERROR,
            model_key=model_key,
            error_message="Kontrak counting_totals tidak cocok dengan skema pipeline ByteTrack.",
        )

    try:
        timeline_frame = None
        timeline_path = model_root / COUNTING_TIMELINE_FILENAME
        if timeline_path.is_file():
            timeline_frame = _read_csv_safe(timeline_path)

        overlay_manifest = None
        overlay_path = model_root / OVERLAY_MANIFEST_FILENAME
        if overlay_path.is_file():
            overlay_manifest = json.loads(overlay_path.read_text(encoding="utf-8"))

        event_clip_manifest = None
        event_clip_path = model_root / EVENT_CLIP_MANIFEST_FILENAME
        if event_clip_path.is_file():
            event_clip_manifest = json.loads(event_clip_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as artifact_error:
        return CountingSnapshot(
            state=STATE_ERROR,
            model_key=model_key,
            error_message=str(artifact_error),
        )

    return CountingSnapshot(
        state=STATE_READY,
        model_key=model_key,
        summary=summary_payload,
        per_video_frame=per_video_frame,
        camera_table=build_camera_table(per_video_frame),
        timeline_frame=timeline_frame,
        overlay_manifest=overlay_manifest,
        event_clip_manifest=event_clip_manifest,
        missing_artifacts=missing_artifacts,
    )


def _load_optional_csv(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    frame = _read_csv_safe(path)
    return None if frame.empty and len(frame.columns) == 0 else frame


def _load_training_curve(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    if path.suffix.lower() == ".jsonl":
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return pd.DataFrame(rows) if rows else None
    frame = _read_csv_safe(path)
    return None if frame.empty else frame


def load_quantitative_bundle(
    quant_root: Path | None = None,
) -> tuple[dict[str, Any] | None, pd.DataFrame | None]:
    """Muat statistik kuantitatif dan ringkasan trek 2-kelas dari nb10 secara aman."""
    resolved_quant = DEFAULT_QUANT_ROOT if quant_root is None else quant_root
    if not resolved_quant.is_dir():
        return None, None

    quantitative_stats: dict[str, Any] | None = None
    stats_path = resolved_quant / "summary_stats.json"
    if stats_path.is_file():
        try:
            loaded_stats = json.loads(stats_path.read_text(encoding="utf-8"))
            if isinstance(loaded_stats, dict):
                quantitative_stats = loaded_stats
        except (OSError, ValueError):
            quantitative_stats = None

    quantitative_tracks: pd.DataFrame | None = None
    tracks_path = resolved_quant / "tracks_summary.csv"
    if tracks_path.is_file():
        try:
            quantitative_tracks = _load_optional_csv(tracks_path)
        except (OSError, ValueError, pd.errors.ParserError):
            quantitative_tracks = None

    return quantitative_stats, quantitative_tracks


def load_dashboard_bundle(
    bytetrack_root: Path | None = None,
    ablation_root: Path | None = None,
    outputs_root: Path | None = None,
    quant_root: Path | None = None,
) -> DashboardBundle:
    """Muat bundel artefak seluruh model ByteTrack, tabel ablasi, dan kurva pelatihan."""
    resolved_bytetrack = resolve_bytetrack_root() if bytetrack_root is None else bytetrack_root
    resolved_ablation = DEFAULT_ABLATION_ROOT if ablation_root is None else ablation_root
    resolved_outputs = DEFAULT_OUTPUTS_ROOT if outputs_root is None else outputs_root
    resolved_quant = (
        (resolved_outputs / "nb10_quantitative_stats")
        if quant_root is None
        else quant_root
    )

    models = {
        model_key: load_model_snapshot(resolved_bytetrack / model_key)
        for model_key in MODEL_ORDER
    }

    errors = [
        f"{key}: {snap.error_message}"
        for key, snap in models.items()
        if snap.state == STATE_ERROR and snap.error_message
    ]

    comparison_summary: dict[str, Any] | None = None
    comparison_path = resolved_bytetrack / COMPARISON_SUMMARY_FILENAME
    if comparison_path.is_file():
        try:
            loaded_comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
            if not isinstance(loaded_comparison, dict):
                raise ValueError("comparison_summary.json harus berupa objek JSON.")
            comparison_summary = loaded_comparison
        except (OSError, ValueError) as exc:
            errors.append(f"comparison_summary: {exc}")

    ablation_table = _load_optional_csv(resolved_ablation / HOLDOUT_ABLATION_SUBPATH)
    cosine_eval_table: pd.DataFrame | None = None
    for subpath in COSINE_EVAL_SUBPATHS:
        cosine_eval_table = _load_optional_csv(resolved_ablation / subpath)
        if cosine_eval_table is not None:
            break

    training_curves: dict[str, pd.DataFrame] = {}
    for model_key, rel_path in TRAINING_CURVE_SUBPATHS.items():
        curve_path = resolved_outputs / rel_path
        if curve_path.is_file():
            try:
                curve_df = _load_training_curve(curve_path)
            except (OSError, ValueError):
                curve_df = None
            if curve_df is not None:
                training_curves[model_key] = curve_df

    quantitative_stats, quantitative_tracks = load_quantitative_bundle(quant_root)

    snapshot_states = {snap.state for snap in models.values()}
    if errors or STATE_ERROR in snapshot_states:
        overall_state = STATE_ERROR
    elif snapshot_states == {STATE_EMPTY}:
        overall_state = STATE_EMPTY
    elif snapshot_states == {STATE_READY}:
        overall_state = STATE_READY
    else:
        overall_state = STATE_PARTIAL

    return DashboardBundle(
        state=overall_state,
        models=models,
        comparison_summary=comparison_summary,
        ablation_table=ablation_table,
        cosine_eval_table=cosine_eval_table,
        training_curves=training_curves,
        quantitative_stats=quantitative_stats,
        quantitative_tracks=quantitative_tracks,
        error_message="; ".join(errors) if errors else None,
    )


def _extract_model_metrics(
    snapshot: CountingSnapshot | None,
    comparison_model_entry: dict[str, Any] | None = None,
) -> dict[str, int | float | None]:
    if snapshot is None or snapshot.state != STATE_READY or snapshot.summary is None:
        return {
            "crossing_test": None,
            "crossing_all": None,
            "tracks_total": None,
            "tidak_standar": None,
            "standar": None,
            "inference_fps": None,
            "ms_per_frame": None,
        }
    summary = snapshot.summary
    class_counts = summary.get("class_counts") or {}
    comp = comparison_model_entry or {}
    inference_fps = summary.get("mean_inference_fps")
    if inference_fps is None:
        inference_fps = comp.get("inference_fps")
    ms_per_frame = summary.get("mean_ms_per_frame")
    if ms_per_frame is None:
        ms_per_frame = comp.get("ms_per_frame")
    if ms_per_frame is None and inference_fps is not None:
        try:
            fps_num = float(inference_fps)
            if fps_num > 0.0 and math.isfinite(fps_num):
                ms_per_frame = round(1000.0 / fps_num, 2)
        except (TypeError, ValueError):
            ms_per_frame = None
    return {
        "crossing_test": summary.get("line_crossings_counted"),
        "crossing_all": summary.get("line_crossings_all_videos"),
        "tracks_total": summary.get(TRACKS_TOTAL_COLUMN),
        "tidak_standar": class_counts.get("TidakStandar"),
        "standar": class_counts.get("Standar"),
        "inference_fps": inference_fps,
        "ms_per_frame": ms_per_frame,
    }


def _comparison_models_map(bundle: DashboardBundle) -> dict[str, dict[str, Any]]:
    if not isinstance(bundle.comparison_summary, dict):
        return {}
    models_map = bundle.comparison_summary.get("models")
    return models_map if isinstance(models_map, dict) else {}


def build_fps_comparison_table(bundle: DashboardBundle) -> pd.DataFrame:
    """Tabel numerik FPS inferensi, ms/frame, dan speedup vs Teacher v3."""
    comp_models = _comparison_models_map(bundle)
    metrics_by_model = {
        model_key: _extract_model_metrics(
            bundle.models.get(model_key),
            comp_models.get(model_key) if isinstance(comp_models.get(model_key), dict) else None,
        )
        for model_key in MODEL_ORDER
    }
    raw_teacher_fps = metrics_by_model["teacher_v3"]["inference_fps"]
    teacher_fps: float | None = None
    if raw_teacher_fps is not None and not pd.isna(raw_teacher_fps):
        val = float(raw_teacher_fps)
        if val > 0.0 and math.isfinite(val):
            teacher_fps = val

    rows: list[dict[str, Any]] = []
    for model_key in MODEL_ORDER:
        m = metrics_by_model[model_key]
        raw_fps = m["inference_fps"]
        fps_val = float(raw_fps) if raw_fps is not None and not pd.isna(raw_fps) and math.isfinite(float(raw_fps)) else None
        raw_ms = m["ms_per_frame"]
        ms_val = float(raw_ms) if raw_ms is not None and not pd.isna(raw_ms) and math.isfinite(float(raw_ms)) else None
        speedup: float | None = None
        if fps_val is not None and teacher_fps is not None:
            speedup = fps_val / teacher_fps
        rows.append(
            {
                "model_key": model_key,
                "Model": MODEL_LABELS[model_key],
                "FPS Inferensi": fps_val,
                "ms/frame": ms_val,
                "Speedup vs Teacher": speedup,
            }
        )
    return pd.DataFrame(rows)


def build_mimicry_comparison_table(bundle: DashboardBundle) -> pd.DataFrame:
    """Tabel keselarasan (mimicry) Student Baseline & Student Distilled terhadap Teacher v3."""
    mimicry = (
        bundle.comparison_summary.get("student_vs_teacher_mimicry")
        if isinstance(bundle.comparison_summary, dict)
        else None
    )
    if not isinstance(mimicry, dict):
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for model_key in ("student_baseline", "student_distilled"):
        entry = mimicry.get(model_key)
        if not isinstance(entry, dict):
            continue
        temporal = entry.get("temporal_agreement") or {}
        rows.append(
            {
                "model_key": model_key,
                "Model": MODEL_LABELS.get(model_key, model_key),
                "Count MAE": entry.get("count_mae_vs_teacher"),
                "Temporal Precision": temporal.get("temporal_precision"),
                "Temporal Recall": temporal.get("temporal_recall"),
                "Temporal F1": temporal.get("temporal_f1"),
                "Matched Events": temporal.get("matched_events"),
                "Student Events": temporal.get("student_events"),
                "Teacher Events": temporal.get("teacher_events"),
                "Tolerance (dtk)": temporal.get("tolerance_seconds"),
            }
        )
    return pd.DataFrame(rows)


def build_bytetrack_comparison_numeric_table(bundle: DashboardBundle) -> pd.DataFrame:
    """Tabel numerik perbandingan 3 model ByteTrack untuk grafik atau kalkulasi lanjut."""
    comp_models = _comparison_models_map(bundle)
    metrics_by_model = {
        model_key: _extract_model_metrics(
            bundle.models.get(model_key),
            comp_models.get(model_key) if isinstance(comp_models.get(model_key), dict) else None,
        )
        for model_key in MODEL_ORDER
    }
    teacher_crossing = metrics_by_model["teacher_v3"]["crossing_test"]

    rows: list[dict[str, Any]] = []
    for model_key in MODEL_ORDER:
        m = metrics_by_model[model_key]
        crossing_test = m["crossing_test"]
        if teacher_crossing is None or crossing_test is None:
            delta: int | None = None
        else:
            delta = int(crossing_test) - int(teacher_crossing)
        rows.append(
            {
                "model_key": model_key,
                "Model": MODEL_LABELS[model_key],
                "Crossing Test (Resmi)": crossing_test,
                "Crossing Semua Kamera": m["crossing_all"],
                "Track Total": m["tracks_total"],
                "Deteksi TidakStandar": m["tidak_standar"],
                "Deteksi Standar": m["standar"],
                "Selisih vs Teacher v3": delta,
                "FPS Inferensi": m["inference_fps"],
            }
        )
    return pd.DataFrame(rows)


def build_bytetrack_comparison_table(bundle: DashboardBundle) -> pd.DataFrame:
    """Tabel siap tampil perbandingan metrik ByteTrack antar model (n/a jika belum tersedia)."""
    numeric_df = build_bytetrack_comparison_numeric_table(bundle)
    formatted_rows: list[dict[str, str]] = []
    for _, row in numeric_df.iterrows():
        model_key = row["model_key"]
        delta = row["Selisih vs Teacher v3"]
        if pd.isna(delta):
            delta_label = NOT_AVAILABLE_LABEL
        elif model_key == "teacher_v3":
            delta_label = "0 (acuan)"
        else:
            delta_label = format_signed_delta(int(delta))

        formatted_rows.append(
            {
                "Model": str(row["Model"]),
                "Crossing Test (Resmi)": format_count(row["Crossing Test (Resmi)"]),
                "Crossing Semua Kamera": format_count(row["Crossing Semua Kamera"]),
                "Track Total": format_count(row["Track Total"]),
                "Deteksi TidakStandar": format_count(row["Deteksi TidakStandar"]),
                "Deteksi Standar": format_count(row["Deteksi Standar"]),
                "Selisih vs Teacher v3": delta_label,
                "FPS Inferensi": format_fps(row["FPS Inferensi"]),
            }
        )
    return pd.DataFrame(formatted_rows, columns=list(COMPARISON_TABLE_COLUMNS))


def _camera_crossings_map(snapshot: CountingSnapshot | None) -> dict[str, int]:
    if snapshot is None or snapshot.state != STATE_READY:
        return {}
    if snapshot.camera_table is not None and not snapshot.camera_table.empty:
        return {
            str(row[CAMERA_ID_COLUMN]): int(row[CROSSINGS_COUNTED_COLUMN])
            for _, row in snapshot.camera_table.iterrows()
            if CROSSINGS_COUNTED_COLUMN in row and not pd.isna(row[CROSSINGS_COUNTED_COLUMN])
        }
    if snapshot.summary is not None:
        by_camera = snapshot.summary.get("counting_totals", {}).get("by_camera", {})
        if isinstance(by_camera, dict):
            return {str(cam): int(val) for cam, val in by_camera.items()}
    return {}


def build_camera_comparison_table(bundle: DashboardBundle) -> pd.DataFrame:
    """Tabel lintas-kamera (5 CCTV) berisi status split dan crossings_counted tiap model."""
    counted_splits: Sequence[str] = ("test",)
    for model_key in MODEL_ORDER:
        snap = bundle.models.get(model_key)
        if snap is not None and snap.state == STATE_READY and snap.summary is not None:
            raw_splits = snap.summary.get("counted_splits")
            if isinstance(raw_splits, list) and raw_splits:
                counted_splits = tuple(str(s) for s in raw_splits)
                break

    per_model_cam = {
        model_key: _camera_crossings_map(bundle.models.get(model_key))
        for model_key in MODEL_ORDER
    }
    processed_camera_ids = {
        cam_id for cam_map in per_model_cam.values() for cam_id in cam_map
    }

    rows: list[dict[str, Any]] = []
    for camera_id, split_name in sorted(DEFAULT_SPLIT_BY_CAMERA.items()):
        if split_name not in counted_splits:
            status = f"{CAMERA_STATUS_OUTSIDE} ({split_name})"
        elif camera_id in processed_camera_ids:
            status = CAMERA_STATUS_COUNTED
        else:
            status = CAMERA_STATUS_NO_VIDEO

        row: dict[str, Any] = {
            CAMERA_ID_COLUMN: camera_id,
            SPLIT_COLUMN: split_name,
            STATUS_COLUMN: status,
        }
        for model_key in MODEL_ORDER:
            row[MODEL_LABELS[model_key]] = per_model_cam[model_key].get(camera_id)
        rows.append(row)

    frame = pd.DataFrame(rows)
    for model_key in MODEL_ORDER:
        col_label = MODEL_LABELS[model_key]
        frame[col_label] = pd.array(frame[col_label].tolist(), dtype="Int64")
    return frame
