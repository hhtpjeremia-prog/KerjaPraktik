"""Loader data ber-cache Streamlit dan instance LocalVideoServer bersama."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from services.kd_data import (
    COUNTING_BY_VIDEO_FILENAME,
    COUNTING_SUMMARY_FILENAME,
    COUNTING_TIMELINE_FILENAME,
    DEFAULT_QUANT_SUBDIR,
    EVENT_CLIP_MANIFEST_FILENAME,
    MODEL_ORDER,
    OVERLAY_MANIFEST_FILENAME,
    DashboardBundle,
    load_dashboard_bundle,
    resolve_bytetrack_root,
    resolve_revisi_kp_root,
)
from services.media_server import LocalVideoServer
from services.one_shot_data import CountingSnapshot, load_counting_snapshot, resolve_nb06_root

_FINGERPRINT_FILES: tuple[str, ...] = (
    COUNTING_SUMMARY_FILENAME,
    COUNTING_BY_VIDEO_FILENAME,
    COUNTING_TIMELINE_FILENAME,
    OVERLAY_MANIFEST_FILENAME,
    EVENT_CLIP_MANIFEST_FILENAME,
)


def _file_sig(path: Path) -> tuple[str, int, int]:
    try:
        stat = path.stat()
        return (str(path), stat.st_mtime_ns, stat.st_size)
    except OSError:
        return (str(path), -1, -1)


def _one_shot_fingerprint(nb06_root: Path) -> tuple[tuple[str, int, int], ...]:
    return tuple(_file_sig(nb06_root / name) for name in _FINGERPRINT_FILES)


def _kd_bundle_fingerprint(
    revisi_root: Path, bytetrack_root: Path
) -> tuple[tuple[str, int, int], ...]:
    sigs: list[tuple[str, int, int]] = [_file_sig(bytetrack_root / "comparison_summary.json")]
    for model_key in MODEL_ORDER:
        model_dir = bytetrack_root / model_key
        sigs.extend(_file_sig(model_dir / name) for name in _FINGERPRINT_FILES)
    quant_dir = revisi_root / DEFAULT_QUANT_SUBDIR
    sigs.extend(
        (
            _file_sig(quant_dir / "summary_stats.json"),
            _file_sig(quant_dir / "tracks_summary.csv"),
            _file_sig(revisi_root / "ablation_5model.csv"),
            _file_sig(revisi_root / "dataset_flow.json"),
        )
    )
    return tuple(sigs)


@st.cache_resource
def get_local_video_server() -> LocalVideoServer:
    """Satu server HTTP Range lokal per proses Streamlit."""
    return LocalVideoServer()


@st.cache_data(show_spinner=False)
def _load_one_shot_cached(
    nb06_root_str: str,
    _fingerprint: tuple[tuple[str, int, int], ...],
) -> CountingSnapshot:
    del _fingerprint
    return load_counting_snapshot(Path(nb06_root_str))


def load_cached_one_shot_snapshot() -> CountingSnapshot:
    """Muat snapshot One-Shot dengan invalidasi cache otomatis saat artefak berubah."""
    nb06_root = resolve_nb06_root()
    return _load_one_shot_cached(str(nb06_root), _one_shot_fingerprint(nb06_root))


@st.cache_data(show_spinner=False)
def _load_kd_bundle_cached(
    revisi_root_str: str,
    bytetrack_root_str: str,
    _fingerprint: tuple[tuple[str, int, int], ...],
) -> DashboardBundle:
    del _fingerprint
    return load_dashboard_bundle(
        bytetrack_root=Path(bytetrack_root_str),
        outputs_root=Path(revisi_root_str),
    )


def load_cached_kd_bundle() -> DashboardBundle:
    """Muat bundle 5 model KD + ablasi + statistik dengan invalidasi cache otomatis."""
    revisi_root = resolve_revisi_kp_root()
    bytetrack_root = resolve_bytetrack_root()
    return _load_kd_bundle_cached(
        str(revisi_root),
        str(bytetrack_root),
        _kd_bundle_fingerprint(revisi_root, bytetrack_root),
    )
