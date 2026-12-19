"""Small write-once helpers for reproducible notebook artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_complete_manifest(path: Path, *, status_key: str = "status") -> dict[str, Any] | None:
    """Load an existing complete artifact; refuse to overwrite an incomplete one."""
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get(status_key) != "complete":
        raise RuntimeError(
            f"Output exists but is not marked complete: {path}. "
            "Choose a new output path; existing files are preserved."
        )
    print(f"[SKIP] Reusing existing output: {path}")
    return payload


def refuse_partial_output_dir(output_dir: Path, marker_path: Path) -> None:
    """Prevent cleanup code from destroying files from an interrupted prior run."""
    if marker_path.is_file():
        return
    if output_dir.is_dir() and any(output_dir.iterdir()):
        raise RuntimeError(
            f"Output directory contains files but has no completion marker: {output_dir}. "
            "Choose a new output directory; existing files are preserved."
        )


def savefig_once(fig: Any, path: Path, **kwargs: Any) -> Path:
    """Save a figure only when its destination does not already exist."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        print(f"[SKIP] Preserving existing figure: {path}")
        return path
    fig.savefig(path, **kwargs)
    return path


def write_text_once(path: Path, content: str, *, encoding: str = "utf-8") -> Path:
    """Write text only once; never replace an existing artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        print(f"[SKIP] Preserving existing file: {path}")
        return path
    with path.open("x", encoding=encoding, newline="") as handle:
        handle.write(content)
    return path


def write_dataframe_once(frame: Any, path: Path, **kwargs: Any) -> Path:
    """Write a pandas dataframe only when its destination does not exist."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        print(f"[SKIP] Preserving existing table: {path}")
        return path
    frame.to_csv(path, **kwargs)
    return path


def write_json_once(path: Path, payload: Any, *, indent: int = 2) -> Path:
    """Write JSON only once; stable current artifacts are left byte-for-byte alone."""
    return write_text_once(path, json.dumps(payload, indent=indent, ensure_ascii=False) + "\n")
