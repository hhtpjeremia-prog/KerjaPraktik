"""Helper ROI polygon, cropping konsisten, dan perceptual dHash untuk deduplikasi."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.config import DEDUP_HASH_SIZE, MAX_CROP_SIDE


def load_roi_config(roi_config_path: Path) -> dict:
    """Baca konfigurasi polygon ROI per kamera."""
    if not roi_config_path.exists():
        raise FileNotFoundError(f"Konfigurasi ROI tidak ditemukan: {roi_config_path}")
    return json.loads(roi_config_path.read_text(encoding="utf-8"))


def resolve_roi_polygon(
    roi_entry: dict | None, frame_width: int, frame_height: int
) -> list[list[int]] | None:
    if not roi_entry:
        return None
    points = roi_entry.get("polygon")
    if not points or len(points) < 3:
        return None
    return [
        [min(max(int(pt[0]), 0), frame_width), min(max(int(pt[1]), 0), frame_height)]
        for pt in points
    ]


def crop_to_polygon(frame_image: Image.Image, polygon_points: list[list[int]]) -> Image.Image:
    xs = [pt[0] for pt in polygon_points]
    ys = [pt[1] for pt in polygon_points]
    x1, y1 = max(0, min(xs)), max(0, min(ys))
    x2, y2 = min(frame_image.size[0], max(xs)), min(frame_image.size[1], max(ys))
    if x2 <= x1 or y2 <= y1:
        return frame_image.convert("RGB").copy()
    cropped = frame_image.convert("RGB").crop((x1, y1, x2, y2))
    local_pts = [(pt[0] - x1, pt[1] - y1) for pt in polygon_points]
    mask = Image.new("L", cropped.size, 0)
    ImageDraw.Draw(mask).polygon(local_pts, fill=255)
    canvas = Image.new("RGB", cropped.size, (0, 0, 0))
    canvas.paste(cropped, mask=mask)
    return canvas


def build_roi_crop(
    frame_image: Image.Image,
    roi_entry: dict | None,
    max_side: int = MAX_CROP_SIDE,
) -> tuple[Image.Image, int, int, float]:
    """Crop frame ke polygon ROI dan kembalikan `(crop_image, offset_x, offset_y, scale)`."""
    width, height = frame_image.size
    polygon = resolve_roi_polygon(roi_entry, width, height)
    if polygon is not None:
        cropped = crop_to_polygon(frame_image, polygon)
        offset_x = max(0, min(pt[0] for pt in polygon))
        offset_y = max(0, min(pt[1] for pt in polygon))
    else:
        cropped = frame_image.convert("RGB").copy()
        offset_x, offset_y = 0, 0

    pre_width = cropped.size[0]
    resized = cropped.copy()
    resized.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    scale = resized.size[0] / pre_width if pre_width else 1.0
    return resized, offset_x, offset_y, scale


def difference_hash(gray_image: np.ndarray, hash_size: tuple[int, int] = DEDUP_HASH_SIZE) -> int:
    """Hitung 64-bit dHash untuk deteksi frame near-duplicate."""
    pil_gray = Image.fromarray(np.asarray(gray_image, dtype=np.uint8)).convert("L")
    resized = np.asarray(pil_gray.resize(hash_size, Image.Resampling.LANCZOS), dtype=np.int16)
    diff = resized[:, 1:] >= resized[:, :-1]
    return sum(1 << i for i, bit in enumerate(diff.reshape(-1)) if bit)


def hamming_distance(hash_a: int, hash_b: int) -> int:
    return (int(hash_a) ^ int(hash_b)).bit_count()


def compute_ssim(gray_a: np.ndarray, gray_b: np.ndarray, *, resize_to: tuple[int, int] = (160, 120)) -> float:
    """Hitung Structural Similarity Index (SSIM; Wang et al. 2004) antar dua citra grayscale.

    Digunakan sebagai metrik pendukung dHash pada NB02 agar frame yang secara struktural hampir
    identik (mis. lampu lalu lintas berhenti / kamera statis malam hari) tersaring bersih.
    """
    import cv2

    a = cv2.resize(np.asarray(gray_a, dtype=np.float64), resize_to, interpolation=cv2.INTER_AREA)
    b = cv2.resize(np.asarray(gray_b, dtype=np.float64), resize_to, interpolation=cv2.INTER_AREA)

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu_a = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(b, (11, 11), 1.5)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b

    sigma_a2 = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu_a2
    sigma_b2 = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu_b2
    sigma_ab = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu_ab

    numerator = (2.0 * mu_ab + c1) * (2.0 * sigma_ab + c2)
    denominator = (mu_a2 + mu_b2 + c1) * (sigma_a2 + sigma_b2 + c2)
    ssim_map = numerator / np.maximum(denominator, 1e-12)
    return float(np.clip(ssim_map.mean(), -1.0, 1.0))
