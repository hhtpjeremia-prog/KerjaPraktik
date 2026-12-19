"""Generate Wave 1 clean presentation figures in Laporan_KP_Jeremia/presentasi/."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon as MplPolygon
from matplotlib.ticker import FuncFormatter
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

PRESENTASI_DIR = Path(__file__).resolve().parent
BASE_DIR = PRESENTASI_DIR.parent
REPO_ROOT = BASE_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import DEDUP_HAMMING_THRESHOLD, DEDUP_HASH_SIZE, ProjectPaths
from src.data.gold_dataset import load_all_gold_frames
from src.data.roi import (
    build_roi_crop,
    compute_ssim,
    difference_hash,
    hamming_distance,
    load_roi_config,
    resolve_roi_polygon,
)

DATASETS_DIR = BASE_DIR / "datasets"
FIGURES_DIR = DATASETS_DIR / "figures"
LOGBOOK_DIR = BASE_DIR / "Dokumentasi" / "Logbook"
ROI_CONFIG_PATH = REPO_ROOT / "data" / "config" / "roi_config.json"
MANIFEST_PATH = DATASETS_DIR / "dataset_bundle_manifest.json"

# Big-3 Consulting palette (matching build_slide_deck.py)
PRUSSIAN_INK = "#10243E"
SIGNAL_AMBER = "#C86D1F"
STEEL_BLUE = "#285D78"
EMERALD = "#1E6B52"
TEST_PURPLE = "#5B3E7A"
WARM_ALABASTER = "#F8F7F4"
PURE_PAPER = "#FFFFFF"
CHARCOAL_BODY = "#2D3748"
MUTED_CAPTION = "#5A6577"
HAIRLINE = "#DCE1E7"
INK_BLACK = "#111827"
SLATE_GRAY = "#4B5563"
CARD_HDR_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"

# Representative frames (verified present across all required stages)
TRAINVAL_ROWS = [
    {
        "camera_id": "bogor-kab-bappenda1",
        "label": "Bappenda 1",
        "split": "train",
        "split_badge": "TRAIN",
        "split_color": STEEL_BLUE,
        "stem": "atcs_bogor-kab-bappenda1_20261002_185759_frame_000078",
        "box_note": "10S · 4TS (14 box)",
    },
    {
        "camera_id": "bogor-kab-bappenda3",
        "label": "Bappenda 3",
        "split": "train",
        "split_badge": "TRAIN",
        "split_color": STEEL_BLUE,
        "stem": "atcs_bogor-kab-bappenda3_20261002_191842_frame_002994",
        "box_note": "14S · 8TS (22 box)",
    },
    {
        "camera_id": "bogor-kab-pemda2",
        "label": "Pemda 2",
        "split": "val",
        "split_badge": "VAL",
        "split_color": SIGNAL_AMBER,
        "stem": "atcs_bogor-kab-pemda2_20261002_193906_frame_006984",
        "box_note": "13S · 8TS (21 box)",
    },
]

TEST_ROWS = [
    {
        "camera_id": "bogor-kab-bappenda2",
        "label": "Bappenda 2",
        "split": "test",
        "split_badge": "TEST · WAVE 0",
        "split_color": TEST_PURPLE,
        "stem": "atcs_bogor-kab-bappenda2_20261002_190817_frame_007727",
        "box_note": "6S · 14TS (20 box)",
    },
    {
        "camera_id": "bogor-kab-pdam2",
        "label": "PDAM 2",
        "split": "test",
        "split_badge": "TEST · WAVE 0",
        "split_color": TEST_PURPLE,
        "stem": "atcs_bogor-kab-pdam2_20261002_192854_frame_011938",
        "box_note": "15S · 11TS (26 box)",
    },
]


def enhance_for_projector(rgb_img: np.ndarray, gamma: float = 1.38) -> np.ndarray:
    """Lift night-CCTV shadow/midtone brightness and crispness for bright projectors."""
    arr = np.clip(rgb_img.astype(np.float32) / 255.0, 0.0, 1.0)
    lifted = np.power(arr, 1.0 / max(gamma, 0.1))
    # Gentle highlight-anchored stretch that keeps pure-black ROI masks at 0
    hi = float(np.percentile(lifted, 99.5))
    if hi > 0.25:
        lifted = np.clip(lifted / max(hi, 0.88), 0.0, 1.0)
    u8 = np.clip(lifted * 255.0 + 0.5, 0, 255).astype(np.uint8)
    blur = cv2.GaussianBlur(u8, (0, 0), sigmaX=1.0)
    return cv2.addWeighted(u8, 1.18, blur, -0.18, 0)


def _in_to_px(val_in: float, dpi: float = 200.0) -> int:
    """Convert inches to pixel coordinates at the given DPI."""
    return int(round(val_in * dpi))


def _rounded_mask(width: int, height: int, radius: int) -> Image.Image:
    """Create an anti-aliased 2x-supersampled rounded rectangle alpha mask."""
    scale = 2
    mask = Image.new("L", (width * scale, height * scale), 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle(
        [0, 0, width * scale - 1, height * scale - 1],
        radius=radius * scale,
        fill=255,
    )
    return mask.resize((width, height), Image.Resampling.LANCZOS)


def _rounded_border_overlay(
    width: int,
    height: int,
    radius: int,
    border_rgba: tuple[int, int, int, int],
    border_width: int,
) -> Image.Image:
    """Create an anti-aliased 2x-supersampled rounded-rect hairline border RGBA layer."""
    scale = 2
    layer = Image.new("RGBA", (width * scale, height * scale), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    draw.rounded_rectangle(
        [0, 0, width * scale - 1, height * scale - 1],
        radius=radius * scale,
        outline=border_rgba,
        width=max(1, border_width * scale),
    )
    return layer.resize((width, height), Image.Resampling.LANCZOS)


def _build_diskominfo_base_bg(width: int = 2667, height: int = 1500) -> Image.Image:
    """Build bright 2667x1500 Diskominfo facade background with sign centered in x=6.05..8.00 in."""
    gedung_path = PRESENTASI_DIR / "fig" / "Foto-Gedung-Diskominfo.jpeg"
    if not gedung_path.is_file():
        raise FileNotFoundError(f"Missing Diskominfo building image: {gedung_path}")
    with Image.open(gedung_path) as gim:
        grgb = ImageOps.exif_transpose(gim).convert("RGB")

    scaled_w = int(round(grgb.width * (height / grgb.height)))
    grgb = grgb.resize((scaled_w, height), Image.Resampling.LANCZOS)

    # Place "DISKOMINFO" + crest (at ~34.25% width) centered in open corridor x=6.05..8.00 in (~7.03 in)
    sign_center_in_img = int(round(scaled_w * 0.3425))
    x_place = _in_to_px(7.03) - sign_center_in_img

    canvas = Image.new("RGB", (width, height), (140, 185, 232))
    if x_place > 0:
        # Seamless 1:1 horizontal mirror extension on the far left (exact C0 continuity at x_place)
        ext_left = grgb.crop((0, 0, x_place, height)).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        canvas.paste(ext_left, (0, 0))
    canvas.paste(grgb, (x_place, 0))
    return canvas


def _apply_frosted_bento_panel(
    canvas: Image.Image,
    bg_blurred: Image.Image,
    box_in: tuple[float, float, float, float],
    radius: int = 26,
    fill_rgba: tuple[int, int, int, int] = (248, 251, 255, 212),
    border_rgba: tuple[int, int, int, int] = (255, 255, 255, 235),
    border_width: int = 2,
) -> Image.Image:
    """Composite a true optical frosted-glass rounded bento box with soft drop shadow."""
    x0, y0, x1, y1 = (_in_to_px(v) for v in box_in)
    w, h = x1 - x0, y1 - y0
    mask = _rounded_mask(w, h, radius)

    # Soft ambient drop shadow
    pad = 44
    shadow_patch = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow_patch)
    sdraw.rounded_rectangle(
        [pad, pad + 8, pad + w - 1, pad + h + 8 - 1],
        radius=radius,
        fill=(14, 30, 54, 58),
    )
    shadow_patch = shadow_patch.filter(ImageFilter.GaussianBlur(radius=16))
    canvas.alpha_composite(shadow_patch, (x0 - pad, y0 - pad))

    # Optical frosted glass: blurred underlying building + translucent cool-white tint
    blur_crop = bg_blurred.crop((x0, y0, x1, y1)).convert("RGBA")
    tint = Image.new("RGBA", (w, h), fill_rgba)
    frosted = Image.alpha_composite(blur_crop, tint)
    frosted.putalpha(mask)
    canvas.alpha_composite(frosted, (x0, y0))

    # Crisp bright white-glass hairline border
    border = _rounded_border_overlay(w, h, radius, border_rgba, border_width)
    canvas.alpha_composite(border, (x0, y0))
    return canvas


def _fit_crop_rgb(
    path: Path,
    target_w: int,
    target_h: int,
    crop_frac: tuple[float, float, float, float] | None = None,
) -> Image.Image:
    """Load photo with EXIF orientation, optional normalized crop, and center-crop to target AR."""
    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
    if crop_frac is not None:
        w0, h0 = rgb.size
        x0f, y0f, x1f, y1f = crop_frac
        rgb = rgb.crop((int(w0 * x0f), int(h0 * y0f), int(w0 * x1f), int(h0 * y1f)))
    src_w, src_h = rgb.size
    target_ar = target_w / target_h
    src_ar = src_w / src_h
    if src_ar > target_ar:
        new_w = int(round(src_h * target_ar))
        x0 = (src_w - new_w) // 2
        rgb = rgb.crop((x0, 0, x0 + new_w, src_h))
    elif src_ar < target_ar:
        new_h = int(round(src_w / target_ar))
        y0 = max(0, int((src_h - new_h) * 0.38))  # bias slightly upward to keep heads/screens
        rgb = rgb.crop((0, y0, src_w, y0 + new_h))
    return rgb.resize((target_w, target_h), Image.Resampling.LANCZOS)


def _draw_amber_tape(
    card: Image.Image,
    cx: float,
    cy: float,
    tape_w: int = 58,
    tape_h: int = 18,
    angle_deg: float = -35.0,
) -> None:
    """Alpha-composite a translucent amber masking-tape strip centered at (cx, cy) on card."""
    patch_sz = max(tape_w, tape_h) * 2
    tape = Image.new("RGBA", (patch_sz, patch_sz), (0, 0, 0, 0))
    tdraw = ImageDraw.Draw(tape)
    x0 = (patch_sz - tape_w) // 2
    y0 = (patch_sz - tape_h) // 2
    tdraw.rounded_rectangle(
        [x0, y0, x0 + tape_w, y0 + tape_h],
        radius=3,
        fill=(224, 158, 68, 152),
        outline=(248, 214, 148, 165),
        width=1,
    )
    rotated = tape.rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=False)
    card.alpha_composite(rotated, (int(round(cx - patch_sz / 2)), int(round(cy - patch_sz / 2))))


def _apply_polaroid_tile(
    canvas: Image.Image,
    photo_path: Path,
    center_in: tuple[float, float],
    size_in: tuple[float, float],
    angle_deg: float,
    crop_frac: tuple[float, float, float, float] | None = None,
    tape_corners: tuple[str, ...] = ("tl", "tr"),
    dpi: float = 200.0,
) -> Image.Image:
    """Composite a tilted cream-framed polaroid photo with amber corner tape & soft drop shadow."""
    if not photo_path.is_file():
        raise FileNotFoundError(f"Missing photo for polaroid gallery: {photo_path}")

    scale = dpi / 200.0
    card_w = _in_to_px(size_in[0], dpi=dpi)
    card_h = _in_to_px(size_in[1], dpi=dpi)
    pad_side = int(round(14 * scale))
    pad_top = int(round(14 * scale))
    pad_bottom = int(round(36 * scale))
    photo_w = max(20, card_w - 2 * pad_side)
    photo_h = max(20, card_h - pad_top - pad_bottom)

    # Build unrotated polaroid card on transparent canvas with margin for tape overhang
    overhang = int(round(18 * scale))
    base_w = card_w + 2 * overhang
    base_h = card_h + 2 * overhang
    card = Image.new("RGBA", (base_w, base_h), (0, 0, 0, 0))

    # Cream polaroid body with subtle warm outline
    rad = max(4, int(round(6 * scale)))
    body_mask = _rounded_mask(card_w, card_h, radius=rad)
    body = Image.new("RGBA", (card_w, card_h), (250, 246, 237, 255))
    body.putalpha(body_mask)
    card.alpha_composite(body, (overhang, overhang))
    body_border = _rounded_border_overlay(card_w, card_h, rad, (218, 208, 190, 235), max(1, int(round(2 * scale))))
    card.alpha_composite(body_border, (overhang, overhang))

    # Fitted photo inside polaroid window
    photo = _fit_crop_rgb(photo_path, photo_w, photo_h, crop_frac=crop_frac).convert("RGBA")
    px0, py0 = overhang + pad_side, overhang + pad_top
    card.alpha_composite(photo, (px0, py0))
    pdraw = ImageDraw.Draw(card)
    pdraw.rectangle(
        [px0, py0, px0 + photo_w - 1, py0 + photo_h - 1],
        outline=(206, 196, 178, 190),
        width=1,
    )

    # Translucent amber tape strips on selected top corners (staying off faces)
    tape_w = int(round(52 * scale))
    tape_h = int(round(16 * scale))
    tape_dx = int(round(20 * scale))
    tape_dy = int(round(12 * scale))
    if "tl" in tape_corners:
        _draw_amber_tape(card, overhang + tape_dx, overhang + tape_dy, tape_w=tape_w, tape_h=tape_h, angle_deg=34.0)
    if "tr" in tape_corners:
        _draw_amber_tape(card, overhang + card_w - tape_dx, overhang + tape_dy, tape_w=tape_w, tape_h=tape_h, angle_deg=-34.0)

    # Rotate card gently
    rotated_card = card.rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=True)
    rw, rh = rotated_card.size

    # Soft drop shadow derived directly from rotated card alpha
    alpha = rotated_card.getchannel("A")
    shadow_pad = int(round(36 * scale))
    shadow_alpha = Image.new("L", (rw + 2 * shadow_pad, rh + 2 * shadow_pad), 0)
    shadow_alpha.paste(alpha, (shadow_pad, shadow_pad))
    shadow_alpha = shadow_alpha.point(lambda p: int(p * 0.32)).filter(ImageFilter.GaussianBlur(radius=14 * scale))
    shadow_rgba = Image.new("RGBA", shadow_alpha.size, (12, 24, 44, 255))
    shadow_rgba.putalpha(shadow_alpha)

    dest_x = _in_to_px(center_in[0], dpi=dpi) - rw // 2
    dest_y = _in_to_px(center_in[1], dpi=dpi) - rh // 2
    canvas.alpha_composite(
        shadow_rgba,
        (dest_x - shadow_pad + int(round(5 * scale)), dest_y - shadow_pad + int(round(9 * scale))),
    )
    canvas.alpha_composite(rotated_card, (dest_x, dest_y))
    return canvas


def generate_cover_flashback_bg(out_path: Path) -> None:
    """Generate 2667x1500 Frosted Glass Bento cover background on unobstructed Diskominfo facade."""
    W, H = 2667, 1500
    bg_base = _build_diskominfo_base_bg(W, H)
    bg_blurred = bg_base.filter(ImageFilter.GaussianBlur(radius=20))
    canvas = bg_base.convert("RGBA")

    # Left-Side 3 Frosted Glass Bento Boxes (x=0.45..6.00 in), leaving full Diskominfo building unobstructed on right
    left_boxes = [
        ((0.45, 0.35, 6.00, 1.20), 26),  # Box 1 (Top-Left): Logos & Kicker
        ((0.45, 1.35, 6.00, 4.95), 28),  # Box 2 (Middle-Left): Main Title & Quote
        ((0.45, 5.10, 6.00, 7.05), 26),  # Box 3 (Bottom-Left): Identity, Instansi, Pembimbing
    ]
    for box_in, radius in left_boxes:
        canvas = _apply_frosted_bento_panel(canvas, bg_blurred, box_in, radius=radius)

    canvas.convert("RGB").save(out_path, format="PNG", dpi=(200, 200))


def _ensure_slide4_video_poster(poster_path: Path, frame_idx: int = 49) -> Path:
    """Extract a crisp representative frame from VID-20260727-WA0261.mp4 as the Slide 4 video poster."""
    video_path = PRESENTASI_DIR / "fig" / "VID-20260727-WA0261.mp4"
    if not video_path.is_file():
        raise FileNotFoundError(f"Missing Slide 4 video: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open Slide 4 video: {video_path}")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, bgr = cap.read()
    finally:
        cap.release()
    if not ok or bgr is None:
        raise RuntimeError(f"Cannot decode frame {frame_idx} from {video_path}")
    cv2.imwrite(str(poster_path), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return poster_path


def _compute_polaroid_photo_slot(
    center_in: tuple[float, float],
    size_in: tuple[float, float],
    canvas_w_in: float = 5.15,
    canvas_h_in: float = 5.65,
    dpi: float = 220.0,
) -> tuple[float, float, float, float]:
    """Return exact normalized (x, y, w, h) of an unrotated 0-deg polaroid photo window."""
    W = _in_to_px(canvas_w_in, dpi=dpi)
    H = _in_to_px(canvas_h_in, dpi=dpi)
    scale = dpi / 200.0
    card_w = _in_to_px(size_in[0], dpi=dpi)
    card_h = _in_to_px(size_in[1], dpi=dpi)
    pad_side = int(round(14 * scale))
    pad_top = int(round(14 * scale))
    pad_bottom = int(round(36 * scale))
    photo_w = max(20, card_w - 2 * pad_side)
    photo_h = max(20, card_h - pad_top - pad_bottom)
    overhang = int(round(18 * scale))
    base_w = card_w + 2 * overhang
    base_h = card_h + 2 * overhang
    dest_x = _in_to_px(center_in[0], dpi=dpi) - base_w // 2
    dest_y = _in_to_px(center_in[1], dpi=dpi) - base_h // 2
    vx0 = dest_x + overhang + pad_side
    vy0 = dest_y + overhang + pad_top
    return (vx0 / W, vy0 / H, photo_w / W, photo_h / H)


SLIDE4_SLOT_CARDS: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
    "rapat": ((1.48, 0.99), (2.22, 1.54)),
    "excel_pie": ((3.70, 0.99), (2.24, 1.54)),
    "excel_bar": ((1.46, 4.72), (2.20, 1.56)),
    "video": ((3.84, 2.82), (1.35, 2.40)),
}

SLIDE4_MEDIA_SLOTS: dict[str, tuple[float, float, float, float]] = {
    key: _compute_polaroid_photo_slot(center_in, size_in)
    for key, (center_in, size_in) in SLIDE4_SLOT_CARDS.items()
}


def _find_ffmpeg_exe() -> str | None:
    """Locate ffmpeg via imageio_ffmpeg or system PATH."""
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return exe
    except Exception:
        pass
    return shutil.which("ffmpeg")


def _count_audio_streams(video_path: Path, ffmpeg_exe: str | None) -> int:
    """Return number of audio streams reported by ffmpeg (0 if none)."""
    if not ffmpeg_exe:
        return 0
    proc = subprocess.run(
        [ffmpeg_exe, "-i", str(video_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    return sum(1 for line in proc.stderr.splitlines() if "Audio:" in line)


def generate_slide4_muted_video(out_path: Path) -> Path:
    """Create muted copy of VID-20260727-WA0261.mp4 with 0 audio streams."""
    src_path = PRESENTASI_DIR / "fig" / "VID-20260727-WA0261.mp4"
    if not src_path.is_file():
        raise FileNotFoundError(f"Missing Slide 3/4 video: {src_path}")
    ffmpeg_exe = _find_ffmpeg_exe()
    if ffmpeg_exe:
        subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-i",
                str(src_path),
                "-c:v",
                "copy",
                "-an",
                "-movflags",
                "+faststart",
                str(out_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        n_audio = _count_audio_streams(out_path, ffmpeg_exe)
        if n_audio != 0:
            raise RuntimeError(f"Expected 0 audio streams in {out_path}, found {n_audio}")
        return out_path

    # OpenCV fallback (VideoWriter produces video-only MP4 with 0 audio streams)
    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {src_path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 28.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                writer.write(frame)
        finally:
            writer.release()
    finally:
        cap.release()
    return out_path


def _save_looping_gif(frames: list[Image.Image], out_path: Path, duration_ms: int) -> Path:
    """Quantize and save RGB PIL frames as a compact, smooth looping GIF."""
    if not frames:
        raise ValueError(f"No frames to save for {out_path}")
    q_frames = [
        fr.convert("RGB").quantize(colors=160, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG)
        for fr in frames
    ]
    q_frames[0].save(
        out_path,
        format="GIF",
        save_all=True,
        append_images=q_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return out_path


def generate_slide4_rapat_gif(out_path: Path) -> Path:
    """Create ~360px 8fps 3.75s looping GIF clip from VID_20260727_091216.mp4 without letterbox bars."""
    vid_path = LOGBOOK_DIR / "VID_20260727_091216.mp4"
    if not vid_path.is_file():
        raise FileNotFoundError(f"Missing rapat video: {vid_path}")

    _, _, sw, sh = SLIDE4_MEDIA_SLOTS["rapat"]
    slot_ar = (sw * 5.15) / (sh * 5.65)
    target_w = 360
    target_h = int(round(target_w / slot_ar))

    cap = cv2.VideoCapture(str(vid_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open rapat video: {vid_path}")
    frames: list[Image.Image] = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 27.28
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        start_sec = 6.2
        clip_sec = 3.75
        out_fps = 8.0
        n_out = int(round(clip_sec * out_fps))
        for k in range(n_out):
            t_sec = start_sec + k / out_fps
            idx = min(total_frames - 1, max(0, int(round(t_sec * fps))))
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            # Crop out top/bottom letterbox bars (active region y=280..1880 on 3840x2160)
            rgb = cv2.cvtColor(bgr[280:1880, :, :], cv2.COLOR_BGR2RGB)
            sh_crop, sw_crop = rgb.shape[:2]
            crop_w = min(sw_crop, int(round(sh_crop * slot_ar)))
            x0 = (sw_crop - crop_w) // 2
            pil_fr = Image.fromarray(rgb[:, x0 : x0 + crop_w]).resize(
                (target_w, target_h), Image.Resampling.LANCZOS
            )
            frames.append(pil_fr)
    finally:
        cap.release()

    return _save_looping_gif(frames, out_path, duration_ms=125)


def _generate_ken_burns_gif(
    img_path: Path,
    out_path: Path,
    start_box: tuple[float, float, float, float],
    end_box: tuple[float, float, float, float],
    slot_key: str,
    target_w: int = 360,
    n_frames: int = 20,
    duration_ms: int = 120,
) -> Path:
    """Create a seamless cosine-eased Ken Burns pan-zoom GIF matching target polaroid slot AR."""
    if not img_path.is_file():
        raise FileNotFoundError(f"Missing Ken Burns source image: {img_path}")
    _, _, sw, sh = SLIDE4_MEDIA_SLOTS[slot_key]
    slot_ar = (sw * 5.15) / (sh * 5.65)
    target_h = int(round(target_w / slot_ar))

    with Image.open(img_path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
    W, H = rgb.size

    frames: list[Image.Image] = []
    for i in range(n_frames):
        # Periodic 0 -> 1 -> 0 cosine ease so final frame loops seamlessly to frame 0
        alpha = 0.5 * (1.0 - math.cos(2.0 * math.pi * i / n_frames))
        bx0 = (start_box[0] + alpha * (end_box[0] - start_box[0])) * W
        by0 = (start_box[1] + alpha * (end_box[1] - start_box[1])) * H
        bx1 = (start_box[2] + alpha * (end_box[2] - start_box[2])) * W
        by1 = (start_box[3] + alpha * (end_box[3] - start_box[3])) * H

        cx = 0.5 * (bx0 + bx1)
        cy = 0.5 * (by0 + by1)
        bw = bx1 - bx0
        bh = by1 - by0
        if bw / bh > slot_ar:
            bh = bw / slot_ar
        else:
            bw = bh * slot_ar
        bw = min(bw, float(W))
        bh = min(bh, float(H))
        if bw / bh > slot_ar:
            bw = bh * slot_ar
        else:
            bh = bw / slot_ar

        x0 = max(0.0, min(W - bw, cx - bw / 2.0))
        y0 = max(0.0, min(H - bh, cy - bh / 2.0))
        crop = rgb.crop((int(round(x0)), int(round(y0)), int(round(x0 + bw)), int(round(y0 + bh))))
        frames.append(crop.resize((target_w, target_h), Image.Resampling.LANCZOS))

    return _save_looping_gif(frames, out_path, duration_ms=duration_ms)


def generate_slide4_excel_pie_gif(out_path: Path) -> Path:
    """Create smooth 20-frame Ken Burns GIF highlighting the 4 Excel pie charts."""
    return _generate_ken_burns_gif(
        img_path=BASE_DIR / "review_annotasi_02" / "assets" / "dashboard_laptop_0714.jpg",
        out_path=out_path,
        start_box=(0.35, 0.31, 0.84, 0.89),
        end_box=(0.40, 0.35, 0.78, 0.85),
        slot_key="excel_pie",
        target_w=360,
        n_frames=20,
        duration_ms=120,
    )


def generate_slide4_excel_bar_gif(out_path: Path) -> Path:
    """Create smooth 20-frame Ken Burns GIF highlighting the Excel survey bar charts."""
    return _generate_ken_burns_gif(
        img_path=LOGBOOK_DIR / "1795766545008.jpg",
        out_path=out_path,
        start_box=(0.00, 0.355, 0.66, 0.600),
        end_box=(0.04, 0.375, 0.61, 0.575),
        slot_key="excel_bar",
        target_w=360,
        n_frames=20,
        duration_ms=120,
    )


def _extract_gif_first_frame(gif_path: Path, fallback_path: Path) -> Path:
    """Return path to use as static poster inside polaroid frame (PNG preview of frame 0 if GIF exists)."""
    if gif_path.is_file():
        preview_path = gif_path.with_suffix(".frame0.png")
        with Image.open(gif_path) as gim:
            gim.seek(0)
            gim.convert("RGB").save(preview_path, format="PNG")
        return preview_path
    return fallback_path


def generate_slide4_polaroids(out_path: Path) -> dict[str, tuple[float, float, float, float]]:
    """Generate 5.15x5.65 in @ 220 DPI polaroid gallery & export SLIDE4_MEDIA_SLOTS."""
    DPI = 220.0
    W = _in_to_px(5.15, dpi=DPI)
    H = _in_to_px(5.65, dpi=DPI)
    canvas = Image.new("RGBA", (W, H), (244, 247, 250, 255))

    fig_dir = PRESENTASI_DIR / "fig"
    poster_path = _ensure_slide4_video_poster(PRESENTASI_DIR / "slide4_video_poster.jpg", frame_idx=49)

    rapat_gif = PRESENTASI_DIR / "slide4_rapat.gif"
    pie_gif = PRESENTASI_DIR / "slide4_excel_pie.gif"
    bar_gif = PRESENTASI_DIR / "slide4_excel_bar.gif"
    temp_previews: list[Path] = []
    if rapat_gif.is_file():
        rapat_img = _extract_gif_first_frame(rapat_gif, LOGBOOK_DIR / "1795766546938.jpg")
        rapat_crop = None
        temp_previews.append(rapat_img)
    else:
        rapat_img = LOGBOOK_DIR / "1795766546938.jpg"
        rapat_crop = (0.54, 0.26, 1.00, 0.87)

    if pie_gif.is_file():
        pie_img = _extract_gif_first_frame(pie_gif, PRESENTASI_DIR / "excel_dashboard_pie.jpg")
        pie_crop = None
        temp_previews.append(pie_img)
    else:
        pie_img = PRESENTASI_DIR / "excel_dashboard_pie.jpg"
        pie_crop = (0.22, 0.08, 0.98, 0.98)

    if bar_gif.is_file():
        bar_img = _extract_gif_first_frame(bar_gif, LOGBOOK_DIR / "1795766545008.jpg")
        bar_crop = None
        temp_previews.append(bar_img)
    else:
        bar_img = LOGBOOK_DIR / "1795766545008.jpg"
        bar_crop = (0.00, 0.355, 0.67, 0.605)

    # Draw the 2 tilted static polaroids first, then the 4 unrotated (0-deg) media slots
    # so all 4 GIF/video windows stay completely unobstructed for flush placement.
    polaroids = [
        (
            fig_dir / "IMG-20260819-WA0043.jpg",
            (1.56, 2.84),
            (2.38, 2.24),
            3.0,
            (0.05, 0.16, 0.95, 0.94),
            ("tr",),
            None,
        ),
        (
            fig_dir / "IMG-20260826-WA0004.jpg",
            (3.72, 4.72),
            (2.26, 1.58),
            4.8,
            (0.04, 0.04, 1.00, 0.88),
            ("tl", "tr"),
            None,
        ),
        (
            rapat_img,
            SLIDE4_SLOT_CARDS["rapat"][0],
            SLIDE4_SLOT_CARDS["rapat"][1],
            0.0,
            rapat_crop,
            ("tl", "tr"),
            "rapat",
        ),
        (
            pie_img,
            SLIDE4_SLOT_CARDS["excel_pie"][0],
            SLIDE4_SLOT_CARDS["excel_pie"][1],
            0.0,
            pie_crop,
            ("tr",),
            "excel_pie",
        ),
        (
            bar_img,
            SLIDE4_SLOT_CARDS["excel_bar"][0],
            SLIDE4_SLOT_CARDS["excel_bar"][1],
            0.0,
            bar_crop,
            ("tl", "tr"),
            "excel_bar",
        ),
        (
            poster_path,
            SLIDE4_SLOT_CARDS["video"][0],
            SLIDE4_SLOT_CARDS["video"][1],
            0.0,
            (0.0, 0.0, 1.0, 1.0),
            ("tl", "tr"),
            "video",
        ),
    ]
    for photo_path, center_in, size_in, angle_deg, crop_frac, tape_corners, slot_key in polaroids:
        canvas = _apply_polaroid_tile(
            canvas,
            photo_path,
            center_in,
            size_in,
            angle_deg,
            crop_frac=crop_frac,
            tape_corners=tape_corners,
            dpi=DPI,
        )
        if slot_key is not None:
            SLIDE4_MEDIA_SLOTS[slot_key] = _compute_polaroid_photo_slot(
                center_in, size_in, canvas_w_in=5.15, canvas_h_in=5.65, dpi=DPI
            )

    for tp in temp_previews:
        tp.unlink(missing_ok=True)

    canvas.convert("RGB").save(out_path, format="PNG", dpi=(220, 220))
    (PRESENTASI_DIR / "slide4_media_slots.json").write_text(
        json.dumps(SLIDE4_MEDIA_SLOTS, indent=2), encoding="utf-8"
    )
    print(f"[SLIDE4_MEDIA_SLOTS] {SLIDE4_MEDIA_SLOTS}")
    return dict(SLIDE4_MEDIA_SLOTS)


def generate_closing_glass_bg(out_path: Path) -> None:
    """Generate 2667x1500 single wide Bento + Terima Kasih band on Diskominfo facade."""
    W, H = 2667, 1500
    bg_base = _build_diskominfo_base_bg(W, H)
    bg_blurred = bg_base.filter(ImageFilter.GaussianBlur(radius=20))
    canvas = bg_base.convert("RGBA")

    closing_boxes = [
        ((0.75, 0.65, 12.58, 5.25), 28),  # Wide horizontal Frosted Glass Bento panel
        ((3.50, 5.55, 9.83, 6.80), 26),   # Clean Frosted Glass "Terima Kasih." band below
    ]
    for box_in, radius in closing_boxes:
        canvas = _apply_frosted_bento_panel(canvas, bg_blurred, box_in, radius=radius)

    canvas.convert("RGB").save(out_path, format="PNG", dpi=(200, 200))


def _draw_rounded_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    facecolor: str = PURE_PAPER,
    edgecolor: str = HAIRLINE,
    linewidth: float = 1.2,
    radius: float = 0.010,
    zorder: int = 2,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _load_yolo_boxes(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    """Parse normalized YOLO bounding boxes: (class_id, cx, cy, w, h)."""
    boxes: list[tuple[int, float, float, float, float]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        cx, cy, bw, bh = (float(v) for v in parts[1:5])
        boxes.append((cls_id, cx, cy, bw, bh))
    return boxes


def _extract_raw_full_frame(camera_id: str, stem: str) -> np.ndarray:
    """Extract the exact unmasked RGB full frame from data/raw/videos/*.mp4."""
    frame_idx = int(stem.rsplit("_frame_", 1)[1])
    videos_dir = REPO_ROOT / "data" / "raw" / "videos"
    matches = sorted(videos_dir.glob(f"*{camera_id}*.mp4"))
    if not matches:
        raise FileNotFoundError(f"No raw video matching *{camera_id}*.mp4 in {videos_dir}")
    cap = cv2.VideoCapture(str(matches[0]))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open raw video: {matches[0]}")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, bgr = cap.read()
    finally:
        cap.release()
    if not ok or bgr is None:
        raise RuntimeError(f"Cannot decode frame {frame_idx} from {matches[0]}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _roi_box_mapping(roi_poly: list[list[int]], full_w: int, full_h: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """Return ((offset_x, offset_y), (crop_w, crop_h)) mapping ROI-crop YOLO coords onto full frame."""
    xs = [pt[0] for pt in roi_poly]
    ys = [pt[1] for pt in roi_poly]
    x1 = max(0, min(xs))
    y1 = max(0, min(ys))
    x2 = min(full_w, max(xs))
    y2 = min(full_h, max(ys))
    return (x1, y1), (x2 - x1, y2 - y1)


def _load_enhanced_rgb(path: Path, gamma: float = 1.34) -> np.ndarray:
    with Image.open(path) as im:
        return enhance_for_projector(np.asarray(im.convert("RGB")), gamma=gamma)


def _fit_image_axes(
    fig,
    img_arr: np.ndarray,
    box_x: float,
    box_y: float,
    box_w: float,
    box_h: float,
    fig_w_in: float,
    fig_h_in: float,
    yolo_boxes: list[tuple[int, float, float, float, float]] | None = None,
    box_offset: tuple[int, int] = (0, 0),
    orig_size: tuple[int, int] | None = None,
    bbox_lw_pt: float = 0.85,
) -> None:
    """Place an image inside normalized figure box while preserving exact pixel aspect ratio."""
    px_h, px_w = img_arr.shape[:2]
    img_aspect = px_w / px_h
    box_w_in = box_w * fig_w_in
    box_h_in = box_h * fig_h_in
    box_aspect = box_w_in / box_h_in

    if img_aspect >= box_aspect:
        draw_w_in = box_w_in
        draw_h_in = box_w_in / img_aspect
    else:
        draw_h_in = box_h_in
        draw_w_in = box_h_in * img_aspect

    draw_w = draw_w_in / fig_w_in
    draw_h = draw_h_in / fig_h_in
    ax_x = box_x + (box_w - draw_w) / 2.0
    ax_y = box_y + (box_h - draw_h) / 2.0

    iax = fig.add_axes([ax_x, ax_y, draw_w, draw_h])
    iax.imshow(img_arr)
    if yolo_boxes:
        from matplotlib.patches import Rectangle
        ox, oy = box_offset
        ow, oh = orig_size if orig_size is not None else (px_w - ox, px_h - oy)
        for cls_id, cx, cy, bw, bh in yolo_boxes:
            x0 = (cx - bw / 2.0) * ow + ox
            y0 = (cy - bh / 2.0) * oh + oy
            rw = bw * ow
            rh = bh * oh
            edge_hex = "#22C55E" if cls_id == 0 else "#EF4444"
            iax.add_patch(
                Rectangle(
                    (x0, y0),
                    rw,
                    rh,
                    fill=False,
                    edgecolor=edge_hex,
                    linewidth=bbox_lw_pt,
                    zorder=5,
                )
            )
    iax.set_xticks([])
    iax.set_yticks([])
    for sp in iax.spines.values():
        sp.set_edgecolor(HAIRLINE)
        sp.set_linewidth(0.8)


def _draw_calm_header(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    *,
    pastel_bg: str,
    accent_hex: str,
    fontsize: float,
) -> None:
    """Draw a calm pastel header pill with a thin accent bottom stripe and dark ink text."""
    _draw_rounded_box(
        ax, x, y, w, h,
        facecolor=pastel_bg, edgecolor=accent_hex, linewidth=1.25, radius=0.008, zorder=2,
    )
    _draw_rounded_box(
        ax, x + 0.004, y + 0.003, w - 0.008, 0.007,
        facecolor=accent_hex, edgecolor=accent_hex, linewidth=0.0, radius=0.003, zorder=3,
    )
    ax.text(
        x + w / 2.0, y + h * 0.53,
        title, color=PRUSSIAN_INK,
        fontsize=fontsize,
        fontweight="bold",
        ha="center", va="center", linespacing=1.14, zorder=4,
    )


def generate_fig_bbox_5cam_trainval(out_path: Path) -> None:
    """Generate 3-row (Bappenda 1, Bappenda 3, Pemda 2) x 4-stage progression figure."""
    roi_cfg = load_roi_config(ROI_CONFIG_PATH)
    fig_w, fig_h = 12.35, 5.72
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=220, facecolor=PURE_PAPER)
    bg_ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    bg_ax.set_xlim(0.0, 1.0)
    bg_ax.set_ylim(0.0, 1.0)
    bg_ax.axis("off")

    cols = [
        ("1. Raw ROI (Tanpa BBox)", "#EEF2F7", "#4A6785"),
        ("2. Proposal Grounding DINO", "#FDF5EC", "#C9894B"),
        ("3. Koreksi Manual (HITL)", "#EDF4F8", "#4A7C96"),
        ("4. Dataset Final\n(Hijau: Standar | Merah: TidakStandar)", "#EEF6F2", "#47856D"),
    ]
    split_styles = {
        "train": ("#EAF1F6", STEEL_BLUE),
        "val": ("#FDF3E8", SIGNAL_AMBER),
    }

    margin_l = 0.005
    margin_r = 0.005
    badge_w = 0.106
    gap_badge = 0.007
    gap_x = 0.006
    grid_x0 = margin_l + badge_w + gap_badge
    col_w = (1.0 - grid_x0 - margin_r - (len(cols) - 1) * gap_x) / len(cols)

    header_y = 0.910
    header_h = 0.080
    top_gap = 0.008
    margin_b = 0.008
    gap_y = 0.010
    n_rows = len(TRAINVAL_ROWS)
    row_h = (header_y - top_gap - margin_b - (n_rows - 1) * gap_y) / n_rows

    # Left corner header
    _draw_rounded_box(
        bg_ax, margin_l, header_y, badge_w, header_h,
        facecolor=WARM_ALABASTER, edgecolor=HAIRLINE, linewidth=1.2, radius=0.008, zorder=2,
    )
    bg_ax.text(
        margin_l + badge_w / 2.0, header_y + header_h / 2.0,
        "KAMERA\n& SPLIT", color=PRUSSIAN_INK, fontsize=8.0, fontweight="bold",
        ha="center", va="center", linespacing=1.15, zorder=4,
    )

    # Column header pills (calm pastel + thin accent stripe + dark text)
    for c_idx, (col_title, pastel_bg, accent_hex) in enumerate(cols):
        cx = grid_x0 + c_idx * (col_w + gap_x)
        _draw_calm_header(
            bg_ax, cx, header_y, col_w, header_h, col_title,
            pastel_bg=pastel_bg, accent_hex=accent_hex,
            fontsize=8.1 if "\n" in col_title else 8.9,
        )

    # Rows
    for r_idx, row in enumerate(TRAINVAL_ROWS):
        ry = header_y - top_gap - (r_idx + 1) * row_h - r_idx * gap_y
        stem = row["stem"]
        split = row["split"]
        raw_p = DATASETS_DIR / "images" / split / f"{stem}.png"
        if not raw_p.is_file():
            raw_p = DATASETS_DIR / "images" / split / f"{stem}.jpg"
        fm_p = DATASETS_DIR / "overlay" / "overlay FM kedua" / split / f"{stem}.jpg"
        hitl_p = DATASETS_DIR / "overlay" / "overlay koreksi kedua" / split / f"{stem}.jpg"
        lbl_p = DATASETS_DIR / "labels" / split / f"{stem}.txt"

        for p in (raw_p, fm_p, hitl_p, lbl_p):
            if not p.is_file():
                raise FileNotFoundError(f"Missing Train/Val frame asset: {p}")

        raw_roi_img = _load_enhanced_rgb(raw_p, gamma=1.38)
        fm_full_img = _load_enhanced_rgb(fm_p, gamma=1.34)
        hitl_full_img = _load_enhanced_rgb(hitl_p, gamma=1.34)
        full_rgb = _extract_raw_full_frame(row["camera_id"], stem)
        full_h, full_w = full_rgb.shape[:2]
        final_full_img = enhance_for_projector(full_rgb, gamma=1.38)
        box_offset, crop_size = _roi_box_mapping(roi_cfg[row["camera_id"]]["polygon"], full_w, full_h)
        panels = [raw_roi_img, fm_full_img, hitl_full_img, final_full_img]
        yolo_boxes = _load_yolo_boxes(lbl_p)

        split_bg, split_acc = split_styles[split]
        # Camera badge card on the left
        _draw_rounded_box(
            bg_ax, margin_l, ry, badge_w, row_h,
            facecolor=WARM_ALABASTER, edgecolor=split_acc, linewidth=1.3, radius=0.009, zorder=2,
        )
        pill_h = 0.048
        pill_y = ry + row_h - pill_h - 0.014
        _draw_rounded_box(
            bg_ax, margin_l + 0.010, pill_y, badge_w - 0.020, pill_h,
            facecolor=split_bg, edgecolor=split_acc, linewidth=1.2, radius=0.006, zorder=3,
        )
        bg_ax.text(
            margin_l + badge_w / 2.0, pill_y + pill_h / 2.0,
            row["split_badge"], color=PRUSSIAN_INK, fontsize=7.6, fontweight="bold",
            ha="center", va="center", zorder=4,
        )
        bg_ax.text(
            margin_l + badge_w / 2.0, ry + row_h * 0.50,
            row["label"], color=PRUSSIAN_INK, fontsize=9.2, fontweight="bold",
            ha="center", va="center", zorder=4,
        )
        frame_short = stem.split("_")[-1]
        bg_ax.text(
            margin_l + badge_w / 2.0, ry + row_h * 0.22,
            f"frame_{frame_short}\n{row['box_note']}",
            color=MUTED_CAPTION, fontsize=7.0, ha="center", va="center", linespacing=1.24, zorder=4,
        )

        # 4 image cells
        for c_idx, (img_arr, (_, _, accent_hex)) in enumerate(zip(panels, cols)):
            cx = grid_x0 + c_idx * (col_w + gap_x)
            _draw_rounded_box(
                bg_ax, cx, ry, col_w, row_h,
                facecolor=WARM_ALABASTER, edgecolor=accent_hex, linewidth=1.05, radius=0.008, zorder=1,
            )
            pad_x = 0.002
            pad_y = 0.004
            _fit_image_axes(
                fig, img_arr,
                cx + pad_x, ry + pad_y, col_w - 2 * pad_x, row_h - 2 * pad_y,
                fig_w, fig_h,
                yolo_boxes=yolo_boxes if c_idx == 3 else None,
                box_offset=box_offset if c_idx == 3 else (0, 0),
                orig_size=crop_size if c_idx == 3 else None,
                bbox_lw_pt=0.80,
            )

    fig.savefig(out_path, dpi=220, facecolor=PURE_PAPER)
    plt.close(fig)


def _generate_bbox_cam_2x2(row: dict[str, str], out_path: Path) -> None:
    """Generate a large 12.13x5.65 in 2x2 progression figure for one Train/Val camera."""
    roi_cfg = load_roi_config(ROI_CONFIG_PATH)
    fig_w, fig_h = 12.13, 5.65
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=220, facecolor=PURE_PAPER)
    bg_ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    bg_ax.set_xlim(0.0, 1.0)
    bg_ax.set_ylim(0.0, 1.0)
    bg_ax.axis("off")

    stem = row["stem"]
    split = row["split"]
    raw_p = DATASETS_DIR / "images" / split / f"{stem}.png"
    if not raw_p.is_file():
        raw_p = DATASETS_DIR / "images" / split / f"{stem}.jpg"
    fm_p = DATASETS_DIR / "overlay" / "overlay FM kedua" / split / f"{stem}.jpg"
    hitl_p = DATASETS_DIR / "overlay" / "overlay koreksi kedua" / split / f"{stem}.jpg"
    lbl_p = DATASETS_DIR / "labels" / split / f"{stem}.txt"

    for p in (raw_p, fm_p, hitl_p, lbl_p):
        if not p.is_file():
            raise FileNotFoundError(f"Missing Train/Val frame asset: {p}")

    raw_roi_img = _load_enhanced_rgb(raw_p, gamma=1.38)
    fm_full_img = _load_enhanced_rgb(fm_p, gamma=1.34)
    hitl_full_img = _load_enhanced_rgb(hitl_p, gamma=1.34)
    full_rgb = _extract_raw_full_frame(row["camera_id"], stem)
    full_h, full_w = full_rgb.shape[:2]
    final_full_img = enhance_for_projector(full_rgb, gamma=1.38)
    box_offset, crop_size = _roi_box_mapping(roi_cfg[row["camera_id"]]["polygon"], full_w, full_h)
    yolo_boxes = _load_yolo_boxes(lbl_p)

    # Top metadata strip with consistent semantic split color badge (Train #285D78 / Val #C86D1F)
    margin_x = 0.006
    top_bar_h = 0.046
    top_bar_y = 0.946
    split_color = row["split_color"]
    split_bg = "#EAF1F6" if split == "train" else "#FDF3E8"
    _draw_rounded_box(
        bg_ax, margin_x, top_bar_y, 1.0 - 2 * margin_x, top_bar_h,
        facecolor=split_bg, edgecolor=split_color, linewidth=1.25, radius=0.007, zorder=2,
    )
    badge_w = 0.068
    badge_pad_x = 0.006
    badge_pad_y = 0.006
    _draw_rounded_box(
        bg_ax,
        margin_x + badge_pad_x,
        top_bar_y + badge_pad_y,
        badge_w,
        top_bar_h - 2 * badge_pad_y,
        facecolor=split_color,
        edgecolor=split_color,
        linewidth=0.0,
        radius=0.005,
        zorder=3,
    )
    bg_ax.text(
        margin_x + badge_pad_x + badge_w / 2.0,
        top_bar_y + top_bar_h / 2.0,
        row["split_badge"],
        color=PURE_PAPER,
        fontsize=8.3,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )
    frame_short = stem.split("_")[-1]
    split_title = "Train" if split == "train" else "Val"
    bg_ax.text(
        margin_x + badge_pad_x + badge_w + 0.012, top_bar_y + top_bar_h / 2.0,
        f"{row['label']} — {split_title} (frame_{frame_short})",
        color=INK_BLACK, fontsize=9.8, fontweight="bold", ha="left", va="center", zorder=4,
    )
    bg_ax.text(
        1.0 - margin_x - 0.012, top_bar_y + top_bar_h / 2.0,
        f"Anotasi Final: {row['box_note']}  ·  Resolusi Full Frame: {full_w}×{full_h}",
        color=SLATE_GRAY, fontsize=8.6, fontweight="bold", ha="right", va="center", zorder=4,
    )

    gap_x = 0.010
    gap_y = 0.014
    top_gap = 0.010
    margin_b = 0.008
    card_w = (1.0 - 2 * margin_x - gap_x) / 2.0
    card_h = (top_bar_y - top_gap - margin_b - gap_y) / 2.0
    card_hdr_h = 0.052

    panels = [
        (0, 0, "1. Raw ROI (Tanpa BBox)", raw_roi_img, False),
        (0, 1, "2. Proposal Grounding DINO", fm_full_img, False),
        (1, 0, "3. Koreksi Manual (HITL)", hitl_full_img, False),
        (1, 1, "4. Dataset Final (Full Frame · Hijau: Standar | Merah: TidakStandar)", final_full_img, True),
    ]

    for r_idx, c_idx, title, img_arr, draw_boxes in panels:
        cx = margin_x + c_idx * (card_w + gap_x)
        cy = top_bar_y - top_gap - (r_idx + 1) * card_h - r_idx * gap_y

        # Outer card shell
        _draw_rounded_box(
            bg_ax, cx, cy, card_w, card_h,
            facecolor=PURE_PAPER, edgecolor=CARD_BORDER, linewidth=1.1, radius=0.008, zorder=1,
        )
        # Subtle #F8FAFC card header strip with clean #111827 text
        hdr_y = cy + card_h - card_hdr_h
        _draw_rounded_box(
            bg_ax, cx + 0.002, hdr_y, card_w - 0.004, card_hdr_h - 0.002,
            facecolor=CARD_HDR_BG, edgecolor=CARD_BORDER, linewidth=0.8, radius=0.006, zorder=2,
        )
        bg_ax.text(
            cx + 0.012, hdr_y + (card_hdr_h - 0.002) / 2.0,
            title, color=INK_BLACK, fontsize=8.8, fontweight="bold",
            ha="left", va="center", zorder=4,
        )

        pad_x = 0.005
        pad_y = 0.006
        img_y = cy + pad_y
        img_h = hdr_y - pad_y - img_y
        _fit_image_axes(
            fig, img_arr,
            cx + pad_x, img_y, card_w - 2 * pad_x, img_h,
            fig_w, fig_h,
            yolo_boxes=yolo_boxes if draw_boxes else None,
            box_offset=box_offset if draw_boxes else (0, 0),
            orig_size=crop_size if draw_boxes else None,
            bbox_lw_pt=1.05,
        )

    fig.savefig(out_path, dpi=220, facecolor=PURE_PAPER)
    plt.close(fig)


def generate_fig_bbox_cam_bappenda1(out_path: Path) -> None:
    """Generate 2x2 progression figure for Bappenda 1 (Train)."""
    _generate_bbox_cam_2x2(TRAINVAL_ROWS[0], out_path)


def generate_fig_bbox_cam_bappenda3(out_path: Path) -> None:
    """Generate 2x2 progression figure for Bappenda 3 (Train)."""
    _generate_bbox_cam_2x2(TRAINVAL_ROWS[1], out_path)


def generate_fig_bbox_cam_pemda2(out_path: Path) -> None:
    """Generate 2x2 progression figure for Pemda 2 (Val)."""
    _generate_bbox_cam_2x2(TRAINVAL_ROWS[2], out_path)


def generate_fig_bbox_5cam_test(out_path: Path) -> None:
    """Generate enlarged 12.13x5.25 in 2-row x 2-column Gold-only Test figure on full raw frames."""
    roi_cfg = load_roi_config(ROI_CONFIG_PATH)
    fig_w, fig_h = 12.13, 5.25
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=220, facecolor=PURE_PAPER)
    bg_ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    bg_ax.set_xlim(0.0, 1.0)
    bg_ax.set_ylim(0.0, 1.0)
    bg_ax.axis("off")

    cols = [
        "1. Raw (Full Frame)",
        "2. Wave 0 (Kurasi Manual HITL)\n(Full Frame · Hijau: Standar | Merah: TidakStandar)",
    ]

    margin_l = 0.006
    margin_r = 0.006
    badge_w = 0.140
    gap_badge = 0.009
    gap_x = 0.010
    grid_x0 = margin_l + badge_w + gap_badge
    col_w = (1.0 - grid_x0 - margin_r - gap_x) / 2.0

    header_y = 0.906
    header_h = 0.084
    top_gap = 0.010
    margin_b = 0.009
    gap_y = 0.014
    n_rows = len(TEST_ROWS)
    row_h = (header_y - top_gap - margin_b - (n_rows - 1) * gap_y) / n_rows

    _draw_rounded_box(
        bg_ax, margin_l, header_y, badge_w, header_h,
        facecolor="#F2EDF6", edgecolor=TEST_PURPLE, linewidth=1.25, radius=0.008, zorder=2,
    )
    bg_ax.text(
        margin_l + badge_w / 2.0, header_y + header_h / 2.0,
        "KAMERA TEST\n(WAVE 0 · HITL MANUAL)", color=TEST_PURPLE, fontsize=8.0, fontweight="bold",
        ha="center", va="center", linespacing=1.16, zorder=4,
    )

    for c_idx, col_title in enumerate(cols):
        cx = grid_x0 + c_idx * (col_w + gap_x)
        _draw_rounded_box(
            bg_ax, cx, header_y, col_w, header_h,
            facecolor=CARD_HDR_BG, edgecolor=CARD_BORDER, linewidth=1.1, radius=0.008, zorder=2,
        )
        bg_ax.text(
            cx + col_w / 2.0, header_y + header_h / 2.0,
            col_title, color=INK_BLACK,
            fontsize=8.3 if "\n" in col_title else 9.0,
            fontweight="bold", linespacing=1.18,
            ha="center", va="center", zorder=4,
        )

    for r_idx, row in enumerate(TEST_ROWS):
        ry = header_y - top_gap - (r_idx + 1) * row_h - r_idx * gap_y
        stem = row["stem"]
        split = row["split"]
        lbl_p = DATASETS_DIR / "labels" / split / f"{stem}.txt"
        if not lbl_p.is_file():
            raise FileNotFoundError(f"Missing Test label asset: {lbl_p}")

        full_rgb = _extract_raw_full_frame(row["camera_id"], stem)
        full_h, full_w = full_rgb.shape[:2]
        full_enh = enhance_for_projector(full_rgb, gamma=1.38)
        box_offset, crop_size = _roi_box_mapping(roi_cfg[row["camera_id"]]["polygon"], full_w, full_h)
        panels = [full_enh, full_enh]
        yolo_boxes = _load_yolo_boxes(lbl_p)

        split_color = row["split_color"]
        _draw_rounded_box(
            bg_ax, margin_l, ry, badge_w, row_h,
            facecolor="#F8F5FB", edgecolor=split_color, linewidth=1.25, radius=0.009, zorder=2,
        )
        pill_h = 0.056
        pill_y = ry + row_h - pill_h - 0.022
        _draw_rounded_box(
            bg_ax, margin_l + 0.012, pill_y, badge_w - 0.024, pill_h,
            facecolor=split_color, edgecolor=split_color, linewidth=0.0, radius=0.006, zorder=3,
        )
        bg_ax.text(
            margin_l + badge_w / 2.0, pill_y + pill_h / 2.0,
            row["split_badge"], color=PURE_PAPER, fontsize=7.9, fontweight="bold",
            ha="center", va="center", zorder=4,
        )
        bg_ax.text(
            margin_l + badge_w / 2.0, ry + row_h * 0.54,
            row["label"], color=INK_BLACK, fontsize=10.6, fontweight="bold",
            ha="center", va="center", zorder=4,
        )
        frame_short = stem.split("_")[-1]
        bg_ax.text(
            margin_l + badge_w / 2.0, ry + row_h * 0.24,
            f"frame_{frame_short}\n{row['box_note']}\nWave 0 · 100% HITL Manual",
            color=SLATE_GRAY, fontsize=7.9, ha="center", va="center", linespacing=1.28, zorder=4,
        )

        for c_idx, img_arr in enumerate(panels):
            cx = grid_x0 + c_idx * (col_w + gap_x)
            _draw_rounded_box(
                bg_ax, cx, ry, col_w, row_h,
                facecolor=PURE_PAPER, edgecolor=CARD_BORDER, linewidth=1.05, radius=0.008, zorder=1,
            )
            pad_x = 0.004
            pad_y = 0.006
            _fit_image_axes(
                fig, img_arr,
                cx + pad_x, ry + pad_y, col_w - 2 * pad_x, row_h - 2 * pad_y,
                fig_w, fig_h,
                yolo_boxes=yolo_boxes if c_idx == 1 else None,
                box_offset=box_offset if c_idx == 1 else (0, 0),
                orig_size=crop_size if c_idx == 1 else None,
                bbox_lw_pt=0.95,
            )

    fig.savefig(out_path, dpi=220, facecolor=PURE_PAPER)
    plt.close(fig)


def generate_fig02_clean(out_path: Path) -> None:
    """Re-render 5-camera ROI + split figure cleanly with ample vertical gap and no bottom-right note box."""
    paths = ProjectPaths(REPO_ROOT)
    split_by_camera = {
        "bogor-kab-bappenda1": "train",
        "bogor-kab-bappenda3": "train",
        "bogor-kab-pemda2": "val",
        "bogor-kab-bappenda2": "test",
        "bogor-kab-pdam2": "test",
    }
    camera_labels = {
        "bogor-kab-bappenda1": "Simpang Bappenda 1",
        "bogor-kab-bappenda3": "Simpang Bappenda 3",
        "bogor-kab-pemda2": "Simpang Pemda 2",
        "bogor-kab-bappenda2": "Simpang Bappenda 2",
        "bogor-kab-pdam2": "Simpang PDAM 2",
    }
    split_colors = {"train": STEEL_BLUE, "val": SIGNAL_AMBER, "test": TEST_PURPLE}
    gold = load_all_gold_frames(paths)
    sample_by_camera = {}
    for split in ("train", "val", "test"):
        for frame in gold[split]:
            sample_by_camera.setdefault(frame.camera_id, frame)
    rois = load_roi_config(ROI_CONFIG_PATH)

    fig, axes = plt.subplots(2, 3, figsize=(16, 10.2), dpi=220, facecolor=PURE_PAPER)
    for idx_ax, (ax, camera) in enumerate(zip(axes.flat, split_by_camera)):
        sample = sample_by_camera[camera]
        idx = int(sample.frame_stem.rsplit("_frame_", 1)[1])
        video = next(paths.videos_dir.glob(f"*{camera}*.mp4"))
        cap = cv2.VideoCapture(str(video))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        cap.release()
        if not ok or bgr is None:
            raise RuntimeError(f"Cannot decode representative full frame: {sample.frame_stem}")
        rgb = enhance_for_projector(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), gamma=1.42)
        h, w = rgb.shape[:2]
        ax.imshow(rgb)
        ax.set_anchor("N")
        polygon = resolve_roi_polygon(rois.get(camera), w, h)
        if polygon:
            ax.add_patch(
                MplPolygon(
                    polygon,
                    closed=True,
                    facecolor="#35d07f",
                    edgecolor="#00e676",
                    alpha=0.22,
                    linewidth=2.4,
                )
            )
            ax.plot(
                [p[0] for p in polygon + [polygon[0]]],
                [p[1] for p in polygon + [polygon[0]]],
                color="#00e676",
                linewidth=2.5,
            )
        split = split_by_camera[camera]
        ax.set_title(
            f"{camera_labels[camera]}\n{split.upper()} · {w} × {h}",
            color=split_colors[split],
            fontsize=14.2,
            fontweight="bold",
            pad=11,
        )
        ax.axis("off")

    axes.flat[-1].axis("off")
    fig.suptitle(
        "Lima Aliran CCTV, ROI, dan Penetapan Split",
        fontsize=17,
        fontweight="bold",
        color=PRUSSIAN_INK,
        y=0.975,
    )
    fig.subplots_adjust(left=0.015, right=0.985, top=0.875, bottom=0.02, hspace=0.36, wspace=0.05)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.14, facecolor=PURE_PAPER)
    plt.close(fig)


def generate_fig05_clean(out_path: Path) -> None:
    """Regenerate fig05_contoh_proposal_koreksi tightly with minimal gaps and Grounding DINO labels."""
    stages = [
        ("overlay FM pertama", "overlay koreksi pertama", "Wave 1"),
        ("overlay FM kedua", "overlay koreksi kedua", "Wave 2"),
    ]
    fig_w, fig_h = 10.6, 9.25
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=220, facecolor=PURE_PAPER)

    fig.text(
        0.5, 0.980,
        "Perbandingan Proposal Grounding DINO vs Koreksi Manusia",
        fontsize=13.5,
        fontweight="bold",
        color=PRUSSIAN_INK,
        ha="center",
        va="top",
    )

    margin_x = 0.012
    w_gap = 0.018
    col_w = (1.0 - 2.0 * margin_x - w_gap) / 2.0
    row_boxes = [
        (0.500, 0.905),  # Row 0 (top): images occupy y=0.500..0.905, title sits in 0.905..0.946
        (0.012, 0.417),  # Row 1 (bottom): images occupy y=0.012..0.417, title sits in 0.417..0.458
    ]

    for row, (fm_dir, hitl_dir, title) in enumerate(stages):
        fm = DATASETS_DIR / "overlay" / fm_dir / "train"
        hitl = DATASETS_DIR / "overlay" / hitl_dir / "train"
        ids = sorted(p.stem for p in fm.glob("*.jpg") if (hitl / f"{p.stem}.jpg").is_file())
        if not ids:
            raise RuntimeError(f"No shared frame IDs for {title}")
        stem = max(ids, key=lambda s: len((fm / f"{s}.jpg").read_bytes()) + len((hitl / f"{s}.jpg").read_bytes()))
        y0, y1 = row_boxes[row]
        box_h = y1 - y0
        for col, (folder, label) in enumerate(((fm_dir, "Proposal Grounding DINO"), (hitl_dir, "Hasil Koreksi Manusia"))):
            x0 = margin_x + col * (col_w + w_gap)
            with Image.open(DATASETS_DIR / "overlay" / folder / "train" / f"{stem}.jpg") as im:
                rgb_enh = enhance_for_projector(np.asarray(im.convert("RGB")), gamma=1.35)
            _fit_image_axes(fig, rgb_enh, x0, y0, col_w, box_h, fig_w, fig_h)
            fig.text(
                x0 + col_w / 2.0,
                y1 + 0.008,
                f"{title} · {label}\nID: {stem}",
                fontsize=8.6,
                fontweight="bold",
                color=PRUSSIAN_INK,
                ha="center",
                va="bottom",
                linespacing=1.18,
            )

    fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.04, facecolor=PURE_PAPER)
    plt.close(fig)


def generate_fig04_clean(out_path: Path) -> None:
    """Regenerate fig04_distribusi_bbox_final with unclipped Y-label & consistent '.' thousands separator."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    split_actual = manifest["split_actual"]

    names = ["Standar", "TidakStandar"]
    splits = ["train", "val", "test"]
    split_labels = {"train": "Train", "val": "Val", "test": "Test"}
    split_colors = {"train": STEEL_BLUE, "val": SIGNAL_AMBER, "test": TEST_PURPLE}

    x = np.arange(len(names))
    width = 0.24
    fig, ax = plt.subplots(figsize=(9.6, 5.8), dpi=240, facecolor=PURE_PAPER)
    ax.set_facecolor(PURE_PAPER)

    max_val = 0
    for k, split in enumerate(splits):
        vals = [int(split_actual[split]["boxes"][name]) for name in names]
        max_val = max(max_val, max(vals))
        bars = ax.bar(
            x + (k - 1) * width,
            vals,
            width,
            label=split_labels[split],
            color=split_colors[split],
            edgecolor=PRUSSIAN_INK,
            linewidth=0.7,
            zorder=3,
        )
        ax.bar_label(
            bars,
            fmt=lambda v: f"{int(round(v)):,}".replace(",", "."),
            padding=4,
            fontsize=10.8,
            fontweight="bold",
            color=PRUSSIAN_INK,
        )

    ax.set_xticks(x, names, fontsize=12.0, fontweight="bold", color=PRUSSIAN_INK)
    ax.set_ylabel("Jumlah bounding box", fontsize=12.0, fontweight="bold", color=PRUSSIAN_INK, labelpad=10)
    ax.set_ylim(0, max_val * 1.13)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{int(round(v)):,}".replace(",", ".")))
    ax.tick_params(axis="y", labelsize=10.5, colors=PRUSSIAN_INK)
    ax.set_title(
        "Komposisi Bounding Box pada Dataset Final",
        fontsize=15.0,
        fontweight="bold",
        color=PRUSSIAN_INK,
        pad=14,
    )
    ax.legend(ncol=3, loc="upper right", frameon=True, facecolor=WARM_ALABASTER, edgecolor="#64748B", fontsize=10.5)
    ax.grid(axis="y", color="#CBD5E1", linewidth=0.9, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#475569")
    ax.spines["left"].set_linewidth(1.1)
    ax.spines["bottom"].set_color("#475569")
    ax.spines["bottom"].set_linewidth(1.1)

    fig.tight_layout()
    fig.savefig(out_path, dpi=240, bbox_inches="tight", pad_inches=0.22, facecolor=PURE_PAPER)
    plt.close(fig)


def _draw_xor_grid(
    fig,
    xor_bits: np.ndarray,
    box_x: float,
    box_y: float,
    box_size_in: float,
    fig_w_in: float,
    fig_h_in: float,
    *,
    active_hex: str,
    idle_hex: str,
    border_hex: str,
    one_fontsize: float = 6.4,
    zero_fontsize: float = 5.2,
    grid_lw: float = 0.55,
) -> None:
    """Render an 8x8 square binary XOR diff grid with crisp cell counts."""
    ax_w = box_size_in / fig_w_in
    ax_h = box_size_in / fig_h_in
    ax = fig.add_axes([box_x, box_y, ax_w, ax_h])
    nrows, ncols = xor_bits.shape
    cmap_arr = np.zeros((nrows, ncols, 3), dtype=np.float32)
    active_rgb = np.array(matplotlib.colors.to_rgb(active_hex), dtype=np.float32)
    idle_rgb = np.array(matplotlib.colors.to_rgb(idle_hex), dtype=np.float32)
    for r in range(nrows):
        for c in range(ncols):
            cmap_arr[r, c] = active_rgb if xor_bits[r, c] else idle_rgb
    ax.imshow(cmap_arr, interpolation="nearest", aspect="equal")
    for k in range(1, nrows):
        ax.axhline(k - 0.5, color="#CBD5E1", linewidth=grid_lw, zorder=3)
    for k in range(1, ncols):
        ax.axvline(k - 0.5, color="#CBD5E1", linewidth=grid_lw, zorder=3)
    for r in range(nrows):
        for c in range(ncols):
            if xor_bits[r, c]:
                ax.text(
                    c, r, "1",
                    ha="center", va="center",
                    fontsize=one_fontsize, fontweight="bold", color="#FFFFFF", zorder=4,
                )
            else:
                ax.text(
                    c, r, "0",
                    ha="center", va="center",
                    fontsize=zero_fontsize, color="#64748B", zorder=4,
                )
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(border_hex)
        sp.set_linewidth(1.2)


def _draw_8x9_int16_heatmap(
    fig,
    g_mat: np.ndarray,
    box_x: float,
    box_y: float,
    box_w: float,
    box_h: float,
    fig_w_in: float,
    fig_h_in: float,
    border_hex: str,
    *,
    cell_fontsize: float = 4.4,
    grid_lw: float = 0.45,
) -> None:
    """Render an 8x9 int16 grayscale matrix with integer intensity labels."""
    nrows, ncols = g_mat.shape  # 8 x 9
    aspect = ncols / nrows
    bw_in = box_w * fig_w_in
    bh_in = box_h * fig_h_in
    if bw_in / bh_in >= aspect:
        draw_h_in = bh_in
        draw_w_in = bh_in * aspect
    else:
        draw_w_in = bw_in
        draw_h_in = bw_in / aspect
    dw = draw_w_in / fig_w_in
    dh = draw_h_in / fig_h_in
    ax = fig.add_axes([box_x + (box_w - dw) / 2.0, box_y + (box_h - dh) / 2.0, dw, dh])
    ax.imshow(g_mat, cmap="gray", vmin=0, vmax=255, aspect="equal", interpolation="nearest")
    for k in range(1, nrows):
        ax.axhline(k - 0.5, color="#64748B", linewidth=grid_lw, alpha=0.60)
    for k in range(1, ncols):
        ax.axvline(k - 0.5, color="#64748B", linewidth=grid_lw, alpha=0.60)
    for r in range(nrows):
        for c in range(ncols):
            val = int(g_mat[r, c])
            txt_col = "#0F172A" if val >= 122 else "#F8FAFC"
            ax.text(c, r, str(val), ha="center", va="center", fontsize=cell_fontsize, fontweight="bold", color=txt_col)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(border_hex)
        sp.set_linewidth(1.1)


def _draw_8x8_bits_grid(
    fig,
    bits: np.ndarray,
    box_x: float,
    box_y: float,
    box_size_in: float,
    fig_w_in: float,
    fig_h_in: float,
    *,
    one_hex: str,
    zero_hex: str,
    border_hex: str,
    diff_mask: np.ndarray | None = None,
    diff_edge_hex: str = "#DC2626",
    cell_fontsize: float = 6.3,
    grid_lw: float = 0.50,
    diff_lw: float = 1.35,
) -> None:
    """Render an 8x8 square binary bit grid, optionally outlining differing cells."""
    ax_w = box_size_in / fig_w_in
    ax_h = box_size_in / fig_h_in
    ax = fig.add_axes([box_x, box_y, ax_w, ax_h])
    nrows, ncols = bits.shape
    cmap_arr = np.zeros((nrows, ncols, 3), dtype=np.float32)
    c_one = np.array(matplotlib.colors.to_rgb(one_hex), dtype=np.float32)
    c_zero = np.array(matplotlib.colors.to_rgb(zero_hex), dtype=np.float32)
    for r in range(nrows):
        for c in range(ncols):
            cmap_arr[r, c] = c_one if bits[r, c] else c_zero
    ax.imshow(cmap_arr, interpolation="nearest", aspect="equal")
    for k in range(1, nrows):
        ax.axhline(k - 0.5, color="#94A3B8", linewidth=grid_lw, zorder=3)
    for k in range(1, ncols):
        ax.axvline(k - 0.5, color="#94A3B8", linewidth=grid_lw, zorder=3)
    for r in range(nrows):
        for c in range(ncols):
            bit = int(bits[r, c])
            ax.text(
                c, r, str(bit),
                ha="center", va="center",
                fontsize=cell_fontsize, fontweight="bold",
                color="#FFFFFF" if bit == 1 else PRUSSIAN_INK,
                zorder=4,
            )
            if diff_mask is not None and diff_mask[r, c]:
                from matplotlib.patches import Rectangle
                ax.add_patch(
                    Rectangle(
                        (c - 0.46, r - 0.46), 0.92, 0.92,
                        fill=False, edgecolor=diff_edge_hex, linewidth=diff_lw, zorder=5,
                    )
                )
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(border_hex)
        sp.set_linewidth(1.15)


def generate_fig_scraping_branch(out_path: Path) -> None:
    """Generate clean 5-camera HLS acquisition overview in a 2-row staggered (3+2) layout."""
    fig_w, fig_h = 12.13, 5.45
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=220, facecolor=PURE_PAPER)
    bg_ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    bg_ax.set_xlim(0.0, 1.0)
    bg_ax.set_ylim(0.0, 1.0)
    bg_ax.axis("off")

    NAVY = "#0F233C"
    BORDER_NEUTRAL = "#CBD5E1"
    CARD_BG = "#F8FAFC"

    # Slim top metadata bar (#0F233C fill, crisp white/light-slate text)
    bar_x, bar_y, bar_w, bar_h = 0.012, 0.910, 0.976, 0.076
    _draw_rounded_box(
        bg_ax, bar_x, bar_y, bar_w, bar_h,
        facecolor=NAVY, edgecolor=NAVY, linewidth=0.0, radius=0.008, zorder=2,
    )

    segments = [
        (0.018, 0.300, "Portal ATCS Indonesia (atcsindonesia)"),
        (0.308, 0.562, "FFmpeg -c copy -an (HLS lossless)"),
        (0.570, 0.794, "2 Okt 2026, 18.57–19.44 WIB"),
        (0.802, 0.980, "Total: 67.790 frame"),
    ]
    for idx_seg, (sx0, sx1, text_val) in enumerate(segments):
        scx = 0.5 * (sx0 + sx1)
        is_total = idx_seg == len(segments) - 1
        bg_ax.text(
            scx, bar_y + bar_h * 0.50,
            text_val,
            color="#FFFFFF" if is_total else "#E2E8F0",
            fontsize=10.2 if is_total else 9.6,
            fontweight="bold",
            ha="center", va="center", zorder=4,
        )
        if not is_total:
            bg_ax.plot(
                [sx1 + 0.004, sx1 + 0.004],
                [bar_y + 0.016, bar_y + bar_h - 0.016],
                color="#334155", linewidth=1.1, zorder=3,
            )

    cam_rows = [
        {
            "idx": 1,
            "camera_id": "bogor-kab-bappenda1",
            "stem": "atcs_bogor-kab-bappenda1_20261002_185759_frame_000078",
            "name": "Bappenda 1",
            "split": "TRAIN",
            "split_color": STEEL_BLUE,
            "detail": "10 menit · 15.000 frame · 704×576",
        },
        {
            "idx": 2,
            "camera_id": "bogor-kab-bappenda3",
            "stem": "atcs_bogor-kab-bappenda3_20261002_191842_frame_002994",
            "name": "Bappenda 3",
            "split": "TRAIN",
            "split_color": STEEL_BLUE,
            "detail": "10 menit · 15.000 frame · 640×480",
        },
        {
            "idx": 3,
            "camera_id": "bogor-kab-pemda2",
            "stem": "atcs_bogor-kab-pemda2_20261002_193906_frame_006984",
            "name": "Pemda 2",
            "split": "VALIDASI",
            "split_color": SIGNAL_AMBER,
            "detail": "5,2 menit · 7.840 frame · 640×480",
        },
        {
            "idx": 4,
            "camera_id": "bogor-kab-bappenda2",
            "stem": "atcs_bogor-kab-bappenda2_20261002_190817_frame_007727",
            "name": "Bappenda 2",
            "split": "TEST",
            "split_color": TEST_PURPLE,
            "detail": "10 menit · 15.000 frame · 640×480",
        },
        {
            "idx": 5,
            "camera_id": "bogor-kab-pdam2",
            "stem": "atcs_bogor-kab-pdam2_20261002_192854_frame_011938",
            "name": "PDAM 2",
            "split": "TEST",
            "split_color": TEST_PURPLE,
            "detail": "10 menit · 14.950 frame · 640×360",
        },
    ]

    # 2-row zigzag/staggered layout: Row 1 (3 cards full width), Row 2 (2 cards centered in gaps)
    gap_x = 0.016
    card_w = (bar_w - 2.0 * gap_x) / 3.0
    row_gap_y = 0.020
    row2_y = 0.044
    row1_top = 0.896
    card_h = (row1_top - row2_y - row_gap_y) / 2.0
    row1_y = row2_y + card_h + row_gap_y
    row2_x0 = bar_x + 0.5 * (card_w + gap_x)

    placements = [
        (bar_x + i * (card_w + gap_x), row1_y, cam_rows[i]) for i in range(3)
    ] + [
        (row2_x0 + i * (card_w + gap_x), row2_y, cam_rows[3 + i]) for i in range(2)
    ]

    for cx, card_y, row in placements:
        card_top = card_y + card_h
        _draw_rounded_box(
            bg_ax, cx, card_y, card_w, card_h,
            facecolor=CARD_BG, edgecolor=BORDER_NEUTRAL, linewidth=1.15, radius=0.008, zorder=1,
        )

        # Dominant CCTV raw frame thumbnail
        raw_rgb = _extract_raw_full_frame(row["camera_id"], row["stem"])
        thumb_enh = enhance_for_projector(raw_rgb, gamma=1.42)
        pad_x = 0.008
        pad_top = 0.009
        footer_h = 0.082
        thumb_x = cx + pad_x
        thumb_w = card_w - 2.0 * pad_x
        thumb_y = card_y + footer_h
        thumb_h = card_top - pad_top - thumb_y
        _fit_image_axes(fig, thumb_enh, thumb_x, thumb_y, thumb_w, thumb_h, fig_w, fig_h)

        # Compact 2-line footer (Line 1: camera name + split pill; Line 2: metadata)
        line1_y = card_y + 0.056
        pill_w = 0.064 if row["split"] == "VALIDASI" else 0.052
        pill_h = 0.036
        pill_x = cx + card_w - pad_x - pill_w
        pill_y = line1_y - pill_h / 2.0

        bg_ax.text(
            cx + pad_x + 0.004, line1_y,
            f"{row['idx']}. {row['name']}",
            color=NAVY, fontsize=10.6, fontweight="bold", ha="left", va="center", zorder=4,
        )
        _draw_rounded_box(
            bg_ax, pill_x, pill_y, pill_w, pill_h,
            facecolor=row["split_color"], edgecolor=row["split_color"], linewidth=0.0, radius=0.005, zorder=3,
        )
        bg_ax.text(
            pill_x + pill_w / 2.0, line1_y,
            row["split"],
            color=PURE_PAPER, fontsize=7.8, fontweight="bold", ha="center", va="center", zorder=4,
        )

        bg_ax.text(
            cx + card_w / 2.0, card_y + 0.022,
            row["detail"],
            color=SLATE_GRAY, fontsize=8.4, fontweight="normal", ha="center", va="center", zorder=4,
        )

    bg_ax.text(
        0.5, 0.018,
        "Sumber: Akuisisi HLS Portal ATCS Indonesia (2 Okt 2026, 18.57–19.44 WIB) · Pemisahan berbasis lokasi kamera.",
        color=SLATE_GRAY, fontsize=8.4, ha="center", va="center", zorder=4,
    )

    fig.savefig(out_path, dpi=220, facecolor=PURE_PAPER)
    plt.close(fig)


def generate_fig_sampling_frame(out_path: Path) -> None:
    """Generate Sampling Frame pre-ROI diagram (~12.1x5.3 in) with 25 fps timeline & real thumbnails."""
    fig_w, fig_h = 12.13, 5.30
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=220, facecolor=PURE_PAPER)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    NAVY = "#0F233C"
    SURFACE = "#F8FAFC"
    BORDER = "#CBD5E1"
    SOFT_BORDER = "#E2E8F0"
    SKIP_RED = "#B83227"
    SKIP_BG = "#FEE2E2"
    KEEP_GREEN = "#1E6B52"
    KEEP_BG = "#D1FAE5"

    margin_x = 0.012
    full_w = 1.0 - 2.0 * margin_x

    # --- TOP STRIP: 25 fps raw HLS stream timeline ---
    top_y, top_h = 0.562, 0.418
    _draw_rounded_box(
        ax, margin_x, top_y, full_w, top_h,
        facecolor=SURFACE, edgecolor=BORDER, linewidth=1.2, radius=0.010, zorder=1,
    )
    hdr_h = 0.068
    hdr_y = top_y + top_h - hdr_h
    _draw_rounded_box(
        ax, margin_x, hdr_y, full_w, hdr_h,
        facecolor=NAVY, edgecolor=NAVY, linewidth=0.0, radius=0.008, zorder=2,
    )
    ax.text(
        margin_x + 0.016, hdr_y + hdr_h / 2.0,
        "1. SAMPLING FRAME TEMPORAL (STREAM 25 FPS SEBELUM POLYGON ROI)",
        color=PURE_PAPER, fontsize=10.4, fontweight="bold", ha="left", va="center", zorder=4,
    )
    ax.text(
        1.0 - margin_x - 0.016, hdr_y + hdr_h / 2.0,
        "Raw HLS -> Kandidat Tahap ROI",
        color="#CBD5E1", fontsize=9.2, fontweight="bold", ha="right", va="center", zorder=4,
    )

    # Timeline ticks from f_0..f_30 + ... + f_60 + ... + f_N
    tl_x0 = margin_x + 0.028
    tl_x1 = 1.0 - margin_x - 0.028
    base_y = top_y + 0.155
    ax.plot([tl_x0 - 0.006, tl_x1 + 0.006], [base_y, base_y], color=NAVY, linewidth=1.8, zorder=2)

    # Positions for 31 slots (0..30), then ellipsis gap, f_60, ellipsis gap, f_N
    n_dense = 31  # f_0 .. f_30
    dense_w = (tl_x1 - tl_x0) * 0.78
    step_x = dense_w / (n_dense - 1)
    bar_w = step_x * 0.56

    tick_xs: dict[int, float] = {}
    for k in range(n_dense):
        tx = tl_x0 + k * step_x
        tick_xs[k] = tx
        is_keep = k in (0, 30)
        is_skip_ref = k == 2
        if is_keep:
            bh = 0.088
            fc, ec = KEEP_GREEN, KEEP_GREEN
        elif is_skip_ref:
            bh = 0.072
            fc, ec = SKIP_RED, SKIP_RED
        else:
            bh = 0.048
            fc, ec = "#CBD5E1", "#94A3B8"
        _draw_rounded_box(
            ax, tx - bar_w / 2.0, base_y + 0.006, bar_w, bh,
            facecolor=fc, edgecolor=ec, linewidth=0.8, radius=0.002, zorder=3,
        )

    # Non-overlapping labels: f_0 below k=0; f_2 callout above-left or pointing down; f_1..f_29 below k=16; f_30 below k=30
    ax.text(
        tick_xs[0], base_y - 0.024,
        r"$f_0$", color=KEEP_GREEN, fontsize=9.2, fontweight="bold", ha="center", va="center", zorder=4,
    )
    ax.text(
        tick_xs[2], base_y - 0.024,
        r"$f_2$ ($\Delta=2$)", color=SKIP_RED, fontsize=8.4, fontweight="bold", ha="left", va="center", zorder=4,
    )
    ax.text(
        tick_xs[17], base_y - 0.024,
        r"$f_1 \dots f_{29}$ dilewati ($\Delta < \mathrm{Gap\ Min}$)",
        color=SLATE_GRAY, fontsize=8.3, fontweight="normal", ha="center", va="center", zorder=4,
    )
    ax.text(
        tick_xs[30], base_y - 0.024,
        r"$f_{30}$ ($\Delta=30$)", color=KEEP_GREEN, fontsize=8.6, fontweight="bold", ha="center", va="center", zorder=4,
    )

    # Gap Min stride bracket above f_0 .. f_30
    br_y = base_y + 0.112
    ax.plot(
        [tick_xs[0], tick_xs[0], tick_xs[30], tick_xs[30]],
        [br_y - 0.012, br_y, br_y, br_y - 0.012],
        color=KEEP_GREEN, linewidth=1.6, zorder=4,
    )
    ax.text(
        0.5 * (tick_xs[0] + tick_xs[30]), br_y + 0.022,
        r"$\Delta = 30$ frame (1,20 dtk @ 25 fps) >= Gap Min Wave 0 -> DIPILIH",
        color=KEEP_GREEN, fontsize=8.8, fontweight="bold", ha="center", va="center", zorder=4,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=KEEP_BG, edgecolor=KEEP_GREEN, linewidth=1.0),
    )

    # Continuation: ... f_60 ... f_N
    f60_x = tl_x0 + dense_w + (tl_x1 - (tl_x0 + dense_w)) * 0.45
    fn_x = tl_x1 - 0.012
    ax.text(0.5 * (tick_xs[30] + f60_x), base_y + 0.036, "···", color=SLATE_GRAY, fontsize=14.0, fontweight="bold", ha="center", va="center", zorder=4)
    _draw_rounded_box(
        ax, f60_x - bar_w / 2.0, base_y + 0.006, bar_w, 0.088,
        facecolor=KEEP_GREEN, edgecolor=KEEP_GREEN, linewidth=0.8, radius=0.002, zorder=3,
    )
    ax.text(f60_x, base_y - 0.024, r"$f_{60}$ ($\Delta=30$)", color=KEEP_GREEN, fontsize=8.6, fontweight="bold", ha="center", va="center", zorder=4)

    ax.text(0.5 * (f60_x + fn_x), base_y + 0.036, "···", color=SLATE_GRAY, fontsize=14.0, fontweight="bold", ha="center", va="center", zorder=4)
    _draw_rounded_box(
        ax, fn_x - bar_w / 2.0, base_y + 0.006, bar_w, 0.068,
        facecolor=NAVY, edgecolor=NAVY, linewidth=0.8, radius=0.002, zorder=3,
    )
    ax.text(fn_x, base_y - 0.024, r"$f_N$", color=NAVY, fontsize=8.8, fontweight="bold", ha="center", va="center", zorder=4)

    # Legend / status pills + 3 Gap Min policy pills at bottom of top strip
    rule_y = top_y + 0.016
    rule_h = 0.084
    rules = [
        ("ATURAN GAP MIN", "Wave 0: >= 30 frame (1,2 dtk)", NAVY, "#EEF2F7"),
        ("WAVE 2 TRAIN", "Bappenda 1 & 3: >= 6 frame (0,24 dtk)", STEEL_BLUE, "#EAF1F6"),
        ("WAVE 2 VAL", "Pemda 2: >= 8 frame (0,32 dtk)", SIGNAL_AMBER, "#FDF3E8"),
        ("STATUS SAMPLING", "Dipilih (>= Gap)  vs  Dilewati (< Gap)", KEEP_GREEN, KEEP_BG),
    ]
    r_gap = 0.010
    r_w = (full_w - 0.028 - (len(rules) - 1) * r_gap) / len(rules)
    for r_idx, (r_lbl, r_txt, r_edge, r_bg) in enumerate(rules):
        rx = margin_x + 0.014 + r_idx * (r_w + r_gap)
        _draw_rounded_box(
            ax, rx, rule_y, r_w, rule_h,
            facecolor=r_bg, edgecolor=r_edge, linewidth=1.0, radius=0.006, zorder=2,
        )
        ax.text(
            rx + r_w / 2.0, rule_y + rule_h * 0.68,
            r_lbl, color=r_edge, fontsize=7.6, fontweight="bold", ha="center", va="center", zorder=4,
        )
        ax.text(
            rx + r_w / 2.0, rule_y + rule_h * 0.28,
            r_txt, color=NAVY, fontsize=8.2, fontweight="bold", ha="center", va="center", zorder=4,
        )

    # --- BOTTOM COMPARISON: 2 Real Raw Full-Frame Thumbnails (image-left + info-right) ---
    bot_y, bot_h = 0.054, 0.486
    gap_cards = 0.022
    card_w = (full_w - gap_cards) / 2.0

    bappenda1_vid = REPO_ROOT / "data" / "raw" / "videos" / "atcs_bogor-kab-bappenda1_20261002_185759.mp4"
    if not bappenda1_vid.is_file():
        raise FileNotFoundError(f"Missing raw Bappenda 1 video: {bappenda1_vid}")
    cap = cv2.VideoCapture(str(bappenda1_vid))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open raw video: {bappenda1_vid}")
    raw_pair: dict[int, np.ndarray] = {}
    try:
        for f_idx in (2, 30):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                raise RuntimeError(f"Cannot decode frame {f_idx} from {bappenda1_vid}")
            raw_pair[f_idx] = enhance_for_projector(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), gamma=1.40)
    finally:
        cap.release()

    import textwrap
    comp_specs = [
        (
            0,
            raw_pair[2],
            "Kandidat f_2 (Δ = 2 frame / 0,08 dtk)",
            "DILEWATI\n(Δ < Gap Min)",
            SKIP_RED,
            SKIP_BG,
            "Jarak dari f_0: 2 frame (0,08 dtk)",
            "Posisi kendaraan nyaris identik dengan f_0. Langsung dilewati sebelum masking Polygon ROI.",
        ),
        (
            1,
            raw_pair[30],
            "Kandidat f_30 (Δ = 30 frame / 1,20 dtk)",
            "DIPILIH ->\nPOLYGON ROI",
            KEEP_GREEN,
            KEEP_BG,
            "Jarak dari f_0: 30 frame (1,20 dtk)",
            "Pergeseran arus lalu lintas signifikan. Diteruskan ke masking & crop Polygon ROI.",
        ),
    ]

    for c_idx, img_arr, title_txt, badge_txt, acc_col, pill_bg, metric_txt, note_txt in comp_specs:
        cx = margin_x + c_idx * (card_w + gap_cards)
        _draw_rounded_box(
            ax, cx, bot_y, card_w, bot_h,
            facecolor=SURFACE, edgecolor=BORDER, linewidth=1.25, radius=0.009, zorder=1,
        )
        c_hdr_h = 0.064
        c_hdr_y = bot_y + bot_h - c_hdr_h
        _draw_rounded_box(
            ax, cx, c_hdr_y, card_w, c_hdr_h,
            facecolor=PURE_PAPER, edgecolor=BORDER, linewidth=1.0, radius=0.008, zorder=2,
        )
        _draw_rounded_box(
            ax, cx + 0.004, c_hdr_y + 0.008, 0.005, c_hdr_h - 0.016,
            facecolor=acc_col, edgecolor=acc_col, linewidth=0.0, radius=0.002, zorder=3,
        )
        ax.text(
            cx + 0.016, c_hdr_y + c_hdr_h / 2.0,
            title_txt, color=NAVY, fontsize=10.2, fontweight="bold", ha="left", va="center", zorder=4,
        )

        # Left 56% of card body: large real raw full-frame thumbnail
        img_pad_x = 0.010
        img_pad_y = 0.016
        img_w = card_w * 0.56
        img_y = bot_y + img_pad_y
        img_h = c_hdr_y - img_y - img_pad_y
        _fit_image_axes(
            fig, img_arr,
            cx + img_pad_x, img_y, img_w, img_h,
            fig_w, fig_h,
        )

        # Right 39% of card body: crisp decision pill + explanation card
        info_x = cx + img_pad_x + img_w + 0.012
        info_w = (cx + card_w - 0.010) - info_x
        info_y = bot_y + img_pad_y
        info_h = img_h
        _draw_rounded_box(
            ax, info_x, info_y, info_w, info_h,
            facecolor=PURE_PAPER, edgecolor=BORDER, linewidth=1.0, radius=0.007, zorder=2,
        )
        pill_h = 0.110
        pill_y = info_y + info_h - pill_h - 0.014
        _draw_rounded_box(
            ax, info_x + 0.010, pill_y, info_w - 0.020, pill_h,
            facecolor=pill_bg, edgecolor=acc_col, linewidth=1.25, radius=0.006, zorder=3,
        )
        ax.text(
            info_x + info_w / 2.0, pill_y + pill_h / 2.0,
            badge_txt, color=acc_col, fontsize=9.2, fontweight="bold",
            ha="center", va="center", linespacing=1.18, zorder=4,
        )
        ax.text(
            info_x + info_w / 2.0, pill_y - 0.036,
            metric_txt, color=NAVY, fontsize=8.4, fontweight="bold", ha="center", va="center", zorder=4,
        )
        wrapped_note = textwrap.fill(note_txt, width=24)
        ax.text(
            info_x + info_w / 2.0, info_y + 0.095,
            wrapped_note, color=SLATE_GRAY, fontsize=8.2, ha="center", va="center", linespacing=1.28, zorder=4,
        )

    # Center transition badge between skipped vs sampled cards
    mid_x = 0.5
    mid_y = bot_y + bot_h * 0.45
    ax.text(
        mid_x, mid_y, "vs",
        color=PURE_PAPER, fontsize=9.2, fontweight="bold", ha="center", va="center", zorder=6,
        bbox=dict(boxstyle="circle,pad=0.30", facecolor=NAVY, edgecolor=PURE_PAPER, linewidth=1.2),
    )

    ax.text(
        0.5, 0.022,
        "Sumber: Video HLS mentah Bappenda 1 (25 fps, 704×576 px) · Sampling temporal dievaluasi sebelum tahap Polygon ROI.",
        color=SLATE_GRAY, fontsize=8.4, ha="center", va="center", zorder=4,
    )

    fig.savefig(out_path, dpi=220, facecolor=PURE_PAPER)
    plt.close(fig)


def generate_fig02_roi_v20(out_path: Path) -> None:
    """Generate balanced 2x3 ROI grid: 5 camera polygon overlays + Slot 6 policy summary card."""
    paths = ProjectPaths(REPO_ROOT)
    cam_specs = [
        ("bogor-kab-bappenda1", "1. Simpang Bappenda 1", "TRAIN", STEEL_BLUE),
        ("bogor-kab-bappenda3", "2. Simpang Bappenda 3", "TRAIN", STEEL_BLUE),
        ("bogor-kab-pemda2", "3. Simpang Pemda 2", "VALIDASI", SIGNAL_AMBER),
        ("bogor-kab-bappenda2", "4. Simpang Bappenda 2", "TEST", TEST_PURPLE),
        ("bogor-kab-pdam2", "5. Simpang PDAM 2", "TEST", TEST_PURPLE),
    ]

    gold = load_all_gold_frames(paths)
    sample_by_camera = {}
    for split in ("train", "val", "test"):
        for frame in gold[split]:
            sample_by_camera.setdefault(frame.camera_id, frame)
    rois = load_roi_config(ROI_CONFIG_PATH)

    fig_w, fig_h = 12.13, 5.45
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=220, facecolor=PURE_PAPER)
    bg_ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    bg_ax.set_xlim(0.0, 1.0)
    bg_ax.set_ylim(0.0, 1.0)
    bg_ax.axis("off")

    NAVY = "#0F233C"
    SURFACE = "#F8FAFC"
    BORDER = "#CBD5E1"

    margin_x = 0.010
    margin_b = 0.018
    margin_t = 0.016
    gap_x = 0.012
    gap_y = 0.022
    card_w = (1.0 - 2.0 * margin_x - 2.0 * gap_x) / 3.0
    card_h = (1.0 - margin_t - margin_b - gap_y) / 2.0
    hdr_h = 0.064

    # Slots 1-5: Camera ROI polygon overlays
    for idx_cam, (camera_id, cam_label, split_lbl, split_col) in enumerate(cam_specs):
        r_idx = idx_cam // 3
        c_idx = idx_cam % 3
        cx = margin_x + c_idx * (card_w + gap_x)
        cy = 1.0 - margin_t - (r_idx + 1) * card_h - r_idx * gap_y

        _draw_rounded_box(
            bg_ax, cx, cy, card_w, card_h,
            facecolor=SURFACE, edgecolor=BORDER, linewidth=1.15, radius=0.008, zorder=1,
        )
        hdr_y = cy + card_h - hdr_h
        _draw_rounded_box(
            bg_ax, cx, hdr_y, card_w, hdr_h,
            facecolor=PURE_PAPER, edgecolor=BORDER, linewidth=0.95, radius=0.007, zorder=2,
        )

        sample = sample_by_camera[camera_id]
        frame_idx = int(sample.frame_stem.rsplit("_frame_", 1)[1])
        video = next(paths.videos_dir.glob(f"*{camera_id}*.mp4"))
        cap = cv2.VideoCapture(str(video))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, bgr = cap.read()
        cap.release()
        if not ok or bgr is None:
            raise RuntimeError(f"Cannot decode representative full frame: {sample.frame_stem}")
        rgb = enhance_for_projector(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), gamma=1.42)
        h, w = rgb.shape[:2]

        bg_ax.text(
            cx + 0.010, hdr_y + hdr_h / 2.0,
            cam_label, color=NAVY, fontsize=9.4, fontweight="bold", ha="left", va="center", zorder=4,
        )
        pill_w = 0.056 if split_lbl == "VALIDASI" else 0.048
        pill_h = 0.040
        pill_x = cx + card_w - pill_w - 0.008
        pill_y = hdr_y + (hdr_h - pill_h) / 2.0
        _draw_rounded_box(
            bg_ax, pill_x, pill_y, pill_w, pill_h,
            facecolor=split_col, edgecolor=split_col, linewidth=0.0, radius=0.005, zorder=3,
        )
        bg_ax.text(
            pill_x + pill_w / 2.0, hdr_y + hdr_h / 2.0,
            split_lbl, color=PURE_PAPER, fontsize=7.2, fontweight="bold", ha="center", va="center", zorder=4,
        )
        bg_ax.text(
            pill_x - 0.007, hdr_y + hdr_h / 2.0,
            f"{w}×{h}", color=SLATE_GRAY, fontsize=7.8, fontweight="normal", ha="right", va="center", zorder=4,
        )

        # Fit image proportionally inside card body and overlay exact polygon
        pad_x = 0.006
        pad_y = 0.010
        box_x = cx + pad_x
        box_y = cy + pad_y
        box_w = card_w - 2.0 * pad_x
        box_h = hdr_y - box_y - pad_y

        img_aspect = w / h
        box_w_in = box_w * fig_w
        box_h_in = box_h * fig_h
        box_aspect = box_w_in / box_h_in
        if img_aspect >= box_aspect:
            draw_w_in = box_w_in
            draw_h_in = box_w_in / img_aspect
        else:
            draw_h_in = box_h_in
            draw_w_in = box_h_in * img_aspect
        dw = draw_w_in / fig_w
        dh = draw_h_in / fig_h
        ax_x = box_x + (box_w - dw) / 2.0
        ax_y = box_y + (box_h - dh) / 2.0

        iax = fig.add_axes([ax_x, ax_y, dw, dh])
        iax.imshow(rgb)
        polygon = resolve_roi_polygon(rois.get(camera_id), w, h)
        if polygon:
            iax.add_patch(
                MplPolygon(
                    polygon,
                    closed=True,
                    facecolor="#35D07F",
                    edgecolor="#00E676",
                    alpha=0.22,
                    linewidth=2.0,
                )
            )
            iax.plot(
                [p[0] for p in polygon + [polygon[0]]],
                [p[1] for p in polygon + [polygon[0]]],
                color="#00E676",
                linewidth=2.0,
            )
        iax.set_xticks([])
        iax.set_yticks([])
        for sp in iax.spines.values():
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(0.8)

    # Slot 6 (bottom-right): Clean "Ringkasan & Kebijakan Polygon ROI" card
    s6_x = margin_x + 2.0 * (card_w + gap_x)
    s6_y = 1.0 - margin_t - 2.0 * card_h - gap_y
    _draw_rounded_box(
        bg_ax, s6_x, s6_y, card_w, card_h,
        facecolor=SURFACE, edgecolor=BORDER, linewidth=1.25, radius=0.008, zorder=1,
    )
    s6_hdr_y = s6_y + card_h - hdr_h
    _draw_rounded_box(
        bg_ax, s6_x, s6_hdr_y, card_w, hdr_h,
        facecolor=NAVY, edgecolor=NAVY, linewidth=0.0, radius=0.007, zorder=2,
    )
    bg_ax.text(
        s6_x + 0.012, s6_hdr_y + hdr_h / 2.0,
        "Ringkasan & Kebijakan Polygon ROI",
        color=PURE_PAPER, fontsize=9.6, fontweight="bold", ha="left", va="center", zorder=4,
    )

    bullets = [
        (
            "1",
            "Masking Hitam Luar Jalan",
            "Piksel di luar poligon badan jalan di-mask hitam (0,0,0) untuk mengeliminasi pendaran lampu toko, reklame, dan trotoar.",
        ),
        (
            "2",
            "Crop Sisi Terpanjang 640 px",
            "Bounding box poligon di-crop lalu diskalakan hingga sisi terpanjang maks 640 px tanpa distorsi rasio aspek.",
        ),
        (
            "3",
            "Siap Masuk Tahap Deduplikasi",
            "Total 5 kamera (2 Train · 1 Val · 2 Test) dengan 67.790 frame mentah terisolasi bersih siap difilter dHash & SSIM.",
        ),
    ]
    import textwrap
    item_top = s6_hdr_y - 0.020
    item_gap = 0.104
    for b_idx, (num_str, b_title, b_desc) in enumerate(bullets):
        by = item_top - b_idx * item_gap
        # Number circle badge
        _draw_rounded_box(
            bg_ax, s6_x + 0.012, by - 0.024, 0.024, 0.036,
            facecolor=NAVY, edgecolor=NAVY, linewidth=0.0, radius=0.004, zorder=3,
        )
        bg_ax.text(
            s6_x + 0.024, by - 0.006,
            num_str, color=PURE_PAPER, fontsize=8.4, fontweight="bold", ha="center", va="center", zorder=4,
        )
        bg_ax.text(
            s6_x + 0.044, by - 0.004,
            b_title, color=NAVY, fontsize=9.0, fontweight="bold", ha="left", va="center", zorder=4,
        )
        wrapped = textwrap.fill(b_desc, width=46)
        bg_ax.text(
            s6_x + 0.044, by - 0.028,
            wrapped, color=CHARCOAL_BODY, fontsize=7.7, ha="left", va="top", linespacing=1.22, zorder=4,
        )

    # Compact split summary pills at bottom of Slot 6 (3 crisp non-overlapping pills)
    foot_y = s6_y + 0.014
    foot_h = 0.044
    chip_gap = 0.006
    chip_w = (card_w - 0.024 - 2.0 * chip_gap) / 3.0
    split_chips = [
        ("TRAIN: 2 (30.000)", STEEL_BLUE, "#EAF1F6"),
        ("VAL: 1 (7.840)", SIGNAL_AMBER, "#FDF3E8"),
        ("TEST: 2 (29.950)", TEST_PURPLE, "#F2EDF6"),
    ]
    for c_i, (s_txt, s_col, s_bg) in enumerate(split_chips):
        cx_chip = s6_x + 0.012 + c_i * (chip_w + chip_gap)
        _draw_rounded_box(
            bg_ax, cx_chip, foot_y, chip_w, foot_h,
            facecolor=s_bg, edgecolor=s_col, linewidth=0.9, radius=0.005, zorder=2,
        )
        bg_ax.text(
            cx_chip + chip_w / 2.0, foot_y + foot_h / 2.0,
            s_txt, color=s_col, fontsize=7.2, fontweight="bold", ha="center", va="center", zorder=4,
        )

    fig.savefig(out_path, dpi=220, facecolor=PURE_PAPER)
    plt.close(fig)


def generate_fig_manual_override(out_path: Path) -> None:
    """Generate Slide 9 Case 4 Manual Override figure (~12.1x5.2 in) using Bappenda 1 frames 11636 vs 11643."""
    roi_cfg = load_roi_config(ROI_CONFIG_PATH)
    roi_entry = roi_cfg["bogor-kab-bappenda1"]
    video_path = REPO_ROOT / "data" / "raw" / "videos" / "atcs_bogor-kab-bappenda1_20261002_185759.mp4"
    if not video_path.is_file():
        raise FileNotFoundError(f"Missing raw Bappenda 1 video: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    sampled: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}
    try:
        for idx in (11636, 11643):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                raise RuntimeError(f"Cannot decode Bappenda 1 frame {idx}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            crop_pil, _, _, _ = build_roi_crop(Image.fromarray(rgb), roi_entry)
            gray = np.asarray(crop_pil.convert("L"))
            vis_rgb = enhance_for_projector(np.asarray(crop_pil), gamma=1.40)
            sampled[idx] = (vis_rgb, gray, difference_hash(gray))
    finally:
        cap.release()

    vis_11636, g_11636, h_11636 = sampled[11636]
    vis_11643, g_11643, h_11643 = sampled[11643]
    dh_ov = hamming_distance(h_11636, h_11643)
    ssim_ov = compute_ssim(g_11636, g_11643)
    ssim_str = f"{ssim_ov:.4f}".replace(".", ",")
    roi_h, roi_w = vis_11636.shape[:2]

    fig_w, fig_h = 12.13, 5.20
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=220, facecolor=PURE_PAPER)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    NAVY = "#0F233C"
    SURFACE = "#F8FAFC"
    BORDER = "#CBD5E1"
    OVERRIDE_BLUE = STEEL_BLUE
    OVERRIDE_BG = "#EAF1F6"
    WARN_RED = "#B83227"
    WARN_BG = "#FEE2E2"
    KEEP_GREEN = EMERALD
    KEEP_BG = "#D1FAE5"

    # Top Case Banner Strip (matching fig_dhash_case1.png style)
    _draw_rounded_box(
        ax, 0.010, 0.888, 0.980, 0.090,
        facecolor=OVERRIDE_BG, edgecolor=OVERRIDE_BLUE, linewidth=1.45, radius=0.009, zorder=1,
    )
    ax.text(
        0.022, 0.933,
        "KASUS 4 — Manual Override: Frame 11.636 vs 11.643  (Δ = 7 frame, ~0,28 dtk)",
        color=NAVY, fontsize=11.0, fontweight="bold", ha="left", va="center", zorder=4,
    )
    _draw_rounded_box(
        ax, 0.642, 0.902, 0.338, 0.062,
        facecolor=OVERRIDE_BLUE, edgecolor=OVERRIDE_BLUE, linewidth=0.0, radius=0.007, zorder=2,
    )
    ax.text(
        0.811, 0.933,
        "DIPERTAHANKAN OPERATOR (manual_override)",
        color=PURE_PAPER, fontsize=9.1, fontweight="bold", ha="center", va="center", zorder=4,
    )

    # Left & Center: Side-by-side large ROI images
    body_y = 0.058
    body_h = 0.810
    left_area_w = 0.635
    gap_im = 0.014
    im_card_w = (left_area_w - gap_im) / 2.0
    im_hdr_h = 0.068

    pair_cards = [
        (0, vis_11636, "1. Frame 11.636 (Existing)", "Anchor lolos di pool utama", NAVY),
        (1, vis_11643, "2. Frame 11.643 (Manual Override)", "Kandidat jarak dekat (Δ = 7)", OVERRIDE_BLUE),
    ]
    for c_idx, img_arr, c_title, c_sub, acc_col in pair_cards:
        cx = 0.010 + c_idx * (im_card_w + gap_im)
        _draw_rounded_box(
            ax, cx, body_y, im_card_w, body_h,
            facecolor=SURFACE, edgecolor=BORDER, linewidth=1.25, radius=0.009, zorder=1,
        )
        hdr_y = body_y + body_h - im_hdr_h
        _draw_rounded_box(
            ax, cx, hdr_y, im_card_w, im_hdr_h,
            facecolor=PURE_PAPER, edgecolor=BORDER, linewidth=1.0, radius=0.008, zorder=2,
        )
        _draw_rounded_box(
            ax, cx + 0.004, hdr_y + 0.008, 0.005, im_hdr_h - 0.016,
            facecolor=acc_col, edgecolor=acc_col, linewidth=0.0, radius=0.002, zorder=3,
        )
        ax.text(
            cx + 0.016, hdr_y + im_hdr_h * 0.52,
            c_title, color=NAVY, fontsize=10.2, fontweight="bold", ha="left", va="center", zorder=4,
        )
        pad_x = 0.010
        img_y = body_y + 0.054
        img_h = hdr_y - img_y - 0.012
        _fit_image_axes(
            fig, img_arr,
            cx + pad_x, img_y, im_card_w - 2.0 * pad_x, img_h,
            fig_w, fig_h,
        )
        ax.text(
            cx + im_card_w / 2.0, body_y + 0.026,
            c_sub, color=SLATE_GRAY, fontsize=8.8, fontweight="normal", ha="center", va="center", zorder=4,
        )

    # Right Column: Clear Annotation & Decision Card
    rx = 0.010 + left_area_w + 0.016
    rw = 0.990 - rx
    _draw_rounded_box(
        ax, rx, body_y, rw, body_h,
        facecolor=SURFACE, edgecolor=OVERRIDE_BLUE, linewidth=1.35, radius=0.009, zorder=1,
    )
    r_hdr_y = body_y + body_h - im_hdr_h
    _draw_rounded_box(
        ax, rx, r_hdr_y, rw, im_hdr_h,
        facecolor=NAVY, edgecolor=NAVY, linewidth=0.0, radius=0.008, zorder=2,
    )
    ax.text(
        rx + rw / 2.0, r_hdr_y + im_hdr_h / 2.0,
        "Evaluasi Otomatis & Alasan Override",
        color=PURE_PAPER, fontsize=10.2, fontweight="bold", ha="center", va="center", zorder=4,
    )

    # Box A: Penolakan Otomatis (Gap Min + dHash/SSIM)
    bx = rx + 0.014
    bw = rw - 0.028
    box_a_y = r_hdr_y - 0.252
    box_a_h = 0.232
    _draw_rounded_box(
        ax, bx, box_a_y, bw, box_a_h,
        facecolor=PURE_PAPER, edgecolor=WARN_RED, linewidth=1.15, radius=0.007, zorder=2,
    )
    _draw_rounded_box(
        ax, bx + 0.010, box_a_y + box_a_h - 0.056, bw - 0.020, 0.044,
        facecolor=WARN_BG, edgecolor=WARN_RED, linewidth=0.9, radius=0.005, zorder=3,
    )
    ax.text(
        bx + bw / 2.0, box_a_y + box_a_h - 0.034,
        "TERTOLAK ATURAN OTOMATIS",
        color=WARN_RED, fontsize=8.8, fontweight="bold", ha="center", va="center", zorder=4,
    )
    ax.text(
        bx + bw / 2.0, box_a_y + box_a_h * 0.50,
        r"$\Delta = 7 < 30$ (tertolak aturan Gap Min otomatis)",
        color=NAVY, fontsize=9.2, fontweight="bold", ha="center", va="center", zorder=4,
    )
    ax.text(
        bx + bw / 2.0, box_a_y + box_a_h * 0.23,
        f"d_H = {dh_ov} (<= 4)   |   SSIM = {ssim_str} (< 0,92)",
        color=SLATE_GRAY, fontsize=9.0, fontweight="bold", ha="center", va="center", zorder=4,
    )

    # Box B: Alasan Retensi Operator
    box_b_y = box_a_y - 0.246
    box_b_h = 0.228
    _draw_rounded_box(
        ax, bx, box_b_y, bw, box_b_h,
        facecolor=PURE_PAPER, edgecolor=OVERRIDE_BLUE, linewidth=1.15, radius=0.007, zorder=2,
    )
    ax.text(
        bx + bw / 2.0, box_b_y + box_b_h * 0.78,
        "TEMUAN VISUAL KURASI MANUAL",
        color=OVERRIDE_BLUE, fontsize=8.8, fontweight="bold", ha="center", va="center", zorder=4,
    )
    import textwrap
    reason_txt = textwrap.fill(
        "Mengandung kendaraan ber-Lampu Tidak Standar langka yang perlu direkam "
        "agar variasi kelas minoritas tetap terjaga di dataset Train.",
        width=36,
    )
    ax.text(
        bx + bw / 2.0, box_b_y + box_b_h * 0.36,
        reason_txt, color=CHARCOAL_BODY, fontsize=8.6, ha="center", va="center", linespacing=1.28, zorder=4,
    )

    # Box C: Final Verdict Pill
    box_c_y = body_y + 0.018
    box_c_h = box_b_y - box_c_y - 0.018
    _draw_rounded_box(
        ax, bx, box_c_y, bw, box_c_h,
        facecolor=KEEP_BG, edgecolor=KEEP_GREEN, linewidth=1.4, radius=0.008, zorder=2,
    )
    ax.text(
        bx + bw / 2.0, box_c_y + box_c_h * 0.65,
        "DIPERTAHANKAN OPERATOR\n(manual_override)",
        color=KEEP_GREEN, fontsize=10.6, fontweight="bold", ha="center", va="center", linespacing=1.22, zorder=4,
    )
    ax.text(
        bx + bw / 2.0, box_c_y + box_c_h * 0.18,
        "Masuk pool kurasi -> tahap anotasi Wave 1/2",
        color=NAVY, fontsize=8.3, fontweight="bold", ha="center", va="center", zorder=4,
    )

    ax.text(
        0.5, 0.022,
        f"Sumber: Bappenda 1 ROI ({roi_w}×{roi_h} px) · dihitung via src/data/roi.py (build_roi_crop, difference_hash, compute_ssim).",
        color=SLATE_GRAY, fontsize=8.4, ha="center", va="center", zorder=4,
    )

    fig.savefig(out_path, dpi=220, facecolor=PURE_PAPER)
    plt.close(fig)


def _load_bappenda1_roi_frames(indices: tuple[int, ...]) -> dict[int, dict[str, object]]:
    """Load real Bappenda 1 ROI crops, grayscale arrays, 8x9 int16 matrices, and dHash signatures."""
    roi_cfg = load_roi_config(ROI_CONFIG_PATH)
    roi_entry = roi_cfg["bogor-kab-bappenda1"]
    video_path = REPO_ROOT / "data" / "raw" / "videos" / "atcs_bogor-kab-bappenda1_20261002_185759.mp4"
    if not video_path.is_file():
        raise FileNotFoundError(f"Missing raw Bappenda 1 video: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    frame_data: dict[int, dict[str, object]] = {}
    try:
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                raise RuntimeError(f"Cannot decode Bappenda 1 frame {idx}")
            pil_rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            roi_crop, _, _, _ = build_roi_crop(pil_rgb, roi_entry)
            pil_gray = roi_crop.convert("L")
            gray_u8 = np.asarray(pil_gray, dtype=np.uint8)
            g_8x9 = np.asarray(pil_gray.resize(DEDUP_HASH_SIZE, Image.Resampling.LANCZOS), dtype=np.int16)
            bits_8x8 = (g_8x9[:, 1:] >= g_8x9[:, :-1]).astype(np.uint8)
            dhash_val = difference_hash(gray_u8, hash_size=DEDUP_HASH_SIZE)
            frame_data[idx] = {
                "roi_rgb": np.asarray(roi_crop, dtype=np.uint8),
                "gray_u8": gray_u8,
                "g_8x9": g_8x9,
                "bits": bits_8x8,
                "hash": dhash_val,
            }
    finally:
        cap.release()
    return frame_data


def _load_bappenda1_dhash_frames() -> tuple[dict[int, dict[str, object]], int, int, np.ndarray, np.ndarray]:
    """Load real Bappenda 1 ROI frames (60, 90, 270, 300) and verify exact Δ=30 dHash distances."""
    frame_data = _load_bappenda1_roi_frames((60, 90, 270, 300))

    dh_60_90 = hamming_distance(frame_data[60]["hash"], frame_data[90]["hash"])
    dh_270_300 = hamming_distance(frame_data[270]["hash"], frame_data[300]["hash"])
    if dh_60_90 != 3 or dh_270_300 != 9:
        raise RuntimeError(f"Unexpected dHash distances: d_H(60,90)={dh_60_90}, d_H(270,300)={dh_270_300}")

    xor_60_90 = np.bitwise_xor(frame_data[60]["bits"], frame_data[90]["bits"])
    xor_270_300 = np.bitwise_xor(frame_data[270]["bits"], frame_data[300]["bits"])
    assert int(xor_60_90.sum()) == 3 and int(xor_270_300.sum()) == 9
    return frame_data, dh_60_90, dh_270_300, xor_60_90, xor_270_300


def _generate_fig_dhash_case(
    out_path: Path,
    *,
    frame_data: dict[int, dict[str, object]],
    idx_a: int,
    idx_b: int,
    xor_mat: np.ndarray,
    dh: int,
    case_title: str,
    banner_badge: str,
    decision: str,
    cmp_text: str,
    verdict_note: str,
    row_bg: str,
    row_edge: str,
    pill_bg: str,
    pill_fg: str,
    active_hex: str,
) -> None:
    """Render a full-canvas 12.13x5.65 in projector-legible dHash case comparison."""
    fig_w, fig_h = 12.13, 5.65
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=220, facecolor=PURE_PAPER)
    bg_ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    bg_ax.set_xlim(0.0, 1.0)
    bg_ax.set_ylim(0.0, 1.0)
    bg_ax.axis("off")

    # Top Case Banner Strip
    _draw_rounded_box(
        bg_ax, 0.010, 0.892, 0.980, 0.088,
        facecolor=row_bg, edgecolor=row_edge, linewidth=1.45, radius=0.009, zorder=1,
    )
    bg_ax.text(
        0.024, 0.936, case_title,
        color=INK_BLACK, fontsize=12.6, fontweight="bold", ha="left", va="center", zorder=4,
    )
    _draw_rounded_box(
        bg_ax, 0.708, 0.905, 0.270, 0.062,
        facecolor=pill_bg, edgecolor=row_edge, linewidth=1.25, radius=0.007, zorder=2,
    )
    bg_ax.text(
        0.843, 0.936, banner_badge,
        color=pill_fg, fontsize=11.0, fontweight="bold", ha="center", va="center", zorder=4,
    )

    # 4 Column Header Pills
    col_specs = [
        (0.010, 0.205, "1. Input ROI Frame", "Bappenda 1 (527×440 px)", "#F1F5F9", "#4A6785"),
        (0.235, 0.238, "2. Resize 8×9 (uint8 → int16)", "dtype=int16 · bebas underflow", "#F1F5F9", STEEL_BLUE),
        (0.493, 0.210, "3. Gradien Horizontal 8×8 Bit", r"$h_{r,c}=\mathbb{I}(G_{r,c+1}\geq G_{r,c})$ (64 bit)", "#F1F5F9", "#3B5B7E"),
        (0.740, 0.250, "4. XOR & Jarak Hamming", rf"$d_H=\sum\mathrm{{XOR}}$ (ambang $\leq$ {DEDUP_HAMMING_THRESHOLD})", "#F1F5F9", SIGNAL_AMBER),
    ]
    hdr_y, hdr_h = 0.800, 0.078
    for cx, cw, title, sub, pastel_bg, accent in col_specs:
        _draw_rounded_box(bg_ax, cx, hdr_y, cw, hdr_h, facecolor=pastel_bg, edgecolor=accent, linewidth=1.15, radius=0.007, zorder=2)
        _draw_rounded_box(bg_ax, cx + 0.004, hdr_y + 0.003, cw - 0.008, 0.007, facecolor=accent, edgecolor=accent, linewidth=0.0, radius=0.003, zorder=3)
        bg_ax.text(cx + cw / 2.0, hdr_y + hdr_h * 0.68, title, color=INK_BLACK, fontsize=9.8, fontweight="bold", ha="center", va="center", zorder=4)
        bg_ax.text(cx + cw / 2.0, hdr_y + hdr_h * 0.28, sub, color=SLATE_GRAY, fontsize=8.3, ha="center", va="center", zorder=4)

    for ax_x in (0.225, 0.483):
        bg_ax.text(ax_x, hdr_y + hdr_h * 0.5, "▶", color="#64748B", fontsize=10.5, ha="center", va="center", zorder=4)

    # Two Rows for Frame idx_a (top) and Frame idx_b (bottom) across Cols 1-3
    row_top_y, row_bot_y = 0.056, 0.786
    row_gap = 0.020
    row_h = (row_bot_y - row_top_y - row_gap) / 2.0  # 0.355
    row_specs = [
        (idx_a, row_bot_y - row_h),
        (idx_b, row_top_y),
    ]

    row_centers_y: list[float] = []
    for fidx, ry in row_specs:
        # Subtle card backdrop spanning Cols 1-3
        _draw_rounded_box(
            bg_ax, 0.010, ry, 0.693, row_h,
            facecolor=WARM_ALABASTER, edgecolor=HAIRLINE, linewidth=1.15, radius=0.009, zorder=1,
        )
        lbl_y = ry + 0.026
        content_y = ry + 0.052
        content_h = row_h - 0.064
        content_mid_y = content_y + content_h / 2.0
        row_centers_y.append(content_mid_y)

        # Col 1: ROI Frame
        c1_x, c1_w = 0.018, 0.189
        rgb_enh = enhance_for_projector(frame_data[fidx]["roi_rgb"], gamma=1.36)
        _fit_image_axes(fig, rgb_enh, c1_x, content_y, c1_w, content_h, fig_w, fig_h)
        bg_ax.text(c1_x + c1_w / 2.0, lbl_y, f"Frame {fidx} (ROI)", color=INK_BLACK, fontsize=9.8, fontweight="bold", ha="center", va="center", zorder=4)

        # Col 2: 8x9 int16 Matrix
        c2_x, c2_w = 0.241, 0.226
        _draw_8x9_int16_heatmap(
            fig, frame_data[fidx]["g_8x9"], c2_x, content_y, c2_w, content_h, fig_w, fig_h,
            border_hex="#4A6785", cell_fontsize=6.8, grid_lw=0.65,
        )
        bg_ax.text(c2_x + c2_w / 2.0, lbl_y, f"G_{fidx} (8×9 int16)", color=INK_BLACK, fontsize=9.8, fontweight="bold", ha="center", va="center", zorder=4)

        # Col 3: 8x8 Gradient Binary Grid
        c3_x, c3_w = 0.501, 0.194
        bit_in = min(content_h * fig_h, c3_w * fig_w)
        bit_w_norm = bit_in / fig_w
        bit_h_norm = bit_in / fig_h
        bit_x = c3_x + (c3_w - bit_w_norm) / 2.0
        bit_y = content_y + (content_h - bit_h_norm) / 2.0
        _draw_8x8_bits_grid(
            fig, frame_data[fidx]["bits"], bit_x, bit_y, bit_in, fig_w, fig_h,
            one_hex="#1B3B5A", zero_hex="#E6ECF2", border_hex=STEEL_BLUE,
            diff_mask=xor_mat, diff_edge_hex=active_hex,
            cell_fontsize=9.8, grid_lw=0.65, diff_lw=1.8,
        )
        bg_ax.text(c3_x + c3_w / 2.0, lbl_y, f"h_{fidx} (8×8 bit)", color=INK_BLACK, fontsize=9.8, fontweight="bold", ha="center", va="center", zorder=4)

        # Row flow arrows (Col 1 -> Col 2 -> Col 3)
        for sx, ex in ((0.214, 0.236), (0.472, 0.494)):
            bg_ax.add_patch(
                FancyArrowPatch(
                    (sx, content_mid_y), (ex, content_mid_y),
                    arrowstyle="-|>,head_length=5.5,head_width=3.5",
                    color="#64748B", linewidth=1.6, zorder=4,
                )
            )

    # Col 4: Full-height XOR Grid + Verdict Card
    c4_x, c4_y, c4_w, c4_h = 0.740, 0.056, 0.250, 0.730
    _draw_rounded_box(
        bg_ax, c4_x, c4_y, c4_w, c4_h,
        facecolor=row_bg, edgecolor=row_edge, linewidth=1.45, radius=0.010, zorder=1,
    )

    xor_in = 2.12
    xor_w_norm = xor_in / fig_w
    xor_h_norm = xor_in / fig_h
    xor_x = c4_x + (c4_w - xor_w_norm) / 2.0
    xor_y = 0.392
    _draw_xor_grid(
        fig, xor_mat, xor_x, xor_y, xor_in, fig_w, fig_h,
        active_hex=active_hex, idle_hex="#F1F5F9", border_hex=row_edge,
        one_fontsize=11.4, zero_fontsize=9.2, grid_lw=0.75,
    )
    bg_ax.text(
        c4_x + c4_w / 2.0, 0.358,
        f"Peta XOR 8×8  ({dh} bit = 1)",
        color=INK_BLACK, fontsize=10.2, fontweight="bold", ha="center", va="center", zorder=4,
    )

    # Verdict Box below XOR Grid
    vx, vy, vw, vh = c4_x + 0.014, c4_y + 0.016, c4_w - 0.028, 0.256
    _draw_rounded_box(
        bg_ax, vx, vy, vw, vh,
        facecolor=PURE_PAPER, edgecolor=row_edge, linewidth=1.15, radius=0.008, zorder=2,
    )
    bg_ax.text(
        vx + vw / 2.0, vy + vh * 0.80,
        rf"$d_H = \sum\,\mathrm{{XOR}} = {dh}$",
        color=INK_BLACK, fontsize=13.2, fontweight="bold", ha="center", va="center", zorder=4,
    )
    bg_ax.text(
        vx + vw / 2.0, vy + vh * 0.58,
        cmp_text,
        color=SLATE_GRAY, fontsize=9.8, fontweight="bold", ha="center", va="center", zorder=4,
    )
    pill_h = 0.068
    pill_y = vy + 0.044
    _draw_rounded_box(
        bg_ax, vx + 0.012, pill_y, vw - 0.024, pill_h,
        facecolor=pill_bg, edgecolor=row_edge, linewidth=1.2, radius=0.007, zorder=3,
    )
    bg_ax.text(
        vx + vw / 2.0, pill_y + pill_h / 2.0,
        decision,
        color=pill_fg, fontsize=11.6, fontweight="bold", ha="center", va="center", zorder=4,
    )
    bg_ax.text(
        vx + vw / 2.0, vy + 0.020,
        verdict_note,
        color=SLATE_GRAY, fontsize=8.4, ha="center", va="center", zorder=4,
    )

    # Converging XOR connector from Row 0 & Row 1 h-grids into Col 4 XOR grid
    join_x = 0.715
    y_top_c, y_bot_c = row_centers_y[0], row_centers_y[1]
    xor_mid_y = xor_y + xor_h_norm / 2.0
    bg_ax.plot([0.703, join_x], [y_top_c, y_top_c], color=PRUSSIAN_INK, linewidth=1.7, zorder=3)
    bg_ax.plot([0.703, join_x], [y_bot_c, y_bot_c], color=PRUSSIAN_INK, linewidth=1.7, zorder=3)
    bg_ax.plot([join_x, join_x], [y_bot_c, y_top_c], color=PRUSSIAN_INK, linewidth=1.7, zorder=3)
    bg_ax.add_patch(
        FancyArrowPatch(
            (join_x + 0.008, xor_mid_y), (c4_x - 0.002, xor_mid_y),
            arrowstyle="-|>,head_length=5.5,head_width=3.6",
            color=row_edge, linewidth=2.0, zorder=4,
        )
    )
    bg_ax.text(
        join_x, xor_mid_y, "⊕",
        color=PURE_PAPER, fontsize=11.0, fontweight="bold", ha="center", va="center", zorder=6,
        bbox=dict(boxstyle="circle,pad=0.22", facecolor=PRUSSIAN_INK, edgecolor=PURE_PAPER, linewidth=1.1),
    )

    bg_ax.text(
        0.5, 0.024,
        "Sumber: Bappenda 1 ROI (527×440 px) · src/data/roi.py:77 (dtype=int16 mencegah unsigned underflow pada G[r, c+1] − G[r, c]) · Krawetz (2013).",
        color=SLATE_GRAY, fontsize=8.5, ha="center", va="center", zorder=4,
    )

    fig.savefig(out_path, dpi=220, facecolor=PURE_PAPER)
    plt.close(fig)


def generate_fig_dhash_case1(out_path: Path) -> None:
    """Generate full-canvas dHash Case 1 (Frame 60 vs Frame 90 -> rejected by dHash)."""
    frame_data, dh_60_90, _, xor_60_90, _ = _load_bappenda1_dhash_frames()
    _generate_fig_dhash_case(
        out_path,
        frame_data=frame_data,
        idx_a=60,
        idx_b=90,
        xor_mat=xor_60_90,
        dh=dh_60_90,
        case_title="KASUS 1 — Frame 60 vs Frame 90  (Δ = 30 frame, 1,2 dtk)",
        banner_badge=f"d_H = {dh_60_90} <= {DEDUP_HAMMING_THRESHOLD}  ->  DITOLAK dHash",
        decision="DITOLAK dHash",
        cmp_text=f"{dh_60_90} <= {DEDUP_HAMMING_THRESHOLD}  (ambang <= {DEDUP_HAMMING_THRESHOLD})",
        verdict_note="Frame hampir identik · langsung dibuang",
        row_bg="#FCF2F1",
        row_edge="#C53030",
        pill_bg="#FEE2E2",
        pill_fg="#991B1B",
        active_hex="#DC2626",
    )


def generate_fig_dhash_case2(out_path: Path) -> None:
    """Generate full-canvas dHash Case 2 (Frame 270 vs Frame 300 -> passed to SSIM)."""
    frame_data, _, dh_270_300, _, xor_270_300 = _load_bappenda1_dhash_frames()
    _generate_fig_dhash_case(
        out_path,
        frame_data=frame_data,
        idx_a=270,
        idx_b=300,
        xor_mat=xor_270_300,
        dh=dh_270_300,
        case_title="KASUS 2 — Frame 270 vs Frame 300  (Δ = 30 frame, 1,2 dtk)",
        banner_badge=f"d_H = {dh_270_300} > {DEDUP_HAMMING_THRESHOLD}  ->  LOLOS KE SSIM",
        decision="LOLOS KE SSIM",
        cmp_text=f"{dh_270_300} > {DEDUP_HAMMING_THRESHOLD}  (ambang <= {DEDUP_HAMMING_THRESHOLD})",
        verdict_note="Perubahan cukup signifikan · lanjut uji SSIM",
        row_bg="#EFF6F3",
        row_edge=EMERALD,
        pill_bg="#D1FAE5",
        pill_fg="#065F46",
        active_hex=EMERALD,
    )


def generate_fig_ssim_gaussian_kernel(out_path: Path) -> None:
    """Generate full-canvas 2-frame spatial SSIM visual from real Δ=30 Bappenda 1 frames (1800 vs 1830)."""
    frame_data = _load_bappenda1_roi_frames((270, 300, 1800, 1830))
    dh_1800_1830 = hamming_distance(frame_data[1800]["hash"], frame_data[1830]["hash"])
    ssim_1800_1830 = compute_ssim(frame_data[1800]["gray_u8"], frame_data[1830]["gray_u8"])
    ssim_270_300 = compute_ssim(frame_data[270]["gray_u8"], frame_data[300]["gray_u8"])
    if dh_1800_1830 != 5:
        raise RuntimeError(f"Unexpected d_H(1800,1830)={dh_1800_1830}, expected 5")
    if ssim_1800_1830 < 0.92 or ssim_270_300 >= 0.92:
        raise RuntimeError(
            f"Unexpected SSIM values: ssim(1800,1830)={ssim_1800_1830:.4f}, ssim(270,300)={ssim_270_300:.4f}"
        )

    # Exact 160x120 spatial SSIM map matching src/data/roi.py:compute_ssim
    a = cv2.resize(np.asarray(frame_data[1800]["gray_u8"], dtype=np.float64), (160, 120), interpolation=cv2.INTER_AREA)
    b = cv2.resize(np.asarray(frame_data[1830]["gray_u8"], dtype=np.float64), (160, 120), interpolation=cv2.INTER_AREA)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu_a = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(b, (11, 11), 1.5)
    sigma_a2 = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu_a * mu_a
    sigma_b2 = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu_b * mu_b
    sigma_ab = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu_a * mu_b
    ssim_map = ((2.0 * mu_a * mu_b + c1) * (2.0 * sigma_ab + c2)) / np.maximum(
        (mu_a * mu_a + mu_b * mu_b + c1) * (sigma_a2 + sigma_b2 + c2), 1e-12
    )

    k1d = cv2.getGaussianKernel(11, 1.5).ravel()
    k2d = np.outer(k1d, k1d)
    box1d = np.full(11, 1.0 / 11.0)
    offsets = np.arange(-5, 6)

    fig_w, fig_h = 12.13, 5.65
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=220, facecolor=PURE_PAPER)
    bg_ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    bg_ax.set_xlim(0.0, 1.0)
    bg_ax.set_ylim(0.0, 1.0)
    bg_ax.axis("off")

    panel_y0, panel_y1 = 0.052, 0.985
    panel_h = panel_y1 - panel_y0
    hdr_h = 0.086
    hdr_y = panel_y1 - hdr_h - 0.008

    panels = [
        (0.008, 0.296, "1. 2 Frame Uji Duplikasi (160×120 Gray)", "#F1F5F9", "#4A6785", "#F8FAFC"),
        (0.320, 0.322, "2. Jendela Spasial Gaussian 11×11 (σ = 1,5)", "#FDF6EE", SIGNAL_AMBER, "#FAF8F5"),
        (0.658, 0.334, "3. Peta Kemiripan SSIM & Skor Akhir", "#FCF2F1", "#B83227", "#FDF9F9"),
    ]
    for px, pw, title, hbg, accent, cbg in panels:
        _draw_rounded_box(bg_ax, px, panel_y0, pw, panel_h, facecolor=cbg, edgecolor=CARD_BORDER, linewidth=1.2, radius=0.010, zorder=1)
        _draw_rounded_box(bg_ax, px + 0.005, hdr_y, pw - 0.010, hdr_h, facecolor=hbg, edgecolor=accent, linewidth=1.2, radius=0.008, zorder=2)
        _draw_rounded_box(bg_ax, px + 0.009, hdr_y + 0.003, pw - 0.018, 0.007, facecolor=accent, edgecolor=accent, linewidth=0.0, radius=0.003, zorder=3)
        bg_ax.text(px + pw / 2.0, hdr_y + hdr_h * 0.54, title, color=PRUSSIAN_INK, fontsize=8.8, fontweight="bold", ha="center", va="center", zorder=4)

    for ax_x in (0.312, 0.650):
        bg_ax.text(ax_x, 0.51, "▶", color="#64748B", fontsize=10.5, ha="center", va="center", zorder=4)

    # --- Panel 1: 2 Input 160x120 Grayscale Frames (Frame 1800 vs Frame 1830) ---
    p1_x, p1_w = 0.008, 0.296
    img_h_norm = 0.290
    img_w_norm = (img_h_norm * fig_h * (160.0 / 120.0)) / fig_w
    img_x = p1_x + (p1_w - img_w_norm) / 2.0

    for fidx, iy, arr_raw in ((1800, 0.578, a), (1830, 0.140, b)):
        u8_img = np.clip(arr_raw, 0, 255).astype(np.uint8)
        rgb_stack = np.repeat(u8_img[:, :, None], 3, axis=2)
        vis_gray = enhance_for_projector(rgb_stack, gamma=1.28)[:, :, 0]
        ax_f = fig.add_axes([img_x, iy, img_w_norm, img_h_norm])
        ax_f.imshow(vis_gray, cmap="gray", vmin=0, vmax=255, aspect="equal", interpolation="nearest")
        ax_f.set_xticks([])
        ax_f.set_yticks([])
        for sp in ax_f.spines.values():
            sp.set_edgecolor("#4A6785")
            sp.set_linewidth(1.1)
        bg_ax.text(
            p1_x + p1_w / 2.0, iy - 0.024,
            f"Frame {fidx} · ROI 160×120 Grayscale",
            color=PRUSSIAN_INK, fontsize=7.9, fontweight="bold", ha="center", va="center", zorder=4,
        )

    _draw_rounded_box(bg_ax, p1_x + 0.012, 0.448, p1_w - 0.024, 0.082, facecolor="#EFF6F3", edgecolor=EMERALD, linewidth=1.1, radius=0.008, zorder=3)
    bg_ax.text(
        p1_x + p1_w / 2.0, 0.489,
        f"Δ = 30 frame (1,2 dtk)\nLolos dHash (d_H = {dh_1800_1830} > {DEDUP_HAMMING_THRESHOLD})",
        color="#065F46", fontsize=7.5, fontweight="bold", ha="center", va="center", linespacing=1.18, zorder=4,
    )
    bg_ax.text(
        p1_x + p1_w / 2.0, 0.078,
        f"Lolos tahap 1 karena perbedaan bit > {DEDUP_HAMMING_THRESHOLD}\n-> diteruskan ke uji struktural SSIM",
        color=CHARCOAL_BODY, fontsize=7.5, ha="center", va="center", linespacing=1.20, zorder=4,
    )

    # --- Panel 2: 11x11 Gaussian Weight Heatmap + 1D Profile vs Box Filter ---
    p2_x, p2_w = 0.320, 0.322
    hm_size_in = 1.72
    hm_w = hm_size_in / fig_w
    hm_h = hm_size_in / fig_h
    hm_x = p2_x + (p2_w - hm_w) / 2.0 - 0.015
    hm_y = 0.552

    ax_h = fig.add_axes([hm_x, hm_y, hm_w, hm_h])
    im_k = ax_h.imshow(k2d, cmap="YlGnBu", interpolation="nearest", origin="upper")
    ax_h.set_xticks(np.arange(0, 11, 2))
    ax_h.set_xticklabels([str(v) for v in range(-5, 6, 2)], fontsize=7.2, fontweight="bold", color=PRUSSIAN_INK)
    ax_h.set_yticks(np.arange(0, 11, 2))
    ax_h.set_yticklabels([str(v) for v in range(-5, 6, 2)], fontsize=7.2, fontweight="bold", color=PRUSSIAN_INK)
    ax_h.set_xticks(np.arange(-0.5, 11, 1), minor=True)
    ax_h.set_yticks(np.arange(-0.5, 11, 1), minor=True)
    ax_h.grid(which="minor", color="#94A3B8", linestyle="-", linewidth=0.45)
    ax_h.tick_params(which="minor", length=0)
    ax_h.text(5, 5, f"{k2d[5, 5]:.3f}\n(7,1%)", color=PURE_PAPER, fontsize=6.8, fontweight="bold", ha="center", va="center")
    ax_h.annotate(
        f"Pojok: {k2d[0, 0]:.1e}",
        xy=(0, 0), xytext=(2.4, 1.4),
        color=PRUSSIAN_INK, fontsize=6.9, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.16", facecolor=PURE_PAPER, edgecolor="#64748B", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#475569", lw=0.9),
    )
    cax_k = fig.add_axes([hm_x + hm_w + 0.008, hm_y, 0.010, hm_h])
    cb_k = fig.colorbar(im_k, cax=cax_k)
    cb_k.ax.tick_params(labelsize=6.9, colors=PRUSSIAN_INK)
    cb_k.outline.set_edgecolor("#64748B")

    bg_ax.text(
        p2_x + p2_w / 2.0, 0.486,
        "Pusat 3×3 = 47,9% | 5×5 = 82,9% | Total = 1,000",
        color=PRUSSIAN_INK, fontsize=7.2, fontweight="bold", ha="center", va="center", zorder=4,
    )

    ax_p = fig.add_axes([p2_x + 0.046, 0.140, p2_w - 0.064, 0.288])
    ax_p.set_facecolor(PURE_PAPER)
    ax_p.plot(offsets, k1d, color=STEEL_BLUE, linewidth=2.0, marker="o", markersize=3.8, label="Gaussian 1D (σ=1,5)", zorder=4)
    ax_p.fill_between(offsets, k1d, color="#4A7C96", alpha=0.14, zorder=2)
    ax_p.plot(offsets, box1d, color=SIGNAL_AMBER, linewidth=1.7, linestyle="--", label="Box Filter (1/11=0,091)", zorder=3)
    ax_p.grid(True, linestyle="--", linewidth=0.55, color=CARD_BORDER, zorder=0)
    for spine in ("top", "right"):
        ax_p.spines[spine].set_visible(False)
    ax_p.spines["left"].set_color("#64748B")
    ax_p.spines["bottom"].set_color("#64748B")
    ax_p.set_xlim(-5.3, 5.3)
    ax_p.set_ylim(0.0, 0.32)
    ax_p.set_xticks(range(-5, 6, 2))
    ax_p.tick_params(labelsize=7.2, colors=PRUSSIAN_INK)
    ax_p.set_xlabel("Offset dari piksel pusat (piksel)", fontsize=7.4, fontweight="bold", color=PRUSSIAN_INK, labelpad=2)
    ax_p.set_ylabel("Bobot 1D", fontsize=7.4, fontweight="bold", color=PRUSSIAN_INK, labelpad=2)
    ax_p.legend(loc="upper right", frameon=True, facecolor=PURE_PAPER, edgecolor="#94A3B8", fontsize=6.7)
    ax_p.text(
        0.0, 0.042,
        "Turun mulus ke tepi -> bebas artefak kotak",
        fontsize=6.9, fontweight="bold", color=PRUSSIAN_INK, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#EFF6F3", edgecolor=EMERALD, lw=0.95),
        zorder=5,
    )

    # --- Panel 3: Local SSIM Spatial Map & Final Score ---
    p3_x, p3_w = 0.658, 0.334
    smap_h = 0.340
    smap_w = (smap_h * fig_h * (160.0 / 120.0)) / fig_w
    smap_x = p3_x + (p3_w - smap_w) / 2.0 - 0.015
    smap_y = 0.530

    ax_s = fig.add_axes([smap_x, smap_y, smap_w, smap_h])
    im_s = ax_s.imshow(ssim_map, cmap="viridis", vmin=0.0, vmax=1.0, aspect="equal", interpolation="nearest")
    ax_s.set_xticks([])
    ax_s.set_yticks([])
    for sp in ax_s.spines.values():
        sp.set_edgecolor("#4A6785")
        sp.set_linewidth(1.1)

    cax_s = fig.add_axes([smap_x + smap_w + 0.008, smap_y, 0.011, smap_h])
    cb_s = fig.colorbar(im_s, cax=cax_s)
    cb_s.set_ticks([0.0, 0.5, 1.0])
    cb_s.ax.tick_params(labelsize=7.1, colors=PRUSSIAN_INK)
    cb_s.outline.set_edgecolor("#64748B")

    bg_ax.text(
        p3_x + p3_w / 2.0, 0.495,
        "Terang (~1,0): latar identik  |  Gelap: geser kendaraan",
        color=CHARCOAL_BODY, fontsize=7.1, fontweight="bold", ha="center", va="center", zorder=4,
    )

    # Formula Box
    _draw_rounded_box(bg_ax, p3_x + 0.014, 0.336, p3_w - 0.028, 0.132, facecolor=PURE_PAPER, edgecolor=CARD_BORDER, linewidth=1.0, radius=0.008, zorder=2)
    bg_ax.text(
        p3_x + p3_w / 2.0, 0.422,
        r"$\mathrm{SSIM}(x,y)=\frac{(2\mu_x\mu_y+C_1)(2\sigma_{xy}+C_2)}{(\mu_x^2+\mu_y^2+C_1)(\sigma_x^2+\sigma_y^2+C_2)}$",
        color=PRUSSIAN_INK, fontsize=9.1, ha="center", va="center", zorder=4,
    )
    bg_ax.text(
        p3_x + p3_w / 2.0, 0.360,
        r"$C_1=(0{,}01\cdot 255)^2=6{,}50,\quad C_2=(0{,}03\cdot 255)^2=58{,}52$",
        color=MUTED_CAPTION, fontsize=7.4, ha="center", va="center", zorder=4,
    )

    # Final Score Decision Box (Frame 1800 vs 1830)
    ssim_str = f"{ssim_1800_1830:.4f}".replace(".", ",")
    _draw_rounded_box(bg_ax, p3_x + 0.014, 0.180, p3_w - 0.028, 0.136, facecolor="#FEE2E2", edgecolor="#B83227", linewidth=1.35, radius=0.009, zorder=2)
    bg_ax.text(
        p3_x + p3_w / 2.0, 0.276,
        f"Skor Peta (Frame 1800 vs 1830): SSIM = {ssim_str} >= 0,92",
        color=PRUSSIAN_INK, fontsize=7.4, fontweight="bold", ha="center", va="center", zorder=4,
    )
    bg_ax.text(
        p3_x + p3_w / 2.0, 0.214,
        "KEPUTUSAN: DITOLAK SSIM (NEAR-DUPLICATE)",
        color="#991B1B", fontsize=7.9, fontweight="bold", ha="center", va="center", zorder=4,
    )

    # Contrast Reference Note (Frame 270 vs 300)
    ssim_ref_str = f"{ssim_270_300:.4f}".replace(".", ",")
    _draw_rounded_box(bg_ax, p3_x + 0.014, 0.072, p3_w - 0.028, 0.088, facecolor="#EFF6F3", edgecolor=EMERALD, linewidth=1.1, radius=0.008, zorder=2)
    bg_ax.text(
        p3_x + p3_w / 2.0, 0.116,
        f"Pembanding lolos: Frame 270 vs 300 (Δ = 30)\nSSIM = {ssim_ref_str} < 0,92  ->  LOLOS KE POOL",
        color="#065F46", fontsize=7.6, fontweight="bold", ha="center", va="center", linespacing=1.22, zorder=4,
    )

    bg_ax.text(
        0.5, 0.022,
        "Dihitung langsung pada Bappenda 1 ROI (160×120 grayscale) via src/data/roi.py:compute_ssim · Wang et al. (2004).",
        color=MUTED_CAPTION, fontsize=7.6, ha="center", va="center", zorder=4,
    )

    fig.savefig(out_path, dpi=220, facecolor=PURE_PAPER)
    plt.close(fig)


def generate_v21_case_previews(out_dir: Path) -> list[Path]:
    """Save clean Bappenda 1 ROI preview PNGs for v21 Δ=30 cases into _tmp_v21_cases."""
    out_dir.mkdir(parents=True, exist_ok=True)
    target_indices = (60, 90, 270, 300, 1800, 1830)
    frame_data = _load_bappenda1_roi_frames(target_indices)
    saved: list[Path] = []
    for idx in target_indices:
        vis_rgb = enhance_for_projector(frame_data[idx]["roi_rgb"], gamma=1.40)
        out_path = out_dir / f"bappenda1_f{idx}.png"
        Image.fromarray(vis_rgb).save(out_path)
        saved.append(out_path)
    return saved


def generate_fig09_clean(out_path: Path) -> None:
    """Tightly crop the 9 CCTV sample tiles from fig09 and re-pack into full-width 12.13x5.15 in canvas."""
    src_path = FIGURES_DIR / "fig09_kriteria_kelas_lampu.png"
    if not src_path.is_file():
        raise FileNotFoundError(f"Missing source figure: {src_path}")

    with Image.open(src_path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()

    # Locate the 9 embedded CCTV sample tiles dynamically (row-major: 3 Standar, 3 TidakStandar, 3 Pantulan)
    non_pastel = (np.min(rgb, axis=-1) < 225).astype(np.uint8)
    dilated = cv2.dilate(non_pastel, np.ones((5, 5), dtype=np.uint8))
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(dilated)
    raw_boxes: list[tuple[int, int, int, int]] = []
    for idx in range(1, num_labels):
        x, y, w, h, _ = stats[idx]
        if 150 <= w <= 350 and 150 <= h <= 350:
            raw_boxes.append((int(y), int(x), int(w), int(h)))
    if len(raw_boxes) != 9:
        raise RuntimeError(f"Expected 9 CCTV sample tiles in fig09, found {len(raw_boxes)}")

    # Group into 3 rows by y, then sort left-to-right by x within each row
    raw_boxes.sort(key=lambda b: b[0])
    row_tiles: list[list[np.ndarray]] = []
    for r in range(3):
        row_b = sorted(raw_boxes[r * 3 : (r + 1) * 3], key=lambda b: b[1])
        crops: list[np.ndarray] = []
        for y, x, w, h in row_b:
            inset = 4
            tile = rgb[y + inset : y + h - inset, x + inset : x + w - inset]
            crops.append(enhance_for_projector(tile, gamma=1.34))
        row_tiles.append(crops)

    rows_meta = [
        (
            "KELAS 0 · STANDAR (HIJAU)",
            "Kriteria Standar",
            "Cahaya putih/kuning terarah, intensitas wajar, tanpa glare ekstrem atau warna menyimpang.",
            "#EFF7F2",
            "#1E6B52",
            ["Pemda 2\nMobilStandar", "Pemda 2\nMobilStandar", "Bappenda 1\nMobilStandar"],
        ),
        (
            "KELAS 1 · TIDAKSTANDAR (MERAH)",
            "Kriteria TidakStandar",
            "Pendaran silau berlebih (glare), lampu sangat redup/mati sebelah, atau warna menyimpang (biru/merah/strobo).",
            "#FDF2F1",
            "#B83227",
            ["Bappenda 1\nMobilTidakStandar", "Bappenda 1\nMobilTidakStandar", "Pemda 2\nMobilTidakStandar"],
        ),
        (
            "LATAR BELAKANG · DIABAIKAN",
            "Pantulan Aspal",
            "Pantulan cahaya pada permukaan jalan tidak diberi label target agar detektor belajar menolaknya.",
            "#F1F5F9",
            "#475569",
            ["Bappenda 1\nPantulanCahaya", "Bappenda 1\nPantulanCahaya", "Bappenda 1\nPantulanCahaya"],
        ),
    ]

    fig_w, fig_h = 12.13, 5.15
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=220, facecolor=PURE_PAPER)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    margin_x = 0.006
    margin_y = 0.012
    gap_y = 0.016
    row_w = 1.0 - 2.0 * margin_x
    row_h = (1.0 - 2.0 * margin_y - 2.0 * gap_y) / 3.0

    info_w = 0.245
    info_gap = 0.012
    tiles_x0 = margin_x + 0.010 + info_w + info_gap
    tiles_right = margin_x + row_w - 0.010
    sub_gap = 0.011
    sub_w = (tiles_right - tiles_x0 - 2.0 * sub_gap) / 3.0
    sub_pad_y = 0.018
    sub_h = row_h - 2.0 * sub_pad_y

    for r_idx, ((badge_txt, title_txt, desc_txt, bg_hex, acc_hex, lbls), tiles) in enumerate(zip(rows_meta, row_tiles)):
        ry = 1.0 - margin_y - (r_idx + 1) * row_h - r_idx * gap_y
        _draw_rounded_box(
            ax, margin_x, ry, row_w, row_h,
            facecolor=bg_hex, edgecolor=acc_hex, linewidth=1.35, radius=0.010, zorder=1,
        )
        # Left category block: badge + criteria description
        ix = margin_x + 0.012
        badge_h = 0.056
        badge_y = ry + row_h - badge_h - 0.024
        _draw_rounded_box(
            ax, ix, badge_y, info_w - 0.006, badge_h,
            facecolor=acc_hex, edgecolor=acc_hex, linewidth=0.0, radius=0.007, zorder=2,
        )
        ax.text(
            ix + (info_w - 0.006) / 2.0, badge_y + badge_h / 2.0,
            badge_txt, color=PURE_PAPER, fontsize=8.4, fontweight="bold",
            ha="center", va="center", zorder=3,
        )
        ax.text(
            ix, ry + row_h * 0.56,
            title_txt, color=INK_BLACK, fontsize=10.4, fontweight="bold",
            ha="left", va="center", zorder=3,
        )
        import textwrap
        wrapped = textwrap.fill(desc_txt, width=37)
        ax.text(
            ix, ry + row_h * 0.27,
            wrapped, color=CHARCOAL_BODY, fontsize=8.2,
            ha="left", va="center", linespacing=1.26, zorder=3,
        )

        # Right 3 packed sample cards filling the full remaining row width
        for c_idx, (tile_arr, lbl) in enumerate(zip(tiles, lbls)):
            sx = tiles_x0 + c_idx * (sub_w + sub_gap)
            sy = ry + sub_pad_y
            _draw_rounded_box(
                ax, sx, sy, sub_w, sub_h,
                facecolor=PURE_PAPER, edgecolor="#CBD5E1", linewidth=1.0, radius=0.008, zorder=2,
            )
            # Square image inside left portion of sub-card, sized by sub_h
            pad_in_y = 0.014
            im_h = sub_h - 2.0 * pad_in_y
            im_w = (im_h * fig_h) / fig_w  # exact 1:1 square in physical inches
            im_x = sx + 0.008
            im_y = sy + pad_in_y
            iax = fig.add_axes([im_x, im_y, im_w, im_h])
            iax.imshow(tile_arr)
            iax.set_xticks([])
            iax.set_yticks([])
            for sp in iax.spines.values():
                sp.set_edgecolor(acc_hex)
                sp.set_linewidth(1.25)

            # Label neatly beside the square tile inside the sub-card
            tx = im_x + im_w + 0.009
            tw = (sx + sub_w - 0.006) - tx
            cam_part, cls_part = lbl.split("\n", 1)
            ax.text(
                tx + tw / 2.0, sy + sub_h * 0.62,
                cam_part, color=INK_BLACK, fontsize=9.2, fontweight="bold",
                ha="center", va="center", zorder=4,
            )
            ax.text(
                tx + tw / 2.0, sy + sub_h * 0.36,
                f"({cls_part})", color=acc_hex, fontsize=7.9, fontweight="bold",
                ha="center", va="center", zorder=4,
            )

    fig.savefig(out_path, dpi=220, facecolor=PURE_PAPER)
    plt.close(fig)


def generate_fig01b_v19(out_path: Path) -> None:
    """Generate clean Slide 5 logic flow diagram with Wave 0/1/2 HITL terminology."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon
    from matplotlib.path import Path as MplPath

    fig, ax = plt.subplots(figsize=(13, 9.2))
    ax.set_xlim(0, 13.0)
    ax.set_ylim(0, 9.2)
    ax.axis("off")

    def draw_band(x: float, y: float, w: float, h: float, title: str, fc: str, ec: str) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.04,rounding_size=0.16",
                linewidth=1.2,
                edgecolor=ec,
                facecolor=fc,
            )
        )
        ax.text(x + 0.22, y + h - 0.22, title, ha="left", va="center", fontsize=10.5, weight="bold", color="#1e4e68")

    def draw_box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        desc: str = "",
        fc: str = "#edf5f8",
        ec: str = "#285d78",
    ) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.04,rounding_size=0.12",
                linewidth=1.5,
                edgecolor=ec,
                facecolor=fc,
            )
        )
        if desc:
            ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=10.8, weight="bold", color="#102a43")
            ax.text(x + w / 2, y + h * 0.28, desc, ha="center", va="center", fontsize=9.2, color="#334e68", linespacing=1.3)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=10.8, weight="bold", color="#102a43")

    def draw_diamond(cx: float, cy: float, rx: float, ry: float, text: str) -> None:
        pts = [(cx, cy + ry), (cx + rx, cy), (cx, cy - ry), (cx - rx, cy)]
        ax.add_patch(Polygon(pts, closed=True, facecolor="#fff8e8", edgecolor="#c58b1f", linewidth=1.6))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=9.6, weight="bold", color="#4a3410", linespacing=1.25)

    def draw_label(x: float, y: float, text: str, color: str) -> None:
        ax.text(
            x,
            y,
            text,
            ha="center",
            va="center",
            fontsize=9.2,
            weight="bold",
            color=color,
            zorder=5,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=color, linewidth=0.9),
        )

    def draw_arrow(
        p1: tuple[float, float],
        p2: tuple[float, float],
        label: str | None = None,
        label_xy: tuple[float, float] | None = None,
        label_color: str = "#1f2933",
        color: str = "#486581",
    ) -> None:
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=14, color=color, lw=1.8, zorder=2))
        if label:
            lx, ly = label_xy if label_xy else ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)
            draw_label(lx, ly, label, label_color)

    def draw_ortho(
        points: list[tuple[float, float]],
        label: str | None = None,
        label_xy: tuple[float, float] | None = None,
        label_color: str = "#1f2933",
        color: str = "#486581",
    ) -> None:
        codes = [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1)
        ax.add_patch(PathPatch(MplPath(points, codes), facecolor="none", edgecolor=color, lw=1.8, joinstyle="round", zorder=2))
        ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=14, color=color, lw=1.8, zorder=2))
        if label and label_xy:
            draw_label(label_xy[0], label_xy[1], label, label_color)

    ax.text(6.5, 8.86, "Logika Keputusan & Alur Pemrosesan Pipeline Dataset", ha="center", va="center", fontsize=16.5, weight="bold", color="#102a43")

    # Band 1: Sampling & Deduplikasi
    draw_band(0.25, 5.34, 12.50, 3.16, "1. SAMPLING & DEDUPLIKASI", "#f7fafc", "#cbd5e1")
    draw_box(0.45, 7.22, 2.00, 0.88, "Video CCTV & ROI", "5 aliran ATCS\nPoligon ROI kamera")
    draw_diamond(4.55, 7.66, 1.48, 0.56, "Jarak temporal >= ambang\n& dHash/SSIM lolos?")
    draw_box(6.90, 7.26, 2.55, 0.80, "Masuk Pool Kandidat", "Lolos jarak & deduplikasi", fc="#e8f6ef", ec="#2b8a57")

    draw_diamond(4.55, 6.02, 1.42, 0.52, "Kurasi manual:\nmemuat kejadian langka?")
    draw_box(0.55, 5.64, 1.75, 0.76, "Dibuang", "Tidak dipakai", fc="#fdecec", ec="#c0392b")
    draw_box(6.90, 5.64, 2.55, 0.76, "Tetap Dipertahankan", "Masuk kurasi event manual", fc="#e8f6ef", ec="#2b8a57")
    draw_box(10.15, 6.38, 2.35, 0.90, "Pool Frame Terkurasi", "Siap tahap anotasi", fc="#e6f0fa", ec="#2b6cb0")

    draw_arrow((2.50, 7.66), (3.03, 7.66))
    draw_arrow((6.07, 7.66), (6.85, 7.66), label="Ya", label_xy=(6.46, 7.66), label_color="#1b7a43")
    draw_arrow((4.55, 7.08), (4.55, 6.57), label="Tidak", label_xy=(4.55, 6.84), label_color="#b42318")
    draw_arrow((3.10, 6.02), (2.35, 6.02), label="Tidak", label_xy=(2.74, 6.02), label_color="#b42318")
    draw_arrow((6.00, 6.02), (6.85, 6.02), label="Ya", label_xy=(6.43, 6.02), label_color="#1b7a43")
    draw_ortho([(9.50, 7.66), (9.82, 7.66), (9.82, 7.00), (10.11, 7.00)])
    draw_ortho([(9.50, 6.02), (9.82, 6.02), (9.82, 6.66), (10.11, 6.66)])

    # Band 2: Anotasi 3-Wave
    draw_band(0.25, 3.18, 12.50, 1.88, "2. ANOTASI 3-WAVE (WAVE 0/1/2 · HITL)", "#f7fafc", "#cbd5e1")
    draw_box(0.50, 3.40, 3.50, 1.10, "Anotasi Manual Awal", "Wave 0: 528 frame manual awal\nLabel manual oleh anotator")
    draw_box(4.75, 3.40, 3.50, 1.10, "Model Grounding DINO", "Confidence >= tau & NMS\nProposal bounding box otomatis")
    draw_box(9.00, 3.40, 3.50, 1.10, "Koreksi Manual HITL", "Pertahankan / Geser / Ubah Kelas\nHapus / Tambah kotak")

    draw_ortho([(11.325, 6.33), (11.325, 5.19), (3.92, 5.19), (3.92, 4.55)])
    draw_arrow((4.05, 3.95), (4.70, 3.95))
    draw_arrow((8.30, 3.95), (8.95, 3.95))

    # Band 3: Split & Verifikasi
    draw_band(0.25, 0.22, 12.50, 2.66, "3. SPLIT KAMERA & VERIFIKASI", "#f7fafc", "#cbd5e1")
    draw_diamond(2.25, 1.50, 1.38, 0.62, "Kamera test?")
    draw_box(4.85, 1.68, 3.35, 0.82, "Wave 0 · Kurasi Manual HITL", "Bappenda 2 & PDAM 2 (254 frame Test)", fc="#f3ecfa", ec="#7b4397")
    draw_box(4.85, 0.46, 3.35, 0.82, "Train / Validasi", "Train: Bappenda 1 & 3 · Val: Pemda 2", fc="#edf5f8", ec="#285d78")
    draw_box(9.05, 0.96, 3.45, 1.08, "Ekspor .txt YOLO 2-Kelas\n& Verifikasi Integritas", "Standar (0), TidakStandar (1) · 1.790 frame", fc="#e8f6ef", ec="#1e6b43")

    draw_ortho([(10.75, 3.35), (10.75, 3.02), (3.72, 3.02), (3.72, 2.38), (2.25, 2.38), (2.25, 2.16)])
    draw_ortho([(3.67, 1.50), (3.98, 1.50), (3.98, 2.09), (4.80, 2.09)], label="Ya", label_xy=(4.36, 2.09), label_color="#1b7a43")
    draw_ortho([(3.67, 1.50), (3.98, 1.50), (3.98, 0.87), (4.80, 0.87)], label="Tidak", label_xy=(4.36, 0.87), label_color="#b42318")
    draw_ortho([(8.25, 2.09), (8.62, 2.09), (8.62, 1.68), (9.00, 1.68)])
    draw_ortho([(8.25, 0.87), (8.62, 0.87), (8.62, 1.32), (9.00, 1.32)])

    fig.tight_layout()
    fig.savefig(out_path, dpi=240, bbox_inches="tight", facecolor=PURE_PAPER)
    plt.close(fig)


def generate_all() -> dict[str, Path]:
    outputs = {
        "slide4_video_muted": PRESENTASI_DIR / "slide4_video_muted.mp4",
        "slide4_rapat_gif": PRESENTASI_DIR / "slide4_rapat.gif",
        "slide4_excel_pie_gif": PRESENTASI_DIR / "slide4_excel_pie.gif",
        "slide4_excel_bar_gif": PRESENTASI_DIR / "slide4_excel_bar.gif",
        "fig_cover_flashback_bg": PRESENTASI_DIR / "fig_cover_flashback_bg.png",
        "fig_slide4_polaroids": PRESENTASI_DIR / "fig_slide4_polaroids.png",
        "fig_closing_glass_bg": PRESENTASI_DIR / "fig_closing_glass_bg.png",
        "fig_bbox_5cam_trainval": PRESENTASI_DIR / "fig_bbox_5cam_trainval.png",
        "fig_bbox_cam_bappenda1": PRESENTASI_DIR / "fig_bbox_cam_bappenda1.png",
        "fig_bbox_cam_bappenda3": PRESENTASI_DIR / "fig_bbox_cam_bappenda3.png",
        "fig_bbox_cam_pemda2": PRESENTASI_DIR / "fig_bbox_cam_pemda2.png",
        "fig_bbox_5cam_test": PRESENTASI_DIR / "fig_bbox_5cam_test.png",
        "fig02_kamera_roi_split_clean": PRESENTASI_DIR / "fig02_kamera_roi_split_clean.png",
        "fig02_kamera_roi_split_v20": PRESENTASI_DIR / "fig02_kamera_roi_split_v20.png",
        "fig05_contoh_proposal_koreksi_clean": PRESENTASI_DIR / "fig05_contoh_proposal_koreksi_clean.png",
        "fig04_distribusi_bbox_final_clean": PRESENTASI_DIR / "fig04_distribusi_bbox_final_clean.png",
        "fig_scraping_branch": PRESENTASI_DIR / "fig_scraping_branch.png",
        "fig_sampling_frame": PRESENTASI_DIR / "fig_sampling_frame.png",
        "fig_manual_override_case": PRESENTASI_DIR / "fig_manual_override_case.png",
        "fig_dhash_case1": PRESENTASI_DIR / "fig_dhash_case1.png",
        "fig_dhash_case2": PRESENTASI_DIR / "fig_dhash_case2.png",
        "fig_ssim_gaussian_kernel": PRESENTASI_DIR / "fig_ssim_gaussian_kernel.png",
        "fig09_kriteria_kelas_lampu_clean": PRESENTASI_DIR / "fig09_kriteria_kelas_lampu_clean.png",
        "fig01b_logika_pipeline_v19": PRESENTASI_DIR / "fig01b_logika_pipeline_v19.png",
    }
    generate_slide4_muted_video(outputs["slide4_video_muted"])
    generate_slide4_rapat_gif(outputs["slide4_rapat_gif"])
    generate_slide4_excel_pie_gif(outputs["slide4_excel_pie_gif"])
    generate_slide4_excel_bar_gif(outputs["slide4_excel_bar_gif"])
    generate_cover_flashback_bg(outputs["fig_cover_flashback_bg"])
    generate_slide4_polaroids(outputs["fig_slide4_polaroids"])
    generate_closing_glass_bg(outputs["fig_closing_glass_bg"])
    generate_fig_bbox_5cam_trainval(outputs["fig_bbox_5cam_trainval"])
    generate_fig_bbox_cam_bappenda1(outputs["fig_bbox_cam_bappenda1"])
    generate_fig_bbox_cam_bappenda3(outputs["fig_bbox_cam_bappenda3"])
    generate_fig_bbox_cam_pemda2(outputs["fig_bbox_cam_pemda2"])
    generate_fig_bbox_5cam_test(outputs["fig_bbox_5cam_test"])
    generate_fig02_clean(outputs["fig02_kamera_roi_split_clean"])
    generate_fig02_roi_v20(outputs["fig02_kamera_roi_split_v20"])
    generate_fig05_clean(outputs["fig05_contoh_proposal_koreksi_clean"])
    generate_fig04_clean(outputs["fig04_distribusi_bbox_final_clean"])
    generate_fig_scraping_branch(outputs["fig_scraping_branch"])
    generate_fig_sampling_frame(outputs["fig_sampling_frame"])
    generate_fig_manual_override(outputs["fig_manual_override_case"])
    generate_fig_dhash_case1(outputs["fig_dhash_case1"])
    generate_fig_dhash_case2(outputs["fig_dhash_case2"])
    generate_fig_ssim_gaussian_kernel(outputs["fig_ssim_gaussian_kernel"])
    generate_v21_case_previews(PRESENTASI_DIR / "_tmp_v21_cases")
    generate_fig09_clean(outputs["fig09_kriteria_kelas_lampu_clean"])
    generate_fig01b_v19(outputs["fig01b_logika_pipeline_v19"])
    return outputs


if __name__ == "__main__":
    outs = generate_all()
    for name, path in outs.items():
        if path.suffix.lower() in {".png", ".gif"}:
            with Image.open(path) as im:
                n_frames = getattr(im, "n_frames", 1)
                print(
                    f"[OK] {name}: {path} -> {im.size[0]}x{im.size[1]} px "
                    f"(frames={n_frames}, {path.stat().st_size:,} bytes)"
                )
        else:
            print(f"[OK] {name}: {path} ({path.stat().st_size:,} bytes)")
