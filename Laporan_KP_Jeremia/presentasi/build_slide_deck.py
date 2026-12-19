"""Generate the 29-slide executive presentation deck (Slide-Deck.pptx)."""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from lxml import etree
from PIL import Image, ImageOps
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls, qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BASE_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.roi import (
    build_roi_crop,
    compute_ssim,
    difference_hash,
    hamming_distance,
    load_roi_config,
)

PRESENTASI_DIR = Path(__file__).resolve().parent
if str(PRESENTASI_DIR) not in sys.path:
    sys.path.insert(0, str(PRESENTASI_DIR))

from gen_v6_figures import enhance_for_projector

FIGURES_DIR = BASE_DIR / "datasets" / "figures"
DATASETS_DIR = BASE_DIR / "datasets"
LOGBOOK_DIR = BASE_DIR / "Dokumentasi" / "Logbook"
DEFAULT_OUTPUT_PPTX = PRESENTASI_DIR / "Slide-Deck.pptx"
FIG_SCRAPING_BRANCH = PRESENTASI_DIR / "fig_scraping_branch.png"
FIG_SAMPLING_FRAME = PRESENTASI_DIR / "fig_sampling_frame.png"
FIG_DHASH_SSIM = PRESENTASI_DIR / "fig_dhash_ssim_mechanism.png"
FIG_DHASH_CASE1 = PRESENTASI_DIR / "fig_dhash_case1.png"
FIG_DHASH_CASE2 = PRESENTASI_DIR / "fig_dhash_case2.png"
FIG_MANUAL_OVERRIDE = PRESENTASI_DIR / "fig_manual_override_case.png"
FIG_SAMPLING_CAM = PRESENTASI_DIR / "fig_sampling_per_camera.png"
FIG_DEDUP_PAIRS = PRESENTASI_DIR / "fig_dedup_frame_pairs.png"
FIG_SSIM_KERNEL = PRESENTASI_DIR / "fig_ssim_gaussian_kernel.png"
FIG_BBOX_5CAM_TRAINVAL = PRESENTASI_DIR / "fig_bbox_5cam_trainval.png"
FIG_BBOX_CAM_BAPPENDA1 = PRESENTASI_DIR / "fig_bbox_cam_bappenda1.png"
FIG_BBOX_CAM_BAPPENDA3 = PRESENTASI_DIR / "fig_bbox_cam_bappenda3.png"
FIG_BBOX_CAM_PEMDA2 = PRESENTASI_DIR / "fig_bbox_cam_pemda2.png"
FIG_BBOX_5CAM_TEST = PRESENTASI_DIR / "fig_bbox_5cam_test.png"
FIG_SLIDE4_POLAROIDS = PRESENTASI_DIR / "fig_slide4_polaroids.png"
FIG_ROI_CLEAN = PRESENTASI_DIR / "fig02_kamera_roi_split_clean.png"
FIG_ROI_V20 = PRESENTASI_DIR / "fig02_kamera_roi_split_v20.png"
FIG_PROPOSAL_CLEAN = PRESENTASI_DIR / "fig05_contoh_proposal_koreksi_clean.png"
FIG_DIST_CLEAN = PRESENTASI_DIR / "fig04_distribusi_bbox_final_clean.png"
FIG_KRITERIA_CLEAN = PRESENTASI_DIR / "fig09_kriteria_kelas_lampu_clean.png"
FIG_LOGIKA_PIPELINE_V19 = PRESENTASI_DIR / "fig01b_logika_pipeline_v19.png"
FIG_COVER_BG = PRESENTASI_DIR / "fig_cover_flashback_bg.png"
FIG_CLOSING_BG = PRESENTASI_DIR / "fig_closing_glass_bg.png"
LOGO_ITS = BASE_DIR / "figs" / "logoITS.png"
LOGO_MATEMATIKA = PRESENTASI_DIR / "fig" / "logo_matematika-its-besar.png"
LOGO_DISKOMINFO = BASE_DIR / "figs" / "logoPerusahaan.png"
SOTK_DISKOMINFO = BASE_DIR / "figs" / "sotk-diskominfo.png"
FIG_TEACHER_LOG = PRESENTASI_DIR / "teacher_v3_nb_log.png"
FIG_QUANT_MODELS_FPS = PRESENTASI_DIR / "fig_quant_models_fps.png"
FIG_QUANT_CHISQUARE = PRESENTASI_DIR / "fig_quant_chisquare_prop.png"
FIG_QUANT_EXPOSURE_MWU = PRESENTASI_DIR / "fig_quant_exposure_mwu.png"
FIG_QUANT_SPEED_RATE = PRESENTASI_DIR / "fig_quant_speed_rate.png"
FIG_QUANT_SURVEY_PRIORITY = PRESENTASI_DIR / "fig_quant_survey_priority.png"
VID_SLIDE4 = PRESENTASI_DIR / "slide4_video_muted.mp4"
SLIDE4_MEDIA_SLOTS_PATH = PRESENTASI_DIR / "slide4_media_slots.json"
POSTER_SLIDE4 = PRESENTASI_DIR / "slide4_video_poster.jpg"
RAW_VIDEO_PATH = REPO_ROOT / "data" / "raw" / "videos" / "atcs_bogor-kab-bappenda1_20261002_185759.mp4"
ROI_CONFIG_PATH = REPO_ROOT / "data" / "config" / "roi_config.json"

# 16:9 Widescreen dimensions
SLIDE_WIDTH = Inches(13.333)
SLIDE_HEIGHT = Inches(7.5)
TOTAL_SLIDES = 29

# Monochrome Consulting Palette (Black / White / Gray + Semantic Data Markers)
WARM_ALABASTER = RGBColor(0xF8, 0xFA, 0xFC)  # #F8FAFC
BENTO_BG = RGBColor(0xF8, 0xFA, 0xFC)        # #F8FAFC (Content Bento canvas)
PURE_PAPER = RGBColor(0xFF, 0xFF, 0xFF)      # #FFFFFF
INK_BLACK = RGBColor(0x11, 0x18, 0x27)       # #111827
SLATE_GRAY = RGBColor(0x4B, 0x55, 0x63)      # #4B5563
MUTED_GRAY = RGBColor(0x64, 0x74, 0x8B)      # #64748B
PRUSSIAN_INK = INK_BLACK                     # #111827
DARK_CARD_BG = RGBColor(0x1F, 0x29, 0x37)    # #1F2937
DARK_CARD_BORDER = RGBColor(0x37, 0x41, 0x51)# #374151
SIGNAL_AMBER = INK_BLACK                     # #111827 (headings monochrome)
AMBER_LIGHT = RGBColor(0x94, 0xA3, 0xB8)     # #94A3B8
CHARCOAL_BODY = INK_BLACK                    # #111827
MUTED_CAPTION = SLATE_GRAY                   # #4B5563
HAIRLINE = RGBColor(0xCB, 0xD5, 0xE1)        # #CBD5E1 (Bento hairline border)
ROW_ALT = RGBColor(0xF8, 0xFA, 0xFC)         # #F8FAFC
LIGHT_TEXT = RGBColor(0xE2, 0xE8, 0xF0)      # #E2E8F0
MUTED_LIGHT = MUTED_GRAY                     # #64748B

# Semantic Data Colors (reserved strictly for data class markers)
EMERALD_STANDAR = RGBColor(0x1E, 0x6B, 0x52) # #1E6B52
CRIMSON_TIDAK = RGBColor(0xB8, 0x32, 0x27)   # #B83227
AMBER_SEMANTIC = RGBColor(0xC8, 0x6D, 0x1F)  # #C86D1F
SPLIT_TRAIN = RGBColor(0x28, 0x5D, 0x78)     # #285D78
SPLIT_VAL = RGBColor(0xC8, 0x6D, 0x1F)       # #C86D1F
SPLIT_TEST = RGBColor(0x5B, 0x3E, 0x7A)      # #5B3E7A
SOFT_TRAIN = RGBColor(0xEA, 0xF1, 0xF6)      # #EAF1F6
SOFT_VAL = RGBColor(0xFD, 0xF3, 0xE8)        # #FDF3E8
SOFT_TEST = RGBColor(0xF3, 0xEF, 0xF7)       # #F3EFF7
SLATE_BLUE = RGBColor(0x47, 0x55, 0x69)      # #475569

# Neutral Tints
SOFT_SLATE = RGBColor(0xF1, 0xF5, 0xF9)      # #F1F5F9
SOFT_AMBER = RGBColor(0xF8, 0xFA, 0xFC)      # #F8FAFC
SOFT_EMERALD = RGBColor(0xEF, 0xF6, 0xF3)    # #EFF6F3
SOFT_ROSE = RGBColor(0xFC, 0xF2, 0xF1)       # #FCF2F1
SOFT_STEEL = RGBColor(0xF1, 0xF5, 0xF9)      # #F1F5F9
SOFT_PLUM = RGBColor(0xF8, 0xFA, 0xFC)       # #F8FAFC
SOFT_HEADER_BG = RGBColor(0xF8, 0xFA, 0xFC)  # #F8FAFC
NAVY_SOFT = INK_BLACK                        # #111827
SLATE_BORDER = MUTED_GRAY                    # #64748B

# Typography (clean native Windows PowerPoint metrics matching Slide-Deck.md)
FONT_TITLE = "Segoe UI"
FONT_BODY = "Segoe UI"
FONT_MONO = "Consolas"


def set_slide_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_layout_rect(
    layout,
    shape_id: int,
    name: str,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_hex: str,
) -> None:
    """Append a flat, shadowless rectangle shape directly onto a SlideLayout."""
    sp_xml = f"""
    <p:sp {nsdecls('p', 'a')}>
      <p:nvSpPr>
        <p:cNvPr id="{shape_id}" name="{name}"/>
        <p:cNvSpPr/>
        <p:nvPr/>
      </p:nvSpPr>
      <p:spPr>
        <a:xfrm>
          <a:off x="{int(Inches(left))}" y="{int(Inches(top))}"/>
          <a:ext cx="{int(Inches(width))}" cy="{int(Inches(height))}"/>
        </a:xfrm>
        <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
        <a:solidFill><a:srgbClr val="{fill_hex}"/></a:solidFill>
        <a:ln><a:noFill/></a:ln>
        <a:effectLst/>
      </p:spPr>
    </p:sp>
    """
    layout.shapes._spTree.append(parse_xml(sp_xml))


def _remove_layout_placeholders(layout, keep_idxs: set[int]) -> None:
    for ph in list(layout.placeholders):
        if ph.placeholder_format.idx not in keep_idxs:
            sp = ph._element
            sp.getparent().remove(sp)


def _style_layout_placeholder(
    ph,
    *,
    left: float,
    top: float,
    width: float,
    height: float,
    font_name: str,
    size_pt: float,
    color: RGBColor,
    bold: bool = False,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    text: str | None = None,
) -> None:
    ph.left = Inches(left)
    ph.top = Inches(top)
    ph.width = Inches(width)
    ph.height = Inches(height)
    tf = ph.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    if text is not None:
        p.text = text
    for run in p.runs:
        run.font.name = font_name
        run.font.size = Pt(size_pt)
        run.font.bold = bold
        run.font.color.rgb = color


def strip_empty_placeholders(slide) -> None:
    """Remove unused auto-cloned placeholder boxes so custom slide typography stays clean."""
    for sh in list(slide.shapes):
        if sh.is_placeholder:
            sp = sh._element
            sp.getparent().remove(sp)


def configure_theme_and_master(prs: Presentation):
    """Program Slide Master theme XML and reusable Cover/Content/Closing layouts."""
    sm = prs.slide_masters[0]

    # 1. Update Theme XML linked from prs.slide_masters[0]
    theme_part = next(
        rel.target_part for rel in sm.part.rels.values() if "theme" in rel.reltype
    )
    theme_el = etree.fromstring(theme_part.blob)
    a_ns = "http://schemas.openxmlformats.org/drawingml/2006/main"

    clr_scheme = theme_el.find(f".//{{{a_ns}}}clrScheme")
    if clr_scheme is not None:
        clr_scheme.set("name", "MonochromeConsulting")
        palette = {
            "dk1": "111827",
            "lt1": "F8FAFC",
            "dk2": "4B5563",
            "lt2": "FFFFFF",
            "accent1": "111827",
            "accent2": "1E6B52",
            "accent3": "B83227",
            "accent4": "64748B",
            "accent5": "4B5563",
            "accent6": "CBD5E1",
        }
        for slot, hex_val in palette.items():
            node = clr_scheme.find(f"{{{a_ns}}}{slot}")
            if node is not None:
                for child in list(node):
                    node.remove(child)
                srgb = etree.SubElement(node, f"{{{a_ns}}}srgbClr")
                srgb.set("val", hex_val)

    font_scheme = theme_el.find(f".//{{{a_ns}}}fontScheme")
    if font_scheme is not None:
        font_scheme.set("name", "Consulting")
        for font_group in ("majorFont", "minorFont"):
            grp = font_scheme.find(f"{{{a_ns}}}{font_group}")
            if grp is not None:
                latin = grp.find(f"{{{a_ns}}}latin")
                if latin is not None:
                    latin.set("typeface", FONT_BODY)

    theme_part._blob = etree.tostring(
        theme_el, xml_declaration=True, encoding="UTF-8", standalone="yes"
    )

    # 2. Master default background
    sm.background.fill.solid()
    sm.background.fill.fore_color.rgb = BENTO_BG

    # 3. Reusable Cover Layout (slide_layouts[0])
    cover_layout = sm.slide_layouts[0]
    cover_layout.name = "Cover"
    cover_layout.background.fill.solid()
    cover_layout.background.fill.fore_color.rgb = PRUSSIAN_INK
    _remove_layout_placeholders(cover_layout, {0, 1})
    for ph in cover_layout.placeholders:
        if ph.placeholder_format.idx == 0:
            _style_layout_placeholder(
                ph, left=1.15, top=1.58, width=11.1, height=2.55,
                font_name=FONT_TITLE, size_pt=28, color=PURE_PAPER, bold=True,
            )
        elif ph.placeholder_format.idx == 1:
            _style_layout_placeholder(
                ph, left=1.15, top=4.72, width=11.0, height=1.75,
                font_name=FONT_BODY, size_pt=13, color=LIGHT_TEXT,
            )

    # 4. Reusable Content Layout (slide_layouts[6])
    content_layout = sm.slide_layouts[6]
    content_layout.name = "Content"
    content_layout.background.fill.solid()
    content_layout.background.fill.fore_color.rgb = BENTO_BG
    _remove_layout_placeholders(content_layout, {11, 12})
    _add_layout_rect(
        content_layout, 902, "MasterHeaderHairline", 0.60, 1.08, 12.13, 1.0 / 72.0, "CBD5E1"
    )
    _add_layout_rect(
        content_layout, 903, "MasterFooterHairline", 0.60, 7.02, 12.13, max(0.75 / 72.0, 0.01), "CBD5E1"
    )
    for ph in content_layout.placeholders:
        if ph.placeholder_format.idx == 11:
            _style_layout_placeholder(
                ph, left=0.60, top=7.08, width=9.0, height=0.28,
                font_name=FONT_BODY, size_pt=8.5, color=MUTED_CAPTION,
                text="Seminar Hasil Kerja Praktek — Diskominfo Kab. Bogor | Dataset Lampu Kendaraan Malam Hari",
            )
        elif ph.placeholder_format.idx == 12:
            _style_layout_placeholder(
                ph, left=11.20, top=7.08, width=1.53, height=0.28,
                font_name=FONT_BODY, size_pt=8.5, color=MUTED_CAPTION,
                bold=True, align=PP_ALIGN.RIGHT,
            )

    # 5. Compact Content Layout (slide_layouts[5]) for Slides 16-19 enlarged 2x2 visuals
    compact_content_layout = sm.slide_layouts[5]
    compact_content_layout.name = "CompactContent"
    compact_content_layout.background.fill.solid()
    compact_content_layout.background.fill.fore_color.rgb = BENTO_BG
    _remove_layout_placeholders(compact_content_layout, {11, 12})
    _add_layout_rect(
        compact_content_layout, 905, "MasterCompactHeaderHairline", 0.32, 0.78, 12.69, 1.0 / 72.0, "CBD5E1"
    )
    _add_layout_rect(
        compact_content_layout, 906, "MasterCompactFooterHairline", 0.60, 7.02, 12.13, max(0.75 / 72.0, 0.01), "CBD5E1"
    )
    for ph in compact_content_layout.placeholders:
        if ph.placeholder_format.idx == 11:
            _style_layout_placeholder(
                ph, left=0.60, top=7.08, width=9.0, height=0.28,
                font_name=FONT_BODY, size_pt=8.5, color=MUTED_CAPTION,
                text="Seminar Hasil Kerja Praktek — Diskominfo Kab. Bogor | Dataset Lampu Kendaraan Malam Hari",
            )
        elif ph.placeholder_format.idx == 12:
            _style_layout_placeholder(
                ph, left=11.20, top=7.08, width=1.53, height=0.28,
                font_name=FONT_BODY, size_pt=8.5, color=MUTED_CAPTION,
                bold=True, align=PP_ALIGN.RIGHT,
            )

    # 6. Reusable Closing Layout (slide_layouts[2])
    closing_layout = sm.slide_layouts[2]
    closing_layout.name = "Closing"
    closing_layout.background.fill.solid()
    closing_layout.background.fill.fore_color.rgb = PRUSSIAN_INK
    _remove_layout_placeholders(closing_layout, {0, 1})
    _add_layout_rect(
        closing_layout, 904, "ClosingAccentBar", 0.60, 0.42, 0.07, 6.46, "C86D1F"
    )
    for ph in closing_layout.placeholders:
        if ph.placeholder_format.idx == 0:
            _style_layout_placeholder(
                ph, left=0.88, top=0.66, width=11.8, height=0.84,
                font_name=FONT_TITLE, size_pt=20, color=PURE_PAPER, bold=True,
            )
        elif ph.placeholder_format.idx == 1:
            _style_layout_placeholder(
                ph, left=0.88, top=1.76, width=11.85, height=5.12,
                font_name=FONT_BODY, size_pt=12, color=LIGHT_TEXT,
            )

    return cover_layout, content_layout, compact_content_layout, closing_layout


def disable_shadow(shape) -> None:
    shape.shadow.inherit = False
    sp_pr = shape._element.spPr
    effect_lst = sp_pr.find(qn("a:effectLst"))
    if effect_lst is not None:
        sp_pr.remove(effect_lst)
    sp_pr.append(OxmlElement("a:effectLst"))


def add_rect(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor | None = PURE_PAPER,
    line_color: RGBColor | None = HAIRLINE,
    line_pt: float = 1.0,
):
    is_card = height > 0.14 and width > 0.14
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if is_card else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(
        shape_type,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    if is_card:
        shape.adjustments[0] = min(0.05, 0.12 / max(0.3, min(width, height)))
    if fill_color is None:
        shape.fill.background()
    else:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill_color

    if line_color is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line_color
        shape.line.width = Pt(line_pt)

    disable_shadow(shape)
    return shape


def add_hline(
    slide,
    left: float,
    top: float,
    width: float,
    color: RGBColor = HAIRLINE,
    thickness_pt: float = 0.75,
) -> None:
    # Thin horizontal rectangle hairline for consistent rendering across viewers
    h_in = max(thickness_pt / 72.0, 0.01)
    add_rect(slide, left, top, width, h_in, fill_color=color, line_color=None)


def add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    word_wrap: bool = True,
    anchor: MSO_ANCHOR = MSO_ANCHOR.TOP,
):
    tb = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tf = tb.text_frame
    tf.word_wrap = word_wrap
    tf.vertical_anchor = anchor
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    return tb, tf


def add_para(
    tf,
    text: str = "",
    *,
    first: bool = False,
    font_name: str = FONT_BODY,
    size_pt: float = 12,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = CHARCOAL_BODY,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    space_before: float = 0,
    space_after: float = 4,
    line_spacing: float = 1.15,
    hanging_indent_in: float = 0.0,
):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.alignment = align
    p.space_before = Pt(space_before)
    p.space_after = Pt(space_after)
    p.line_spacing = line_spacing
    if hanging_indent_in > 0:
        emu = int(round(hanging_indent_in * 914400))
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(emu))
        pPr.set("indent", str(-emu))
    if text:
        run = p.add_run()
        run.text = text
        run.font.name = font_name
        run.font.size = Pt(size_pt)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = color
    return p


def add_run(
    p,
    text: str,
    *,
    font_name: str = FONT_BODY,
    size_pt: float = 12,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = CHARCOAL_BODY,
    subscript: bool = False,
):
    run = p.add_run()
    run.text = text
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    if subscript:
        run._r.get_or_add_rPr().set("baseline", "-25000")
    return run


def add_header(slide, kicker: str, action_title: str) -> None:
    # Background (#F8FAFC) and header hairline (#CBD5E1 at y=1.08) are inherited from Content layout
    _, tf_k = add_textbox(slide, 0.60, 0.20, 12.13, 0.22)
    add_para(
        tf_k,
        kicker.upper(),
        first=True,
        font_name=FONT_TITLE,
        size_pt=9,
        bold=True,
        color=MUTED_GRAY,
        space_after=0,
    )
    _, tf_t = add_textbox(slide, 0.60, 0.41, 12.13, 0.62)
    add_para(
        tf_t,
        action_title,
        first=True,
        font_name=FONT_TITLE,
        size_pt=16,
        bold=True,
        color=INK_BLACK,
        space_after=0,
        line_spacing=1.12,
    )


def add_compact_header(slide, kicker: str, action_title: str) -> None:
    # Compact header for enlarged visual slides (divider at y=0.78)
    _, tf_k = add_textbox(slide, 0.32, 0.11, 10.90, 0.18)
    add_para(
        tf_k,
        kicker.upper(),
        first=True,
        font_name=FONT_TITLE,
        size_pt=8.0,
        bold=True,
        color=MUTED_GRAY,
        space_after=0,
    )
    _, tf_t = add_textbox(slide, 0.32, 0.29, 12.69, 0.46)
    add_para(
        tf_t,
        action_title,
        first=True,
        font_name=FONT_TITLE,
        size_pt=13.5,
        bold=True,
        color=INK_BLACK,
        space_after=0,
        line_spacing=1.08,
    )


def add_footer(slide, slide_num: int, *, dark: bool = False) -> None:
    # Footer hairline (#DCE1E7 at y=7.02) is inherited from Content layout; draw subtle hairline on dark layouts
    text_color = MUTED_LIGHT if dark else MUTED_CAPTION
    if dark:
        add_hline(slide, 0.88, 7.02, 11.85, color=DARK_CARD_BORDER, thickness_pt=0.75)
    left_x = 0.88 if dark else 0.60
    _, tf_l = add_textbox(slide, left_x, 7.08, 9.0, 0.28)
    add_para(
        tf_l,
        "Seminar Hasil Kerja Praktek — Diskominfo Kab. Bogor | Dataset Lampu Kendaraan Malam Hari",
        first=True,
        size_pt=8.5,
        color=text_color,
        space_after=0,
    )
    _, tf_r = add_textbox(slide, 11.20, 7.08, 1.53, 0.28)
    add_para(
        tf_r,
        f"{slide_num:02d} / {TOTAL_SLIDES:02d}",
        first=True,
        size_pt=8.5,
        bold=True,
        color=text_color,
        align=PP_ALIGN.RIGHT,
        space_after=0,
    )


def add_picture_fit(
    slide,
    img_path: Path,
    box_left: float,
    box_top: float,
    box_width: float,
    box_height: float,
    *,
    apply_exif: bool = True,
) -> tuple[float, float, float, float]:
    """Insert image proportionally centered inside (box_left, box_top, box_width, box_height)."""
    if not img_path.exists():
        raise FileNotFoundError(f"Missing image asset: {img_path}")

    with Image.open(img_path) as im:
        if apply_exif:
            im = ImageOps.exif_transpose(im)
        px_w, px_h = im.size
        buf = io.BytesIO()
        fmt = "JPEG" if img_path.suffix.lower() in {".jpg", ".jpeg"} else "PNG"
        if fmt == "JPEG" and im.mode not in ("RGB", "L"):
            im = im.convert("RGB")
        im.save(buf, format=fmt, quality=92)
        buf.seek(0)

    img_ratio = px_w / px_h
    box_ratio = box_width / box_height
    if img_ratio >= box_ratio:
        draw_w = box_width
        draw_h = box_width / img_ratio
    else:
        draw_h = box_height
        draw_w = box_height * img_ratio

    draw_left = box_left + (box_width - draw_w) / 2.0
    draw_top = box_top + (box_height - draw_h) / 2.0
    slide.shapes.add_picture(
        buf,
        Inches(draw_left),
        Inches(draw_top),
        width=Inches(draw_w),
        height=Inches(draw_h),
    )
    return draw_left, draw_top, draw_w, draw_h


def style_table_cell(
    cell,
    text: str,
    *,
    fill_rgb: RGBColor,
    text_rgb: RGBColor = CHARCOAL_BODY,
    font_name: str = FONT_BODY,
    size_pt: float = 10,
    bold: bool = False,
    align: PP_ALIGN = PP_ALIGN.LEFT,
) -> None:
    cell.fill.solid()
    cell.fill.fore_color.rgb = fill_rgb
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.08)
    cell.margin_right = Inches(0.08)
    cell.margin_top = Inches(0.05)
    cell.margin_bottom = Inches(0.05)

    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    p.space_before = Pt(0)
    p.space_after = Pt(0)
    run = p.add_run()
    run.text = text
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.color.rgb = text_rgb


def set_cell_borders(cell, border_hex: str = "DCE1E7", width_emu: int = 9525) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        existing = tc_pr.find(qn(tag))
        if existing is not None:
            tc_pr.remove(existing)
        ln = OxmlElement(tag)
        ln.set("w", str(width_emu))
        ln.set("cap", "flat")
        ln.set("cmpd", "sng")
        ln.set("algn", "ctr")
        solid_fill = OxmlElement("a:solidFill")
        srgb = OxmlElement("a:srgbClr")
        srgb.set("val", border_hex)
        solid_fill.append(srgb)
        ln.append(solid_fill)
        tc_pr.append(ln)


def set_notes(slide, notes: str) -> None:
    slide.notes_slide.notes_text_frame.text = notes.strip()


# ---------------------------------------------------------------------------
# Helper Figure Generators (dpi=240, Big-3 Palette)
# ---------------------------------------------------------------------------

def _draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    facecolor: str = "#FFFFFF",
    edgecolor: str = "#DCE1E7",
    linewidth: float = 1.4,
    radius: float = 0.014,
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


def _draw_arrow(
    ax,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    color: str = "#5A6577",
    lw: float = 1.6,
    zorder: int = 3,
):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.6",
        color=color,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(arr)


def generate_dhash_ssim_figure(out_path: Path) -> None:
    """Generate fig_dhash_ssim_mechanism.png explaining full 5-stage Sampling -> ROI -> dHash -> SSIM -> Pool flow."""
    fig = plt.figure(figsize=(12.13, 3.45), dpi=220, facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Band 0 (Top): Full 5-Stage End-to-End Deduplication Flow
    _draw_box(ax, 0.006, 0.806, 0.988, 0.184, facecolor="#F8FAFC", edgecolor="#64748B", linewidth=1.25, radius=0.010)
    top_stages = [
        ("1. Sampling Frame", "(Gap Min / Interval Tetap)", "#FFFFFF", "#64748B", "#10243E"),
        ("2. Polygon ROI", "Masking jalan · <=640 px", "#FFFFFF", "#64748B", "#10243E"),
        ("3. Filter dHash (8×9 int16)", "Vektor 64-bit · d_H <= ambang", "#EBF1F6", "#4A6785", "#10243E"),
        ("4. Filter SSIM (11×11 Gaussian)", "Lokal 160×120 · SSIM >= ambang", "#FDF5EC", "#C9894B", "#8C4A14"),
        ("5. Retensi Manual / Pool Kurasi", "Lolos Oto + manual_override", "#EEF6F2", "#47856D", "#1E5B45"),
    ]
    sw0, sh0 = 0.176, 0.146
    gap0 = 0.022
    sx0 = 0.016
    sy0 = 0.825
    for idx, (title, sub, bg, ec, tc) in enumerate(top_stages):
        bx = sx0 + idx * (sw0 + gap0)
        _draw_box(ax, bx, sy0, sw0, sh0, facecolor=bg, edgecolor=ec, linewidth=1.35 if idx >= 2 else 1.15, radius=0.008)
        ax.text(bx + sw0 / 2, sy0 + sh0 * 0.65, title, color=tc, fontsize=8.0, fontweight="bold", ha="center", va="center", zorder=4)
        ax.text(bx + sw0 / 2, sy0 + sh0 * 0.28, sub, color="#334155", fontsize=7.3, ha="center", va="center", zorder=4)
        if idx < len(top_stages) - 1:
            _draw_arrow(ax, bx + sw0 + 0.002, sy0 + sh0 / 2, bx + sw0 + gap0 - 0.002, sy0 + sh0 / 2, color="#475569", lw=1.45)

    # Connector from Top Flow down to Stage 1 Detail
    _draw_arrow(ax, 0.500, 0.804, 0.500, 0.760, color="#4A6785", lw=1.7, zorder=5)
    ax.text(0.512, 0.782, "Detail Mekanisme Penyaringan Bertingkat (Tahap 3 & 4)", color="#334155", fontsize=7.8, fontweight="bold", ha="left", va="center")

    # Band 1 (Upper-Mid): dHash 64-bit (8x9 int16)
    _draw_box(ax, 0.006, 0.460, 0.988, 0.298, facecolor="#F8F9FA", edgecolor="#5B7692", linewidth=1.35, radius=0.010)
    _draw_box(ax, 0.006, 0.692, 0.988, 0.066, facecolor="#EBF1F6", edgecolor="#5B7692", linewidth=1.1, radius=0.008, zorder=3)
    _draw_box(ax, 0.010, 0.692, 0.980, 0.007, facecolor="#4A6785", edgecolor="#4A6785", linewidth=0.0, radius=0.003, zorder=3)
    ax.text(
        0.020, 0.726,
        "TAHAP 3 — FILTER dHash 64-BIT (8×9 int16 · PENYARING CEPAT DUPLIKAT)",
        color="#10243E", fontsize=8.8, fontweight="bold", va="center", ha="left", zorder=4,
    )
    ax.text(
        0.980, 0.726,
        "Wave 1 (R1): 312 kandidat ditolak dHash",
        color="#8C4A14", fontsize=8.3, fontweight="bold", va="center", ha="right", zorder=4,
    )

    dhash_steps = [
        ("1. Resize 8×9 (int16)", "72 piksel grayscale\nbebas underflow", "#FFFFFF", "#94A3B8", "#10243E"),
        ("2. Gradien Horizontal", "G[r,c+1] >= G[r,c]\nper baris", "#FFFFFF", "#94A3B8", "#10243E"),
        ("3. Vektor 64-Bit (8×8)", "Sidik jari biner\nstruktur tepi", "#FFFFFF", "#94A3B8", "#10243E"),
        ("4. Jarak Hamming d_H", "d_H <= ambang\n-> Tolak Cepat", "#FDF5EC", "#C9894B", "#8C4A14"),
    ]
    sw1, sh1 = 0.214, 0.204
    gap1 = 0.032
    sx1 = 0.021
    sy1 = 0.474
    for idx, (title, sub, bg, ec, tc) in enumerate(dhash_steps):
        bx = sx1 + idx * (sw1 + gap1)
        _draw_box(ax, bx, sy1, sw1, sh1, facecolor=bg, edgecolor=ec, linewidth=1.45 if idx == 3 else 1.15, radius=0.008)
        ax.text(bx + sw1 / 2, sy1 + sh1 * 0.69, title, color=tc, fontsize=8.8, fontweight="bold", ha="center", va="center", linespacing=1.12, zorder=4)
        ax.text(bx + sw1 / 2, sy1 + sh1 * 0.28, sub, color="#10243E", fontsize=8.0, ha="center", va="center", linespacing=1.14, zorder=4)
        if idx < len(dhash_steps) - 1:
            _draw_arrow(ax, bx + sw1 + 0.002, sy1 + sh1 / 2, bx + sw1 + gap1 - 0.002, sy1 + sh1 / 2, color="#4A6785", lw=1.5)

    # Connector arrow dHash -> SSIM (if d_H > ambang)
    _draw_arrow(ax, 0.445, 0.458, 0.445, 0.410, color="#3F7A63", lw=1.8, zorder=5)
    ax.text(0.456, 0.434, "Lolos ke Uji Struktural (d_H > ambang)", color="#1E5B45", fontsize=8.2, fontweight="bold", ha="left", va="center")

    # Band 2 (Lower-Mid): SSIM Lokal (11x11 Gaussian)
    _draw_box(ax, 0.006, 0.156, 0.888, 0.252, facecolor="#FAF8F5", edgecolor="#C9894B", linewidth=1.35, radius=0.010)
    _draw_box(ax, 0.006, 0.348, 0.888, 0.060, facecolor="#FDF5EC", edgecolor="#C9894B", linewidth=1.1, radius=0.008, zorder=3)
    _draw_box(ax, 0.010, 0.348, 0.880, 0.006, facecolor="#C9894B", edgecolor="#C9894B", linewidth=0.0, radius=0.003, zorder=3)
    ax.text(
        0.020, 0.380,
        "TAHAP 4 — FILTER SSIM LOKAL (11×11 Gaussian · VERIFIKASI STRUKTURAL)",
        color="#10243E", fontsize=8.8, fontweight="bold", va="center", ha="left", zorder=4,
    )
    ax.text(
        0.882, 0.380,
        "Wave 1 (R1): 9 kandidat ditolak SSIM",
        color="#8C4A14", fontsize=8.3, fontweight="bold", va="center", ha="right", zorder=4,
    )

    ssim_steps = [
        ("1. Crop ROI 160×120", "Resolusi uji seragam", "#FFFFFF", "#94A3B8", "#10243E"),
        ("2. Jendela Gaussian 11×11", "Luminansi, Kontras, Struktur", "#FFFFFF", "#94A3B8", "#10243E"),
        ("3. Skor SSIM Lokal", "SSIM >= ambang -> Tolak", "#FDF5EC", "#C9894B", "#8C4A14"),
    ]
    sw2, sh2 = 0.260, 0.166
    gap2 = 0.036
    sx2 = 0.020
    sy2 = 0.170
    for idx, (title, sub, bg, ec, tc) in enumerate(ssim_steps):
        bx = sx2 + idx * (sw2 + gap2)
        _draw_box(ax, bx, sy2, sw2, sh2, facecolor=bg, edgecolor=ec, linewidth=1.45 if idx == 2 else 1.15, radius=0.008)
        ax.text(bx + sw2 / 2, sy2 + sh2 * 0.66, title, color=tc, fontsize=8.8, fontweight="bold", ha="center", va="center", zorder=4)
        ax.text(bx + sw2 / 2, sy2 + sh2 * 0.27, sub, color="#10243E", fontsize=8.0, ha="center", va="center", zorder=4)
        if idx < len(ssim_steps) - 1:
            _draw_arrow(ax, bx + sw2 + 0.002, sy2 + sh2 / 2, bx + sw2 + gap2 - 0.002, sy2 + sh2 / 2, color="#C9894B", lw=1.5)

    # Arrows from Reject boxes down to Manual Retention / Pool Bar
    _draw_arrow(ax, 0.944, 0.458, 0.944, 0.124, color="#C9894B", lw=1.7, zorder=5)
    ax.text(0.944, 0.292, "Tolak\ndHash", color="#8C4A14", fontsize=8.0, fontweight="bold", ha="center", va="center",
            zorder=6, bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.94))
    _draw_arrow(ax, 0.742, 0.156, 0.742, 0.124, color="#C9894B", lw=1.7, zorder=5)

    # Bottom Decision Bar: Tahap 5 Retensi Manual / Pool Kurasi
    _draw_box(ax, 0.006, 0.010, 0.988, 0.112, facecolor="#EEF6F2", edgecolor="#47856D", linewidth=1.4, radius=0.010)
    ax.text(
        0.50, 0.084,
        "TAHAP 5 — RETENSI MANUAL / POOL KURASI (Lolos Otomatis + manual_override)",
        color="#10243E", fontsize=8.8, fontweight="bold", ha="center", va="center", zorder=4,
    )
    ax.text(
        0.50, 0.036,
        "Kandidat lolos dHash & SSIM langsung masuk Pool Kurasi; kandidat tertolak ditinjau operator (Δ = 1) bila memuat lampu tidak standar langka.",
        color="#2D3748", fontsize=8.0, ha="center", va="center", zorder=4,
    )

    fig.savefig(out_path, dpi=220, facecolor="#FFFFFF")
    plt.close(fig)


def generate_sampling_per_camera_figure(out_path: Path) -> None:
    """Generate fig_sampling_per_camera.png with consistent Train (#285D78), Val (#C86D1F), Test (#5B3E7A) split badges."""
    cameras = [
        ("Bappenda 1", "train"),
        ("Bappenda 3", "train"),
        ("Pemda 2", "val"),
        ("Bappenda 2", "test"),
        ("PDAM 2", "test"),
    ]
    split_palette = {
        "train": ("TRAIN", "#285D78"),
        "val": ("VAL", "#C86D1F"),
        "test": ("TEST", "#5B3E7A"),
    }
    auto_vals = np.array([121, 4, 6, 15, 15])
    manual_vals = np.array([15, 55, 73, 145, 79])
    totals = auto_vals + manual_vals

    # Reverse so Bappenda 1 is at top
    cameras_r = cameras[::-1]
    auto_r = auto_vals[::-1]
    manual_r = manual_vals[::-1]
    totals_r = totals[::-1]

    fig = plt.figure(figsize=(8.8, 5.25), dpi=240, facecolor="#FFFFFF")
    ax = fig.add_axes([0.24, 0.24, 0.73, 0.56])
    ax.set_facecolor("#FFFFFF")

    y = np.arange(len(cameras_r))
    bar_h = 0.56

    ax.barh(
        y, auto_r, height=bar_h, color="#D6E2EE", edgecolor="#4A6785", linewidth=1.4,
        label="Lolos Otomatis (jarak & dHash) [161]", zorder=3,
    )
    ax.barh(
        y, manual_r, left=auto_r, height=bar_h, color="#F9E5D0", edgecolor="#C9894B", linewidth=1.4,
        label="Manual Override (kejadian langka) [367]", zorder=3,
    )

    # Grid & spines
    ax.xaxis.grid(True, linestyle="--", linewidth=0.8, color="#CBD5E1", zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#64748B")
    ax.spines["left"].set_linewidth(1.1)
    ax.spines["bottom"].set_color("#64748B")
    ax.spines["bottom"].set_linewidth(1.1)

    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_xlim(0, 290)
    ax.set_xlabel("Jumlah Frame Wave 0 (Kurasi Manual Awal, Total = 528 Frame)", fontsize=10.0, fontweight="bold", color="#10243E", labelpad=6)
    ax.tick_params(axis="x", labelsize=9.5, colors="#10243E")
    ax.tick_params(axis="y", length=0)

    # Color-coded split pills + camera names aligned to each horizontal bar
    y_trans = ax.get_yaxis_transform()
    for idx, (cam_name, sp) in enumerate(cameras_r):
        sp_lbl, sp_hex = split_palette[sp]
        pill = FancyBboxPatch(
            (-0.110, y[idx] - 0.17),
            0.095,
            0.34,
            boxstyle="round,pad=0.0,rounding_size=0.015",
            facecolor=sp_hex,
            edgecolor=sp_hex,
            linewidth=0.0,
            transform=y_trans,
            clip_on=False,
            zorder=4,
        )
        ax.add_patch(pill)
        ax.text(
            -0.0625, y[idx], sp_lbl,
            color="#FFFFFF", fontsize=7.6, fontweight="bold",
            ha="center", va="center", transform=y_trans, clip_on=False, zorder=5,
        )
        ax.text(
            -0.128, y[idx], cam_name,
            color=sp_hex, fontsize=10.2, fontweight="bold",
            ha="right", va="center", transform=y_trans, clip_on=False, zorder=5,
        )

    # Segment annotations + right-end totals
    for idx in range(len(cameras_r)):
        av = int(auto_r[idx])
        mv = int(manual_r[idx])
        tot = int(totals_r[idx])
        cam_name, _ = cameras_r[idx]

        if av >= 28:
            ax.text(av / 2, y[idx], str(av), color="#10243E", fontsize=9.6, fontweight="bold", ha="center", va="center", zorder=4)
        if mv >= 28:
            ax.text(av + mv / 2, y[idx], str(mv), color="#10243E", fontsize=9.6, fontweight="bold", ha="center", va="center", zorder=4)

        if "Bappenda 1" in cam_name:
            lbl = f"Total {tot}  (121 oto [107+14] + 15 override)"
        else:
            lbl = f"Total {tot}  ({av} oto + {mv} override)"
        ax.text(tot + 4.5, y[idx], lbl, color="#10243E", fontsize=8.6, fontweight="bold", ha="left", va="center", zorder=4)

    # Title & Legend
    fig.text(
        0.03, 0.94,
        "Distribusi 528 Frame Wave 0 (Manual Awal) per Kamera: Lolos Otomatis vs Retensi Manual",
        fontsize=11.0, fontweight="bold", color="#10243E", ha="left", va="center",
    )
    ax.legend(
        loc="lower left", bbox_to_anchor=(-0.27, 1.03), ncol=2, frameon=False,
        fontsize=8.8, handlelength=1.4, columnspacing=1.4,
    )

    # Bottom Pool Wave 1 & Wave 2 summary box
    summary_ax = fig.add_axes([0.03, 0.025, 0.94, 0.125])
    summary_ax.set_xlim(0, 1)
    summary_ax.set_ylim(0, 1)
    summary_ax.axis("off")
    _draw_box(summary_ax, 0.0, 0.05, 1.0, 0.90, facecolor="#F8F9FA", edgecolor="#5B7692", linewidth=1.35, radius=0.015)
    summary_ax.text(
        0.018, 0.68,
        "Ringkasan Pool Ekspansi — Wave 1 (Train): 279 frame masuk (277 HITL R1)  |  312 ditolak dHash  |  9 ditolak SSIM",
        fontsize=8.3, fontweight="bold", color="#10243E", va="center", ha="left",
    )
    summary_ax.text(
        0.018, 0.28,
        "Ringkasan Pool Ekspansi — Wave 2 (Train + Val): 726 train + 266 val  (992 proposal DINO R2 -> 985 kurasi HITL R2)",
        fontsize=8.1, fontweight="bold", color="#2D3748", va="center", ha="left",
    )

    fig.savefig(out_path, dpi=240, facecolor="#FFFFFF")
    plt.close(fig)


def generate_dedup_frame_pairs_figure(out_path: Path) -> None:
    """Generate fig_dedup_frame_pairs.png (full-canvas 2x2 grid of 4 real Bappenda 1 cases via src.data.roi)."""
    # Load Δ=30 ROI previews from _tmp_v21_cases for Cases 1-3; keep 11636 & 11643 from raw video for Case 4
    tmp_cases_dir = PRESENTASI_DIR / "_tmp_v21_cases"
    case_previews: dict[int, np.ndarray] = {}
    for idx in (60, 90, 270, 300, 1800, 1830):
        img_path = tmp_cases_dir / f"bappenda1_f{idx}.png"
        if not img_path.exists():
            raise FileNotFoundError(f"Preview v21 tidak ditemukan: {img_path}")
        with Image.open(img_path) as im_prev:
            case_previews[idx] = np.asarray(im_prev.convert("RGB"), dtype=np.uint8)

    if not RAW_VIDEO_PATH.exists():
        raise FileNotFoundError(f"Video tidak ditemukan: {RAW_VIDEO_PATH}")
    roi_cfg = load_roi_config(ROI_CONFIG_PATH)
    roi_entry = roi_cfg["bogor-kab-bappenda1"]

    cap = cv2.VideoCapture(str(RAW_VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka video: {RAW_VIDEO_PATH}")

    sampled: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}
    try:
        for idx in (11636, 11643):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if not ok:
                raise RuntimeError(f"Gagal membaca frame {idx} dari {RAW_VIDEO_PATH}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            crop_pil, _, _, _ = build_roi_crop(Image.fromarray(rgb), roi_entry)
            gray = np.asarray(crop_pil.convert("L"))
            vis_rgb = enhance_for_projector(np.asarray(crop_pil), gamma=1.40)
            sampled[idx] = (vis_rgb, gray, difference_hash(gray))
    finally:
        cap.release()

    def _pair_metrics(idx_a: int, idx_b: int) -> tuple[np.ndarray, np.ndarray, int, float]:
        rgb_a, g_a, h_a = sampled[idx_a]
        rgb_b, g_b, h_b = sampled[idx_b]
        return rgb_a, rgb_b, hamming_distance(h_a, h_b), compute_ssim(g_a, g_b)

    rgb60, rgb90 = case_previews[60], case_previews[90]
    rgb1800, rgb1830 = case_previews[1800], case_previews[1830]
    rgb270, rgb300 = case_previews[270], case_previews[300]
    rgb11636, rgb11643, dh_ov, ssim_ov = _pair_metrics(11636, 11643)

    def _fmt_comma(val: float) -> str:
        return f"{val:.4f}".replace(".", ",")

    fig_w, fig_h = 12.13, 5.65
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=220, facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    cards = [
        # (card_bg, hdr_bg, acc_hex, hdr_txt, im_l, im_r, lbl_l, lbl_r, line1, line2, badge_txt)
        (
            "#FCF8F8", "#F9EBEB", "#B86B64",
            "1. Ditolak Cepat oleh dHash",
            rgb60, rgb90, "Frame 60", "Frame 90 (Δ=30)",
            "d_H = 3 ≤ 4",
            "Tidak perlu SSIM",
            "DITOLAK dHash",
        ),
        (
            "#FCF9F5", "#FAEDE0", "#C9894B",
            "2. Lolos dHash, Ditolak oleh SSIM",
            rgb1800, rgb1830, "Frame 1800", "Frame 1830 (Δ=30)",
            "d_H = 5 > 4 [Lolos]",
            "SSIM = 0,9551 ≥ 0,92",
            "DITOLAK SSIM",
        ),
        (
            "#F5FAF7", "#E6F3EC", "#47856D",
            "3. Lolos dHash & SSIM",
            rgb270, rgb300, "Frame 270", "Frame 300 (Δ=30)",
            "d_H = 9 > 4 [Lolos]",
            "SSIM = 0,8740 < 0,92",
            "LOLOS OTOMATIS",
        ),
        (
            "#F5F9FC", "#E8F1F7", "#285D78",
            "4. Manual Override (Kejadian Langka)",
            rgb11636, rgb11643, "11.636 (existing)", "11.643 (override)",
            "Δ = 7 < 30 (tertolak oto)",
            f"d_H = {dh_ov} | SSIM = {_fmt_comma(ssim_ov)}",
            "DIPERTAHANKAN\nOPERATOR",
        ),
    ]

    margin_x = 0.006
    margin_y = 0.010
    gap_x = 0.012
    gap_y = 0.018
    card_w = (1.0 - 2.0 * margin_x - gap_x) / 2.0
    card_h = (1.0 - 2.0 * margin_y - gap_y) / 2.0
    hdr_h = 0.068

    roi_h_px, roi_w_px = rgb60.shape[:2]
    roi_ar = roi_w_px / roi_h_px
    img_h = 0.276
    img_w = (img_h * fig_h / fig_w) * roi_ar
    gap_im = 0.009

    for idx_card, (card_bg, hdr_bg, acc_hex, hdr_txt, im_l, im_r, lbl_l, lbl_r, line1, line2, badge_txt) in enumerate(cards):
        r_idx = idx_card // 2
        c_idx = idx_card % 2
        cx = margin_x + c_idx * (card_w + gap_x)
        cy = 1.0 - margin_y - (r_idx + 1) * card_h - r_idx * gap_y

        _draw_box(ax, cx, cy, card_w, card_h, facecolor=card_bg, edgecolor=acc_hex, linewidth=1.35, radius=0.010, zorder=1)
        _draw_box(ax, cx, cy + card_h - hdr_h, card_w, hdr_h, facecolor=hdr_bg, edgecolor=acc_hex, linewidth=1.0, radius=0.008, zorder=3)
        _draw_box(ax, cx + 0.004, cy + card_h - hdr_h + 0.008, 0.006, hdr_h - 0.016, facecolor=acc_hex, edgecolor=acc_hex, linewidth=0.0, radius=0.002, zorder=4)
        ax.text(
            cx + 0.017, cy + card_h - hdr_h / 2.0,
            hdr_txt, color="#10243E", fontsize=10.2, fontweight="bold", va="center", ha="left", zorder=4,
        )

        # Left side inside card: two enlarged ROI images side-by-side + crisp labels
        img_y = cy + 0.068
        for idx_im, (im_arr, im_lbl) in enumerate(((im_l, lbl_l), (im_r, lbl_r))):
            ix = cx + 0.012 + idx_im * (img_w + gap_im)
            iax = fig.add_axes([ix, img_y, img_w, img_h])
            iax.imshow(im_arr)
            iax.set_xticks([])
            iax.set_yticks([])
            for sp in iax.spines.values():
                sp.set_edgecolor("#94A3B8")
                sp.set_linewidth(0.95)
            ax.text(
                ix + img_w / 2.0, cy + 0.036,
                im_lbl, color="#10243E", fontsize=8.8, fontweight="bold", va="center", ha="center", zorder=4,
            )

        # Right side inside card: metrics + decision badge box
        mbox_x = cx + 0.012 + 2.0 * img_w + gap_im + 0.012
        mbox_w = (cx + card_w - 0.010) - mbox_x
        mbox_y = cy + 0.018
        mbox_h = card_h - hdr_h - 0.036
        _draw_box(ax, mbox_x, mbox_y, mbox_w, mbox_h, facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=1.1, radius=0.008, zorder=2)

        ax.text(
            mbox_x + mbox_w / 2.0, mbox_y + mbox_h * 0.78,
            line1, color="#10243E", fontsize=8.3 if len(line1) > 18 else 9.0, fontweight="bold", va="center", ha="center", zorder=4,
        )
        ax.text(
            mbox_x + mbox_w / 2.0, mbox_y + mbox_h * 0.54,
            line2, color="#10243E", fontsize=8.0 if len(line2) > 20 else 8.5, fontweight="bold", va="center", ha="center", zorder=4,
        )

        pill_h = 0.112 if "\n" in badge_txt else 0.088
        pill_y = mbox_y + 0.018
        _draw_box(ax, mbox_x + 0.008, pill_y, mbox_w - 0.016, pill_h, facecolor=hdr_bg, edgecolor=acc_hex, linewidth=1.5, radius=0.007, zorder=3)
        ax.text(
            mbox_x + mbox_w / 2.0, pill_y + pill_h / 2.0,
            badge_txt, color="#10243E", fontsize=8.4 if "\n" in badge_txt else 8.8,
            fontweight="bold", linespacing=1.15, va="center", ha="center", zorder=4,
        )

    fig.savefig(out_path, dpi=220, facecolor="#FFFFFF")
    plt.close(fig)


def generate_ssim_gaussian_kernel_figure(out_path: Path) -> None:
    """Generate full-canvas 2-frame spatial SSIM visual from real Bappenda 1 frames (235 vs 240)."""
    roi_cfg = load_roi_config(ROI_CONFIG_PATH)
    roi_entry = roi_cfg["bogor-kab-bappenda1"]
    if not RAW_VIDEO_PATH.is_file():
        raise FileNotFoundError(f"Missing raw Bappenda 1 video: {RAW_VIDEO_PATH}")

    cap = cv2.VideoCapture(str(RAW_VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {RAW_VIDEO_PATH}")
    frames_u8: dict[int, np.ndarray] = {}
    hashes: dict[int, int] = {}
    try:
        for idx in (0, 120, 235, 240):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                raise RuntimeError(f"Cannot decode Bappenda 1 frame {idx}")
            pil_rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            roi_crop, _, _, _ = build_roi_crop(pil_rgb, roi_entry)
            gray_u8 = np.asarray(roi_crop.convert("L"), dtype=np.uint8)
            frames_u8[idx] = gray_u8
            hashes[idx] = difference_hash(gray_u8)
    finally:
        cap.release()

    dh_235_240 = hamming_distance(hashes[235], hashes[240])
    ssim_235_240 = compute_ssim(frames_u8[235], frames_u8[240])
    ssim_0_120 = compute_ssim(frames_u8[0], frames_u8[120])

    # Exact 160x120 spatial SSIM map matching src/data/roi.py:compute_ssim
    a = cv2.resize(np.asarray(frames_u8[235], dtype=np.float64), (160, 120), interpolation=cv2.INTER_AREA)
    b = cv2.resize(np.asarray(frames_u8[240], dtype=np.float64), (160, 120), interpolation=cv2.INTER_AREA)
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
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=220, facecolor="#FFFFFF")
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
        (0.320, 0.322, "2. Jendela Spasial Gaussian 11×11 (σ = 1,5)", "#FDF6EE", "#C86D1F", "#FAF8F5"),
        (0.658, 0.334, "3. Peta Kemiripan SSIM & Skor Akhir", "#FCF2F1", "#B83227", "#FDF9F9"),
    ]
    for px, pw, title, hbg, accent, cbg in panels:
        _draw_box(bg_ax, px, panel_y0, pw, panel_h, facecolor=cbg, edgecolor="#CBD5E1", linewidth=1.2, radius=0.010, zorder=1)
        _draw_box(bg_ax, px + 0.005, hdr_y, pw - 0.010, hdr_h, facecolor=hbg, edgecolor=accent, linewidth=1.2, radius=0.008, zorder=2)
        _draw_box(bg_ax, px + 0.009, hdr_y + 0.003, pw - 0.018, 0.007, facecolor=accent, edgecolor=accent, linewidth=0.0, radius=0.003, zorder=3)
        bg_ax.text(px + pw / 2.0, hdr_y + hdr_h * 0.54, title, color="#10243E", fontsize=8.8, fontweight="bold", ha="center", va="center", zorder=4)

    for ax_x in (0.312, 0.650):
        bg_ax.text(ax_x, 0.51, "▶", color="#64748B", fontsize=10.5, ha="center", va="center", zorder=4)

    # --- Panel 1: 2 Input 160x120 Grayscale Frames (Frame 235 vs Frame 240) ---
    p1_x, p1_w = 0.008, 0.296
    img_h_norm = 0.290
    img_w_norm = (img_h_norm * fig_h * (160.0 / 120.0)) / fig_w
    img_x = p1_x + (p1_w - img_w_norm) / 2.0

    for fidx, iy, arr_raw in ((235, 0.578, a), (240, 0.140, b)):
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
            color="#10243E", fontsize=7.9, fontweight="bold", ha="center", va="center", zorder=4,
        )

    _draw_box(bg_ax, p1_x + 0.012, 0.448, p1_w - 0.024, 0.082, facecolor="#EFF6F3", edgecolor="#1E6B52", linewidth=1.1, radius=0.008, zorder=3)
    bg_ax.text(
        p1_x + p1_w / 2.0, 0.489,
        f"Δ = 5 frame (~0,20 dtk)\nLolos dHash (d_H = {dh_235_240} > 4)",
        color="#065F46", fontsize=7.5, fontweight="bold", ha="center", va="center", linespacing=1.18, zorder=4,
    )
    bg_ax.text(
        p1_x + p1_w / 2.0, 0.078,
        "Lolos tahap 1 karena perbedaan bit > 4\n-> diteruskan ke uji struktural SSIM",
        color="#2D3748", fontsize=7.5, ha="center", va="center", linespacing=1.20, zorder=4,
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
    ax_h.set_xticklabels([str(v) for v in range(-5, 6, 2)], fontsize=7.2, fontweight="bold", color="#10243E")
    ax_h.set_yticks(np.arange(0, 11, 2))
    ax_h.set_yticklabels([str(v) for v in range(-5, 6, 2)], fontsize=7.2, fontweight="bold", color="#10243E")
    ax_h.set_xticks(np.arange(-0.5, 11, 1), minor=True)
    ax_h.set_yticks(np.arange(-0.5, 11, 1), minor=True)
    ax_h.grid(which="minor", color="#94A3B8", linestyle="-", linewidth=0.45)
    ax_h.tick_params(which="minor", length=0)
    ax_h.text(5, 5, f"{k2d[5, 5]:.3f}\n(7,1%)", color="#FFFFFF", fontsize=6.8, fontweight="bold", ha="center", va="center")
    ax_h.annotate(
        f"Pojok: {k2d[0, 0]:.1e}",
        xy=(0, 0), xytext=(2.4, 1.4),
        color="#10243E", fontsize=6.9, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFFFF", edgecolor="#64748B", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#475569", lw=0.9),
    )
    cax_k = fig.add_axes([hm_x + hm_w + 0.008, hm_y, 0.010, hm_h])
    cb_k = fig.colorbar(im_k, cax=cax_k)
    cb_k.ax.tick_params(labelsize=6.9, colors="#10243E")
    cb_k.outline.set_edgecolor("#64748B")

    bg_ax.text(
        p2_x + p2_w / 2.0, 0.486,
        "Pusat 3×3 = 47,9% | 5×5 = 82,9% | Total = 1,000",
        color="#10243E", fontsize=7.2, fontweight="bold", ha="center", va="center", zorder=4,
    )

    ax_p = fig.add_axes([p2_x + 0.046, 0.140, p2_w - 0.064, 0.288])
    ax_p.set_facecolor("#FFFFFF")
    ax_p.plot(offsets, k1d, color="#285D78", linewidth=2.0, marker="o", markersize=3.8, label="Gaussian 1D (σ=1,5)", zorder=4)
    ax_p.fill_between(offsets, k1d, color="#4A7C96", alpha=0.14, zorder=2)
    ax_p.plot(offsets, box1d, color="#C86D1F", linewidth=1.7, linestyle="--", label="Box Filter (1/11=0,091)", zorder=3)
    ax_p.grid(True, linestyle="--", linewidth=0.55, color="#CBD5E1", zorder=0)
    for spine in ("top", "right"):
        ax_p.spines[spine].set_visible(False)
    ax_p.spines["left"].set_color("#64748B")
    ax_p.spines["bottom"].set_color("#64748B")
    ax_p.set_xlim(-5.3, 5.3)
    ax_p.set_ylim(0.0, 0.32)
    ax_p.set_xticks(range(-5, 6, 2))
    ax_p.tick_params(labelsize=7.2, colors="#10243E")
    ax_p.set_xlabel("Offset dari piksel pusat (piksel)", fontsize=7.4, fontweight="bold", color="#10243E", labelpad=2)
    ax_p.set_ylabel("Bobot 1D", fontsize=7.4, fontweight="bold", color="#10243E", labelpad=2)
    ax_p.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#94A3B8", fontsize=6.7)
    ax_p.text(
        0.0, 0.042,
        "Turun mulus ke tepi -> bebas artefak kotak",
        fontsize=6.9, fontweight="bold", color="#10243E", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#EFF6F3", edgecolor="#1E6B52", lw=0.95),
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
    cb_s.ax.tick_params(labelsize=7.1, colors="#10243E")
    cb_s.outline.set_edgecolor("#64748B")

    bg_ax.text(
        p3_x + p3_w / 2.0, 0.495,
        "Terang (~1,0): latar identik  |  Gelap: geser kendaraan",
        color="#2D3748", fontsize=7.1, fontweight="bold", ha="center", va="center", zorder=4,
    )

    # Formula Box
    _draw_box(bg_ax, p3_x + 0.014, 0.336, p3_w - 0.028, 0.132, facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=1.0, radius=0.008, zorder=2)
    bg_ax.text(
        p3_x + p3_w / 2.0, 0.422,
        r"$\mathrm{SSIM}(x,y)=\frac{(2\mu_x\mu_y+C_1)(2\sigma_{xy}+C_2)}{(\mu_x^2+\mu_y^2+C_1)(\sigma_x^2+\sigma_y^2+C_2)}$",
        color="#10243E", fontsize=9.1, ha="center", va="center", zorder=4,
    )
    bg_ax.text(
        p3_x + p3_w / 2.0, 0.360,
        r"$C_1=(0{,}01\cdot 255)^2=6{,}50,\quad C_2=(0{,}03\cdot 255)^2=58{,}52$",
        color="#5A6577", fontsize=7.4, ha="center", va="center", zorder=4,
    )

    # Final Score Decision Box (Frame 235 vs 240)
    ssim_str = f"{ssim_235_240:.4f}".replace(".", ",")
    _draw_box(bg_ax, p3_x + 0.014, 0.180, p3_w - 0.028, 0.136, facecolor="#FEE2E2", edgecolor="#B83227", linewidth=1.35, radius=0.009, zorder=2)
    bg_ax.text(
        p3_x + p3_w / 2.0, 0.276,
        f"Skor Peta (Frame 235 vs 240): SSIM = {ssim_str} >= 0,92",
        color="#10243E", fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=4,
    )
    bg_ax.text(
        p3_x + p3_w / 2.0, 0.214,
        "KEPUTUSAN: DITOLAK SSIM (NEAR-DUPLICATE)",
        color="#991B1B", fontsize=7.9, fontweight="bold", ha="center", va="center", zorder=4,
    )

    # Contrast Reference Note (Frame 0 vs 120)
    ssim_ref_str = f"{ssim_0_120:.4f}".replace(".", ",")
    _draw_box(bg_ax, p3_x + 0.014, 0.072, p3_w - 0.028, 0.088, facecolor="#EFF6F3", edgecolor="#1E6B52", linewidth=1.1, radius=0.008, zorder=2)
    bg_ax.text(
        p3_x + p3_w / 2.0, 0.116,
        f"Pembanding lolos: Frame 0 vs 120 (Δ = 120)\nSSIM = {ssim_ref_str} < 0,92  ->  LOLOS KE POOL",
        color="#065F46", fontsize=7.6, fontweight="bold", ha="center", va="center", linespacing=1.22, zorder=4,
    )

    bg_ax.text(
        0.5, 0.022,
        "Dihitung langsung pada Bappenda 1 ROI (160×120 grayscale) via src/data/roi.py:compute_ssim · Wang et al. (2004).",
        color="#5A6577", fontsize=7.6, ha="center", va="center", zorder=4,
    )

    fig.savefig(out_path, dpi=220, facecolor="#FFFFFF")
    plt.close(fig)


def ensure_helper_figures() -> None:
    generate_dhash_ssim_figure(FIG_DHASH_SSIM)
    generate_sampling_per_camera_figure(FIG_SAMPLING_CAM)
    generate_dedup_frame_pairs_figure(FIG_DEDUP_PAIRS)
    # Preserve fig_ssim_gaussian_kernel.png generated by gen_v6_figures.py (Frame 1800 vs 1830, Δ=30)


# ---------------------------------------------------------------------------
# Slide Builders (1 to 14)
# ---------------------------------------------------------------------------

def build_slide_01(prs: Presentation, cover_layout) -> None:
    slide = prs.slides.add_slide(cover_layout)
    strip_empty_placeholders(slide)
    # Full-bleed Frosted Glass Bento cover background on Diskominfo facade
    slide.shapes.add_picture(
        str(FIG_COVER_BG), Inches(0), Inches(0), SLIDE_WIDTH, SLIDE_HEIGHT
    )

    # Box 1 (x=0.45..6.00, y=0.35..1.20 in): 3 Logos on left + plain clean text on right
    def _add_cropped_rgba_logo(
        img_path: Path,
        box_left: float,
        box_top: float,
        box_w: float,
        box_h: float,
        *,
        strip_near_white: bool = False,
    ) -> None:
        with Image.open(img_path) as im_src:
            im_rgba = im_src.convert("RGBA")
        arr = np.array(im_rgba)
        if strip_near_white:
            near_white = (arr[:, :, 0] > 240) & (arr[:, :, 1] > 240) & (arr[:, :, 2] > 240)
            arr[near_white, 3] = 0
            im_rgba = Image.fromarray(arr, mode="RGBA")
        mask = arr[:, :, 3] > 20
        ys, xs = np.where(mask)
        if len(xs) > 0 and len(ys) > 0:
            pad = 4
            crop_box = (
                max(0, int(xs.min()) - pad),
                max(0, int(ys.min()) - pad),
                min(im_rgba.width, int(xs.max()) + pad + 1),
                min(im_rgba.height, int(ys.max()) + pad + 1),
            )
            im_rgba = im_rgba.crop(crop_box)
        buf = io.BytesIO()
        im_rgba.save(buf, format="PNG")
        buf.seek(0)
        ratio = im_rgba.width / im_rgba.height
        if ratio >= (box_w / box_h):
            draw_w, draw_h = box_w, box_w / ratio
        else:
            draw_h, draw_w = box_h, box_h * ratio
        draw_left = box_left + (box_w - draw_w) / 2.0
        draw_top = box_top + (box_h - draw_h) / 2.0
        slide.shapes.add_picture(
            buf,
            Inches(draw_left),
            Inches(draw_top),
            width=Inches(draw_w),
            height=Inches(draw_h),
        )

    _add_cropped_rgba_logo(LOGO_ITS, 0.58, 0.54, 0.46, 0.46)
    _add_cropped_rgba_logo(LOGO_MATEMATIKA, 1.09, 0.54, 0.48, 0.46)
    add_rect(slide, 1.63, 0.56, 0.012, 0.42, fill_color=HAIRLINE, line_color=None)
    _add_cropped_rgba_logo(LOGO_DISKOMINFO, 1.70, 0.54, 1.24, 0.46, strip_near_white=True)

    _, tf_k = add_textbox(slide, 3.00, 0.47, 2.86, 0.60, anchor=MSO_ANCHOR.MIDDLE)
    add_para(
        tf_k,
        "SEMINAR HASIL KERJA PRAKTEK — SM234701",
        first=True,
        font_name=FONT_TITLE,
        size_pt=8.8,
        bold=True,
        color=SLATE_GRAY,
        align=PP_ALIGN.RIGHT,
        line_spacing=1.15,
        space_after=0,
    )

    # Box 2 (x=0.45..6.00, y=1.35..4.95 in): Title + Quote
    _, tf_t = add_textbox(slide, 0.68, 1.54, 5.10, 2.46)
    add_para(
        tf_t,
        (
            "Penyusunan Dataset Citra Lampu Kendaraan Malam Hari Berbasis "
            "Anotasi Human-in-the-Loop dan Deduplikasi dHash–SSIM dari "
            "Rekaman CCTV Lalu Lintas"
        ),
        first=True,
        font_name=FONT_TITLE,
        size_pt=20.5,
        bold=True,
        color=INK_BLACK,
        line_spacing=1.18,
        space_after=0,
    )

    add_hline(slide, 0.68, 4.06, 5.10, color=HAIRLINE, thickness_pt=0.75)

    _, tf_q = add_textbox(slide, 0.68, 4.14, 5.10, 0.72, anchor=MSO_ANCHOR.MIDDLE)
    p_q = add_para(tf_q, "", first=True, size_pt=10.8, line_spacing=1.18, space_after=0)
    add_run(p_q, "“Label the unlabeled data.”", size_pt=10.8, bold=True, italic=True, color=INK_BLACK)
    add_run(
        p_q,
        " — dari rekaman CCTV mentah menuju dataset teraudit & uji statistika 5 titik survei Pemkot/Diskominfo.",
        size_pt=10.8,
        italic=True,
        color=SLATE_GRAY,
    )

    # Box 3 (x=0.45..6.00, y=5.10..7.05 in): Exact Presenter Metadata
    _, tf_m = add_textbox(slide, 0.68, 5.20, 5.10, 1.74, anchor=MSO_ANCHOR.MIDDLE)
    p1 = add_para(tf_m, "", first=True, size_pt=12.0, space_after=7, line_spacing=1.20)
    add_run(p1, "Jeremia Hasiholan Hutapea ", size_pt=12.0, bold=True, color=INK_BLACK)
    add_run(p1, "(NRP 5002231171) — Departemen Matematika, FSAD ITS", size_pt=11.0, color=SLATE_GRAY)

    p2 = add_para(tf_m, "", size_pt=11.0, space_after=7, line_spacing=1.20)
    add_run(p2, "Instansi: ", size_pt=11.0, bold=True, color=INK_BLACK)
    add_run(
        p2,
        "Dinas Komunikasi dan Informatika Kabupaten Bogor (Bidang Persandian dan Statistik)",
        size_pt=11.0,
        color=SLATE_GRAY,
    )

    p3 = add_para(tf_m, "", size_pt=11.0, space_after=0, line_spacing=1.20)
    add_run(p3, "Pembimbing: ", size_pt=11.0, bold=True, color=INK_BLACK)
    add_run(
        p3,
        "Dr. Budi Setiyono, S.Si., M.T. (ITS) & Ananto Prasetyo, S.T., M.I.R. (Diskominfo Kab. Bogor)  |  2026",
        size_pt=11.0,
        color=SLATE_GRAY,
    )

    # Bottom-right clean pill without colliding with Box 3 (y=5.10..7.05) or photo tiles (y<=7.05)
    pg_pill = add_rect(slide, 12.04, 7.12, 0.84, 0.25, fill_color=PURE_PAPER, line_color=HAIRLINE, line_pt=0.75)
    pg_pill.adjustments[0] = 0.45
    tf_p1 = pg_pill.text_frame
    tf_p1.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf_p1.margin_left = Inches(0.02)
    tf_p1.margin_right = Inches(0.02)
    add_para(
        tf_p1,
        f"01 / {TOTAL_SLIDES:02d}",
        first=True,
        size_pt=8.5,
        bold=True,
        color=PRUSSIAN_INK,
        align=PP_ALIGN.CENTER,
        space_after=0,
    )

    set_notes(
        slide,
        "Selamat pagi/siang Bapak dan Ibu penguji serta pembimbing. Saya Jeremia Hasiholan Hutapea, "
        "NRP 5002231171 dari Departemen Matematika FSAD ITS. Proyek ini berdiri di atas dua pilar yang saling melengkapi: "
        "pertama, menyusun dataset citra lampu kendaraan malam hari yang teraudit dari rekaman CCTV ATCS Diskominfo Kabupaten Bogor "
        "melalui anotasi Human-in-the-Loop dan deduplikasi dHash–SSIM; kedua, melanjutkannya dengan distilasi detektor cepat, "
        "pelacakan ByteTrack, serta kuantifikasi dan uji statistika pada 5 titik kamera untuk mendukung keputusan prioritas survei lapangan Pemkot/Diskominfo.",
    )


def build_slide_02(prs: Presentation, blank_layout) -> None:
    slide = prs.slides.add_slide(blank_layout)
    add_header(
        slide,
        "RINGKASAN EKSEKUTIF — KERANGKA SCR",
        "Dataset teraudit (1.790 frame, 0% kebocoran) & kuantifikasi statistika 5.109 track mendukung prioritas survei 5 CCTV",
    )

    # Top: 3 SCR Cards (monochrome header + crisp bullets; RESOLUTION has mini visual flow)
    scr_items = [
        (
            "SITUATION",
            INK_BLACK,
            SOFT_HEADER_BG,
            [
                "Diskominfo Kab. Bogor belum memiliki data terstruktur untuk menganalisis tren kendaraan berlampu tidak standar.",
                "Tersedia 67.790 frame rekaman CCTV ATCS malam hari (5 titik kamera), namun belum berlabel maupun terkuantifikasi.",
                "Diperlukan bukti statistika lintas kamera untuk mendukung keputusan prioritas survei lapangan Pemkot/Diskominfo.",
            ],
        ),
        (
            "COMPLICATION",
            INK_BLACK,
            SOFT_HEADER_BG,
            [
                "Pelabelan manual penuh menyita waktu tinggi (~68 dtk/frame); auto-labeling mentah rentan glare & pantulan aspal.",
                "Split acak per frame berisiko kebocoran data (data leakage) antar-frame kamera statis yang sama.",
                "Teacher v3 terlalu lambat untuk pemrosesan video kontinu (3,63 FPS) tanpa distilasi ke detektor ringan.",
            ],
        ),
        (
            "RESOLUTION",
            INK_BLACK,
            SOFT_HEADER_BG,
            [
                ("Filtering & HITL: ", "ROI + dHash–SSIM + Grounding DINO-tiny + audit manusia."),
                ("Isolasi Split: ", "Pemisahan ketat per ID kamera (Test 100% manual murni)."),
                ("Distilasi & Track: ", "Student YOLO11n (69,75 FPS) + ByteTrack 2-kelas (33.895 frame)."),
                ("Uji & Prioritas: ", "Chi-Square, Mann-Whitney U, & peringkat survei 5 CCTV."),
            ],
        ),
    ]
    col_w = 3.88
    gap = 0.245
    for idx, (label, accent, tint_bg, bullets) in enumerate(scr_items):
        x = 0.60 + idx * (col_w + gap)
        add_rect(slide, x, 1.18, col_w, 3.96, fill_color=PURE_PAPER, line_color=HAIRLINE)
        add_rect(slide, x, 1.18, col_w, 0.44, fill_color=tint_bg, line_color=None)
        add_rect(slide, x, 1.18, col_w, 0.035, fill_color=accent, line_color=None)
        _, tf = add_textbox(slide, x + 0.20, 1.27, col_w - 0.40, 0.28)
        add_para(
            tf,
            label,
            first=True,
            font_name=FONT_TITLE,
            size_pt=11,
            bold=True,
            color=INK_BLACK,
            space_after=0,
        )
        add_hline(slide, x + 0.20, 1.62, col_w - 0.40, color=HAIRLINE, thickness_pt=0.75)

        is_res = label == "RESOLUTION"
        body_h = 2.66 if is_res else 3.30
        _, tf_b = add_textbox(slide, x + 0.20, 1.72, col_w - 0.40, body_h)
        for b_idx, item in enumerate(bullets):
            p = add_para(
                tf_b,
                "",
                first=(b_idx == 0),
                size_pt=10.2 if is_res else 10.6,
                align=PP_ALIGN.LEFT,
                line_spacing=1.16,
                space_after=6 if is_res else 9,
                hanging_indent_in=0.16,
            )
            add_run(p, "• ", size_pt=10.2 if is_res else 10.6, bold=True, color=INK_BLACK)
            if isinstance(item, tuple):
                add_run(p, item[0], size_pt=10.2, bold=True, color=INK_BLACK)
                add_run(p, item[1], size_pt=10.2, color=INK_BLACK)
            else:
                add_run(p, item, size_pt=10.6, color=INK_BLACK)

        if is_res:
            # Mini visual flow strip: [Citra Tanpa Label] -> [Foundation Model] -> [Citra Berlabel]
            add_hline(slide, x + 0.20, 4.38, col_w - 0.40, color=HAIRLINE, thickness_pt=0.5)
            flow_y = 4.49
            flow_h = 0.50
            fx_cur = x + 0.16
            chips = [
                ("Citra Tanpa\nLabel", 1.04, SOFT_SLATE, HAIRLINE, INK_BLACK),
                ("Foundation\nModel", 1.08, SOFT_TRAIN, SPLIT_TRAIN, SPLIT_TRAIN),
                ("Citra\nBerlabel", 0.98, SOFT_EMERALD, EMERALD_STANDAR, EMERALD_STANDAR),
            ]
            for c_idx, (c_lbl, cw, c_bg, c_brd, c_txt) in enumerate(chips):
                sh_c = add_rect(slide, fx_cur, flow_y, cw, flow_h, fill_color=c_bg, line_color=c_brd, line_pt=1.0)
                sh_c.adjustments[0] = 0.18
                tf_c = sh_c.text_frame
                tf_c.word_wrap = True
                tf_c.vertical_anchor = MSO_ANCHOR.MIDDLE
                tf_c.margin_left = Inches(0.03)
                tf_c.margin_right = Inches(0.03)
                tf_c.margin_top = Inches(0.02)
                tf_c.margin_bottom = Inches(0.02)
                add_para(
                    tf_c,
                    c_lbl,
                    first=True,
                    font_name=FONT_TITLE,
                    size_pt=7.8,
                    bold=True,
                    color=c_txt,
                    align=PP_ALIGN.CENTER,
                    line_spacing=1.05,
                    space_after=0,
                )
                fx_cur += cw
                if c_idx < len(chips) - 1:
                    _, tf_arr = add_textbox(slide, fx_cur, flow_y, 0.23, flow_h, word_wrap=False, anchor=MSO_ANCHOR.MIDDLE)
                    add_para(
                        tf_arr,
                        "->",
                        first=True,
                        font_name=FONT_MONO,
                        size_pt=9.5,
                        bold=True,
                        color=SLATE_GRAY,
                        align=PP_ALIGN.CENTER,
                        space_after=0,
                    )
                    fx_cur += 0.23

    # Bottom: 1 Unified Bento Box (x=0.60, y=5.32, w=12.13, h=1.54 in) divided into 4 columns
    bx, by, bw, bh = 0.60, 5.32, 12.13, 1.54
    add_rect(slide, bx, by, bw, bh, fill_color=PURE_PAPER, line_color=HAIRLINE)
    bento_cols = [
        (
            "1.790 Frame · 5.109 Track",
            "Reduksi 97,4% dari 67.790 frame (ROI & dHash–SSIM); ByteTrack 2-kelas pada 33.895 frame (5 CCTV).",
        ),
        (
            "16.894 BBox · 25,93% TS",
            "100% audit HITL (39,5% koreksi/tambah); proporsi TidakStandar 25,93% (95% CI 24,75%–27,15%).",
        ),
        (
            "0% Kebocoran · χ² = 44,73",
            "Isolasi ID kamera (Test 100% manual murni); uji proporsi 5 CCTV signifikan (p = 4,53×10⁻⁹).",
        ),
        (
            "~3× HITL · #1 Pemda 2",
            "Anotasi 68→23 dtk/frame; Student 69,75 FPS (~19,2×); Pemda 2 prioritas survei #1 (skor 0,9422).",
        ),
    ]
    b_col_w = bw / 4.0
    for idx, (num_txt, desc_txt) in enumerate(bento_cols):
        cx = bx + idx * b_col_w
        if idx > 0:
            add_rect(slide, cx, by + 0.18, 0.01, bh - 0.36, fill_color=HAIRLINE, line_color=None)
        _, tf_m = add_textbox(slide, cx + 0.15, by + 0.15, b_col_w - 0.30, bh - 0.28)
        add_para(
            tf_m,
            num_txt,
            first=True,
            font_name=FONT_TITLE,
            size_pt=14.4,
            bold=True,
            color=INK_BLACK,
            space_after=5,
        )
        add_para(
            tf_m,
            desc_txt,
            size_pt=9.6,
            color=SLATE_GRAY,
            align=PP_ALIGN.LEFT,
            line_spacing=1.16,
            space_after=0,
        )

    add_footer(slide, 2)
    set_notes(
        slide,
        "Secara ringkas dengan alur Situation–Complication–Resolution untuk dua pilar sekaligus: Diskominfo Kab. Bogor belum memiliki "
        "data terstruktur maupun bukti kuantitatif lintas kamera untuk mendukung prioritas survei lapangan terkait kendaraan berlampu tidak standar, "
        "meski tersedia 67.790 frame CCTV ATCS malam hari dari lima titik kamera. Tantangannya adalah pelabelan manual penuh menyita ~68 detik per frame, "
        "auto-labeling mentah rentan glare dan pantulan aspal, split acak berisiko kebocoran data, serta Teacher v3 hanya berjalan 3,63 FPS. "
        "Resolusi kami memadukan Filtering ROI & dHash–SSIM, Pre-labeling Grounding DINO-tiny, Audit HITL, dan Isolasi Split per Kamera menjadi "
        "1.790 frame teraudit, 16.894 bounding box, 0% kebocoran split, dan anotasi ~3x lebih cepat (68 menjadi 23 dtk/frame)—yang kemudian didistilasi "
        "ke Student YOLO11n (69,75 FPS) dan ByteTrack 2-kelas pada 33.895 frame, menghasilkan 5.109 track valid, proporsi TidakStandar 25,93%, "
        "uji Chi-Square signifikan chi2 = 44,73 (p = 4,53e-9), serta peringkat prioritas survei #1 pada Simpang Pemda 2 (skor 0,9422).",
    )


def build_slide_03(prs: Presentation, blank_layout) -> None:
    slide = prs.slides.add_slide(blank_layout)
    add_header(
        slide,
        "KONTEKS INSTANSI & BATASAN RUANG LINGKUP",
        "Pekerjaan berfokus pada rekayasa tata kelola dataset visual teraudit untuk mendukung analitika data non-tradisional Diskominfo",
    )

    # Left column (~40%)
    add_rect(slide, 0.60, 1.22, 4.75, 5.58)
    _, tf_l = add_textbox(slide, 0.85, 1.42, 4.25, 5.18)
    add_para(
        tf_l,
        "PERAN UNIT PENEMPATAN",
        first=True,
        font_name=FONT_TITLE,
        size_pt=10.5,
        bold=True,
        color=MUTED_GRAY,
        space_after=4,
    )
    add_para(
        tf_l,
        "Bidang Persandian & Statistik",
        font_name=FONT_TITLE,
        size_pt=17,
        bold=True,
        color=INK_BLACK,
        space_after=14,
    )
    add_hline(slide, 0.85, 2.18, 4.25, color=HAIRLINE, thickness_pt=0.75)

    _, tf_lb = add_textbox(slide, 0.85, 2.36, 4.25, 4.20)
    points = [
        ("Walidata Daerah", "Mengelola standar kualitas, validasi, dan keterlacakan data dalam ekosistem Satu Data Kabupaten Bogor."),
        ("Sumber Data Non-Tradisional", "Mengeksplorasi rekaman CCTV ATCS sebagai sumber data kuantitatif objektif kondisi lalu lintas malam."),
        ("Keluaran Utama KP", "Paket dataset citra dan anotasi teraudit yang siap digunakan untuk pemodelan lanjutan."),
    ]
    for i, (head, desc) in enumerate(points):
        p = add_para(tf_lb, "", first=(i == 0), size_pt=12.5, align=PP_ALIGN.JUSTIFY, space_after=12, line_spacing=1.22)
        add_run(p, f"{head}: ", size_pt=12.5, bold=True, color=INK_BLACK)
        add_run(p, desc, size_pt=12.5, color=INK_BLACK)

    # Right column (~60%): Two stacked neutral monochrome panels
    add_rect(slide, 5.65, 1.22, 7.08, 2.68, fill_color=PURE_PAPER, line_color=HAIRLINE)
    add_rect(slide, 5.65, 1.22, 0.04, 2.68, fill_color=INK_BLACK, line_color=None)
    _, tf_in = add_textbox(slide, 5.90, 1.40, 6.58, 2.34)
    add_para(
        tf_in,
        "TERMASUK DALAM RUANG LINGKUP (IN-SCOPE)",
        first=True,
        font_name=FONT_TITLE,
        size_pt=11,
        bold=True,
        color=INK_BLACK,
        space_after=10,
    )
    in_items = [
        "Akuisisi aliran HLS 5 kamera ATCS tanpa re-encode (FFmpeg stream copy).",
        "Pembatasan area pengamatan dengan Polygon ROI dan crop maksimal 640px.",
        "Sampling deterministik, deduplikasi dHash–SSIM, dan anotasi 2-kelas (Standar vs TidakStandar).",
        "Audit integritas split berbasis ID kamera dan ekspor ke dalam format dataset yang didukung model YOLO (label .txt + data.yaml).",
    ]
    for idx, item in enumerate(in_items):
        p_in = add_para(
            tf_in,
            "",
            size_pt=11.5,
            align=PP_ALIGN.JUSTIFY,
            space_after=6,
            line_spacing=1.16,
            hanging_indent_in=0.20,
        )
        add_run(p_in, "•  ", size_pt=11.5, bold=True, color=INK_BLACK)
        add_run(p_in, item, size_pt=11.5, color=INK_BLACK)

    add_rect(slide, 5.65, 4.12, 7.08, 2.68, fill_color=SOFT_HEADER_BG, line_color=HAIRLINE)
    add_rect(slide, 5.65, 4.12, 0.04, 2.68, fill_color=MUTED_GRAY, line_color=None)
    _, tf_out = add_textbox(slide, 5.90, 4.30, 6.58, 2.34)
    add_para(
        tf_out,
        "DI LUAR RUANG LINGKUP (OUT-OF-SCOPE)",
        first=True,
        font_name=FONT_TITLE,
        size_pt=11,
        bold=True,
        color=INK_BLACK,
        space_after=10,
    )
    out_items = [
        "Pelatihan penuh maupun benchmark evaluasi model detektor akhir.",
        "Pelacakan lintas-frame (multi-object tracking) dan estimasi kecepatan kendaraan.",
        "Pembangunan dasbor pemantauan real-time di ruang kendali ATCS.",
        "Penentuan pelanggaran atau kepatuhan hukum lalu lintas (bukan pengukuran lux fisik).",
    ]
    for idx, item in enumerate(out_items):
        p_out = add_para(
            tf_out,
            "",
            size_pt=11.5,
            align=PP_ALIGN.JUSTIFY,
            space_after=6,
            line_spacing=1.16,
            hanging_indent_in=0.20,
        )
        add_run(p_out, "•  ", size_pt=11.5, bold=True, color=SLATE_GRAY)
        add_run(p_out, item, size_pt=11.5, color=INK_BLACK)

    add_footer(slide, 3)
    set_notes(
        slide,
        "Bidang Persandian dan Statistik berperan sebagai Walidata Daerah dalam ekosistem Satu Data Kabupaten Bogor. "
        "Pekerjaan ini memposisikan rekaman CCTV ATCS sebagai sumber data visual terstruktur. Ruang lingkup tugas "
        "dibatasi ketat pada rekayasa dataset—mulai dari akuisisi HLS, Polygon ROI, deduplikasi, anotasi 2-kelas, "
        "hingga paket YOLO terverifikasi—tanpa mencakup pelatihan detektor akhir, tracking, dasbor real-time, maupun "
        "penilaian pelanggaran hukum.",
    )


def build_slide_04(prs: Presentation, blank_layout) -> None:
    slide = prs.slides.add_slide(blank_layout)
    add_header(
        slide,
        "TIMELINE & DOKUMENTASI KEGIATAN KP",
        "Pelaksanaan KP memadukan fase on-site Diskominfo (Jul–Agu) dan rekayasa dataset CCTV malam (Sep–Nov 2026)",
    )

    # Top-Left Card (x=0.60, w=6.82, y=1.18..3.84): Compact 5-Row Gantt Chart
    add_rect(slide, 0.60, 1.18, 6.82, 2.66, fill_color=PURE_PAPER, line_color=HAIRLINE)
    _, tf_gh = add_textbox(slide, 0.76, 1.23, 6.50, 0.22)
    add_para(
        tf_gh,
        "JADWAL REALISASI KP & REKAYASA DATASET (JUL – NOV 2026)",
        first=True,
        font_name=FONT_TITLE,
        size_pt=8.8,
        bold=True,
        color=INK_BLACK,
        space_after=0,
    )

    task_col_x = 0.76
    task_col_w = 2.40
    grid_x = 3.16
    grid_w = 4.10
    n_cols = 5
    col_w = grid_w / n_cols

    hdr_top = 1.47
    hdr_h = 0.28
    body_top = hdr_top + hdr_h
    row_h = 0.40

    # Header Row
    sh_th = add_rect(slide, task_col_x, hdr_top, task_col_w, hdr_h, fill_color=INK_BLACK, line_color=PURE_PAPER, line_pt=0.75)
    tf_th = sh_th.text_frame
    tf_th.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf_th.margin_left = Inches(0.08)
    add_para(tf_th, "Tahapan Kegiatan", first=True, font_name=FONT_TITLE, size_pt=8.4, bold=True, color=PURE_PAPER, space_after=0)

    for col_idx, m_lbl in enumerate(["JUL", "AGU", "SEP", "OKT", "NOV"]):
        mx = grid_x + col_idx * col_w
        sh_m = add_rect(slide, mx, hdr_top, col_w, hdr_h, fill_color=INK_BLACK, line_color=PURE_PAPER, line_pt=0.75)
        tf_m = sh_m.text_frame
        tf_m.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf_m.margin_left = Inches(0.02)
        tf_m.margin_right = Inches(0.02)
        add_para(tf_m, m_lbl, first=True, font_name=FONT_TITLE, size_pt=8.2, bold=True, color=PURE_PAPER, align=PP_ALIGN.CENTER, space_after=0)

    gantt_tasks = [
        ("1. Orientasi & Buku Stat.", 0.35, 1.65, RGBColor(0xF1, 0xF5, 0xF9), SLATE_GRAY, INK_BLACK, "JUL–AGU", False),
        ("2. Scraping Data CCTV", 2.00, 1.00, INK_BLACK, INK_BLACK, PURE_PAPER, "SEP · Scraping", False),
        ("3. ROI, Dedup & Wave 0", 3.00, 1.00, RGBColor(0xE2, 0xE8, 0xF0), SLATE_GRAY, INK_BLACK, "OKT", False),
        ("4. Wave 1 & 2 (DINO -> HITL)", 3.35, 1.65, RGBColor(0xCB, 0xD5, 0xE1), INK_BLACK, INK_BLACK, "OKT–NOV", False),
        ("5. Audit & Format YOLO", 4.00, 1.00, RGBColor(0xF1, 0xF5, 0xF9), INK_BLACK, INK_BLACK, "NOV", False),
    ]

    # Pass 1: Row backgrounds, task labels, and vertical column gridlines
    for r_idx, (t_name, *_rest) in enumerate(gantt_tasks):
        ry = body_top + r_idx * row_h
        row_bg = ROW_ALT if r_idx % 2 == 1 else PURE_PAPER
        add_rect(slide, task_col_x, ry, task_col_w, row_h, fill_color=row_bg, line_color=HAIRLINE, line_pt=0.5)
        add_rect(slide, grid_x, ry, grid_w, row_h, fill_color=row_bg, line_color=HAIRLINE, line_pt=0.5)

        _, tf_tn = add_textbox(slide, task_col_x + 0.06, ry + 0.02, task_col_w - 0.10, row_h - 0.04, anchor=MSO_ANCHOR.MIDDLE)
        add_para(tf_tn, t_name, first=True, font_name=FONT_BODY, size_pt=8.4, bold=True, color=INK_BLACK, line_spacing=1.05, space_after=0)

        for c_idx in range(1, n_cols):
            vx = grid_x + c_idx * col_w
            add_rect(slide, vx, ry, 0.01, row_h, fill_color=HAIRLINE, line_color=None)

    # Pass 2: Draw Gantt bars cleanly above gridlines (zero gridline collision)
    for r_idx, (_t_name, start_c, span_c, bar_bg, bar_border, txt_col, bar_lbl, two_line) in enumerate(gantt_tasks):
        ry = body_top + r_idx * row_h
        bx = grid_x + start_c * col_w + 0.04
        bw = span_c * col_w - 0.08
        by = ry + 0.06
        bh = row_h - 0.12
        sh_bar = add_rect(slide, bx, by, bw, bh, fill_color=bar_bg, line_color=bar_border, line_pt=1.2)
        tf_bar = sh_bar.text_frame
        tf_bar.word_wrap = two_line
        tf_bar.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf_bar.margin_left = Inches(0.02)
        tf_bar.margin_right = Inches(0.02)
        tf_bar.margin_top = Inches(0.01)
        tf_bar.margin_bottom = Inches(0.01)
        add_para(
            tf_bar,
            bar_lbl,
            first=True,
            font_name=FONT_BODY,
            size_pt=6.8 if two_line else 7.4,
            bold=True,
            color=txt_col,
            align=PP_ALIGN.CENTER,
            line_spacing=1.00,
            space_after=0,
        )

    # Outer border around timeline table
    add_rect(slide, grid_x, hdr_top, grid_w, hdr_h + len(gantt_tasks) * row_h, fill_color=None, line_color=HAIRLINE, line_pt=0.75)

    # Bottom-Left Card (x=0.60, w=6.82, y=3.96..6.86): Struktur Organisasi Diskominfo Kab. Bogor
    add_rect(slide, 0.60, 3.96, 6.82, 2.90, fill_color=PURE_PAPER, line_color=HAIRLINE)
    _, tf_sotk = add_textbox(slide, 0.76, 4.02, 6.50, 0.22)
    add_para(
        tf_sotk,
        "STRUKTUR ORGANISASI DISKOMINFO KAB. BOGOR",
        first=True,
        font_name=FONT_TITLE,
        size_pt=8.8,
        bold=True,
        color=INK_BLACK,
        space_after=0,
    )
    add_hline(slide, 0.76, 4.26, 6.50, color=HAIRLINE, thickness_pt=0.75)
    add_picture_fit(
        slide,
        SOTK_DISKOMINFO,
        0.68,
        4.30,
        6.66,
        2.50,
    )

    # Right (x=7.58, y=1.18, w=5.15, h=5.65 in): Polaroids collage + 3 GIFs + muted playable video
    add_rect(slide, 7.58, 1.18, 5.15, 5.68, fill_color=PURE_PAPER, line_color=HAIRLINE)
    fx, fy, fw, fh = add_picture_fit(
        slide,
        FIG_SLIDE4_POLAROIDS,
        7.58,
        1.18,
        5.15,
        5.65,
    )
    slots = json.loads(SLIDE4_MEDIA_SLOTS_PATH.read_text(encoding="utf-8"))
    for slot_key, gif_name in [
        ("rapat", "slide4_rapat.gif"),
        ("excel_pie", "slide4_excel_pie.gif"),
        ("excel_bar", "slide4_excel_bar.gif"),
    ]:
        sx, sy, sw, sh = slots[slot_key]
        slide.shapes.add_picture(
            str(PRESENTASI_DIR / gif_name),
            Inches(fx + sx * fw),
            Inches(fy + sy * fh),
            width=Inches(sw * fw),
            height=Inches(sh * fh),
        )
    vx, vy, vw, vh = slots["video"]
    slide.shapes.add_movie(
        str(VID_SLIDE4),
        Inches(fx + vx * fw),
        Inches(fy + vy * fh),
        Inches(vw * fw),
        Inches(vh * fh),
        poster_frame_image=str(POSTER_SLIDE4),
        mime_type="video/mp4",
    )

    add_footer(slide, 3)
    set_notes(
        slide,
        "Slide ini merangkum lini masa pelaksanaan Kerja Praktek lima bulan (Juli–November 2026) beserta dokumentasi kegiatan. "
        "Baris pertama adalah orientasi dan dukungan desain Buku Statistik Sektoral pada Juli–Agustus di Diskominfo Kabupaten Bogor. "
        "Baris kedua adalah tahap scraping data CCTV ATCS pada September. Baris ketiga mencakup perancangan Polygon ROI, "
        "deduplikasi dHash–SSIM, dan Wave 0 (kurasi manual awal 528 frame tanpa proposal model) pada Oktober (~68 detik per frame). "
        "Baris keempat adalah siklus iteratif Wave 1 (Proposal DINO R1 + Kurasi HITL R1, 277 frame) dan Wave 2 (Proposal DINO R2 + Kurasi HITL R2, 985 frame) pada Oktober–November (1.262 frame "
        "selesai dalam 8 jam atau ~23 detik per frame), lalu ditutup baris kelima audit split antar-kamera dan paket format YOLO pada November.",
    )


def build_slide_06(prs: Presentation, blank_layout) -> None:
    slide = prs.slides.add_slide(blank_layout)
    add_header(
        slide,
        "IDENTIFIKASI HAMBATAN TEKNIS",
        "Penyusunan dataset malam hari terkendala derau optik aspal, redundansi kamera statis, dan risiko kebocoran evaluasi",
    )

    problems = [
        (
            "01",
            "Derau Optik & Pantulan Aspal",
            "Kontras tinggi lampu depan kendaraan pada malam hari memicu efek glare serta pantulan cahaya di permukaan aspal yang menyerupai objek lampu asli.",
            "Menuntut taksonomi kelas yang eksplisit membedakan lampu kendaraan dengan pantulan jalan.",
        ),
        (
            "02",
            "Redundansi Frame Kamera Statis",
            "Dari 67.790 frame rekaman CCTV malam, mayoritas frame berurutan nyaris identik, sedangkan kejadian lampu tidak standar hanya muncul sesaat.",
            "Menuntut penyaringan duplikat deterministik yang tetap menjaga kejadian visual langka.",
        ),
        (
            "03",
            "Biaya Anotasi & Kebocoran Split",
            "Pelabelan manual penuh memakan waktu lama, sementara pemisahan acak per frame berisiko membocorkan latar kamera yang identik ke himpunan uji.",
            "Menuntut akselerasi anotasi terkendali (HITL) dan pemisahan data berbasis identitas kamera.",
        ),
    ]
    col_w = 3.88
    gap = 0.245
    for idx, (num, title, desc, impact) in enumerate(problems):
        x = 0.60 + idx * (col_w + gap)
        add_rect(slide, x, 1.22, col_w, 5.56)

        _, tf_n = add_textbox(slide, x + 0.25, 1.44, 1.40, 0.72)
        add_para(
            tf_n,
            num,
            first=True,
            font_name=FONT_TITLE,
            size_pt=36,
            bold=True,
            color=INK_BLACK,
            space_after=0,
        )

        _, tf_h = add_textbox(slide, x + 0.25, 2.22, col_w - 0.50, 0.70)
        add_para(
            tf_h,
            title,
            first=True,
            font_name=FONT_TITLE,
            size_pt=16,
            bold=True,
            color=INK_BLACK,
            line_spacing=1.15,
            space_after=0,
        )

        add_hline(slide, x + 0.25, 3.04, col_w - 0.50, color=HAIRLINE, thickness_pt=0.75)

        _, tf_b = add_textbox(slide, x + 0.25, 3.24, col_w - 0.50, 2.08)
        add_para(
            tf_b,
            desc,
            first=True,
            size_pt=12.5,
            color=INK_BLACK,
            align=PP_ALIGN.JUSTIFY,
            line_spacing=1.25,
            space_after=0,
        )

        add_hline(slide, x + 0.25, 5.46, col_w - 0.50, color=HAIRLINE, thickness_pt=0.75)

        _, tf_i = add_textbox(slide, x + 0.25, 5.60, col_w - 0.50, 1.02)
        p = add_para(tf_i, "", first=True, size_pt=11, align=PP_ALIGN.JUSTIFY, line_spacing=1.2, space_after=0)
        add_run(p, "Implikasi: ", size_pt=11, bold=True, color=INK_BLACK)
        add_run(p, impact, size_pt=11, color=SLATE_GRAY)

    add_footer(slide, 4)
    set_notes(
        slide,
        "Tiga hambatan teknis utama ditemukan pada rekaman CCTV ATCS malam hari. Pertama, derau optik berupa glare "
        "dan pantulan di aspal yang berpotensi memicu false positive. Kedua, redundansi ekstrem pada kamera statis "
        "di antara 67.790 frame mentah. Ketiga, tingginya biaya anotasi manual penuh serta bahaya kebocoran data jika "
        "split dilakukan secara acak per frame.",
    )


def build_slide_07(prs: Presentation, blank_layout) -> None:
    slide = prs.slides.add_slide(blank_layout)
    add_header(
        slide,
        "ARSITEKTUR PIPELINE END-TO-END",
        "Enam tahapan terintegrasi menjamin keterlacakan data dari aliran video mentah hingga paket siap latih YOLO",
    )

    # Left: Enlarged Gambar 1b (fig01b_logika_pipeline_v19.png)
    add_rect(slide, 0.60, 1.18, 7.90, 5.74)
    _, tf_c2 = add_textbox(slide, 0.78, 1.28, 7.54, 0.26)
    add_para(
        tf_c2,
        "Gambar 1b — Alur Kerja & Logika Sampling, Retensi Manual, HITL & Isolasi Test",
        first=True,
        font_name=FONT_TITLE,
        size_pt=10.5,
        bold=True,
        color=PRUSSIAN_INK,
        space_after=0,
    )
    add_picture_fit(
        slide,
        FIG_LOGIKA_PIPELINE_V19,
        0.68,
        1.56,
        7.74,
        5.28,
    )

    # Right: Vertical 6-step pipeline summary card
    add_rect(slide, 8.66, 1.18, 4.07, 5.74)
    _, tf_sh = add_textbox(slide, 8.84, 1.26, 3.71, 0.24)
    add_para(
        tf_sh,
        "RINGKASAN 6 TAHAPAN PIPELINE",
        first=True,
        font_name=FONT_TITLE,
        size_pt=10.5,
        bold=True,
        color=PRUSSIAN_INK,
        space_after=0,
    )
    add_hline(slide, 8.84, 1.52, 3.71, color=HAIRLINE, thickness_pt=0.75)

    add_rect(slide, 8.84, 1.58, 3.71, 0.30, fill_color=SOFT_SLATE, line_color=None)
    add_rect(slide, 8.84, 1.58, 0.035, 0.30, fill_color=INK_BLACK, line_color=None)
    _, tf_sub = add_textbox(slide, 8.94, 1.60, 3.55, 0.26, anchor=MSO_ANCHOR.MIDDLE)
    p_sub = add_para(tf_sub, "", first=True, size_pt=8.8, space_after=0)
    add_run(p_sub, '"Label the unlabeled data." ', size_pt=8.8, bold=True, color=INK_BLACK)
    add_run(p_sub, "— video mentah ke dataset teraudit.", size_pt=8.8, color=SLATE_GRAY)

    steps = [
        ("1. Akuisisi HLS", "5 CCTV malam (2 Okt 2026), FFmpeg stream copy tanpa re-encode."),
        ("2. Polygon ROI", "Masking area luar jalan & crop maksimal 640px bebas distorsi."),
        ("3. Sampling & Deduplikasi", "Seed tetap + filter dHash & SSIM + jalur retensi manual langka."),
        ("4. Anotasi 3-Wave", "Wave 0 (528 manual awal) -> Wave 1 (DINO R1 + HITL R1) -> Wave 2 (DINO R2 + HITL R2)."),
        ("5. Group Split Kamera", "Pemisahan ketat berbasis ID kamera (Test 100% manual murni)."),
        ("6. Audit & Format Dataset YOLO", "Validasi 1:1 citra–.txt [0,1]^4 dan pembuatan data.yaml."),
    ]
    step_top = 1.94
    step_h = 0.82
    for idx, (st_title, st_desc) in enumerate(steps):
        sy = step_top + idx * step_h
        if idx > 0:
            add_hline(slide, 8.84, sy - 0.04, 3.71, color=HAIRLINE, thickness_pt=0.5)
        _, tf_s = add_textbox(slide, 8.84, sy + 0.02, 3.71, step_h - 0.06)
        add_para(
            tf_s,
            st_title,
            first=True,
            font_name=FONT_TITLE,
            size_pt=10.5,
            bold=True,
            color=INK_BLACK,
            space_after=1,
        )
        add_para(
            tf_s,
            st_desc,
            size_pt=9.5,
            color=SLATE_GRAY,
            align=PP_ALIGN.JUSTIFY,
            line_spacing=1.14,
            space_after=0,
        )

    add_footer(slide, 5)
    set_notes(
        slide,
        "Pipeline dataset dibangun dalam enam tahapan terstruktur seperti terlihat pada diagram alur logika pipeline di sebelah kiri. "
        "Tahap 1 melakukan akuisisi HLS tanpa re-encode pada 2 Oktober 2026 pukul 18.57 hingga 19.44 WIB. "
        "Tahap 2 menerapkan Polygon ROI untuk memask area non-jalan dan crop maksimal 640 piksel. "
        "Tahap 3 menyaring duplikat dengan dHash dan SSIM sambil membuka jalur retensi manual bagi kejadian langka. "
        "Tahap 4 menjalankan anotasi tiga wave: Wave 0 (528 frame kurasi manual awal tanpa proposal model), Wave 1 (proposal DINO R1 + kurasi HITL R1), dan Wave 2 (proposal DINO R2 + kurasi HITL R2). "
        "Tahap 5 membagi dataset berdasarkan ID kamera dengan isolasi Test murni, dan Tahap 6 mengaudit pasangan citra dan label .txt YOLO.",
    )


def build_slide_06_scraping(prs: Presentation, blank_layout) -> None:
    slide = prs.slides.add_slide(blank_layout)
    add_header(
        slide,
        "PROSES SCRAPING HLS & PEMILIHAN 5 TITIK CCTV",
        "Lima aliran CCTV ATCS koridor Bogor–Depok–Cibinong diakuisisi via FFmpeg stream copy dan dipetakan ke 3 split bebas kebocoran",
    )

    # Centered visual branching diagram (12.13x5.45 in zigzag inside full-canvas frame)
    add_rect(slide, 0.60, 1.18, 12.13, 5.65, fill_color=PURE_PAPER, line_color=HAIRLINE)
    add_picture_fit(
        slide,
        FIG_SCRAPING_BRANCH,
        0.60,
        1.18,
        12.13,
        5.65,
    )

    add_footer(slide, 6)
    set_notes(
        slide,
        "Slide 6 merinci proses scraping dan percabangan 5 titik kamera ATCS pada 2 Oktober 2026 pukul 18.57 hingga 19.44 WIB "
        "di koridor utama Bogor–Depok–Cibinong. Kelima aliran HLS direkam berurutan via FFmpeg (-c copy -an, stream copy tanpa re-encode dan tanpa audio), "
        "menghasilkan 67.790 frame (2.713,6 detik). Pemetaan dirancang camera-disjoint sejak awal: "
        "(1) Train — Simpang Bappenda 1 (704x576, 15.000 frame, 600,0 dtk, 18.57.59 WIB; basis Wave 0 + Wave 1/2 HITL) & Simpang Bappenda 3 (640x480, 15.000 frame, 600,0 dtk, 19.18.42 WIB; lalu lintas malam padat); "
        "(2) Validasi — Simpang Pemda 2 (640x480, 7.840 frame, 313,6 dtk, 19.39.06 WIB; stream berakhir lebih awal, kamera terpisah untuk kalibrasi threshold); "
        "(3) Test — Simpang Bappenda 2 (640x480, 15.000 frame, 600,0 dtk, 19.08.17 WIB) & Simpang PDAM 2 (640x360, 14.950 frame, 600,0 dtk, 19.28.54 WIB; variasi sudut sorot rendah & resolusi 360p), "
        "keduanya diisolasi pada Wave 0 (kurasi manual awal murni tanpa proposal model) agar bebas kebocoran dan bias model.",
    )


def build_slide_07_sampling_frame(prs: Presentation, blank_layout) -> None:
    slide = prs.slides.add_slide(blank_layout)
    add_header(
        slide,
        "PRE-FILTERING · SAMPLING FRAME TEMPORAL",
        "Sampling deterministik berbasis Gap Min memangkas frame berdekatan sebelum Polygon ROI",
    )

    # Full-width sampling frame diagram (x=0.60, y=1.16, w=12.13, h=5.32 in)
    add_rect(slide, 0.60, 1.16, 12.13, 5.32, fill_color=PURE_PAPER, line_color=HAIRLINE)
    add_picture_fit(
        slide,
        FIG_SAMPLING_FRAME,
        0.60,
        1.18,
        12.13,
        5.28,
    )

    # Slim bottom takeaway strip (x=0.60, y=6.54, w=12.13, h=0.40 in)
    add_rect(slide, 0.60, 6.54, 12.13, 0.40, fill_color=SOFT_SLATE, line_color=HAIRLINE, line_pt=0.9)
    add_rect(slide, 0.60, 6.54, 0.055, 0.40, fill_color=INK_BLACK, line_color=None)
    _, tf_sf = add_textbox(slide, 0.78, 6.56, 11.82, 0.36, anchor=MSO_ANCHOR.MIDDLE)
    p_sf = add_para(tf_sf, "", first=True, size_pt=9.4, color=INK_BLACK, align=PP_ALIGN.LEFT, space_after=0)
    add_run(p_sf, "ATURAN GAP MIN (25 FPS): ", font_name=FONT_TITLE, size_pt=9.3, bold=True, color=INK_BLACK)
    add_run(p_sf, "Wave 0 ", size_pt=9.4, bold=True, color=INK_BLACK)
    add_run(p_sf, ">= 30 frame (1,20 dtk), ", font_name=FONT_MONO, size_pt=9.1, color=INK_BLACK)
    add_run(p_sf, "Wave 2 Train ", size_pt=9.4, bold=True, color=SPLIT_TRAIN)
    add_run(p_sf, ">= 6 frame (0,24 dtk), ", font_name=FONT_MONO, size_pt=9.1, color=INK_BLACK)
    add_run(p_sf, "Wave 2 Val ", size_pt=9.4, bold=True, color=SPLIT_VAL)
    add_run(p_sf, ">= 8 frame (0,32 dtk) sebelum Polygon ROI.", font_name=FONT_MONO, size_pt=9.1, color=INK_BLACK)

    add_footer(slide, 7)
    set_notes(
        slide,
        "Slide 7 menjelaskan tahap pre-filtering paling awal sebelum Polygon ROI, yaitu Sampling Frame Temporal pada aliran video mentah 25 fps. "
        "Alih-alih memroses 67.790 frame sekaligus, sistem menerapkan aturan jarak minimum deterministik (Gap Min): Wave 0 memakai >= 30 frame (1,20 detik), "
        "Wave 2 Train (Bappenda 1 & 3) memakai >= 6 frame (0,24 detik), dan Wave 2 Validasi (Pemda 2) memakai >= 8 frame (0,32 detik). "
        "Pada contoh nyata Bappenda 1 di panel bawah, kandidat f_2 yang hanya berjarak 2 frame (0,08 detik) dari f_0 langsung dilewati karena posisi kendaraan nyaris identik, "
        "sedangkan f_30 yang berjarak 30 frame (1,20 detik) dipilih untuk diteruskan ke tahap masking dan crop Polygon ROI.",
    )


def build_slide_08(prs: Presentation, blank_layout) -> None:
    slide = prs.slides.add_slide(blank_layout)
    add_header(
        slide,
        "PEMBATASAN AREA PENGAMATAN — POLYGON ROI",
        "Poligon ROI memask trotoar dan reklame di lima kamera lalu menskalakan sisi terpanjang maksimal 640 px bebas distorsi",
    )

    # Full-canvas balanced 2x3 grid (Slot 6 already contains Ringkasan & Kebijakan Polygon ROI)
    add_rect(slide, 0.60, 1.18, 12.13, 5.65, fill_color=PURE_PAPER, line_color=HAIRLINE)
    add_picture_fit(
        slide,
        FIG_ROI_V20,
        0.66,
        1.24,
        12.01,
        5.53,
    )

    add_footer(slide, 8)
    set_notes(
        slide,
        "Slide 8 memfokuskan pembahasan pada pembatasan area pengamatan dengan Polygon ROI dalam grid 2x3 yang lapang. "
        "Area di luar poligon jalan di-mask hitam (0,0,0) untuk membuang pendaran lampu toko, reklame, atau trotoar, "
        "lalu di-crop mengikuti bounding box poligon hingga sisi terpanjang maksimal 640 piksel tanpa distorsi rasio aspek. "
        "Lima sel pertama memperlihatkan poligon ROI tiap kamera sesuai warna split Train (Bappenda 1 & 3), Validasi (Pemda 2), dan Test (Bappenda 2 & PDAM 2), "
        "sementara sel keenam merangkum kebijakan teknis dan kesiapan 67.790 frame mentah menuju tahap deduplikasi dHash dan SSIM.",
    )


def build_slide_09(prs: Presentation, blank_layout) -> None:
    slide = prs.slides.add_slide(blank_layout)
    add_header(
        slide,
        "SAMPLING & DEDUPLIKASI (1/7) — MEKANISME FILTER DHASH & SSIM",
        "Penyaringan bertingkat Sampling -> ROI -> dHash -> SSIM menolak duplikat statis dengan retensi manual kejadian langka",
    )

    # Top Full-Width Diagram (x=0.60, y=1.16, w=12.13, h=3.45 in)
    add_rect(slide, 0.60, 1.16, 12.13, 3.45, fill_color=PURE_PAPER, line_color=HAIRLINE)
    add_picture_fit(
        slide,
        FIG_DHASH_SSIM,
        0.60,
        1.16,
        12.13,
        3.45,
    )

    # Bottom Full-Width Card (x=0.60, y=4.73, w=12.13, h=2.15 in): 4 SKENARIO KEPUTUSAN FILTER
    add_rect(slide, 0.60, 4.73, 12.13, 2.15, fill_color=PURE_PAPER, line_color=HAIRLINE)
    _, tf_sc_h = add_textbox(slide, 0.78, 4.81, 11.77, 0.24)
    add_para(
        tf_sc_h,
        "4 SKENARIO KEPUTUSAN FILTER",
        first=True,
        font_name=FONT_TITLE,
        size_pt=10.0,
        bold=True,
        color=INK_BLACK,
        space_after=0,
    )
    add_hline(slide, 0.78, 5.09, 11.77, color=HAIRLINE, thickness_pt=0.75)

    scenarios = [
        ("Kasus 1 — Ditolak dHash", CRIMSON_TIDAK, "Frame 60 vs 90 (Δ=30): d_H = 3 <= 4, langsung ditolak cepat tanpa menghitung SSIM."),
        ("Kasus 2 — Ditolak SSIM", AMBER_SEMANTIC, "Frame 1800 vs 1830 (Δ=30): lolos dHash (d_H = 5 > 4), ditolak SSIM 0,9551 >= 0,92."),
        ("Kasus 3 — Lolos Otomatis", EMERALD_STANDAR, "Frame 270 vs 300 (Δ=30): d_H = 9 > 4 & SSIM = 0,8740 < 0,92; variasi baru masuk pool."),
        ("Kasus 4 — Manual Override", SPLIT_TRAIN, "Frame 11.636 vs 11.643 (Δ=7): tertolak otomatis, dipertahankan operator karena lampu langka."),
    ]
    sc_w = 5.78
    sc_h = 0.73
    sc_gap_x = 0.21
    sc_gap_y = 0.14
    for s_idx, (lead, lead_col, body_txt) in enumerate(scenarios):
        col_i = s_idx % 2
        row_i = s_idx // 2
        sx = 0.78 + col_i * (sc_w + sc_gap_x)
        sy = 5.18 + row_i * (sc_h + sc_gap_y)
        add_rect(slide, sx, sy, sc_w, sc_h, fill_color=SOFT_SLATE, line_color=HAIRLINE, line_pt=0.75)
        add_rect(slide, sx, sy, 0.055, sc_h, fill_color=lead_col, line_color=None)
        _, tf_sc = add_textbox(slide, sx + 0.16, sy + 0.05, sc_w - 0.24, sc_h - 0.10, anchor=MSO_ANCHOR.MIDDLE)
        add_para(tf_sc, lead, first=True, font_name=FONT_TITLE, size_pt=9.6, bold=True, color=lead_col, space_after=2)
        add_para(tf_sc, body_txt, size_pt=9.3, color=INK_BLACK, line_spacing=1.12, space_after=0)

    add_footer(slide, 9)
    set_notes(
        slide,
        "Slide 9 menjelaskan alur lengkap penyaringan mulai dari Tahap Sampling Frame (Gap Min / Interval Tetap), Polygon ROI, "
        "Filter dHash 64-bit (8x9 int16), Filter SSIM Lokal (11x11 Gaussian pada 160x120), hingga Retensi Manual / Pool Kurasi. "
        "Kandidat pertama-tama disaring sangat cepat menggunakan dHash; jika lolos, barulah diuji kemiripan strukturalnya dengan SSIM. "
        "Di bawahnya dirangkum empat skenario keputusan filter yang contoh nyatanya diperbesar pada Slide 10.",
    )


def build_slide_09_cases(prs: Presentation, blank_layout) -> None:
    slide = prs.slides.add_slide(blank_layout)
    add_header(
        slide,
        "SAMPLING & DEDUPLIKASI (2/7) — 4 CONTOH KASUS NYATA BAPPENDA 1",
        "Empat pasang frame nyata Bappenda 1 membuktikan filter dHash–SSIM menolak duplikat dan menjaga variasi langka",
    )

    # Full-canvas spacious 2x2 grid (x=0.60, y=1.18, w=12.13, h=5.65 in)
    add_rect(slide, 0.60, 1.18, 12.13, 5.65, fill_color=PURE_PAPER, line_color=HAIRLINE)
    add_picture_fit(
        slide,
        FIG_DEDUP_PAIRS,
        0.60,
        1.18,
        12.13,
        5.65,
    )

    add_footer(slide, 10)
    set_notes(
        slide,
        "Slide 10 memperbesar empat contoh pasangan frame nyata dari rekaman Simpang Bappenda 1 yang dihitung langsung via src/data/roi.py. "
        "Kasus 1 (Frame 60 vs 90, Δ=30, 1,2 detik) memiliki d_H = 3 <= 4 sehingga langsung ditolak cepat oleh dHash tanpa SSIM. "
        "Kasus 2 (Frame 1800 vs 1830, Δ=30, 1,2 detik) lolos dHash (d_H = 5 > 4), tetapi tertahan SSIM karena skornya 0,9551 >= 0,92. "
        "Kasus 3 (Frame 270 vs 300, Δ=30, 1,2 detik) lolos kedua filter (d_H = 9, SSIM = 0,8740). "
        "Kasus 4 (Frame 11.636 existing vs 11.643 override) berjarak Δ = 7 < 30 frame sehingga tertolak otomatis, namun dipertahankan "
        "operator melalui manual_override karena memuat kejadian lampu tidak standar langka.",
    )


def build_slide_10_dhash_case1(prs: Presentation, blank_layout) -> None:
    slide = prs.slides.add_slide(blank_layout)
    add_header(
        slide,
        "SAMPLING & DEDUPLIKASI (3/7) — DHASH KASUS 1",
        "Visualisasi Teknikal dHash — Kasus 1: Frame 60 vs Frame 90 (Δ = 30, d_H = 3 <= 4, Ditolak)",
    )

    # Full-canvas technical dHash Case 1 diagram (x=0.60, y=1.18, w=12.13, h=5.65 in)
    add_rect(slide, 0.60, 1.18, 12.13, 5.65, fill_color=PURE_PAPER, line_color=HAIRLINE)
    add_picture_fit(
        slide,
        FIG_DHASH_CASE1,
        0.60,
        1.18,
        12.13,
        5.65,
    )

    add_footer(slide, 11)
    set_notes(
        slide,
        "[Pacing: ~20 detik] Kasus 1 dHash (Frame 60 vs Frame 90, Δ = 30 frame / selang 1,2 detik pada ROI Bappenda 1): "
        "Kedua citra ROI diperkecil ke 8x9 grayscale lalu dikonversi uint8 -> int16 (src/data/roi.py:77) agar selisih piksel bebas unsigned underflow. "
        "Perbandingan tetangga kanan menghasilkan peta gradien biner 8x8 = 64 bit. Operasi XOR mendapati hanya 3 bit berbeda (d_H = 3 <= 4), "
        "sehingga Frame 90 langsung ditolak dalam hitungan mikrodetik tanpa perlu menghitung SSIM.",
    )


def build_slide_10_dhash_case2(prs: Presentation, blank_layout) -> None:
    slide = prs.slides.add_slide(blank_layout)
    add_header(
        slide,
        "SAMPLING & DEDUPLIKASI (4/7) — DHASH KASUS 2",
        "Visualisasi Teknikal dHash — Kasus 2: Frame 270 vs Frame 300 (Δ = 30, d_H = 9 > 4, Lolos ke SSIM)",
    )

    # Full-canvas technical dHash Case 2 diagram (x=0.60, y=1.18, w=12.13, h=5.65 in)
    add_rect(slide, 0.60, 1.18, 12.13, 5.65, fill_color=PURE_PAPER, line_color=HAIRLINE)
    add_picture_fit(
        slide,
        FIG_DHASH_CASE2,
        0.60,
        1.18,
        12.13,
        5.65,
    )

    add_footer(slide, 12)
    set_notes(
        slide,
        "[Pacing: ~20 detik] Kasus 2 dHash (Frame 270 vs Frame 300, Δ = 30 frame / selang 1,2 detik pada ROI Bappenda 1): "
        "Dengan langkah reduksi 8x9 grayscale (uint8 -> int16) dan gradien horizontal 8x8 yang sama, pergeseran kendaraan "
        "dalam rentang 30 frame mengubah 9 bit pada peta hash (d_H = 9 > 4). Karena melewati ambang dHash, kandidat Frame 300 "
        "diteruskan ke tahap verifikasi struktural SSIM lokal 160x120 pada slide berikutnya.",
    )


def build_slide_10(prs: Presentation, blank_layout) -> None:
    slide = prs.slides.add_slide(blank_layout)
    add_header(
        slide,
        "SAMPLING & DEDUPLIKASI (5/7) — KERNEL GAUSSIAN & SSIM SPASIAL",
        "Visualisasi Kernel Gaussian (11×11, σ = 1,5) & Perhitungan SSIM — Frame 1800 vs 1830 (Δ = 30)",
    )

    # Full-canvas visual diagram of 11x11 Gaussian Kernel & SSIM Steps
    add_rect(slide, 0.60, 1.18, 12.13, 5.65)
    add_picture_fit(
        slide,
        FIG_SSIM_KERNEL,
        0.60,
        1.18,
        12.13,
        5.65,
    )

    add_footer(slide, 13)
    set_notes(
        slide,
        "[Pacing: ~25–30 detik inti] Narasi alur 3 panel SSIM (Wang et al., 2004; src/data/roi.py:compute_ssim): "
        "(1) Input 2 frame ROI 160x120 grayscale yang lolos dHash (Frame 1800 vs 1830, delta=30 frame / 1,2 detik, d_H=5 > 4). "
        "(2) Konvolusi dengan jendela spasial Gaussian 11x11 (sigma=1,5): pusat piksel mendapat bobot puncak 0,071 (7,1%), area 3x3 = 47,9%, 5x5 = 82,9%, dan total 121 sel = 1,000. Dibanding box filter datar (1/11=0,091), Gaussian turun mulus ke tepi agar bebas artefak kotak dan meniru persepsi visual manusia. "
        "(3) Peta kemiripan spasial SSIM dengan stabilisator malam C1=6,50 dan C2=58,52 menghasilkan skor rata-rata 0,9551 >= 0,92 (kuning terang di latar statis, gelap di posisi geser kendaraan), sehingga Frame 1830 ditolak sebagai near-duplicate; kontras dengan Frame 270 vs 300 (Δ=30, SSIM=0,8740 < 0,92) yang lolos ke pool.",
    )


def build_slide_manual_override(prs: Presentation, blank_layout) -> None:
    slide = prs.slides.add_slide(blank_layout)
    add_header(
        slide,
        "SAMPLING & DEDUPLIKASI (6/7) · MANUAL OVERRIDE",
        "Operator menyelamatkan frame lampu tidak standar langka meski ditolak aturan Gap Min",
    )

    # Full-canvas manual override case comparison (x=0.60, y=1.18, w=12.13, h=5.65 in)
    add_rect(slide, 0.60, 1.18, 12.13, 5.65, fill_color=PURE_PAPER, line_color=HAIRLINE)
    add_picture_fit(
        slide,
        FIG_MANUAL_OVERRIDE,
        0.60,
        1.18,
        12.13,
        5.65,
    )

    add_footer(slide, 14)
    set_notes(
        slide,
        "Slide 14 memperlihatkan mekanisme penyelamatan kejadian langka melalui jalur manual_override pada Kasus 4 (Frame 11.636 Existing vs Frame 11.643 di Bappenda 1 ROI 527x440 px). "
        "Secara otomatis, Frame 11.643 tertolak karena hanya berjarak delta = 7 frame (~0,28 detik) di bawah aturan Gap Min >= 30 dan d_H = 4 <= 4 (meskipun SSIM = 0,8775 < 0,92). "
        "Namun hasil kurasi visual mendapati kendaraan ber-Lampu Tidak Standar langka yang penting untuk menjaga variasi kelas minoritas di dataset Train, "
        "sehingga operator mempertahankannya via manual_override agar tetap masuk pool kurasi menuju tahap anotasi Wave 1/2.",
    )


def build_slide_11(prs: Presentation, blank_layout) -> None:
    slide = prs.slides.add_slide(blank_layout)
    add_header(
        slide,
        "SAMPLING & DEDUPLIKASI (7/7) — DISTRIBUSI PER KAMERA",
        "Distribusi Sampling Otomatis vs Retensi Manual per Titik CCTV (528 Frame Wave 0 & Pool Wave 1/2)",
    )

    # Left: Enlarged Fig Sampling per Camera
    add_rect(slide, 0.60, 1.18, 8.50, 5.72)
    add_picture_fit(
        slide,
        FIG_SAMPLING_CAM,
        0.68,
        1.26,
        8.34,
        5.56,
    )

    # Right: 3 Key Insight Cards (with consistent Train/Val/Test split colors)
    insight_cards = [
        (
            "WAVE 0 (528 FRAME) — OTOMATIS VS MANUAL",
            INK_BLACK,
            [
                ("161 Lolos Otomatis (30,5%): ", True, INK_BLACK),
                ("Bappenda 1", True, SPLIT_TRAIN),
                (" (121: 107 existing + 14 manual), ", False, SLATE_GRAY),
                ("Bappenda 3", True, SPLIT_TRAIN),
                (" (4), ", False, SLATE_GRAY),
                ("Pemda 2", True, SPLIT_VAL),
                (" (6), ", False, SLATE_GRAY),
                ("Bappenda 2", True, SPLIT_TEST),
                (" (15), ", False, SLATE_GRAY),
                ("PDAM 2", True, SPLIT_TEST),
                (" (15).", False, SLATE_GRAY),
                ("\n367 Manual Override (69,5%): ", True, INK_BLACK),
                ("Bappenda 1 (15), Bappenda 3 (55), Pemda 2 (73), Bappenda 2 (145), PDAM 2 (79).", False, SLATE_GRAY),
            ],
            1.18,
            1.88,
        ),
        (
            "RINGKASAN POOL EKSPANSI (WAVE 1 & WAVE 2)",
            INK_BLACK,
            [
                ("Wave 1 (", True, INK_BLACK),
                ("Train", True, SPLIT_TRAIN),
                ("): ", True, INK_BLACK),
                ("279 frame masuk (277 HITL R1), 312 kandidat ditolak dHash, dan 9 ditolak SSIM.", False, SLATE_GRAY),
                ("\nWave 2 (", True, INK_BLACK),
                ("Train", True, SPLIT_TRAIN),
                (" + ", False, SLATE_GRAY),
                ("Val", True, SPLIT_VAL),
                ("): ", True, INK_BLACK),
                ("726 train + 266 val (992 proposal DINO R2 -> 985 kurasi HITL R2).", False, SLATE_GRAY),
            ],
            3.16,
            1.80,
        ),
        (
            "IMPLIKASI KURASI KEJADIAN LANGKA",
            INK_BLACK,
            [
                ("Kemunculan lampu TidakStandar berlangsung singkat di CCTV malam. Jalur ", False, SLATE_GRAY),
                ("manual_override", True, INK_BLACK),
                (" menjaga variasi langka terutama pada kamera ", False, SLATE_GRAY),
                ("Test", True, SPLIT_TEST),
                (" & ", False, SLATE_GRAY),
                ("Validasi", True, SPLIT_VAL),
                (" tanpa memasukkan ledakan duplikat statis.", False, SLATE_GRAY),
            ],
            5.06,
            1.84,
        ),
    ]

    for title, accent, runs, top_y, h in insight_cards:
        add_rect(slide, 9.26, top_y, 3.47, h)
        _, tf_h = add_textbox(slide, 9.42, top_y + 0.12, 3.15, 0.26)
        add_para(
            tf_h,
            title,
            first=True,
            font_name=FONT_TITLE,
            size_pt=9.2,
            bold=True,
            color=accent,
            space_after=0,
        )
        add_hline(slide, 9.42, top_y + 0.40, 3.15, color=HAIRLINE, thickness_pt=0.75)
        _, tf_b = add_textbox(slide, 9.42, top_y + 0.48, 3.15, h - 0.56)
        p = add_para(tf_b, "", first=True, size_pt=9.8, align=PP_ALIGN.JUSTIFY, line_spacing=1.16, space_after=0)
        for txt, is_b, col in runs:
            add_run(p, txt, size_pt=9.8, bold=is_b, color=col)

    add_footer(slide, 15)
    set_notes(
        slide,
        "Grafik batang ini merinci komposisi 528 frame Wave 0 (kurasi manual awal tanpa proposal model) dari curated_dedup_manifest.csv pada lima titik CCTV. "
        "Sebanyak 161 frame lolos otomatis berdasarkan jarak dan dHash—terdiri dari 121 di Bappenda 1 (107 existing ditambah 14 manual), "
        "4 di Bappenda 3, 6 di Pemda 2, 15 di Bappenda 2, dan 15 di PDAM 2. Sementara 367 frame sisanya diloloskan melalui "
        "manual_override karena merekam kejadian lampu tidak standar yang langka. Pada ekspansi berikutnya, Wave 1 meloloskan "
        "279 frame (277 kurasi HITL R1) setelah menolak 312 kandidat via dHash dan 9 via SSIM, sedangkan Wave 2 menyiapkan 726 frame train dan 266 frame validasi (985 kurasi HITL R2).",
    )


def build_slide_12(prs: Presentation, blank_layout) -> None:
    slide = prs.slides.add_slide(blank_layout)
    add_header(
        slide,
        "TAKSONOMI KELAS OPERASIONAL & KEBIJAKAN PANTULAN",
        "Skema dua kelas biner memisahkan karakteristik visual lampu utama sekaligus menolak pantulan aspal sebagai latar negatif",
    )

    # Top compact horizontal legend strip (x=0.60, y=1.16, w=12.13, h=0.56 in)
    add_rect(slide, 0.60, 1.16, 12.13, 0.56, fill_color=PURE_PAPER, line_color=HAIRLINE)
    legend_items = [
        (0.78, 3.82, EMERALD_STANDAR, "Kelas 0: Standar", " — putih/kuning terarah, wajar"),
        (4.68, 4.18, CRIMSON_TIDAK, "Kelas 1: TidakStandar", " — silau ekstrem, redup, warna lain"),
        (8.98, 3.60, MUTED_GRAY, "Latar Negatif: Pantulan Aspal", " — tidak dilabeli YOLO"),
    ]
    for lx, lw, dot_col, bold_lbl, sub_lbl in legend_items:
        sq = add_rect(slide, lx, 1.36, 0.16, 0.16, fill_color=dot_col, line_color=None)
        sq.adjustments[0] = 0.25
        _, tf_leg = add_textbox(slide, lx + 0.22, 1.24, lw - 0.22, 0.40, word_wrap=False, anchor=MSO_ANCHOR.MIDDLE)
        p_leg = add_para(tf_leg, "", first=True, size_pt=9.2, space_after=0)
        add_run(p_leg, bold_lbl, size_pt=9.2, bold=True, color=INK_BLACK)
        add_run(p_leg, sub_lbl, size_pt=9.0, color=SLATE_GRAY)

    # Enlarged full-width Fig 09 below (x=0.60, y=1.80, w=12.13, h=5.12 in)
    add_rect(slide, 0.60, 1.80, 12.13, 5.12, fill_color=PURE_PAPER, line_color=HAIRLINE)
    add_picture_fit(
        slide,
        FIG_KRITERIA_CLEAN,
        0.60,
        1.80,
        12.13,
        5.12,
    )

    add_footer(slide, 16)
    set_notes(
        slide,
        "Taksonomi anotasi menggunakan skema dua kelas operasional berbasis tampilan visual CCTV. "
        "Kelas 0 Standar (penanda hijau) merepresentasikan cahaya putih atau kuning terarah dengan intensitas wajar. "
        "Kelas 1 TidakStandar (penanda merah) mencakup pendaran silau berlebih, lampu redup atau mati sebelah, serta warna menyimpang. "
        "Dataset akhir hanya mendefinisikan dua kelas target pada format YOLO; area pantulan cahaya pada aspal (penanda abu) tidak diberi label target "
        "dan diperlakukan sebagai latar belakang negatif agar model tidak keliru mengenalinya sebagai lampu kendaraan, sementara catatan pantulan disimpan secara internal untuk keperluan audit evaluasi.",
    )


def build_slide_13(prs: Presentation, content_layout) -> None:
    slide = prs.slides.add_slide(content_layout)
    add_header(
        slide,
        "AKSELERASI ANOTASI & PERBANDINGAN WAKTU (MANUAL VS HITL)",
        "Koreksi proposal HITL memangkas waktu anotasi ~3× lebih cepat per frame dan menghasilkan 2,4× lebih banyak frame",
    )

    # Left Card: Enlarged Fig 05 (x=0.58, y=1.18, w=7.20, h=5.68 in)
    add_rect(slide, 0.58, 1.18, 7.20, 5.68)
    add_picture_fit(
        slide,
        FIG_PROPOSAL_CLEAN,
        0.64,
        1.24,
        7.08,
        5.22,
    )
    _, tf_fc = add_textbox(slide, 0.76, 6.50, 6.84, 0.30)
    add_para(
        tf_fc,
        "Wave 1 (277 frame) & Wave 2 (985 frame): deteksi palsu dihapus, kotak melenceng dikoreksi, kotak valid diterima (pseudo).",
        first=True,
        size_pt=8.8,
        color=SLATE_GRAY,
        align=PP_ALIGN.JUSTIFY,
        line_spacing=1.12,
        space_after=0,
    )

    # Right Top Card: Time & Efficiency Comparison (x=7.94, w=4.79 in)
    add_rect(slide, 7.94, 1.18, 4.79, 2.66)
    _, tf_eff_h = add_textbox(slide, 8.10, 1.26, 4.47, 0.24)
    add_para(
        tf_eff_h,
        "WAKTU & EFISIENSI: MANUAL VS HITL",
        first=True,
        font_name=FONT_TITLE,
        size_pt=9.5,
        bold=True,
        color=INK_BLACK,
        space_after=0,
    )

    # Row 1: Wave 0 Manual Awal (528 frame)
    _, tf_m1 = add_textbox(slide, 8.10, 1.54, 4.47, 0.24)
    p_m1 = add_para(tf_m1, "", first=True, size_pt=9.0, space_after=0)
    add_run(p_m1, "Wave 0 Manual Awal (528 frame) ", size_pt=9.0, bold=True, color=INK_BLACK)
    add_run(p_m1, "— 8–12 jam | tanpa proposal", size_pt=8.6, color=SLATE_GRAY)

    bar_left = 8.10
    bar_max_w = 3.15
    add_rect(slide, bar_left, 1.80, bar_max_w, 0.24, fill_color=SOFT_SLATE, line_color=SLATE_GRAY, line_pt=1.5)
    _, tf_b1 = add_textbox(slide, bar_left + bar_max_w + 0.10, 1.78, 1.25, 0.28, anchor=MSO_ANCHOR.MIDDLE)
    add_para(tf_b1, "~68 dtk/f", first=True, font_name=FONT_MONO, size_pt=9.5, bold=True, color=INK_BLACK, space_after=0)

    # Row 2: Wave 1 & 2 Proposal DINO + HITL (1.262 frame)
    _, tf_m2 = add_textbox(slide, 8.10, 2.12, 4.47, 0.24)
    p_m2 = add_para(tf_m2, "", first=True, size_pt=9.0, space_after=0)
    add_run(p_m2, "Wave 1 & 2 HITL (1.262 frame: 277 W1 + 985 W2) ", size_pt=8.7, bold=True, color=INK_BLACK)
    add_run(p_m2, "— 8 jam", size_pt=8.6, bold=True, color=SLATE_GRAY)

    hitl_bar_w = bar_max_w * (23.0 / 68.0)
    add_rect(slide, bar_left, 2.38, hitl_bar_w, 0.24, fill_color=INK_BLACK, line_color=INK_BLACK, line_pt=1.5)
    _, tf_b2 = add_textbox(slide, bar_left + hitl_bar_w + 0.10, 2.36, 1.80, 0.28, anchor=MSO_ANCHOR.MIDDLE)
    add_para(tf_b2, "~23 dtk/f", first=True, font_name=FONT_MONO, size_pt=9.5, bold=True, color=INK_BLACK, space_after=0)

    add_hline(slide, 8.10, 2.74, 4.47, color=HAIRLINE, thickness_pt=0.75)

    # Hero Stats Strip inside Card 1
    _, tf_hs1 = add_textbox(slide, 8.10, 2.82, 2.18, 0.94)
    add_para(tf_hs1, "~3× lebih cepat", first=True, font_name=FONT_TITLE, size_pt=13.5, bold=True, color=INK_BLACK, space_after=2)
    add_para(tf_hs1, '68 -> 23 dtk/frame: misi "Label the unlabeled data." bergeser ke koreksi proposal Grounding DINO.', size_pt=8.2, color=SLATE_GRAY, align=PP_ALIGN.JUSTIFY, line_spacing=1.12, space_after=0)

    add_rect(slide, 10.33, 2.86, 0.01, 0.84, fill_color=HAIRLINE, line_color=None)

    _, tf_hs2 = add_textbox(slide, 10.42, 2.82, 2.15, 0.94)
    add_para(tf_hs2, "2,4× lebih banyak", first=True, font_name=FONT_TITLE, size_pt=13.5, bold=True, color=INK_BLACK, space_after=2)
    add_para(tf_hs2, "1.262 vs 528 frame dalam waktu lebih singkat (total 1.790 frame).", size_pt=8.4, color=SLATE_GRAY, align=PP_ALIGN.JUSTIFY, line_spacing=1.14, space_after=0)

    # Right Bottom Card: Provenance (13.110 boxes) + Teacher v3 alignment (x=7.94, w=4.79 in)
    add_rect(slide, 7.94, 3.96, 4.79, 2.90)
    _, tf_pr_h = add_textbox(slide, 8.10, 4.04, 4.47, 0.24)
    add_para(
        tf_pr_h,
        "PROVENANCE (13.110 KOTAK) & TEACHER v3",
        first=True,
        font_name=FONT_TITLE,
        size_pt=9.2,
        bold=True,
        color=INK_BLACK,
        space_after=0,
    )

    prov_items = [
        ("60,5%", 0.605, "7.929", "pseudo", "proposal langsung diterima tanpa ubah", EMERALD_STANDAR, SOFT_EMERALD),
        ("30,1%", 0.301, "3.946", "edited", "digeser / resize / diganti kelas", AMBER_SEMANTIC, RGBColor(0xFD, 0xF6, 0xEE)),
        ("5,6%", 0.056, "731", "deleted", "deteksi palsu dihapus", CRIMSON_TIDAK, SOFT_ROSE),
        ("3,8%", 0.038, "504", "manual", "ditambahkan manual oleh anotator", MUTED_GRAY, SOFT_SLATE),
    ]
    stack_x = 8.10
    stack_w = 4.47
    stack_y = 4.32
    stack_h = 0.28
    cur_sx = stack_x
    for pct_lbl, frac, _, _, _, seg_col, seg_bg in prov_items:
        sw = stack_w * frac
        sh = add_rect(slide, cur_sx, stack_y, sw, stack_h, fill_color=seg_bg, line_color=seg_col, line_pt=1.25)
        if frac >= 0.15:
            tf_seg = sh.text_frame
            tf_seg.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf_seg.margin_left = Inches(0.02)
            tf_seg.margin_right = Inches(0.02)
            add_para(tf_seg, pct_lbl, first=True, size_pt=9.0, bold=True, color=INK_BLACK, align=PP_ALIGN.CENTER, space_after=0)
        cur_sx += sw

    _, tf_pv = add_textbox(slide, 8.10, 4.64, 4.47, 0.82)
    for idx, (pct_lbl, _, cnt_lbl, status_lbl, desc_lbl, seg_col, _) in enumerate(prov_items):
        p_pv = add_para(tf_pv, "", first=(idx == 0), size_pt=8.4, space_after=1.5, line_spacing=1.10)
        add_run(p_pv, "■ ", size_pt=8.6, bold=True, color=seg_col)
        add_run(p_pv, f"{pct_lbl} ({cnt_lbl}) ", font_name=FONT_MONO, size_pt=8.1, bold=True, color=INK_BLACK)
        add_run(p_pv, f"{status_lbl} ", font_name=FONT_MONO, size_pt=8.1, bold=True, color=INK_BLACK)
        add_run(p_pv, f"— {desc_lbl}", size_pt=8.1, color=SLATE_GRAY)

    # Teacher v3 Training + Validation Log Bento Card
    add_rect(slide, 8.10, 5.52, 4.47, 1.24, fill_color=SOFT_SLATE, line_color=HAIRLINE, line_pt=1.0)
    add_rect(slide, 8.18, 5.59, 4.31, 0.68, fill_color=RGBColor(0x0B, 0x0F, 0x17), line_color=SLATE_BORDER, line_pt=0.75)
    add_picture_fit(slide, FIG_TEACHER_LOG, 8.21, 5.61, 4.25, 0.64)
    _, tf_tv3 = add_textbox(slide, 8.14, 6.32, 4.39, 0.36, word_wrap=False, anchor=MSO_ANCHOR.MIDDLE)
    p_tv3 = add_para(tf_tv3, "", first=True, size_pt=7.6, color=INK_BLACK, align=PP_ALIGN.CENTER, space_after=0)
    add_run(p_tv3, "Teacher v3 (ep 20): ", size_pt=7.6, bold=True, color=INK_BLACK)
    add_run(p_tv3, "train_loss=8,698 | val_mAP50=0,5839 | val_F1=0,6216", size_pt=7.6, bold=True, color=SLATE_GRAY)

    add_footer(slide, 17)
    set_notes(
        slide,
        "Slide ini membandingkan efisiensi waktu dan provenance anotasi manual awal versus koreksi Human-in-the-Loop. "
        "Anotasi manual awal pada 528 frame membutuhkan 8 hingga 12 jam, atau rata-rata sekitar 10 jam dengan kecepatan "
        "68 detik per frame karena seluruh kotak digambar dari nol. Sebaliknya, koreksi proposal Grounding DINO pada 1.262 frame "
        "(277 frame Wave 1 dan 985 frame Wave 2) hanya memakan 8 jam atau sekitar 23 detik per frame, yakni sekitar "
        "3 kali lebih cepat per frame dan menghasilkan 2,4 kali lebih banyak frame dalam waktu lebih singkat. "
        "Dari 13.110 kotak yang ditinjau dalam hitl_store.json dan hitl_store_v2.json, 60,5% langsung diterima sebagai pseudo, "
        "30,1% dikoreksi (edited), 5,6% deteksi palsu dihapus (deleted), dan 3,8% ditambahkan manual. "
        "Tingkat penerimaan 60,5% ini selaras dengan kinerja Teacher v3 (Grounding DINO-tiny) pada epoch 20/20 "
        "yang mencapai train_loss = 8,698, val_mAP50 = 0,5839, dan val_F1 = 0,6216.",
    )


def _build_camera_2x2_slide(
    prs: Presentation,
    compact_layout,
    *,
    slide_num: int,
    kicker: str,
    action_title: str,
    fig_path: Path,
    split_badge: tuple[str, RGBColor] | None = None,
    notes: str,
) -> None:
    slide = prs.slides.add_slide(compact_layout)
    add_compact_header(slide, kicker, action_title)
    if split_badge is not None:
        badge_lbl, badge_col = split_badge
        pill = add_rect(slide, 11.46, 0.09, 1.55, 0.22, fill_color=badge_col, line_color=None)
        pill.adjustments[0] = 0.45
        tf_p = pill.text_frame
        tf_p.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf_p.margin_left = Inches(0.04)
        tf_p.margin_right = Inches(0.04)
        add_para(
            tf_p,
            badge_lbl,
            first=True,
            font_name=FONT_TITLE,
            size_pt=8.0,
            bold=True,
            color=PURE_PAPER,
            align=PP_ALIGN.CENTER,
            space_after=0,
        )
    add_rect(slide, 0.32, 0.86, 12.69, 6.00, fill_color=PURE_PAPER, line_color=HAIRLINE)
    add_picture_fit(slide, fig_path, 0.32, 0.86, 12.69, 6.00)
    add_footer(slide, slide_num)
    set_notes(slide, notes)


def build_slide_14_bappenda1(prs: Presentation, content_layout) -> None:
    _build_camera_2x2_slide(
        prs,
        content_layout,
        slide_num=18,
        kicker="PROGRESI VISUAL BBOX (1/3) — TRAIN: BAPPENDA 1",
        action_title="Koreksi HITL pada Simpang Bappenda 1 memangkas over-prediksi TidakStandar akibat pendaran silau lampu",
        fig_path=FIG_BBOX_CAM_BAPPENDA1,
        split_badge=("SPLIT: TRAIN", SPLIT_TRAIN),
        notes=(
            "Slide 18 menampilkan progresi empat tahap bounding box pada kamera Train Simpang Bappenda 1 "
            "(atcs_bogor-kab-bappenda1_20261002_185759_frame_000078, resolusi full frame 704x576). "
            "Anotasi final memuat 14 bounding box: 10 Standar dan 4 TidakStandar (10S · 4TS). "
            "Terlihat perbandingan dari Raw ROI, Proposal Grounding DINO, Koreksi Manual HITL, hingga Dataset Final "
            "di mana koreksi manusia membersihkan false positive dan mengembalikan kelas lampu normal yang sempat terdeteksi sebagai TidakStandar."
        ),
    )


def build_slide_15_bappenda3(prs: Presentation, content_layout) -> None:
    _build_camera_2x2_slide(
        prs,
        content_layout,
        slide_num=19,
        kicker="PROGRESI VISUAL BBOX (2/3) — TRAIN: BAPPENDA 3",
        action_title="Pada Simpang Bappenda 3, verifikasi HITL menstabilkan anotasi lampu kendaraan padat di koridor utama",
        fig_path=FIG_BBOX_CAM_BAPPENDA3,
        split_badge=("SPLIT: TRAIN", SPLIT_TRAIN),
        notes=(
            "Slide 19 menampilkan progresi empat tahap bounding box pada kamera Train Simpang Bappenda 3 "
            "(atcs_bogor-kab-bappenda3_20261002_191842_frame_002994, resolusi full frame 640x480). "
            "Anotasi final memuat 22 bounding box: 14 Standar dan 8 TidakStandar (14S · 8TS). "
            "Dalam kondisi lalu lintas padat malam hari, koreksi HITL menyempurnakan batas kotak pada kendaraan jarak menengah "
            "serta memisahkan lampu standar yang berdekatan dari pendaran silau."
        ),
    )


def build_slide_16_pemda2(prs: Presentation, content_layout) -> None:
    _build_camera_2x2_slide(
        prs,
        content_layout,
        slide_num=20,
        kicker="PROGRESI VISUAL BBOX (3/3) — VALIDASI: PEMDA 2",
        action_title="Partisi Validasi Pemda 2 menjaga konsistensi batas kelas Standar vs TidakStandar tanpa kebocoran ke Train",
        fig_path=FIG_BBOX_CAM_PEMDA2,
        split_badge=("SPLIT: VALIDASI", SPLIT_VAL),
        notes=(
            "Slide 20 menampilkan progresi empat tahap bounding box pada kamera Validasi Simpang Pemda 2 "
            "(atcs_bogor-kab-pemda2_20261002_193906_frame_006984, resolusi full frame 640x480). "
            "Anotasi final memuat 21 bounding box: 13 Standar dan 8 TidakStandar (13S · 8TS). "
            "Karena kamera Pemda 2 diisolasi khusus untuk split Validasi, konsistensi label hasil HITL pada kamera ini "
            "menjadi acuan kalibrasi threshold dan pemilihan checkpoint model terbaik."
        ),
    )


def build_slide_14b(prs: Presentation, compact_layout) -> None:
    slide = prs.slides.add_slide(compact_layout)
    add_compact_header(
        slide,
        "PROGRESI VISUAL BBOX — ISOLASI SPLIT TEST",
        "Split Test (Bappenda 2 & PDAM 2) dianotasi pada Wave 0 (100% manual murni tanpa proposal model)",
    )
    pill = add_rect(slide, 11.46, 0.09, 1.55, 0.22, fill_color=SPLIT_TEST, line_color=None)
    pill.adjustments[0] = 0.45
    tf_p = pill.text_frame
    tf_p.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf_p.margin_left = Inches(0.04)
    tf_p.margin_right = Inches(0.04)
    add_para(
        tf_p,
        "SPLIT: TEST",
        first=True,
        font_name=FONT_TITLE,
        size_pt=8.0,
        bold=True,
        color=PURE_PAPER,
        align=PP_ALIGN.CENTER,
        space_after=0,
    )

    # Full-width enlarged fig_bbox_5cam_test.png (x=0.32, y=0.86, w=12.69, h=5.54 in)
    add_rect(slide, 0.32, 0.86, 12.69, 5.54, fill_color=PURE_PAPER, line_color=HAIRLINE)
    add_picture_fit(
        slide,
        FIG_BBOX_5CAM_TEST,
        0.32,
        0.86,
        12.69,
        5.54,
    )

    # Single clean 1-line summary bar below (x=0.32, y=6.48, w=12.69, h=0.38 in)
    bar = add_rect(slide, 0.32, 6.48, 12.69, 0.38, fill_color=SOFT_TEST, line_color=SPLIT_TEST, line_pt=1.0)
    tf_bar = bar.text_frame
    tf_bar.word_wrap = False
    tf_bar.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf_bar.margin_left = Inches(0.12)
    tf_bar.margin_right = Inches(0.12)
    tf_bar.margin_top = Inches(0.02)
    tf_bar.margin_bottom = Inches(0.02)
    p_bar = add_para(tf_bar, "", first=True, size_pt=9.6, align=PP_ALIGN.CENTER, space_after=0)
    add_run(p_bar, "254 frame Test ", size_pt=9.6, bold=True, color=SPLIT_TEST)
    add_run(
        p_bar,
        "(160 Bappenda 2 + 94 PDAM 2) · 2.153 bbox (744 Standar + 1.409 TidakStandar) · Wave 0 (100% kurasi manual murni tanpa proposal model).",
        size_pt=9.6,
        bold=True,
        color=INK_BLACK,
    )

    add_footer(slide, 21)
    set_notes(
        slide,
        "Slide 21 menyoroti protokol isolasi khusus untuk split Test pada kamera Bappenda 2 dan PDAM 2. "
        "Berbeda dari Train dan Validasi, data Test hanya diproses pada Wave 0 (alur Raw Full Frame langsung ke kurasi manual murni "
        "tanpa proposal Grounding DINO maupun siklus Wave 1/Wave 2). Seluruh 254 frame Test (160 di Bappenda 2 dan 94 di PDAM 2) "
        "dianotasi 100% secara manual oleh manusia dengan total 2.153 bounding box (744 Standar dan 1.409 TidakStandar). "
        "Pendekatan ini menjamin nol bias Foundation Model sehingga evaluasi pada sudut pandang kamera baru tetap objektif.",
    )


def build_slide_16(prs: Presentation, blank_layout) -> None:
    slide = prs.slides.add_slide(blank_layout)
    add_header(
        slide,
        "STRATEGI PEMBAGIAN DATA & AUDIT INTEGRITAS",
        "Pemisahan dataset berdasarkan identitas kamera mencegah kebocoran frame dan menjaga kemurnian evaluasi uji",
    )

    # Left: Target vs Actual stacked bars + 3-Split breakdown + Automated audit
    add_rect(slide, 0.60, 1.20, 6.18, 1.72)
    _, tf_b = add_textbox(slide, 0.80, 1.32, 5.78, 0.28)
    add_para(
        tf_b,
        "PERBANDINGAN PROPORSI TARGET VS AKTUAL (1.790 FRAME)",
        first=True,
        font_name=FONT_TITLE,
        size_pt=10,
        bold=True,
        color=PRUSSIAN_INK,
        space_after=0,
    )

    bar_x = 1.68
    bar_w = 4.90
    bar_h = 0.28
    # Row 1: Target
    _, tf_r1 = add_textbox(slide, 0.80, 1.70, 0.85, 0.28, anchor=MSO_ANCHOR.MIDDLE)
    add_para(tf_r1, "Target", first=True, size_pt=10, bold=True, color=SLATE_GRAY, space_after=0)
    t_segs = [
        ("65%", 0.65, SPLIT_TRAIN, PURE_PAPER, PURE_PAPER),
        ("20%", 0.20, SPLIT_VAL, PURE_PAPER, PURE_PAPER),
        ("15%", 0.15, SPLIT_TEST, PURE_PAPER, PURE_PAPER),
    ]
    cur_x = bar_x
    for lbl, frac, bg_col, brd_col, txt_col in t_segs:
        seg_w = bar_w * frac
        sh = add_rect(slide, cur_x, 1.70, seg_w, bar_h, fill_color=bg_col, line_color=brd_col, line_pt=1.0)
        tf_seg = sh.text_frame
        tf_seg.margin_left = Inches(0.02)
        tf_seg.margin_right = Inches(0.02)
        tf_seg.margin_top = Inches(0.02)
        tf_seg.margin_bottom = Inches(0.02)
        tf_seg.vertical_anchor = MSO_ANCHOR.MIDDLE
        add_para(tf_seg, lbl, first=True, size_pt=9.5, bold=True, color=txt_col, align=PP_ALIGN.CENTER, space_after=0)
        cur_x += seg_w

    # Row 2: Aktual
    _, tf_r2 = add_textbox(slide, 0.80, 2.10, 0.85, 0.28, anchor=MSO_ANCHOR.MIDDLE)
    add_para(tf_r2, "Aktual", first=True, size_pt=10, bold=True, color=INK_BLACK, space_after=0)
    a_segs = [
        ("66,5%", 0.665, SPLIT_TRAIN, PURE_PAPER, PURE_PAPER),
        ("19,3%", 0.193, SPLIT_VAL, PURE_PAPER, PURE_PAPER),
        ("14,2%", 0.142, SPLIT_TEST, PURE_PAPER, PURE_PAPER),
    ]
    cur_x = bar_x
    for lbl, frac, bg_col, brd_col, txt_col in a_segs:
        seg_w = bar_w * frac
        sh = add_rect(slide, cur_x, 2.10, seg_w, bar_h, fill_color=bg_col, line_color=brd_col, line_pt=1.0)
        tf_seg = sh.text_frame
        tf_seg.margin_left = Inches(0.02)
        tf_seg.margin_right = Inches(0.02)
        tf_seg.margin_top = Inches(0.02)
        tf_seg.margin_bottom = Inches(0.02)
        tf_seg.vertical_anchor = MSO_ANCHOR.MIDDLE
        add_para(tf_seg, lbl, first=True, size_pt=9, bold=True, color=txt_col, align=PP_ALIGN.CENTER, space_after=0)
        cur_x += seg_w

    _, tf_leg = add_textbox(slide, 0.80, 2.50, 5.78, 0.24)
    p_leg = add_para(tf_leg, "", first=True, size_pt=9, space_after=0)
    add_run(p_leg, "■ Train ", size_pt=9, bold=True, color=SPLIT_TRAIN)
    add_run(p_leg, "(1.191)   ", size_pt=9, color=SLATE_GRAY)
    add_run(p_leg, "■ Validasi ", size_pt=9, bold=True, color=SPLIT_VAL)
    add_run(p_leg, "(345)   ", size_pt=9, color=SLATE_GRAY)
    add_run(p_leg, "■ Test ", size_pt=9, bold=True, color=SPLIT_TEST)
    add_run(p_leg, "(254)", size_pt=9, color=SLATE_GRAY)

    # Left Bottom: Format Label .txt YOLO (Koordinat Ternormalisasi)
    add_rect(slide, 0.60, 3.08, 6.18, 3.82)
    _, tf_ah = add_textbox(slide, 0.80, 3.22, 5.78, 0.28)
    add_para(
        tf_ah,
        "FORMAT LABEL .TXT YOLO (KOORDINAT TERNORMALISASI)",
        first=True,
        font_name=FONT_TITLE,
        size_pt=10,
        bold=True,
        color=INK_BLACK,
        space_after=0,
    )
    add_hline(slide, 0.80, 3.56, 5.78, color=HAIRLINE, thickness_pt=0.75)

    _, tf_syn = add_textbox(slide, 0.80, 3.66, 5.78, 0.72)
    add_para(
        tf_syn,
        "<class_id> <x_center> <y_center> <width> <height>",
        first=True,
        font_name=FONT_MONO,
        size_pt=10.6,
        bold=True,
        color=INK_BLACK,
        space_after=4,
    )
    p_cls = add_para(tf_syn, "", size_pt=9.8, space_after=0, line_spacing=1.18)
    add_run(p_cls, "Rentang ", size_pt=9.8, color=SLATE_GRAY)
    add_run(p_cls, "[0, 1]^4", size_pt=9.8, font_name=FONT_MONO, bold=True, color=INK_BLACK)
    add_run(p_cls, " · Kelas biner: ", size_pt=9.8, color=SLATE_GRAY)
    add_run(p_cls, "0 = Standar", size_pt=9.8, bold=True, color=EMERALD_STANDAR)
    add_run(p_cls, " , ", size_pt=9.8, color=SLATE_GRAY)
    add_run(p_cls, "1 = TidakStandar", size_pt=9.8, bold=True, color=CRIMSON_TIDAK)

    # Real frame .txt example code block
    add_rect(slide, 0.80, 4.44, 5.78, 2.26, fill_color=SOFT_SLATE, line_color=HAIRLINE, line_pt=0.75)
    _, tf_fn_lbl = add_textbox(slide, 0.96, 4.54, 5.46, 0.28)
    add_para(
        tf_fn_lbl,
        "atcs_bogor-kab-bappenda1_20261002_185759_frame_000078.txt",
        first=True,
        font_name=FONT_MONO,
        size_pt=8.3,
        bold=True,
        color=SLATE_GRAY,
        space_after=0,
    )
    add_hline(slide, 0.96, 4.86, 5.46, color=HAIRLINE, thickness_pt=0.5)

    _, tf_code = add_textbox(slide, 0.96, 4.96, 5.46, 1.18)
    yolo_lines = [
        ("1", CRIMSON_TIDAK, " 0.420417 0.214693 0.051575 0.085205"),
        ("0", EMERALD_STANDAR, " 0.364383 0.411852 0.051423 0.076068"),
        ("0", EMERALD_STANDAR, " 0.800797 0.612614 0.057040 0.078591"),
    ]
    for l_idx, (cid, cid_col, coords) in enumerate(yolo_lines):
        p_yl = add_para(tf_code, "", first=(l_idx == 0), size_pt=10.8, space_after=5, line_spacing=1.15)
        add_run(p_yl, cid, font_name=FONT_MONO, size_pt=10.8, bold=True, color=cid_col)
        add_run(p_yl, coords, font_name=FONT_MONO, size_pt=10.8, color=INK_BLACK)

    _, tf_yn = add_textbox(slide, 0.96, 6.24, 5.46, 0.34)
    add_para(
        tf_yn,
        "Cuplikan 3 dari 14 bbox pada frame Bappenda 1 (pasangan 1:1 .jpg & .txt teraudit).",
        first=True,
        size_pt=9.0,
        color=MUTED_GRAY,
        space_after=0,
    )

    # Right: Large crisp native PowerPoint cards (3 split cards cleanly filling y=1.20..6.90)
    split_cards = [
        (
            "TRAIN: Bappenda 1 + 3",
            "1.191 Frame · 66,5%",
            SPLIT_TRAIN,
            PURE_PAPER,
            "195 Wave 0 (136 Bappenda 1 + 59 Bappenda 3) + 277 Wave 1 (DINO R1 + HITL R1) + 719 Wave 2 (DINO R2 + HITL R2). Melatih fitur visual utama lampu & latar.",
        ),
        (
            "VALIDASI: Pemda 2",
            "345 Frame · 19,3%",
            SPLIT_VAL,
            SOFT_HEADER_BG,
            "79 Wave 0 + 266 Wave 2 (DINO R2 + HITL R2). Terisolasi penuh dari kamera Train untuk kalibrasi threshold & pemilihan model terbaik.",
        ),
        (
            "TEST: Bappenda 2 + PDAM 2",
            "254 Frame · 14,2%",
            SPLIT_TEST,
            PURE_PAPER,
            "160 Bappenda 2 + 94 PDAM 2 — 100% Wave 0 (Kurasi Manual Awal Murni, Tanpa Proposal Model, 0% pelatihan). Menguji generalisasi sudut kamera baru.",
        ),
    ]
    card_x = 6.96
    card_w = 5.77
    card_h = 1.76
    card_gap = 0.21
    for idx, (c_title, c_badge, c_col, c_bg, c_desc) in enumerate(split_cards):
        cy = 1.20 + idx * (card_h + card_gap)
        add_rect(slide, card_x, cy, card_w, card_h, fill_color=c_bg, line_color=HAIRLINE)
        add_rect(slide, card_x, cy, 0.055, card_h, fill_color=c_col, line_color=None)

        _, tf_ct = add_textbox(slide, card_x + 0.24, cy + 0.22, 3.30, 0.34)
        add_para(tf_ct, c_title, first=True, font_name=FONT_TITLE, size_pt=12.5, bold=True, color=c_col, space_after=0)

        _, tf_cb = add_textbox(slide, card_x + 3.52, cy + 0.22, 2.04, 0.34)
        add_para(tf_cb, c_badge, first=True, font_name=FONT_MONO, size_pt=11.0, bold=True, color=c_col, align=PP_ALIGN.RIGHT, space_after=0)

        add_hline(slide, card_x + 0.24, cy + 0.64, card_w - 0.44, color=HAIRLINE, thickness_pt=0.75)

        _, tf_cd = add_textbox(slide, card_x + 0.24, cy + 0.78, card_w - 0.44, 0.84)
        add_para(tf_cd, c_desc, first=True, size_pt=11.4, color=SLATE_GRAY, align=PP_ALIGN.JUSTIFY, line_spacing=1.22, space_after=0)

    add_footer(slide, 22)
    set_notes(
        slide,
        "Pembagian data dilakukan berbasis identitas kamera, menghasilkan distribusi aktual 66,5% Train (1.191 frame dari Bappenda 1 dan 3), "
        "19,3% Validasi (345 frame dari Pemda 2), dan 14,2% Test (254 frame dari Bappenda 2 dan PDAM 2), sangat dekat dengan target 65/20/15. "
        "Khusus split Test 100% berasal dari Wave 0 (kurasi manual awal murni tanpa proposal model). Di sebelah kiri bawah ditampilkan format standar label .txt YOLO "
        "dengan koordinat ternormalisasi [0, 1]^4 serta cuplikan nyata dari frame_000078 Bappenda 1.",
    )


def build_slide_17(prs: Presentation, blank_layout) -> None:
    slide = prs.slides.add_slide(blank_layout)
    add_header(
        slide,
        "KOMPOSISI KELAS & TEMUAN CLASS PRIOR SHIFT",
        "Pergeseran dominasi kelas terjadi antara split latih (64% Standar) dan split uji (65,4% TidakStandar)",
    )

    # Left: Enlarged Fig 04
    add_rect(slide, 0.60, 1.20, 6.75, 5.70)
    _, tf_lh = add_textbox(slide, 0.78, 1.32, 6.39, 0.28)
    add_para(
        tf_lh,
        "DISTRIBUSI 16.894 BOUNDING BOX PER SPLIT & KELAS",
        first=True,
        font_name=FONT_TITLE,
        size_pt=10,
        bold=True,
        color=PRUSSIAN_INK,
        space_after=0,
    )
    add_picture_fit(
        slide,
        FIG_DIST_CLEAN,
        0.70,
        1.64,
        6.55,
        4.74,
    )
    _, tf_lc = add_textbox(slide, 0.78, 6.46, 6.39, 0.30)
    add_para(
        tf_lc,
        "Distribusi final kotak anotasi teraudit (10.306 Standar vs 6.588 TidakStandar).",
        first=True,
        size_pt=9.5,
        color=MUTED_CAPTION,
        space_after=0,
    )

    # Right: Single Clean Bento Card (Table 4.3 + Class Shift Summary)
    add_rect(slide, 7.53, 1.20, 5.20, 5.70)
    _, tf_th = add_textbox(slide, 7.73, 1.38, 4.80, 0.30)
    add_para(
        tf_th,
        "REKAPITULASI BOUNDING BOX (TABEL 4.3 LAPORAN)",
        first=True,
        font_name=FONT_TITLE,
        size_pt=10.5,
        bold=True,
        color=PRUSSIAN_INK,
        space_after=0,
    )
    add_hline(slide, 7.73, 1.72, 4.80, color=HAIRLINE, thickness_pt=0.75)

    tbl_shape = slide.shapes.add_table(
        5, 4, Inches(7.70), Inches(1.92), Inches(4.86), Inches(3.80)
    )
    tbl = tbl_shape.table
    for i, w in enumerate([1.02, 0.96, 1.44, 1.44]):
        tbl.columns[i].width = Inches(w)

    for c_idx, h in enumerate(["Split", "Total Box", "Standar (0)", "TidakStandar (1)"]):
        cell = tbl.cell(0, c_idx)
        style_table_cell(
            cell,
            h,
            fill_rgb=INK_BLACK,
            text_rgb=PURE_PAPER,
            font_name=FONT_TITLE,
            size_pt=10.0,
            bold=True,
            align=PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.RIGHT,
        )
        set_cell_borders(cell, "111827")

    bbox_rows = [
        ("Train", "9.468", "6.056 (64,0%)", "3.412 (36,0%)", SPLIT_TRAIN, SOFT_TRAIN),
        ("Validasi", "5.273", "3.506 (66,5%)", "1.767 (33,5%)", SPLIT_VAL, SOFT_VAL),
        ("Test", "2.153", "744 (34,6%)", "1.409 (65,4%)", SPLIT_TEST, SOFT_TEST),
        ("Total", "16.894", "10.306 (61,0%)", "6.588 (39,0%)", INK_BLACK, RGBColor(0xEB, 0xEE, 0xF2)),
    ]
    for r_idx, (sp_lbl, tot_lbl, std_lbl, tdk_lbl, sp_col, sp_bg) in enumerate(bbox_rows, start=1):
        is_total = r_idx == 4
        is_test = r_idx == 3
        bg = RGBColor(0xEB, 0xEE, 0xF2) if is_total else (ROW_ALT if r_idx % 2 == 0 else PURE_PAPER)
        for c_idx, val in enumerate([sp_lbl, tot_lbl, std_lbl, tdk_lbl]):
            cell = tbl.cell(r_idx, c_idx)
            cell_bg = sp_bg if (c_idx == 0 and not is_total) else bg
            txt_col = INK_BLACK
            if not is_total and c_idx == 0:
                txt_col = sp_col
            elif not is_total and c_idx == 2:
                txt_col = EMERALD_STANDAR
            elif not is_total and c_idx == 3:
                txt_col = CRIMSON_TIDAK
            style_table_cell(
                cell,
                val,
                fill_rgb=cell_bg,
                text_rgb=txt_col,
                font_name=FONT_MONO if c_idx > 0 else FONT_BODY,
                size_pt=10.0,
                bold=(is_total or is_test or c_idx == 0),
                align=PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.RIGHT,
            )
            set_cell_borders(cell, "CBD5E1")

    add_hline(slide, 7.73, 5.96, 4.80, color=HAIRLINE, thickness_pt=0.75)
    _, tf_rcap = add_textbox(slide, 7.73, 6.08, 4.80, 0.66)
    p_rc = add_para(tf_rcap, "", first=True, size_pt=10.2, align=PP_ALIGN.LEFT, line_spacing=1.20, space_after=0)
    add_run(p_rc, "Temuan Pergeseran Prior: ", size_pt=10.2, bold=True, color=INK_BLACK)
    add_run(
        p_rc,
        "Train & Validasi didominasi Standar (64,0%–66,5%), sedangkan split Test berbalik menjadi 65,4% TidakStandar akibat perbedaan sudut pandang kamera uji.",
        size_pt=10.2,
        color=SLATE_GRAY,
    )

    add_footer(slide, 23)
    set_notes(
        slide,
        "Total bounding box final mencapai 16.894 kotak: 10.306 kelas Standar dan 6.588 kelas TidakStandar. "
        "Temuan analitis penting adalah class prior shift: pada Train dan Validasi, kelas Standar mendominasi di "
        "kisaran 64 hingga 66,5%, namun pada split Test justru berbalik menjadi 65,4% TidakStandar karena perbedaan "
        "sudut pandang kamera.",
    )


def _add_quant_slide(
    prs: Presentation,
    blank_layout,
    *,
    slide_num: int,
    kicker: str,
    action_title: str,
    fig_path: Path,
    takeaway_label: str,
    takeaway_text: str,
    accent_color: RGBColor,
    notes_text: str,
) -> None:
    slide = prs.slides.add_slide(blank_layout)
    add_header(slide, kicker, action_title)

    # Spacious chart frame matching clean Bento layout
    add_rect(slide, 0.60, 1.16, 12.13, 5.26, fill_color=PURE_PAPER, line_color=HAIRLINE)
    add_picture_fit(slide, fig_path, 0.66, 1.20, 12.01, 5.18)

    # Slim bottom takeaway strip
    add_rect(slide, 0.60, 6.49, 12.13, 0.43, fill_color=SOFT_SLATE, line_color=HAIRLINE, line_pt=0.9)
    add_rect(slide, 0.60, 6.49, 0.055, 0.43, fill_color=accent_color, line_color=None)
    _, tf_tk = add_textbox(slide, 0.78, 6.51, 11.82, 0.39, anchor=MSO_ANCHOR.MIDDLE)
    p_tk = add_para(tf_tk, "", first=True, size_pt=9.4, color=INK_BLACK, align=PP_ALIGN.LEFT, space_after=0)
    add_run(p_tk, f"{takeaway_label}: ", font_name=FONT_TITLE, size_pt=9.3, bold=True, color=accent_color)
    add_run(p_tk, takeaway_text, size_pt=9.4, color=INK_BLACK)

    add_footer(slide, slide_num)
    set_notes(slide, notes_text)


def build_slide_24_quant_models(prs: Presentation, blank_layout) -> None:
    _add_quant_slide(
        prs,
        blank_layout,
        slide_num=24,
        kicker="KUANTIFIKASI & PERBANDINGAN MODEL (1/5) — DISTILASI & BYTETRACK",
        action_title="Distilasi ke Student YOLO11n mempercepat inferensi ~19,2× (69,75 vs 3,63 FPS) untuk ByteTrack 5 CCTV",
        fig_path=FIG_QUANT_MODELS_FPS,
        takeaway_label="RINGKASAN MODEL & TRACKING",
        takeaway_text=(
            "Teacher v3 = 3,63 FPS (277,23 ms/f) · Student Baseline = 61,43 FPS · "
            "Student Distilled = 69,75 FPS (15,30 ms/f; ~19,2×) -> 5.109 track valid (3.784 Standar, 1.325 TidakStandar) di 33.895 frame."
        ),
        accent_color=SPLIT_TRAIN,
        notes_text=(
            "Slide 24 menjembatani tahap penyusunan dataset teraudit menuju analisis kuantitatif 5 titik CCTV. "
            "Pada pemrosesan 33.895 frame video kontinu (stride 2, total durasi 2.713,65 detik atau 45,23 menit), "
            "Teacher v3 (Grounding DINO-tiny) hanya mencapai 3,63 FPS (277,23 ms/frame) dengan 4.529 track dan 506 event line-crossing. "
            "Student Baseline (YOLO11n) melesat ke 61,43 FPS (17,17 ms/frame; 6.860 track; 483 line-crossing; temporal F1 = 0,7523). "
            "Melalui knowledge distillation, Student Distilled (YOLO11n) mencapai 69,75 FPS (15,30 ms/frame), atau ~19,2x lebih cepat dari Teacher, "
            "dengan temporal precision lebih bersih (0,8374; temporal F1 = 0,7516). Menggunakan Student Distilled dengan filter ByteTrack 2-kelas "
            "(min_track_hits >= 3), tercatat 5.109 track valid dari 6.310 track mentah: 3.784 Standar dan 1.325 TidakStandar."
        ),
    )


def build_slide_25_quant_chisquare(prs: Presentation, blank_layout) -> None:
    _add_quant_slide(
        prs,
        blank_layout,
        slide_num=25,
        kicker="KUANTIFIKASI & UJI STATISTIKA (2/5) — PROPORSI & CHI-SQUARE ANTAR-KAMERA",
        action_title="Proporsi TidakStandar 25,93% berbeda signifikan antar-5 kamera (χ² = 44,73, p = 4,53×10⁻⁹)",
        fig_path=FIG_QUANT_CHISQUARE,
        takeaway_label="UJI CHI-SQUARE INDEPENDENSI",
        takeaway_text=(
            "Agregat 5.109 track = 25,93% TidakStandar (95% Wilson CI [24,75%, 27,15%]) · "
            "χ² = 44,73 (df = 4, p = 4,53×10⁻⁹, Cramér's V = 0,0936); rentang 19,73% (PDAM 2) hingga 31,09% (Bappenda 1)."
        ),
        accent_color=CRIMSON_TIDAK,
        notes_text=(
            "Slide 25 memaparkan estimasi proporsi kelas TidakStandar dan uji Chi-Square independensi lintas lima kamera. "
            "Dari 5.109 track valid, 1.325 track (25,93%) diklasifikasikan TidakStandar dengan interval kepercayaan Wilson 95% [24,75%, 27,15%]. "
            "Per kamera: Bappenda 1 tertinggi secara proporsi sebesar 31,09% (203/653; CI [27,66%, 34,74%]), Pemda 2 sebesar 29,26% (402/1.374; CI [26,91%, 31,72%]), "
            "Bappenda 2 sebesar 27,59% (301/1.091; CI [25,02%, 30,32%]), Bappenda 3 sebesar 22,12% (242/1.094; CI [19,76%, 24,68%]), dan PDAM 2 sebesar 19,73% (177/897; CI [17,26%, 22,46%]). "
            "Uji Chi-Square menghasilkan chi2 = 44,73 (44,7276) pada df = 4 dengan p = 4,53e-9 (min expected freq = 169,35), membuktikan proporsi TidakStandar berbeda sangat signifikan antar-titik meski ukuran efeknya tergolong kecil-moderat (Cramer's V = 0,0936)."
        ),
    )


def build_slide_26_quant_exposure(prs: Presentation, blank_layout) -> None:
    _add_quant_slide(
        prs,
        blank_layout,
        slide_num=26,
        kicker="KUANTIFIKASI & UJI STATISTIKA (3/5) — KEPADATAN PAPARAN (MANN-WHITNEY U)",
        action_title="Kendaraan TidakStandar melintas pada kepadatan paparan lebih tinggi (median 13,50 vs 12,52; p = 0,0060)",
        fig_path=FIG_QUANT_EXPOSURE_MWU,
        takeaway_label="UJI MANN-WHITNEY EXPOSURE DENSITY",
        takeaway_text=(
            "Overall: U = 2.633.848,5, p = 0,0060, r_rb = +0,0506 (median 13,50 vs 12,52) · "
            "Signifikan di PDAM 2 (p = 2,40×10⁻⁶; r_rb = +0,2286) & Bappenda 3 (p = 0,0105; r_rb = +0,1077)."
        ),
        accent_color=AMBER_SEMANTIC,
        notes_text=(
            "Slide 26 menguji hipotesis kepadatan paparan (exposure density, yaitu rata-rata jumlah kendaraan terdeteksi serempak selama sebuah lintasan). "
            "Karena distribusi miring (non-normal), digunakan uji non-parametrik Mann-Whitney U satu-arah/dua-arah berpasangan kelas. "
            "Secara agregat (n = 1.325 TidakStandar vs 3.784 Standar), kendaraan TidakStandar memiliki median kepadatan paparan 13,50 (IQR 11,41; mean 13,36) "
            "dibandingkan Standar sebesar 12,52 (IQR 9,97; mean 12,75), dengan U = 2.633.848,5, p = 0,0060, dan rank-biserial correlation r_rb = +0,0506. "
            "Di tingkat kamera, perbedaan paling menonjol terjadi pada PDAM 2 (p = 2,40e-6; median 12,30 vs 9,82; r_rb = +0,2286) dan Bappenda 3 (p = 0,0105; median 19,00 vs 16,04; r_rb = +0,1077), "
            "sedangkan untuk paparan puncak (exposure max) agregat tidak berbeda signifikan (p = 0,9580, median sama 15,0)."
        ),
    )


def build_slide_27_quant_speed_rate(prs: Presentation, blank_layout) -> None:
    _add_quant_slide(
        prs,
        blank_layout,
        slide_num=27,
        kicker="KUANTIFIKASI & UJI STATISTIKA (4/5) — KECEPATAN RELATIF & LAJU KEDATANGAN",
        action_title="Kecepatan ROI berbeda signifikan (0,1807 vs 0,1653 ROI-H/s; p = 0,0080); laju puncak di Pemda 2 (76,91 TS/mnt)",
        fig_path=FIG_QUANT_SPEED_RATE,
        takeaway_label="KECEPATAN GERAK & ARRIVAL RATE",
        takeaway_text=(
            "3.047 track bergerak: U = 745.206,0, p = 0,0080 (lebih cepat di Pemda 2 p=0,0116 & PDAM 2 p=0,0243; lebih lambat di antrean Bappenda 3 p=0,0044) · "
            "Laju tertinggi: Pemda 2 = 76,91 TS/mnt."
        ),
        accent_color=SPLIT_VAL,
        notes_text=(
            "Slide 27 membandingkan kecepatan relatif terfilter gerak (satuan ROI-H/s, pada 3.047 track bergerak: 559 TidakStandar dan 2.488 Standar dengan perpindahan >= 0,12*H_roi dan durasi >= 0,24 dtk) "
            "serta laju kedatangan per menit antar-kamera. Secara keseluruhan, kelas TidakStandar bergerak lebih cepat dengan median 0,1807 ROI-H/s dibanding Standar 0,1653 ROI-H/s "
            "(Mann-Whitney U = 745.206,0, p = 0,0080, r_rb = +0,0716). Pola lokal bergantung kondisi lalu lintas: TidakStandar signifikan lebih cepat di Pemda 2 (p = 0,0116; 0,1414 vs 0,1235) "
            "dan PDAM 2 (p = 0,0243; 0,1965 vs 0,1710), namun justru lebih lambat di koridor antrean padat Bappenda 3 (p = 0,0044; 0,1012 vs 0,1390; r_rb = -0,1892). "
            "Sementara itu, laju kedatangan kendaraan TidakStandar tertinggi berada di Pemda 2 sebesar 76,91 TS/menit (total arus 262,88 track/menit), jauh di atas Bappenda 2 (30,10 TS/mnt), Bappenda 3 (24,20 TS/mnt), Bappenda 1 (20,30 TS/mnt), dan PDAM 2 (17,70 TS/mnt)."
        ),
    )


def build_slide_28_quant_priority(prs: Presentation, blank_layout) -> None:
    _add_quant_slide(
        prs,
        blank_layout,
        slide_num=28,
        kicker="KUANTIFIKASI & KEPUTUSAN SURVEI (5/5) — MATRIKS PRIORITAS PEMKOT / DISKOMINFO",
        action_title="Simpang Pemda 2 menempati peringkat #1 prioritas survei (skor 0,9422) sebagai early-warning screening",
        fig_path=FIG_QUANT_SURVEY_PRIORITY,
        takeaway_label="PERINGKAT SKRINING SURVEI",
        takeaway_text=(
            "1. Pemda 2 (0,9422) · 2. Bappenda 3 (0,4400) · 3. Bappenda 2 (0,3978) · 4. Bappenda 1 (0,3480) · 5. PDAM 2 (0,1922) — "
            "digunakan sebagai early-warning screening penjadwalan survei lapangan, bukan klaim kausalitas kecelakaan langsung."
        ),
        accent_color=EMERALD_STANDAR,
        notes_text=(
            "Slide 28 mengintegrasikan tiga indikator ternormalisasi—proporsi TidakStandar (norm_share), laju kedatangan per menit (norm_rate), "
            "dan kepadatan paparan (norm_exposure)—menjadi skor prioritas komposit untuk mendukung penjadwalan survei lapangan Pemkot dan Diskominfo Kab. Bogor. "
            "Hasilnya menempatkan: 1. Pemda 2 pada skor tertinggi 0,9422 (mean rank 1,67; share 29,26%, rate tertinggi 76,91 TS/mnt, exposure mean 17,07); "
            "2. Bappenda 3 = 0,4400 (mean rank 2,67; exposure tertinggi 17,20); 3. Bappenda 2 = 0,3978 (mean rank 3,00; rate 30,10 TS/mnt); "
            "4. Bappenda 1 = 0,3480 (mean rank 3,33; share tertinggi 31,09% namun exposure rendah 6,95); dan 5. PDAM 2 = 0,1922 (mean rank 4,33). "
            "Secara metodologis, peringkat ini diposisikan secara jujur sebagai early-warning screening untuk alokasi tim survei lapangan, bukan bukti kausalitas langsung atas kecelakaan lalu lintas."
        ),
    )


def build_slide_18(prs: Presentation, closing_layout) -> None:
    slide = prs.slides.add_slide(closing_layout)
    strip_empty_placeholders(slide)
    # Full-bleed Frosted Glass Bento background on Diskominfo facade
    slide.shapes.add_picture(
        str(FIG_CLOSING_BG), Inches(0), Inches(0), SLIDE_WIDTH, SLIDE_HEIGHT
    )

    # Top Wide Frosted Glass Bento (x=0.75..12.58, y=0.65..5.25): Keterbatasan Metodologis (4 items)
    _, tf_k = add_textbox(slide, 1.12, 0.84, 11.09, 0.24)
    add_para(
        tf_k,
        "PENUTUP — KETERBATASAN METODOLOGIS & CAKUPAN",
        first=True,
        font_name=FONT_TITLE,
        size_pt=9.6,
        bold=True,
        color=MUTED_GRAY,
        space_after=0,
    )
    _, tf_t = add_textbox(slide, 1.12, 1.09, 11.09, 0.42)
    add_para(
        tf_t,
        "Empat keterbatasan teknis dan cakupan kuantitatif yang diakui untuk pengembangan lanjutan",
        first=True,
        font_name=FONT_TITLE,
        size_pt=16.5,
        bold=True,
        color=INK_BLACK,
        line_spacing=1.12,
        space_after=0,
    )
    add_hline(slide, 1.12, 1.58, 11.09, color=HAIRLINE, thickness_pt=0.75)

    limits = [
        (
            "1. Standar Konversi Fotometri ke Piksel RGB",
            "Belum tersedianya standar konversi satuan intensitas cahaya fisik (lumen/lux) ke nilai piksel RGB pada video CCTV, sehingga klasifikasi mengandalkan batas persepsi visual operasional.",
        ),
        (
            "2. Kalibrasi Jangkauan Optimal Polygon ROI",
            "Batas Polygon ROI belum dikalibrasi secara matang untuk jarak pandang optimal guna menangkap dan membedakan karakteristik lampu standar vs tidak standar secara konsisten.",
        ),
        (
            "3. Heterogenitas Kualitas Kamera & Rekayasa Lanjutan",
            "Perbedaan resolusi (360p–576p), sudut sorot, dan karakteristik sensor antarkamera menuntut rekayasa perangkat lunak lanjutan untuk kalibrasi serta normalisasi lintas kamera.",
        ),
        (
            "4. Cakupan 1 Malam (2 Okt 2026) & Proksi Kecepatan Piksel ROI",
            "Analisis statistika bersumber dari satu malam (45,23 menit) sebagai skrining awal lintas titik—bukan tren pertumbuhan multi-bulan—dan kecepatan diukur dalam ROI-H/s terfilter gerak tanpa homografi meter/detik.",
        ),
    ]
    _, tf_lb = add_textbox(slide, 1.12, 1.70, 11.09, 3.44)
    for i, (h, d) in enumerate(limits):
        add_para(
            tf_lb,
            h,
            first=(i == 0),
            font_name=FONT_TITLE,
            size_pt=11.3,
            bold=True,
            color=INK_BLACK,
            space_after=1,
        )
        add_para(
            tf_lb,
            d,
            size_pt=9.9,
            color=SLATE_GRAY,
            align=PP_ALIGN.LEFT,
            line_spacing=1.16,
            space_after=8 if i < len(limits) - 1 else 0,
        )

    # Bottom Frosted Glass Band (x=3.50..9.83, y=5.55..6.80): Terima Kasih. + summary
    _, tf_qa = add_textbox(slide, 3.55, 5.62, 6.23, 1.11, anchor=MSO_ANCHOR.MIDDLE)
    add_para(
        tf_qa,
        "Terima Kasih.",
        first=True,
        font_name=FONT_TITLE,
        size_pt=24.0,
        bold=True,
        color=INK_BLACK,
        align=PP_ALIGN.CENTER,
        space_after=4,
    )
    add_para(
        tf_qa,
        "1.790 Frame Teraudit · 16.894 BBox · 5.109 Track 5 CCTV · 0% Kebocoran Split",
        font_name=FONT_BODY,
        size_pt=9.6,
        bold=True,
        color=SLATE_GRAY,
        align=PP_ALIGN.CENTER,
        space_after=0,
    )

    # Clean Bento Footer Bar below Bottom band (y=7.08..7.36)
    add_rect(slide, 0.55, 7.08, 12.23, 0.28, fill_color=BENTO_BG, line_color=HAIRLINE, line_pt=0.75)
    _, tf_fl = add_textbox(slide, 0.72, 7.09, 9.50, 0.26, anchor=MSO_ANCHOR.MIDDLE)
    add_para(
        tf_fl,
        "Seminar Hasil Kerja Praktek — Diskominfo Kab. Bogor | Dataset Lampu Kendaraan Malam Hari",
        first=True,
        size_pt=8.5,
        color=SLATE_GRAY,
        space_after=0,
    )
    _, tf_fr = add_textbox(slide, 11.20, 7.09, 1.42, 0.26, anchor=MSO_ANCHOR.MIDDLE)
    add_para(
        tf_fr,
        f"29 / {TOTAL_SLIDES:02d}",
        first=True,
        size_pt=8.5,
        bold=True,
        color=INK_BLACK,
        align=PP_ALIGN.RIGHT,
        space_after=0,
    )

    set_notes(
        slide,
        "Sebagai penutup, kami mencatat empat keterbatasan secara transparan: pertama, belum adanya standar konversi fotometri lumen/lux ke nilai piksel RGB; "
        "kedua, batas Polygon ROI belum dikalibrasi secara matang untuk jarak pandang optimal; ketiga, heterogenitas resolusi 360p hingga 576p serta sensor antarkamera "
        "memerlukan rekayasa perangkat lunak lanjutan; dan keempat, uji statistika bersumber dari satu sesi malam 2 Oktober 2026 (45,23 menit) sebagai early-warning screening "
        "bukan tren pertumbuhan multi-bulan, dengan kecepatan terukur dalam piksel ROI-H/s terfilter gerak. Terima kasih atas perhatian Bapak dan Ibu.",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 29-slide presentation deck.")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output .pptx path (default: Slide-Deck.pptx)",
    )
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="Only regenerate helper figures without building the pptx.",
    )
    args = parser.parse_args()

    ensure_helper_figures()
    if args.figures_only:
        print(
            "Generated helper figures: "
            f"{FIG_DHASH_SSIM}, {FIG_SAMPLING_CAM}, {FIG_DEDUP_PAIRS}, "
            f"{FIG_SSIM_KERNEL}"
        )
        return

    prs = Presentation()
    prs.slide_width = SLIDE_WIDTH
    prs.slide_height = SLIDE_HEIGHT
    cover_layout, content_layout, compact_content_layout, closing_layout = configure_theme_and_master(prs)

    builders = [
        (build_slide_01, cover_layout),
        (build_slide_02, content_layout),
        (build_slide_04, content_layout),
        (build_slide_06, content_layout),
        (build_slide_07, content_layout),
        (build_slide_06_scraping, content_layout),
        (build_slide_07_sampling_frame, content_layout),
        (build_slide_08, content_layout),
        (build_slide_09, content_layout),
        (build_slide_09_cases, content_layout),
        (build_slide_10_dhash_case1, content_layout),
        (build_slide_10_dhash_case2, content_layout),
        (build_slide_10, content_layout),
        (build_slide_manual_override, content_layout),
        (build_slide_11, content_layout),
        (build_slide_12, content_layout),
        (build_slide_13, content_layout),
        (build_slide_14_bappenda1, compact_content_layout),
        (build_slide_15_bappenda3, compact_content_layout),
        (build_slide_16_pemda2, compact_content_layout),
        (build_slide_14b, compact_content_layout),
        (build_slide_16, content_layout),
        (build_slide_17, content_layout),
        (build_slide_24_quant_models, content_layout),
        (build_slide_25_quant_chisquare, content_layout),
        (build_slide_26_quant_exposure, content_layout),
        (build_slide_27_quant_speed_rate, content_layout),
        (build_slide_28_quant_priority, content_layout),
        (build_slide_18, closing_layout),
    ]
    for builder, layout in builders:
        builder(prs, layout)

    out_path = args.out or DEFAULT_OUTPUT_PPTX
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        prs.save(str(out_path))
    except PermissionError:
        if args.out is not None:
            raise
        out_path = PRESENTASI_DIR / "Slide-Deck.pptx"
        prs.save(str(out_path))
    print(f"Generated: {out_path} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
