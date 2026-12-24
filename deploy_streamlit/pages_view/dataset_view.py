"""/0.4 Dataset & Audit: alur penyusunan dataset 8 tahap (selaras slide deck)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from pages_view.stats_kd_view import render_reflection_and_cv_proof, render_visual_panels_explorer
from services.formatters import format_int_id
from services.kd_data import DEFAULT_REVISI_KP_ARTIFACTS, DashboardBundle
from services.video_urls import resolve_kd_artifact
from ui.charts import render_vega_chart
from ui.theme import show_table

DATASET_DECK_STEPS: tuple[tuple[str, str], ...] = (
    ("01", "Hambatan"),
    ("02", "Pipeline"),
    ("03", "ROI & CCTV"),
    ("04", "dHash–SSIM"),
    ("05", "Taksonomi"),
    ("06", "HITL"),
    ("07", "Split & Shift"),
    ("08", "Audit GT"),
)

def _render_ppt_image(relpath: str, caption: str) -> None:
    p = resolve_kd_artifact(relpath)
    if p is not None:
        st.image(str(p), caption=caption, width="stretch")
    else:
        st.info(f"Gambar belum tersedia: `{relpath}`")


def render_dataset_pipeline_tab(bundle: DashboardBundle | None = None) -> None:
    """Render /0.4 Dataset & Audit sebagai PPT Step Deck 1-layar (8 langkah sesuai Slide-Deck.md)."""
    flow_path = resolve_kd_artifact("dataset_flow.json")
    flow: dict[str, Any] = {}
    if flow_path is not None:
        try:
            flow = json.loads(flow_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            flow = {}

    st.session_state.setdefault("ds_deck_step", 0)
    total_steps = len(DATASET_DECK_STEPS)
    cur = int(st.session_state["ds_deck_step"])
    cur = max(0, min(total_steps - 1, cur))

    def _set_step(idx: int) -> None:
        st.session_state["ds_deck_step"] = max(0, min(total_steps - 1, idx))

    # Top single-row stepper bar (01..08) matching Slide-Deck.md flow
    nav_cols = st.columns(total_steps, gap="small")
    for idx, (num, short_lbl) in enumerate(DATASET_DECK_STEPS):
        nav_cols[idx].button(
            f"{num} {short_lbl}",
            key=f"ds_step_btn_{idx}",
            type="primary" if idx == cur else "secondary",
            width="stretch",
            on_click=_set_step,
            args=(idx,),
        )

    is_dark = bool(st.session_state.get("night_mode", False))
    ink = "#F3F4F6" if is_dark else "#1E2124"
    muted = "#B3B8BE" if is_dark else "#595F66"
    surface = "#1E2124" if is_dark else "#F7F7F7"
    border = "#3A4048" if is_dark else "#D8DCE0"
    accent = "#3D8B68" if is_dark else "#2B5945"

    def _slide_head(step_tag: str, action_title: str) -> None:
        import html as _html
        st.markdown(
            f'<div style="border-bottom:1px solid {border};padding:4px 0 8px 0;margin:6px 0 12px 0;">'
            f'<div style="font-size:10.5px;font-weight:600;letter-spacing:0.06em;text-transform:uppercase;color:{accent};">{_html.escape(step_tag)}</div>'
            f'<div style="font-size:1.18rem;font-weight:500;color:{ink};line-height:1.28;margin-top:2px;">{_html.escape(action_title)}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )

    if cur == 0:
        _slide_head(
            "Langkah 01 dari 08 · Ringkasan SCR & Hambatan Data Malam",
            "Dari 67.790 frame CCTV mentah disaring menjadi 1.790 frame terkurasi (reduksi 97,4%) bebas kebocoran split.",
        )
        k = st.columns(4, gap="small")
        k[0].metric("Frame Sumber", "67.790", delta="5 CCTV ATCS, 2 Okt 2026", delta_color="off", border=True)
        k[1].metric("Dataset Final", "1.790", delta="Reduksi 97,4% duplikat", delta_color="off", border=True)
        k[2].metric("Total Bounding Box", "16.894", delta="Standar vs TidakStandar", delta_color="off", border=True)
        k[3].metric("Kebocoran Kamera", "0%", delta="Camera-disjoint split", delta_color="off", border=True)
        c1, c2 = st.columns([1.0, 1.0], gap="medium")
        with c1:
            st.markdown(
                f'<div style="border:1px solid {border};background:{surface};padding:12px 14px;">'
                f'<div style="font-size:11px;font-weight:700;color:{accent};margin-bottom:6px;">KERANGKA SCR (SITUATION · COMPLICATION · RESOLUTION)</div>'
                f'<div style="font-size:12.5px;color:{ink};line-height:1.5;">'
                f'<strong>Situation:</strong> Rekaman CCTV ATCS malam hari (5 titik kamera, ~25 fps) belum terstruktur untuk analitika visual.<br/>'
                f'<strong>Complication:</strong> Frame statis berulang sangat padat, glare & pantulan aspal mengganggu, dan anotasi manual penuh mahal.<br/>'
                f'<strong>Resolution:</strong> Polygon ROI + filter dHash–SSIM + 2 putaran Human-in-the-Loop (Grounding DINO) + isolasi split per kamera.'
                f"</div></div>",
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f'<div style="border:1px solid {border};background:{surface};padding:12px 14px;">'
                f'<div style="font-size:11px;font-weight:700;color:{accent};margin-bottom:6px;">TIGA HAMBATAN TEKNIS UTAMA</div>'
                f'<div style="font-size:12.5px;color:{ink};line-height:1.5;">'
                f'<strong>01 · Derau Optik & Pantulan Aspal:</strong> Cahaya lampu memantul di aspal basah menyerupai objek lampu asli.<br/>'
                f'<strong>02 · Redundansi Frame Statis:</strong> Mayoritas frame berurutan nyaris identik, sedangkan kasus langka muncul sesaat.<br/>'
                f'<strong>03 · Biaya Label & Kebocoran Split:</strong> Split acak per frame membocorkan latar kamera yang sama ke data Test.'
                f"</div></div>",
                unsafe_allow_html=True,
            )

    elif cur == 1:
        _slide_head(
            "Langkah 02 dari 08 · Arsitektur Pipeline End-to-End",
            "Enam tahapan terintegrasi menjaga keterlacakan dari aliran HLS mentah hingga dataset siap latih YOLO.",
        )
        left, right = st.columns([1.45, 1.0], gap="medium")
        with left:
            _render_ppt_image("ppt_flow/02_pipeline.jpg", "Alur logika penyusunan dataset (sumber: Slide Deck KP)")
        with right:
            steps_df = pd.DataFrame([
                {"No": "01", "Tahap": "Akuisisi HLS", "Ringkasan": "5 aliran CCTV malam (18.57–19.44 WIB) tanpa re-encode"},
                {"No": "02", "Tahap": "Polygon ROI", "Ringkasan": "Masking non-jalan & crop maksimal 640 px"},
                {"No": "03", "Tahap": "Sampling & Dedup", "Ringkasan": "Filter dHash + SSIM & retensi manual kasus langka"},
                {"No": "04", "Tahap": "Anotasi 3-Tahap", "Ringkasan": "528 Gold Awal → HITL R1 → HITL R2 (Grounding DINO)"},
                {"No": "05", "Tahap": "Camera-Group Split", "Ringkasan": "Pemisahan ketat berdasarkan ID kamera"},
                {"No": "06", "Tahap": "Verifikasi & Ekspor", "Ringkasan": "Cek pasangan citra–label .txt & data.yaml"},
            ])
            show_table(steps_df, hide_index=True, width="stretch")

    elif cur == 2:
        _slide_head(
            "Langkah 03 dari 08 · Akuisisi Video & Pembatasan Area (Polygon ROI)",
            "Lima titik kamera ATCS menghasilkan 67.790 frame yang difokuskan ke badan jalan menggunakan Polygon ROI.",
        )
        left, right = st.columns([1.0, 1.3], gap="medium")
        with left:
            cam_df = pd.DataFrame([
                {"Kamera": "Bappenda 1", "Split": "TRAIN", "Waktu Rekam (WIB)": "18:57–19:07", "Resolusi": "704×576", "Frame": "15.000"},
                {"Kamera": "Bappenda 2", "Split": "TEST", "Waktu Rekam (WIB)": "19:08–19:18", "Resolusi": "640×480", "Frame": "15.000"},
                {"Kamera": "Bappenda 3", "Split": "TRAIN", "Waktu Rekam (WIB)": "19:18–19:28", "Resolusi": "640×480", "Frame": "15.000"},
                {"Kamera": "PDAM 2", "Split": "TEST", "Waktu Rekam (WIB)": "19:28–19:38", "Resolusi": "640×360", "Frame": "14.950"},
                {"Kamera": "Pemda 2", "Split": "VAL", "Waktu Rekam (WIB)": "19:39–19:44", "Resolusi": "640×480", "Frame": "7.840"},
            ])
            show_table(cam_df, hide_index=True, width="stretch")
            st.caption("Direkam berurutan tanggal 2 Okt 2026 (bukan live streaming / bukan simultan). Area luar poligon di-mask hitam `(0,0,0)`; Bappenda 1–3 berkoordinat metadata berimpit.")
        with right:
            _render_ppt_image("ppt_flow/03_roi_split.jpg", "Perbandingan frame penuh, masking Polygon ROI, dan pembagian kamera")

    elif cur == 3:
        _slide_head(
            "Langkah 04 dari 08 · Sampling & Deduplikasi Dua Tahap (dHash–SSIM)",
            "Filter dHash (8×9) dan SSIM lokal memangkas frame duplikat sambil mempertahankan kejadian langka lewat retensi manual.",
        )
        c1, c2 = st.columns([1.0, 1.0], gap="medium")
        with c1:
            _render_ppt_image("ppt_flow/04_sampling_cam.jpg", "Rekap sampling & penyaringan per kamera")
            param_df = pd.DataFrame([
                {"Batch": "Train Awal (Wave 1)", "Gap Min": "30 frame", "Tolak dHash": "dH ≤ 4", "Tolak SSIM": "≥ 0,920"},
                {"Batch": "Train Putaran 2", "Gap Min": "6 frame", "Tolak dHash": "dH ≤ 2", "Tolak SSIM": "≥ 0,965"},
                {"Batch": "Validasi (Pemda 2)", "Gap Min": "8 frame", "Tolak dHash": "dH ≤ 2", "Tolak SSIM": "≥ 0,950"},
            ])
            show_table(param_df, hide_index=True, width="stretch")
        with c2:
            _render_ppt_image("ppt_flow/04_dhash_ssim.jpg", "Mekanisme filter dua tahap dHash 64-bit dan SSIM lokal")
            _render_ppt_image("ppt_flow/04_manual_override.jpg", "Retensi manual untuk menjaga kejadian lampu langka")

    elif cur == 4:
        _slide_head(
            "Langkah 05 dari 08 · Taksonomi 2 Kelas & Kebijakan Pantulan Aspal",
            "Skema biner memisahkan Standar dan TidakStandar sekaligus mengabaikan pantulan aspal sebagai background.",
        )
        _render_ppt_image("ppt_flow/05_taxonomy.jpg", "Contoh kriteria kelas Standar, TidakStandar, dan PantulanCahaya (diabaikan)")
        tax_df = pd.DataFrame([
            {"Kelas": "Standar (ID 0)", "Peran": "Target", "Kriteria Visual": "Cahaya putih/kuning terarah dengan intensitas wajar tanpa silau ekstrem."},
            {"Kelas": "TidakStandar (ID 1)", "Peran": "Target", "Kriteria Visual": "Glare/silau berlebih, lampu redup/mati sebelah, atau warna menyimpang/strobo."},
            {"Kelas": "PantulanCahaya", "Peran": "Background (Audit)", "Kriteria Visual": "Kilau di aspal basah/kering tidak dilabeli target (1.706 kotak disimpan untuk audit Ref-FP)."},
        ])
        show_table(tax_df, hide_index=True, width="stretch")

    elif cur == 5:
        _slide_head(
            "Langkah 06 dari 08 · Human-in-the-Loop (HITL) & Audit Provenance",
            "Dua putaran proposal Grounding DINO yang dikoreksi manusia memperluas dataset 3,4× dari baseline manual 528 frame.",
        )
        r1_store = (flow.get("hitl_r1") or {}).get("store", {})
        r2_store = (flow.get("hitl_r2") or {}).get("store", {})
        prov_chart: list[dict[str, Any]] = []
        prov_rows: list[dict[str, str]] = []
        for label, store, cur_frames in (
            ("HITL R1 (Train)", r1_store, (flow.get("hitl_r1") or {}).get("curated_frames")),
            ("HITL R2 (Train+Val)", r2_store, (flow.get("hitl_r2") or {}).get("curated_frames")),
        ):
            orig = store.get("box_origin_counts") or {}
            deleted_n = int(store.get("deleted_boxes", 0))
            pseudo_n = int(orig.get("pseudo", 0))
            edited_n = int(orig.get("edited", 0))
            manual_n = int(orig.get("manual", 0))
            for cat, val in (("Pseudo", pseudo_n), ("Edited", edited_n), ("Manual", manual_n), ("Deleted", deleted_n)):
                prov_chart.append({"Putaran": label, "Asal": cat, "Jumlah": val})
            prov_rows.append({
                "Putaran": label,
                "Proposal → Kurasi": f"{format_int_id(store.get('total_frames'))} → {format_int_id(cur_frames)}",
                "Pseudo": format_int_id(pseudo_n),
                "Edited": format_int_id(edited_n),
                "Manual": format_int_id(manual_n),
                "Deleted": format_int_id(deleted_n),
            })
        left, right = st.columns([1.05, 1.0], gap="medium")
        with left:
            if prov_chart:
                render_vega_chart(
                    pd.DataFrame(prov_chart),
                    {
                        "height": 210,
                        "mark": {"type": "bar", "cornerRadiusEnd": 0},
                        "encoding": {
                            "x": {"field": "Asal", "type": "nominal", "sort": ["Pseudo", "Edited", "Manual", "Deleted"], "title": None},
                            "xOffset": {"field": "Putaran"},
                            "y": {"field": "Jumlah", "type": "quantitative", "title": "Jumlah Kotak"},
                            "color": {"field": "Putaran", "type": "nominal", "scale": {"range": ["#8C9298", "#2B5945"]}},
                            "tooltip": [{"field": "Putaran"}, {"field": "Asal"}, {"field": "Jumlah"}],
                        },
                    },
                    width="stretch",
                )
            show_table(pd.DataFrame(prov_rows), hide_index=True, width="stretch")
        with right:
            _render_ppt_image("ppt_flow/06_hitl_example.jpg", "Contoh proposal Grounding DINO vs koreksi manusia")

    elif cur == 6:
        _slide_head(
            "Langkah 07 dari 08 · Shared Split Final & Temuan Class Prior Shift",
            "Split berbasis kamera (1.191 / 345 / 254) mencegah kebocoran; Test (65,4% TidakStandar) berperan sebagai rare-event challenge set.",
        )
        left, right = st.columns([1.0, 1.15], gap="medium")
        with left:
            split_df = pd.DataFrame([
                {"Split": "Train", "Frame": "1.191 (66,5%)", "Sumber": "195 Gold + 277 R1 + 719 R2", "Standar": "6.056 (64,0%)", "TidakStandar": "3.412 (36,0%)"},
                {"Split": "Val", "Frame": "345 (19,3%)", "Sumber": "79 Gold + 266 R2", "Standar": "3.506 (66,5%)", "TidakStandar": "1.767 (33,5%)"},
                {"Split": "Test", "Frame": "254 (14,2%)", "Sumber": "254 Gold (0 HITL)", "Standar": "744 (34,6%)", "TidakStandar": "1.409 (65,4%)"},
            ])
            show_table(split_df, hide_index=True, width="stretch")
            st.caption("Total akhir: **1.790 frame** dan **16.894 bounding box** (`10.306 Standar`, `6.588 TidakStandar`). Pergeseran prior pada `Test` disebabkan 88,2% frame (224/254) berasal dari retensi manual kejadian langka.")
        with right:
            _render_ppt_image("ppt_flow/07_bbox_dist.jpg", "Distribusi 16.894 bounding box lintas split Train / Val / Test")

    else:
        _slide_head(
            "Langkah 08 dari 08 · Bukti Visual Ground Truth & Audit Refleksi",
            "Inspeksi prediksi 5 model terhadap Ground Truth serta audit false positive akibat pantulan cahaya aspal.",
        )
        audit_mode = st.radio(
            "Pilih bukti audit",
            options=["Inferensi 5 Model vs Ground Truth", "Audit Refleksi & Progresi Teacher v1–v3"],
            horizontal=True,
            label_visibility="collapsed",
            key="ds_audit_subview",
        )
        if bundle is not None:
            if audit_mode == "Inferensi 5 Model vs Ground Truth":
                render_visual_panels_explorer(bundle)
            else:
                render_reflection_and_cv_proof(bundle)
        else:
            st.info("Data evaluasi model belum dimuat.")

    # Bottom Prev / Indicator / Next bar
    st.markdown(f'<div style="border-top:1px solid {border};margin:12px 0 8px 0;"></div>', unsafe_allow_html=True)
    b1, b2, b3 = st.columns([1.0, 2.0, 1.0], gap="small")
    b1.button(
        "← Sebelumnya",
        key="ds_deck_prev",
        disabled=(cur == 0),
        width="stretch",
        on_click=_set_step,
        args=(cur - 1,),
    )
    b2.markdown(
        f'<div style="text-align:center;font-size:12px;color:{muted};padding-top:8px;font-variant-numeric:tabular-nums;">'
        f'Langkah <strong>{cur + 1}</strong> dari <strong>{total_steps}</strong> · {DATASET_DECK_STEPS[cur][1]}'
        f"</div>",
        unsafe_allow_html=True,
    )
    b3.button(
        "Berikutnya →",
        key="ds_deck_next",
        disabled=(cur == total_steps - 1),
        width="stretch",
        type="primary",
        on_click=_set_step,
        args=(cur + 1,),
    )
