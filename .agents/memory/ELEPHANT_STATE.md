# Elephant State — Revisi-KP Dashboard & ByteTrack Model Comparison

## Agreed Design (from /grill-me)
1. **Models for ByteTrack & Playback Comparison**:
   - `teacher_v3`: Grounding DINO-tiny (`outputs/teacher_dino_v3/best_checkpoint`)
   - `student_baseline`: YOLO11n (`outputs/student_baseline_shared_hitl_v2_yolo11n_cosine_full60_v1/best.pt`)
   - `student_distilled`: YOLO11n (`outputs/student_distilled_shared_hitl_v2_yolo11n_fullkd_cosine_full60_v1/best.pt`)
2. **Scope**: All 5 cameras (`bappenda1`, `bappenda2`, `bappenda3`, `pdam2`, `pemda2`), with `test` split (`bappenda2`, `pdam2`) as official counted split and `train`/`val` marked `di luar split hitung (<split>)` (available for inspection).
3. **Architecture**: Lightweight YOLO11n/DINO + `BYTETracker` + horizontal counting line (`y_ratio = 0.72` clipped to ROI polygon, hysteresis `0.015 * height`). No SAM2/ResNet.
4. **Dashboard Layout**: NewStyle anti-slop design (`#1F7A4D` accent, cool grey, `tabular-nums`, `format_count()`, `empty`/`partial`/`error`/`ready` states, no emoji in chrome). Side-by-side ByteTrack model comparison table + 1 interactive synced playback with Model & Camera dropdowns + 8x8/Detail event crop gallery + Ablation & Training curves + Camera status table.
5. **Deployment**: Unified in `C:\Users\Public\LocalProjects\NewStyle\deploy_streamlit\` (for `hhtpjeremia-prog/KerjaPraktik` `deploy` branch) with a mode switcher between NewStyle (5-class SAM2+ResNet) and Revisi-KP (2-class Offline Distillation).

## Task Breakdown
- **T1** (`goldfish-coder`, `flash`): Implement `src/infer/bytetrack_compare.py` + `scripts/12_run_bytetrack_comparison.py` + `tests/test_bytetrack_compare.py`.
- **T2** (`goldfish-ponytail-reviewer`, `flash`): Audit T1.
- **T3** (Elephant execution): Run `scripts/12_run_bytetrack_comparison.py` across all 3 models × 5 cameras (15 runs) and verify artifacts.
- **T4** (`goldfish-coder`, `flash_lite`): Create `app/media_server.py` and `.streamlit/config.toml` in `Revisi-KP`.
- **T5** (`goldfish-coder`, `flash`): Create `app/data.py` and `tests/test_dashboard_data.py` in `Revisi-KP`.
- **T6** (`goldfish-coder`, `flash`): Rewrite `app/dashboard.py` in `Revisi-KP` following NewStyle `DESIGN.md` + model comparison features.
- **T7** (`goldfish-ponytail-reviewer`, `flash`): Audit T4–T6.
- **T8** (`goldfish-coder`, `flash`): Integrate Revisi-KP mode into `C:\Users\Public\LocalProjects\NewStyle\deploy_streamlit\` (`app.py`, `revisi_kp_data.py`, `sync_artifacts.py`) and verify import/smoke tests.
- **T9** (`goldfish-ponytail-reviewer`, `flash`): Audit T8.

## Completed Status
- **T1–T3 (ByteTrack Pipeline & 15-Video Run)**: Shipped & verified. `outputs/nb09_bytetrack/` populated for `teacher_v3`, `student_baseline`, `student_distilled` across all 5 cameras.
  - Test crossings: Teacher v3 = `11`, Student Baseline = `9`, Student Distilled = `7`
  - All-camera crossings: Teacher v3 = `32`, Student Baseline = `37`, Student Distilled = `31`
  - Mimicry vs Teacher v3: Count MAE improved from `2.2` (Baseline) to `1.4` (Distilled); Temporal Agreement F1 (±2.0s) improved from `0.7246` (Baseline) to `0.7937` (Distilled).
- **T4–T7 (Revisi-KP Dashboard)**: Shipped & verified (`15 passed` in `pytest tests/test_dashboard_data.py tests/test_bytetrack_compare.py -q`, `AppTest` clean).
- **T8–T9 (`deploy_streamlit` Integration)**: Shipped & verified (`sync_artifacts.py` synced 0.96 MB Revisi-KP artifacts + 8.09 MB NewStyle artifacts, 0 MP4s; `AppTest` clean across both modes and local/cloud configs).
