# `scripts/` — Pipeline & Experiment Entrypoints

Ordered CLI scripts and PowerShell runners for the end-to-end **Revisi-KP** pipeline. All Python scripts should be run from the repository root (`python scripts/<name>.py`).

> **Note on existing artifacts:** Training and evaluation scripts (`07`–`15`) include write-once guards that reuse completed outputs in `outputs/` rather than overwriting them.

## Execution Order Overview

### Stage A — Initial Baseline & Pseudo-Label Pipeline (`01`–`06`)

Can be run individually or orchestrated end-to-end via `run_pipeline.ps1` (runs `pytest -q` first).

| Order | Script | Purpose | Key Inputs | Key Outputs (`outputs/`) |
| --- | --- | --- | --- | --- |
| 1 | `01_prepare_data.py` | Export 2-class Gold YOLO dataset (`D_L`) & sample unlabeled train frames (`D_U`) | `data/gold/`, `data/config/`, `data/raw/videos/` | `datasets/gold_yolo/`, `datasets/unlabeled_train/` |
| 2 | `02_train_baseline_student.py` | Train supervised YOLO11n Baseline on Gold `D_L` only | `datasets/gold_yolo/data.yaml` | `student_baseline/` |
| 3 | `03_train_teacher_dino.py` | Fine-tune Grounding DINO-tiny Teacher + per-class AP@50 gate | `data/gold/`, `data/config/group_split.csv` | `teacher_dino/` (`best_checkpoint`, `teacher_summary.json`) |
| 4 | `04_generate_pseudo_labels.py` | Calibrate high-precision `val` thresholds & filter Teacher pseudo-labels on `D_U` | `teacher_dino/best_checkpoint`, `datasets/unlabeled_train/` | `pseudo_labels/` (`pseudo_manifest.json`, `audit_preview_grid.png`) |
| 5 | `05_train_distilled_student.py` | Merge Gold + filtered pseudo-labels & train YOLO11n Student | `datasets/gold_yolo/`, `pseudo_labels/pseudo_manifest.json` | `datasets/distilled_yolo/`, `student_distilled/` |
| 6 | `06_evaluate_ablation.py` | Evaluate Baseline vs Teacher vs Distilled on frozen holdout test (254 frames) | `student_baseline/`, `teacher_dino/`, `student_distilled/` | `ablation/` (`ablation_summary.json`, `.csv`, `.md`) |

### Stage B — Shared HITL v2 Split & Offline Response KD (`07`–`11`)

Trains and evaluates matched cosine-schedule students on the expanded shared split (`1,191` train / `345` val / `254` test) using cached Teacher v3 response logits.

| Order | Script | Purpose | Key Inputs | Key Outputs (`outputs/`) |
| --- | --- | --- | --- | --- |
| 7 | `07_add_gold_train_teacher_v3_logits.py` | Cache Teacher v3 raw logits on 195 Gold train frames & index all 1,191 train frames | `datasets/shared_split_hitl_v2_1191_345_254/`, `teacher_dino_v3/best_checkpoint`, `teacher_logits_v3/` | `teacher_logits_v3_gold_train_20261201/`, `teacher_logits_v3_full_train_1191_345_254/raw_manifest.json` |
| 8 | `08_audit_teacher_v3_kd_matching.py` | Audit Teacher v3 cache completeness & IoU matching against train labels | `teacher_logits_v3_full_train_1191_345_254/raw_manifest.json`, `teacher_logits_v3/` | `teacher_logits_v3_full_train_1191_345_254/matching_audit.json` |
| 9 | `09_prepare_full_train_kd_targets.py` | Build write-once soft-target KD manifest for all 1,191 shared train frames | `raw_manifest.json`, `teacher_logits_v3/prepared_yolo_kd_v1/` | `teacher_logits_v3_full_train_1191_345_254/prepared_yolo_kd_full_1191_v1/` |
| 10 | `10_retrain_shared_students_cosine.py` | Train matched 60-epoch cosine Baseline & Response-Only KD Student | `datasets/shared_split_hitl_v2_1191_345_254/data.yaml`, `prepared_yolo_kd_full_1191_v1/` | `student_baseline_shared_hitl_v2_cosine_20261201/`, `student_distilled_shared_hitl_v2_cosine_fullkd_20261201/` |
| 11 | `11_evaluate_cosine_fullkd_students.py` | Holdout evaluation & PR/F1 comparison for cosine Baseline vs Response-Only KD | Outputs from step `10` | `ablation/shared_split_hitl_v2_cosine_fullkd_20261201/` |

### Stage C — Feature-Level & Hybrid KD Ablations (`13`–`15`)

Extends offline KD with multi-scale (`P3`/`P4`/`P5`) Grounding DINO encoder feature alignment via `src/eval/kd_ablation_eval.py`.

| Order | Script | Purpose | Key Inputs | Key Outputs (`outputs/`) |
| --- | --- | --- | --- | --- |
| 13 | `13_extract_teacher_v3_features.py` | Extract 640x640 letterbox-aligned `fp16` Teacher v3 `P3/P4/P5` feature tensors | `datasets/shared_split_hitl_v2_1191_345_254/`, `teacher_dino_v3/best_checkpoint` | `teacher_features_v3_1191/feats/*.pt`, `manifest.json` |
| 14 | `14_train_eval_hybrid_feature_kd.py` | Train & evaluate **Hybrid Feature + Response KD** (`lambda_cls=0.5, lambda_box=1.5, feat=0.5`) | Shared split, `prepared_yolo_kd_full_1191_v1/`, `teacher_features_v3_1191/` | `student_distilled_hybrid_feature_kd_yolo11n_v1/`, `ablation/shared_split_hitl_v2_hybrid_feature_kd/` |
| 15 | `15_train_eval_feature_only_kd.py` | Train & evaluate **Feature-Only KD** (`lambda_cls=0.0, lambda_box=0.0, feat=0.5`) vs Hybrid/Response/Baseline | Shared split, `prepared_yolo_kd_full_1191_v1/`, `teacher_features_v3_1191/`, step `14` summary | `student_distilled_feature_only_kd_yolo11n_v1/`, `ablation/shared_split_hitl_v2_feature_only_kd/` |

### Stage D — Downstream Video Tracking, Quantitative Stats & Publishing

| Script | Purpose | Key Inputs | Key Outputs |
| --- | --- | --- | --- |
| `12_run_bytetrack_comparison.py` | Run offline ByteTrack + counting line + H.264 overlay comparison across Teacher v3, Baseline, and Distilled | `data/raw/videos/`, `data/config/roi_config.json`, checkpoints | `outputs/nb09_bytetrack/` (`overlays/`, timeline & count summaries) |
| `run_quantitative_stats.py` | Run 2-class ByteTrack across 5 ATCS CCTV streams & compute non-parametric stats (`Mann–Whitney U`, `Chi-square`) | `data/raw/videos/`, `data/config/roi_config.json`, student weights | `outputs/nb10_quantitative_stats/` (`tracks_summary.csv`, `summary_stats.json`) |
| `upload_revisi_kp_hf.ps1` | Verify 30 H.264 overlay videos (3 models x 5 cameras x 2 modes) and upload to Hugging Face dataset repo | `outputs/nb09_bytetrack/*/overlays/*.mp4` | Hugging Face dataset (`Olannnn/bogor-headlight-overlays`, supports `-DryRun`) |
| `run_pipeline.ps1` | Run `pytest -q` followed by Stages `01`–`06` sequentially (supports `-StartAt`) | Repo root environment | Stages `01`–`06` outputs |
