# `src/` — Core Source Package

Reusable Python modules for nighttime vehicle headlight detection (**`Standar`** vs **`TidakStandar`**) via offline knowledge distillation (**Grounding DINO-tiny** Teacher &rarr; **YOLO11n** Student), evaluation, tracking, and pipeline auditing.

> All `PantulanCahaya` (wet-road glare) annotations are mapped to background (`None`) during training and tracked separately to audit Reflection-FP Rate.

## Package Layout

```text
src/
├── config.py                  # Single source of truth: 2-class taxonomy, prompts, camera splits, ProjectPaths
├── artifact_safety.py         # Write-once artifact helpers (manifest checks, partial-dir guards, safe writers)
├── data/                      # Dataset loading, ROI geometry, unlabeled sampling, photometric proxies
│   ├── gold_dataset.py        # Canonical Gold & curated HITL v2 frame loader + YOLO dataset exporter
│   ├── photometrics.py        # 5-channel (R, G, B, Y, S) pixel photometric proxy & two-sided threshold audit
│   ├── roi.py                 # Polygon ROI masking, consistent crop bounds, perceptual dHash deduplication
│   └── unlabeled_sampler.py   # Camera-split unlabeled CCTV frame sampling & dHash filtering
├── teacher/                   # Foundation model teacher
│   └── grounding_dino.py      # Fine-tuning, class-balanced sampling, span-level decoding, class-agnostic NMS
├── distill/                   # Pseudo-labeling & Human-in-the-Loop curation
│   ├── hitl_curator.py        # Atomic HITL store, box provenance tracking, interactive ipympl widget
│   └── pseudo_label.py        # High-precision pseudo-label filtering, class-cap balancing, audit grid export
├── student/                   # Lightweight YOLO11n student trainers
│   ├── yolo_trainer.py        # Standard Ultralytics YOLO11n trainer (Gold baseline & pseudo-label distilled)
│   └── offline_dino_kd.py     # Offline response + multi-scale feature KD trainer (pinned to Ultralytics 8.4.220)
├── eval/                      # Detection metrics & ablation reporting
│   ├── metrics.py             # IoU, AP@50, mAP@50, macro P/R/F1, Reflection-FP Rate, F1/precision calibration
│   ├── compare_ablation.py    # Unified holdout evaluator, inference FPS benchmark, multi-model ablation writer
│   └── kd_ablation_eval.py    # Shared train/eval runner & table/report formatter for offline KD ablations (14 & 15)
├── infer/                     # Video tracking & lightweight edge inference
│   ├── bytetrack_compare.py   # Offline ByteTrack counting-line comparison, H.264 overlays, timeline summaries
│   └── video_demo.py          # Lightweight YOLO11n-only CCTV video demo inference
└── visualization/             # Notebook audit visualizers
    └── pipeline_audit.py      # Read-only visualization helpers for NB06f pipeline audit figures
```

## Module Dependency Overview

1. **Configuration & Safety**: `config.py` defines `CLASS_NAMES`, `DINO_COMBINED_PROMPT`, `DEFAULT_SPLIT_BY_CAMERA`, and `ProjectPaths`. `artifact_safety.py` provides write-once guards used across distillation and training scripts.
2. **Data (`src/data/`)**: `gold_dataset.py` enforces the 2-class contract (`Standar`, `TidakStandar`) and camera-disjoint splits; `roi.py` and `unlabeled_sampler.py` extract deduplicated frames from CCTV videos; `photometrics.py` provides image-based photometric proxy metrics.
3. **Teacher & Distillation (`src/teacher/`, `src/distill/`)**: `grounding_dino.py` trains/infers Grounding DINO-tiny with disjoint prompts and span decoding; `pseudo_label.py` and `hitl_curator.py` filter and curate proposals with box-level provenance.
4. **Student Training (`src/student/`)**: `yolo_trainer.py` runs standard supervised/pseudo-labeled YOLO11n training; `offline_dino_kd.py` injects cached teacher response logits and multi-scale P3/P4/P5 features into `DetectionTrainer` / `v8DetectionLoss`.
5. **Evaluation & Inference (`src/eval/`, `src/infer/`, `src/visualization/`)**: `metrics.py`, `compare_ablation.py`, and `kd_ablation_eval.py` calibrate thresholds on `val` (Pemda 2) and evaluate on frozen holdout `test` (Bappenda 2 & PDAM 2). `bytetrack_compare.py` and `video_demo.py` run downstream CCTV video inference.
