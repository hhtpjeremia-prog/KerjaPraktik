"""Pengujian logika inti distillation 2-kelas: span decoding DINO, filtering, class-cap, AP@50, dan audit pantulan."""

from __future__ import annotations

import pytest
import torch

from src.config import CLASS_NAMES
from src.distill.pseudo_label import filter_and_balance_pseudo_detections
from src.eval.metrics import (
    Detection,
    audit_reflection_false_positives,
    calibrate_high_precision_thresholds,
    evaluate_detections,
)
from src.teacher.grounding_dino import apply_class_agnostic_nms, decode_dino_span_detections


def test_decode_dino_span_detections_maps_two_segments() -> None:
    """Pastikan decoding span-level memetakan tepat 2 segmen (antara token '.'=1012) ke class_id 0..1."""
    # Simulasi input_ids: [CLS]=101, segmen 0 (pos 1,2), '.'=1012, segmen 1 (pos 4,5), '.'=1012, [SEP]=102
    input_ids = torch.tensor([[101, 2001, 2002, 1012, 2003, 2004, 1012, 102]])
    seq_len = input_ids.shape[1]
    logits = torch.full((1, 2, seq_len), -5.0)
    # Query 0 -> kelas 0 (Standar)
    logits[0, 0, 1] = 3.0
    logits[0, 0, 2] = 3.0
    # Query 1 -> kelas 1 (TidakStandar)
    logits[0, 1, 4] = 2.5
    logits[0, 1, 5] = 2.5

    pred_boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2], [0.2, 0.2, 0.1, 0.1]]])
    dets = decode_dino_span_detections(
        logits,
        pred_boxes,
        input_ids,
        image_width=640,
        image_height=480,
        score_threshold=0.5,
    )
    assert len(dets) == 2
    assert {d.class_id for d in dets} == {0, 1}
    assert all(d.class_probs is not None and len(d.class_probs) == 2 for d in dets)


def test_class_agnostic_nms_suppresses_conflicting_condition_boxes() -> None:
    d_high = Detection(class_id=1, score=0.90, box_xyxy=(10.0, 10.0, 110.0, 110.0))   # TidakStandar
    d_low = Detection(class_id=0, score=0.70, box_xyxy=(12.0, 12.0, 108.0, 108.0))    # Standar overlap tinggi -> dibuang
    d_other = Detection(class_id=0, score=0.80, box_xyxy=(200.0, 200.0, 260.0, 260.0)) # Lampu terpisah -> dipertahankan
    kept = apply_class_agnostic_nms([d_high, d_low, d_other], iou_threshold=0.55)
    assert [(d.class_id, d.score) for d in kept] == [(1, 0.90), (0, 0.80)]


def test_filter_and_balance_enforces_threshold_and_class_cap() -> None:
    raw = {
        "f1": [
            Detection(0, 0.90, (0, 0, 20, 20)),
            Detection(0, 0.85, (30, 0, 50, 20)),
            Detection(0, 0.80, (60, 0, 80, 20)),
            Detection(0, 0.20, (90, 0, 110, 20)),  # di bawah threshold
            Detection(1, 0.95, (0, 30, 20, 50)),
        ],
        "f2": [
            Detection(0, 0.75, (0, 0, 20, 20)),
        ],
    }
    thresholds = {name: 0.50 for name in CLASS_NAMES}
    gold_counts = {name: 1 for name in CLASS_NAMES}
    filtered, stats = filter_and_balance_pseudo_detections(
        raw,
        per_class_thresholds=thresholds,
        gold_train_class_counts=gold_counts,
        max_pseudo_to_gold_ratio=2.0,  # maksimal 2 pseudo-box per kelas!
    )
    assert stats["final_class_counts"]["Standar"] == 2
    assert stats["final_class_counts"]["TidakStandar"] == 1
    assert "f2" not in filtered  # skor 0.75 kalah dari 0.90 & 0.85 di f1


def test_evaluate_calibrate_and_reflection_fp_audit() -> None:
    targets = {
        "f1": [(0, (10.0, 10.0, 50.0, 50.0)), (1, (100.0, 100.0, 150.0, 150.0))],
        "f2": [(0, (20.0, 20.0, 60.0, 60.0))],
    }
    reflections = {
        "f1": [(200.0, 200.0, 240.0, 240.0)],
        "f2": [],
    }
    preds = {
        "f1": [
            Detection(0, 0.85, (11.0, 11.0, 49.0, 49.0)),   # TP Standar
            Detection(1, 0.60, (202.0, 202.0, 238.0, 238.0)),  # FP jatuh tepat di pantulan!
            Detection(1, 0.75, (101.0, 101.0, 149.0, 149.0)),  # TP TidakStandar
        ],
        "f2": [
            Detection(0, 0.80, (20.0, 20.0, 60.0, 60.0)),   # TP Standar
        ],
    }
    metrics = evaluate_detections(preds, targets, score_thresholds=0.70)
    assert metrics["overall"]["precision_macro"] == pytest.approx(1.0)
    assert metrics["overall"]["recall_macro"] == pytest.approx(1.0)
    assert metrics["overall"]["mAP50"] == pytest.approx(1.0)

    calib = calibrate_high_precision_thresholds(preds, targets, target_precision=0.90, min_threshold=0.30)
    assert calib["selected_thresholds"]["TidakStandar"] >= 0.65

    refl_audit = audit_reflection_false_positives(preds, targets, reflections, score_thresholds=0.50)
    assert refl_audit["total_fp"] == 1
    assert refl_audit["fp_on_reflection"] == 1
    assert refl_audit["reflection_share_of_fp"] == pytest.approx(1.0)
    assert refl_audit["reflection_trigger_rate"] == pytest.approx(1.0)
