"""Metrik deteksi objek (IoU, AP@50, mAP@50, P/R/F1 per kelas) & kalibrasi threshold high-precision."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config import CLASS_NAMES


@dataclass(frozen=True)
class Detection:
    class_id: int
    score: float
    box_xyxy: tuple[float, float, float, float]
    class_probs: tuple[float, ...] | None = None


def box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Hitung matriks IoU (N, M) untuk dua array box `[x1, y1, x2, y2]`."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0][None, :], boxes_b[:, 1][None, :], boxes_b[:, 2][None, :], boxes_b[:, 3][None, :]
    inter_w = np.clip(np.minimum(ax2, bx2) - np.maximum(ax1, bx1), 0.0, None)
    inter_h = np.clip(np.minimum(ay2, by2) - np.maximum(ay1, by1), 0.0, None)
    inter = inter_w * inter_h
    area_a = np.clip(ax2 - ax1, 0.0, None) * np.clip(ay2 - ay1, 0.0, None)
    area_b = np.clip(bx2 - bx1, 0.0, None) * np.clip(by2 - by1, 0.0, None)
    union = area_a + area_b - inter
    return np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)


def compute_average_precision(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Hitung AP dengan integrasi kurva PR kontinu (VOC 2010+ / COCO style)."""
    if len(recalls) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    change_idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[change_idx + 1] - mrec[change_idx]) * mpre[change_idx + 1]))


def evaluate_detections(
    predictions_by_frame: dict[str, list[Detection]],
    targets_by_frame: dict[str, list[tuple[int, tuple[float, float, float, float]]]],
    *,
    class_names: tuple[str, ...] = CLASS_NAMES,
    iou_threshold: float = 0.50,
    score_thresholds: dict[str, float] | float = 0.25,
) -> dict:
    """Hitung mAP@50 serta Precision, Recall, dan F1 per kelas pada threshold tertentu."""
    per_class: list[dict] = []
    aps: list[float] = []
    f1s: list[float] = []
    precs: list[float] = []
    recs: list[float] = []

    frame_stems = sorted(targets_by_frame.keys())

    for class_id, class_name in enumerate(class_names):
        if isinstance(score_thresholds, dict):
            cls_thresh = float(score_thresholds.get(class_name, 0.25))
        else:
            cls_thresh = float(score_thresholds)

        all_preds: list[tuple[str, float, np.ndarray]] = []
        gt_by_frame: dict[str, np.ndarray] = {}
        total_gt = 0

        for stem in frame_stems:
            gt_boxes = [box for cid, box in targets_by_frame[stem] if cid == class_id]
            gt_by_frame[stem] = (
                np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
                if gt_boxes
                else np.zeros((0, 4), dtype=np.float64)
            )
            total_gt += len(gt_boxes)
            for det in predictions_by_frame.get(stem, []):
                if det.class_id == class_id:
                    all_preds.append((stem, float(det.score), np.asarray(det.box_xyxy, dtype=np.float64)))

        # Sort semua prediksi descending berdasarkan confidence untuk AP@50.
        all_preds.sort(key=lambda item: item[1], reverse=True)
        matched_gt = {stem: np.zeros(len(arr), dtype=bool) for stem, arr in gt_by_frame.items()}

        tp_flags = np.zeros(len(all_preds), dtype=np.float64)
        fp_flags = np.zeros(len(all_preds), dtype=np.float64)
        scores = np.zeros(len(all_preds), dtype=np.float64)

        for idx, (stem, score, pred_box) in enumerate(all_preds):
            scores[idx] = score
            gt_arr = gt_by_frame[stem]
            if len(gt_arr) == 0:
                fp_flags[idx] = 1.0
                continue
            ious = box_iou_matrix(pred_box.reshape(1, 4), gt_arr)[0]
            ious = np.where(matched_gt[stem], -1.0, ious)
            best_gt = int(np.argmax(ious))
            if ious[best_gt] >= iou_threshold:
                matched_gt[stem][best_gt] = True
                tp_flags[idx] = 1.0
            else:
                fp_flags[idx] = 1.0

        cum_tp = np.cumsum(tp_flags)
        cum_fp = np.cumsum(fp_flags)
        rec_curve = cum_tp / max(total_gt, 1)
        prec_curve = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
        ap50 = compute_average_precision(rec_curve, prec_curve) if total_gt > 0 else 0.0

        # Hitung P/R/F1 pada operating threshold `cls_thresh`
        keep = scores >= cls_thresh
        tp = int(tp_flags[keep].sum())
        fp = int(fp_flags[keep].sum())
        fn = max(0, total_gt - tp)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(total_gt, 1)
        f1 = (2.0 * precision * recall) / max(precision + recall, 1e-12)

        per_class.append(
            {
                "class_id": class_id,
                "class_name": class_name,
                "gt_boxes": total_gt,
                "threshold": round(cls_thresh, 3),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
                "ap50": round(ap50, 4),
            }
        )
        if total_gt > 0:
            aps.append(ap50)
            f1s.append(f1)
            precs.append(precision)
            recs.append(recall)

    return {
        "iou_threshold": iou_threshold,
        "frames": len(frame_stems),
        "overall": {
            "mAP50": round(float(np.mean(aps)) if aps else 0.0, 4),
            "precision_macro": round(float(np.mean(precs)) if precs else 0.0, 4),
            "recall_macro": round(float(np.mean(recs)) if recs else 0.0, 4),
            "f1_macro": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        },
        "per_class": per_class,
    }


def calibrate_high_precision_thresholds(
    predictions_by_frame: dict[str, list[Detection]],
    targets_by_frame: dict[str, list[tuple[int, tuple[float, float, float, float]]]],
    *,
    class_names: tuple[str, ...] = CLASS_NAMES,
    target_precision: float = 0.80,
    min_threshold: float = 0.30,
    max_threshold: float = 0.90,
    step: float = 0.05,
    iou_threshold: float = 0.50,
) -> dict:
    """Pilih threshold pseudo-labeling per kelas di `val` yang memprioritaskan Precision tinggi.

    Aturan seleksi per kelas:
    1. Cari threshold >= `min_threshold` yang mencapai `precision >= target_precision` dengan F1 tertinggi.
    2. Jika tidak ada yang mencapai `target_precision`, pilih threshold >= `min_threshold` dengan F1 tertinggi
       (dengan tie-break precision lebih tinggi) dan beri catatan peringatan eksplisit.
    """
    candidates = [round(float(t), 2) for t in np.arange(min_threshold, max_threshold + 1e-9, step)]
    sweep_by_class: dict[str, list[dict]] = {name: [] for name in class_names}

    for thresh in candidates:
        res = evaluate_detections(
            predictions_by_frame,
            targets_by_frame,
            class_names=class_names,
            iou_threshold=iou_threshold,
            score_thresholds=thresh,
        )
        for row in res["per_class"]:
            sweep_by_class[row["class_name"]].append(row)

    selected: dict[str, float] = {}
    details: list[dict] = []
    for name in class_names:
        rows = sweep_by_class[name]
        high_prec = [r for r in rows if r["precision"] >= target_precision and r["tp"] > 0]
        if high_prec:
            best = max(high_prec, key=lambda r: (r["f1"], r["recall"], r["precision"]))
            mode = f"target_precision>={target_precision:.2f}"
        else:
            nonzero = [r for r in rows if r["tp"] > 0]
            if nonzero:
                best = max(nonzero, key=lambda r: (r["f1"], r["precision"], r["threshold"]))
                mode = "fallback_best_f1_below_target_precision"
            else:
                best = rows[0]
                mode = "collapsed_zero_tp"
        selected[name] = float(best["threshold"])
        details.append({**best, "selection_mode": mode})

    return {
        "target_precision": target_precision,
        "min_threshold": min_threshold,
        "iou_threshold": iou_threshold,
        "selected_thresholds": selected,
        "per_class": details,
    }


def audit_reflection_false_positives(
    predictions_by_frame: dict[str, list[Detection]],
    targets_by_frame: dict[str, list[tuple[int, tuple[float, float, float, float]]]],
    reflections_by_frame: dict[str, list[tuple[float, float, float, float]]],
    *,
    class_names: tuple[str, ...] = CLASS_NAMES,
    score_thresholds: dict[str, float] | float = 0.25,
    match_iou: float = 0.50,
    reflection_iou: float = 0.30,
) -> dict:
    """Audit berapa banyak False Positive model 2-kelas yang jatuh di area anotasi `PantulanCahaya`.

    Metrik ini membuktikan secara kuantitatif apakah menjadikan `PantulanCahaya` sebagai background
    sudah cukup baik menghindari pantulan aspal, tanpa memasukkannya ke kelas target mAP.
    """
    total_predictions = 0
    total_fp = 0
    fp_on_reflection = 0
    total_reflection_gt = 0

    for stem, gt_entries in targets_by_frame.items():
        refl_boxes = reflections_by_frame.get(stem, [])
        total_reflection_gt += len(refl_boxes)
        refl_arr = (
            np.asarray(refl_boxes, dtype=np.float64).reshape(-1, 4)
            if refl_boxes
            else np.zeros((0, 4), dtype=np.float64)
        )
        gt_arr = (
            np.asarray([box for _, box in gt_entries], dtype=np.float64).reshape(-1, 4)
            if gt_entries
            else np.zeros((0, 4), dtype=np.float64)
        )

        preds = []
        for det in predictions_by_frame.get(stem, []):
            cname = class_names[det.class_id]
            thr = float(score_thresholds.get(cname, 0.25)) if isinstance(score_thresholds, dict) else float(score_thresholds)
            if det.score >= thr:
                preds.append(det)

        total_predictions += len(preds)
        for det in preds:
            pbox = np.asarray([det.box_xyxy], dtype=np.float64)
            hits_vehicle = len(gt_arr) > 0 and float(box_iou_matrix(pbox, gt_arr).max()) >= match_iou
            if hits_vehicle:
                continue
            total_fp += 1
            if len(refl_arr) > 0 and float(box_iou_matrix(pbox, refl_arr).max()) >= reflection_iou:
                fp_on_reflection += 1

    return {
        "total_predictions": total_predictions,
        "total_fp": total_fp,
        "fp_on_reflection": fp_on_reflection,
        "reflection_gt_boxes": total_reflection_gt,
        "reflection_share_of_fp": round(fp_on_reflection / max(total_fp, 1), 4),
        "reflection_trigger_rate": round(fp_on_reflection / max(total_reflection_gt, 1), 4),
    }
