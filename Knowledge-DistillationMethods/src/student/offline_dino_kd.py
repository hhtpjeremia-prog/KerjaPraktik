"""Offline detection distillation from cached Grounding DINO targets to YOLO11.

The implementation is pinned to Ultralytics 8.4.220 because it extends internal
DetectionTrainer and v8DetectionLoss APIs. Geometric augmentation is disabled so
cached teacher boxes and the student's fixed assignment remain in the same frame.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import make_anchors

from src.artifact_safety import load_complete_manifest, refuse_partial_output_dir
from src.config import CLASS_NAMES
from src.teacher.grounding_dino import apply_class_agnostic_nms


def _xyxy_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if boxes.size == 0:
        return np.zeros((0,), dtype=np.float32)
    lo = np.maximum(box[:2], boxes[:, :2])
    hi = np.minimum(box[2:], boxes[:, 2:])
    inter = np.prod(np.clip(hi - lo, 0, None), axis=1)
    area_a = np.prod(np.clip(box[2:] - box[:2], 0, None))
    area_b = np.prod(np.clip(boxes[:, 2:] - boxes[:, :2], 0, None), axis=1)
    return inter / np.maximum(area_a + area_b - inter, 1e-9)


def prepare_cached_dino_targets(
    project_root: Path,
    raw_logits_manifest: Path,
    hitl_store_paths: list[Path],
    *,
    confidence_floor: float = 0.20,
    human_match_iou: float = 0.50,
    nms_iou: float = 0.55,
) -> Path:
    """Decode raw teacher caches and attach explicit HITL agreement/deletion provenance.

    Unmatched DINO queries are ignored. Only a reviewed active HITL box can authorize
    a positive soft target; only an explicitly deleted HITL box can authorize a
    negative target. Frame-level rejected HITL entries are excluded.
    """
    from transformers.models.grounding_dino.modeling_grounding_dino import build_label_maps

    payload = json.loads(raw_logits_manifest.read_text(encoding="utf-8"))
    if payload.get("status") != "complete":
        raise ValueError(f"Teacher logits manifest is incomplete: {raw_logits_manifest}")
    from src.config import DINO_COMBINED_PROMPT

    if payload.get("prompt") != DINO_COMBINED_PROMPT:
        raise ValueError("Teacher cache prompt differs from the configured class-span prompt.")
    if payload.get("class_names") != list(CLASS_NAMES):
        raise ValueError("Teacher cache class order differs from the Student class order.")
    stores: dict[str, dict[str, Any]] = {}
    for store_path in hitl_store_paths:
        data = json.loads(store_path.read_text(encoding="utf-8"))
        for stem, entry in data.get("frames", {}).items():
            stores[stem] = entry

    fingerprint = hashlib.sha256(raw_logits_manifest.read_bytes())
    fingerprint.update(b"\0kd_target_prep_v2_valid_span_tokens")
    for path in hitl_store_paths:
        fingerprint.update(path.read_bytes())
    out_dir = raw_logits_manifest.parent / f"prepared_yolo_kd_{fingerprint.hexdigest()[:12]}"
    target_manifest_path = out_dir / "manifest.json"
    existing = load_complete_manifest(target_manifest_path)
    if existing is not None:
        return target_manifest_path
    refuse_partial_output_dir(out_dir, target_manifest_path)

    from src.eval.metrics import Detection

    out_frames: list[dict[str, Any]] = []
    totals = {"positive": 0, "human_deleted_negative": 0, "unmatched_or_conflict": 0}
    for rec in payload.get("frames", []):
        stem = rec["frame_stem"]
        human = stores.get(stem)
        if not human or human.get("split") != "train" or not human.get("reviewed") or human.get("rejected"):
            continue
        active = [b for b in human.get("boxes", []) if not b.get("deleted")]
        deleted = [b for b in human.get("boxes", []) if b.get("deleted")]
        target_path = project_root / rec["teacher_target_path"]
        target = torch.load(target_path, map_location="cpu", weights_only=True)
        image_path_value = rec.get("image_path") or human.get("image_path")
        if not image_path_value:
            raise ValueError(f"Cache manifest has no source image path for {stem}")
        image_path = Path(image_path_value)
        if not image_path.is_absolute():
            image_path = project_root / image_path
        with Image.open(image_path) as source_image:
            width, height = source_image.size
        cached_size = target.get("orig_size_wh")
        if cached_size is not None and list(map(int, cached_size)) != [width, height]:
            raise ValueError(f"Cached dimensions disagree with source image for {stem}")

        logits = target["logits"].float()
        pred_boxes = target["pred_boxes"].float()
        input_ids = target["input_ids"].long()
        label_map = build_label_maps(logits.unsqueeze(0), input_ids.unsqueeze(0))[0].float()
        if label_map.shape[0] != len(CLASS_NAMES):
            raise ValueError(f"Teacher span count for {stem} does not match {CLASS_NAMES}")
        span_masks = [label_map[class_idx].bool() for class_idx in range(len(CLASS_NAMES))]
        if any(not mask.any() for mask in span_masks):
            raise ValueError(f"Prompt has an empty class token span for {stem}")
        class_logits = torch.stack([logits[:, mask].mean(dim=1) for mask in span_masks], dim=1)
        class_probs = torch.stack([logits[:, mask].sigmoid().mean(dim=1) for mask in span_masks], dim=1)
        if not torch.isfinite(class_logits).all() or not torch.isfinite(class_probs).all():
            raise ValueError(f"Non-finite class-span targets after masking prompt tokens for {stem}")
        best_scores, best_classes = class_probs.max(dim=1)

        candidates = []
        for query_idx in torch.where(best_scores >= confidence_floor)[0].tolist():
            cx, cy, bw, bh = [float(v) for v in pred_boxes[query_idx]]
            box = np.asarray([
                max(0.0, min(width, (cx - bw / 2) * width)),
                max(0.0, min(height, (cy - bh / 2) * height)),
                max(0.0, min(width, (cx + bw / 2) * width)),
                max(0.0, min(height, (cy + bh / 2) * height)),
            ], dtype=np.float32)
            if box[2] - box[0] < 2 or box[3] - box[1] < 2:
                continue

            active_boxes = np.asarray([b["box_xyxy"] for b in active], dtype=np.float32).reshape(-1, 4)
            deleted_boxes = np.asarray([b["box_xyxy"] for b in deleted], dtype=np.float32).reshape(-1, 4)
            active_ious = _xyxy_iou(box, active_boxes)
            deleted_ious = _xyxy_iou(box, deleted_boxes)
            active_idx = int(active_ious.argmax()) if active_ious.size else -1
            deleted_idx = int(deleted_ious.argmax()) if deleted_ious.size else -1
            active_iou = float(active_ious[active_idx]) if active_idx >= 0 else 0.0
            deleted_iou = float(deleted_ious[deleted_idx]) if deleted_idx >= 0 else 0.0

            if active_iou >= human_match_iou and active_iou >= deleted_iou:
                human_class = CLASS_NAMES.index(active[active_idx]["class_name"])
                if int(best_classes[query_idx]) != human_class:
                    totals["unmatched_or_conflict"] += 1
                    continue  # HITL label trains the correction; do not distill a wrong teacher class.
                kind = "positive"
            elif deleted_iou >= human_match_iou:
                kind = "human_deleted_negative"
            else:
                totals["unmatched_or_conflict"] += 1
                continue  # Absence of a match is not treated as human rejection.

            det = Detection(
                class_id=int(best_classes[query_idx]),
                score=float(best_scores[query_idx]),
                box_xyxy=tuple(float(v) for v in box),
            )
            candidates.append({
                "query_idx": int(query_idx),
                "kind": kind,
                "box_xyxy": box.tolist(),
                "class_logits": class_logits[query_idx].tolist(),
                "class_probs": class_probs[query_idx].tolist(),
                "score": float(best_scores[query_idx]),
                "nms_detection": det,
            })

        # Same class-agnostic NMS policy as the project decoder, while preserving raw logits.
        selected = []
        # Keep explicit human-deleted targets from being suppressed by a nearby positive.
        for kind in ("positive", "human_deleted_negative"):
            group = [c for c in candidates if c["kind"] == kind]
            nms_dets = apply_class_agnostic_nms(
                [c["nms_detection"] for c in group], iou_threshold=nms_iou
            )
            keep = {(d.class_id, d.box_xyxy, d.score) for d in nms_dets}
            selected.extend(
                c for c in group
                if (c["nms_detection"].class_id, c["nms_detection"].box_xyxy, c["nms_detection"].score) in keep
            )
        selected.sort(key=lambda c: c["score"], reverse=True)
        for c in selected:
            totals[c["kind"]] += 1
            c.pop("nms_detection")
        out_frames.append({
            "frame_stem": stem,
            "camera_id": rec["camera_id"],
            "split": "train",
            "image_path": image_path.relative_to(project_root).as_posix(),
            "image_size_wh": [width, height],
            "reviewed": True,
            "rejected": False,
            "active_human_box_count": len(active),
            "deleted_human_box_count": len(deleted),
            "targets": selected,
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "complete",
        "format": "grounding_dino_span_soft_targets_human_provenance_v2",
        "source_manifest": str(raw_logits_manifest.relative_to(project_root)),
        "hitl_store_paths": [str(p.relative_to(project_root)) for p in hitl_store_paths],
        "class_names": list(CLASS_NAMES),
        "confidence_floor": confidence_floor,
        "human_match_iou": human_match_iou,
        "nms_iou": nms_iou,
        "matching_policy": "positive_requires_reviewed_active_human_box_and_class_agreement; negative_requires_explicit_deleted_human_box; unmatched_ignored",
        "totals": totals,
        "frame_count": len(out_frames),
        "frames": out_frames,
    }
    with target_manifest_path.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
    return target_manifest_path


class CachedDinoDataset:
    """Adapter preserving Ultralytics transforms while attaching cached targets by stem."""

    def __init__(self, dataset, targets_by_stem: dict[str, dict[str, Any]]) -> None:
        self.dataset = dataset
        self.targets_by_stem = targets_by_stem

    def __len__(self) -> int:
        return len(self.dataset)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.dataset, name)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self.dataset[index]
        stem = Path(item["im_file"]).stem
        item["_kd_targets"] = {
            "has_teacher_cache": stem in self.targets_by_stem,
            **self.targets_by_stem.get(stem, {"image_size_wh": None, "targets": []}),
        }
        return item

    @staticmethod
    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
        from ultralytics.data.dataset import YOLODataset

        kd_targets = [item.pop("_kd_targets") for item in batch]
        result = YOLODataset.collate_fn(batch)
        result["kd_targets"] = kd_targets
        return result


@dataclass
class OfflineKDTrainConfig:
    weights: str = "yolo11n.pt"
    epochs: int = 60
    imgsz: int = 640
    batch: int = 8
    patience: int = 20
    workers: int = 0
    seed: int = 20261127
    warmup_epochs: float = 3.0
    cos_lr: bool = False
    lrf: float = 0.01
    lambda_cls: float = 0.5
    lambda_box: float = 1.5
    temperature: float = 2.0
    hsv_h: float = 0.005
    hsv_s: float = 0.15
    hsv_v: float = 0.15
    feature_cache_dir: Path | None = None
    feature_kd_weight: float = 0.5
    feature_fg_weight: float = 4.0


class CachedDinoLoss(v8DetectionLoss):
    """Ultralytics criterion with pickleable offline DINO KD components."""

    def __init__(self, model, kd_config: OfflineKDTrainConfig) -> None:
        super().__init__(model)
        self.kd_config = kd_config
        self.feature_feats_dir: Path | None = None
        self.feature_adapters: torch.nn.ModuleList | None = None
        if kd_config.feature_cache_dir is not None and kd_config.feature_kd_weight > 0:
            cache_root = Path(kd_config.feature_cache_dir)
            feats_dir = cache_root / "feats" if (cache_root / "feats").is_dir() else cache_root
            if not feats_dir.is_dir():
                raise FileNotFoundError(f"Teacher feature cache directory not found: {feats_dir}")
            self.feature_feats_dir = feats_dir
            in_channels = (64, 128, 256)
            if hasattr(model, "model") and len(model.model) > 0 and hasattr(model.model[-1], "cv2"):
                in_channels = tuple(seq[0].conv.in_channels for seq in model.model[-1].cv2)
            self.feature_adapters = torch.nn.ModuleList(
                [torch.nn.Conv2d(c_in, 256, kernel_size=1) for c_in in in_channels]
            ).to(self.device)

    def _compute_feature_kd_loss(self, features: list[torch.Tensor], batch: dict[str, Any]) -> torch.Tensor:
        assert self.feature_adapters is not None and self.feature_feats_dir is not None
        im_files = batch.get("im_file")
        if not im_files or len(im_files) != features[0].shape[0]:
            return features[0].sum() * 0.0

        loaded = []
        for img_path in im_files:
            feat_path = self.feature_feats_dir / f"{Path(img_path).stem}.pt"
            if not feat_path.is_file():
                raise FileNotFoundError(f"Missing cached teacher feature file: {feat_path}")
            loaded.append(torch.load(feat_path, map_location="cpu", weights_only=True))

        bboxes = batch.get("bboxes")
        batch_idx = batch.get("batch_idx")
        box_entries: list[tuple[int, float, float, float, float]] = []
        if bboxes is not None and batch_idx is not None and bboxes.numel() > 0:
            for bi, (cx, cy, bw, bh) in zip(
                batch_idx.detach().long().cpu().tolist(),
                bboxes.detach().float().cpu().tolist(),
            ):
                if bw > 0.0 and bh > 0.0:
                    box_entries.append((int(bi), float(cx), float(cy), float(bw), float(bh)))

        bsz = features[0].shape[0]
        scale_losses = []
        for scale_key, adapter, s_feat in zip(("p3", "p4", "p5"), self.feature_adapters, features[:3]):
            t_feat = torch.stack([item[scale_key] for item in loaded], dim=0).to(
                device=self.device, dtype=torch.float32
            )
            _, _, h, w = s_feat.shape
            fg_weight = torch.ones((bsz, h, w), device=self.device, dtype=torch.float32)
            for bi, cx, cy, bw, bh in box_entries:
                if 0 <= bi < bsz:
                    x1 = max(0, min(w - 1, math.floor((cx - bw / 2.0) * w)))
                    y1 = max(0, min(h - 1, math.floor((cy - bh / 2.0) * h)))
                    x2 = max(x1 + 1, min(w, math.ceil((cx + bw / 2.0) * w)))
                    y2 = max(y1 + 1, min(h, math.ceil((cy + bh / 2.0) * h)))
                    fg_weight[bi, y1:y2, x1:x2] = self.kd_config.feature_fg_weight

            s_proj = adapter(s_feat.float())
            cos_dist = 1.0 - (F.normalize(s_proj, dim=1) * F.normalize(t_feat, dim=1)).sum(dim=1)
            scale_losses.append((cos_dist * fg_weight).sum() / fg_weight.sum().clamp(min=1.0))

        return torch.stack(scale_losses).mean()

    def __call__(self, preds, batch):
        supervised_loss, items = super().__call__(preds, batch)
        parsed = self.parse_output(preds)
        kd_targets = batch.get("kd_targets", [])
        if not kd_targets:
            return supervised_loss, items

        features = parsed["feats"]
        anchor_points, stride_tensor = make_anchors(features, self.stride, 0.5)
        pred_dist = parsed["boxes"].permute(0, 2, 1).contiguous()
        pred_boxes = self.bbox_decode(anchor_points, pred_dist) * stride_tensor
        pred_scores = parsed["scores"].permute(0, 2, 1).contiguous()
        centers = anchor_points * stride_tensor
        min_stride = stride_tensor[:, 0].min()
        min_stride_mask = stride_tensor[:, 0] == min_stride
        used_by_image: list[set[int]] = [set() for _ in kd_targets]
        cls_terms, box_terms = [], []
        temp = self.kd_config.temperature

        for bi, frame_targets in enumerate(kd_targets):
            if not frame_targets.get("has_teacher_cache", False):
                continue
            source_w_h = frame_targets.get("image_size_wh")
            if source_w_h is None:
                continue
            source_w, source_h = map(int, source_w_h)
            net_h, net_w = map(int, batch["img"].shape[-2:])
            ratio = min(net_w / source_w, net_h / source_h)
            new_w, new_h = max(round(source_w * ratio), 1), max(round(source_h * ratio), 1)
            left = round((net_w - new_w) / 2 - 0.1)
            top = round((net_h - new_h) / 2 - 0.1)

            for target in frame_targets.get("targets", []):
                x1, y1, x2, y2 = map(float, target["box_xyxy"])
                teacher_box = torch.tensor(
                    [x1 * ratio + left, y1 * ratio + top, x2 * ratio + left, y2 * ratio + top],
                    device=self.device, dtype=pred_boxes.dtype,
                )
                center = (teacher_box[:2] + teacher_box[2:]) / 2
                candidates = torch.where(
                    min_stride_mask
                    & (centers[:, 0] >= teacher_box[0]) & (centers[:, 0] <= teacher_box[2])
                    & (centers[:, 1] >= teacher_box[1]) & (centers[:, 1] <= teacher_box[3])
                )[0]
                if candidates.numel() == 0:
                    candidates = torch.where(min_stride_mask)[0]
                order = torch.argsort(((centers[candidates] - center) ** 2).sum(1))
                free = [int(candidates[j]) for j in order if int(candidates[j]) not in used_by_image[bi]]
                if not free:
                    continue
                ai = free[0]
                used_by_image[bi].add(ai)
                weight = max(0.05, float(target["score"]))
                if target["kind"] == "positive":
                    teacher_logits = torch.tensor(target["class_logits"], device=self.device, dtype=pred_scores.dtype)
                    soft_target = torch.sigmoid(teacher_logits / temp)
                    cls_terms.append(
                        F.binary_cross_entropy_with_logits(pred_scores[bi, ai] / temp, soft_target, reduction="sum")
                        * (temp * temp) * weight
                    )
                    pred_box = pred_boxes[bi, ai].reshape(1, 4)
                    target_box = teacher_box.to(dtype=pred_box.dtype).reshape(1, 4)
                    iou = bbox_iou(pred_box, target_box, xywh=False, CIoU=True)
                    box_terms.append((1.0 - iou).mean() * weight)
                else:
                    cls_terms.append(
                        F.binary_cross_entropy_with_logits(
                            pred_scores[bi, ai] / temp,
                            torch.zeros_like(pred_scores[bi, ai]), reduction="sum"
                        ) * (temp * temp) * weight
                    )

        zero = pred_scores.sum() * 0.0
        kd_cls = torch.stack(cls_terms).mean() if cls_terms else zero
        kd_box = torch.stack(box_terms).mean() if box_terms else zero
        kd_weight_sum = self.kd_config.lambda_cls * kd_cls + self.kd_config.lambda_box * kd_box
        extra = dict(items)
        extra["kd_cls_loss"] = kd_cls.detach()
        extra["kd_box_loss"] = kd_box.detach()
        if self.feature_adapters is not None and self.kd_config.feature_kd_weight > 0:
            kd_feat = self._compute_feature_kd_loss(features, batch)
            kd_weight_sum = kd_weight_sum + self.kd_config.feature_kd_weight * kd_feat
            extra["kd_feat_loss"] = kd_feat.detach()
        total = supervised_loss + kd_weight_sum * pred_scores.shape[0]
        return total, extra


class CachedDinoModel(DetectionModel):
    """Top-level model class so PyTorch checkpoints can pickle and reload it."""

    kd_train_config: OfflineKDTrainConfig

    def init_criterion(self):
        return CachedDinoLoss(self, self.kd_train_config)


def _load_yolo_api():
    import ultralytics
    if ultralytics.__version__ != "8.4.220":
        raise RuntimeError(
            f"Offline DINO KD uses Ultralytics 8.4.220 internals; found {ultralytics.__version__}. "
            "Install the pinned project requirements before training."
        )
    from ultralytics.models.yolo.detect.train import DetectionTrainer
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils.loss import v8DetectionLoss
    from ultralytics.utils.metrics import bbox_iou
    from ultralytics.utils.tal import make_anchors
    return DetectionTrainer, DetectionModel, v8DetectionLoss, bbox_iou, make_anchors


def train_offline_dino_student(
    data_yaml: Path,
    output_dir: Path,
    run_name: str,
    kd_manifest_path: Path,
    *,
    config: OfflineKDTrainConfig | None = None,
) -> dict[str, Any]:
    """Train YOLO with supervised loss plus cached-box/logit KD on matched HITL frames."""
    cfg = config or OfflineKDTrainConfig()
    summary_path = output_dir / "train_summary.json"
    if summary_path.is_file():
        print(f"[SKIP] Reusing completed offline-KD Student run: {summary_path}")
        return json.loads(summary_path.read_text(encoding="utf-8"))
    refuse_partial_output_dir(output_dir, summary_path)
    kd_manifest = json.loads(kd_manifest_path.read_text(encoding="utf-8"))
    if kd_manifest.get("status") != "complete":
        raise ValueError(f"Prepared DINO target manifest is incomplete: {kd_manifest_path}")
    targets_by_stem = {r["frame_stem"]: r for r in kd_manifest.get("frames", [])}
    _load_yolo_api()  # Enforce the pinned Ultralytics version before using its internals.

    class CachedDinoTrainer(DetectionTrainer):
        def __init__(self, *args, kd_targets_by_stem, kd_config, **kwargs):
            self.kd_targets_by_stem = kd_targets_by_stem
            self.kd_config = kd_config
            super().__init__(*args, **kwargs)

        def get_model(self, cfg=None, weights=None, verbose=True):
            model = CachedDinoModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose)
            model.kd_train_config = self.kd_config
            model = self.set_model_names_for_load(model)
            if weights:
                model.load(weights)
            return model

        def build_optimizer(self, model, name="auto", lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
            optimizer = super().build_optimizer(
                model, name=name, lr=lr, momentum=momentum, decay=decay, iterations=iterations
            )
            if self.kd_config.feature_cache_dir is not None and self.kd_config.feature_kd_weight > 0:
                from ultralytics.utils.torch_utils import unwrap_model

                unwrapped = unwrap_model(model)
                if getattr(unwrapped, "criterion", None) is None:
                    unwrapped.criterion = unwrapped.init_criterion()
                adapters = getattr(unwrapped.criterion, "feature_adapters", None)
                if adapters is not None:
                    adapter_weights = [p for n, p in adapters.named_parameters() if "bias" not in n]
                    adapter_biases = [p for n, p in adapters.named_parameters() if "bias" in n]
                    for group in optimizer.param_groups:
                        pg_type = group.get("param_group")
                        if pg_type == "weight" and adapter_weights:
                            group["params"].extend(adapter_weights)
                            adapter_weights = []
                        elif pg_type == "bias" and adapter_biases:
                            group["params"].extend(adapter_biases)
                            adapter_biases = []
                    if adapter_weights:
                        base = {k: v for k, v in optimizer.param_groups[0].items() if k not in {"params", "use_muon"}}
                        base.update({"params": adapter_weights, "weight_decay": decay, "param_group": "weight"})
                        optimizer.add_param_group(base)
                    if adapter_biases:
                        base = {k: v for k, v in optimizer.param_groups[-1].items() if k not in {"params", "use_muon"}}
                        base.update({"params": adapter_biases, "weight_decay": 0.0, "param_group": "bias"})
                        optimizer.add_param_group(base)
            return optimizer

        def build_dataset(self, img_path, mode="train", batch=None):
            dataset = super().build_dataset(img_path, mode, batch)
            return CachedDinoDataset(dataset, self.kd_targets_by_stem) if mode == "train" else dataset

    device = 0 if torch.cuda.is_available() else "cpu"
    overrides = {
        "model": cfg.weights,
        "data": str(data_yaml.resolve()),
        "epochs": cfg.epochs,
        "imgsz": cfg.imgsz,
        "batch": cfg.batch,
        "patience": cfg.patience,
        "warmup_epochs": cfg.warmup_epochs,
        "cos_lr": cfg.cos_lr,
        "lrf": cfg.lrf,
        "workers": cfg.workers,
        "seed": cfg.seed,
        "device": device,
        "project": str(output_dir.resolve()),
        "name": run_name,
        "exist_ok": False,
        "pretrained": True,
        "val": True,
        "plots": True,
        "save": True,
        "amp": False,
        "rect": False,
        "multi_scale": 0.0,
        "mosaic": 0.0,
        "mixup": 0.0,
        "cutmix": 0.0,
        "copy_paste": 0.0,
        "degrees": 0.0,
        "translate": 0.0,
        "scale": 0.0,
        "shear": 0.0,
        "perspective": 0.0,
        "fliplr": 0.0,
        "flipud": 0.0,
        "hsv_h": cfg.hsv_h,
        "hsv_s": cfg.hsv_s,
        "hsv_v": cfg.hsv_v,
        "close_mosaic": 0,
    }
    trainer = CachedDinoTrainer(
        overrides=overrides, kd_targets_by_stem=targets_by_stem, kd_config=cfg
    )
    trainer.train()
    best_path = Path(trainer.best)
    if not best_path.is_file():
        raise FileNotFoundError(f"Offline-KD training did not produce best.pt: {best_path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    stable_best = output_dir / "best.pt"
    if stable_best.exists():
        raise FileExistsError(f"Preserving existing Student weights: {stable_best}")
    shutil.copy2(best_path, stable_best)
    summary = {
        "status": "complete",
        "run_name": run_name,
        "weights_init": cfg.weights,
        "best_weights": stable_best.name,
        "best_checkpoint": str(best_path.relative_to(output_dir)),
        "results_csv": str((output_dir / run_name / "results.csv").relative_to(output_dir)),
        "offline_kd": {
            "teacher_cache_manifest": str(kd_manifest_path),
            "lambda_cls": cfg.lambda_cls,
            "lambda_box": cfg.lambda_box,
            "temperature": cfg.temperature,
            "lr_schedule": {
                "warmup_epochs": cfg.warmup_epochs,
                "cos_lr": cfg.cos_lr,
                "lrf": cfg.lrf,
            },
            "human_match_policy": kd_manifest["matching_policy"],
            "target_totals": kd_manifest["totals"],
            "geometric_augmentation": "disabled_to_keep_cached_targets_aligned",
        },
        "ultralytics_version": "8.4.220",
        "metrics": trainer.metrics,
    }
    if cfg.feature_cache_dir is not None and cfg.feature_kd_weight > 0:
        summary["offline_kd"]["feature_kd"] = {
            "feature_cache_dir": str(cfg.feature_cache_dir),
            "feature_kd_weight": cfg.feature_kd_weight,
            "feature_fg_weight": cfg.feature_fg_weight,
        }
    with summary_path.open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False, default=float)
    return summary
