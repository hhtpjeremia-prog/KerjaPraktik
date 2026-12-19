"""Fine-tuning dan inferensi Grounding DINO-tiny yang diperbaiki untuk 2 kelas lampu kendaraan.

Perbaikan inti dibanding pipeline lama (`NewStyle`):
1. Kontrak 2 kelas (`Standar`, `TidakStandar`) dengan `PantulanCahaya` sebagai background negatif.
2. Prompt 100% disjoint (`normal headlight. bright glare.`) — tanpa satu pun token bersama antar kelas.
3. Decoding span-level langsung memakai `build_label_maps` (100% selaras dengan loss training),
   menggantikan string-matching `text_labels` yang rentan kehilangan kelas `Standar`.
4. Class-balanced image sampler (`WeightedRandomSampler`) untuk kelas minoritas `Standar`.
5. CosineAnnealingLR + warmup + evaluasi mAP@50 & F1 per kelas di `val` (checkpoint dipilih dari `val mAP@50`,
   bukan raw `val_loss`) beserta gate peringatan bila ada kelas yang kolaps.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
from transformers.models.grounding_dino.modeling_grounding_dino import build_label_maps

from src.config import (
    CLASS_NAMES,
    DEFAULT_SEED,
    DINO_COMBINED_PROMPT,
    DINO_PROMPT_PHRASES,
)
from src.data.gold_dataset import GoldFrame
from src.eval.metrics import Detection, box_iou_matrix, evaluate_detections

DEFAULT_DINO_MODEL_ID = "IDEA-Research/grounding-dino-tiny"


@dataclass
class DinoTrainConfig:
    model_id: str = DEFAULT_DINO_MODEL_ID
    epochs: int = 12
    batch_size: int = 1
    grad_accum_steps: int = 4
    learning_rate: float = 3e-5
    backbone_lr_scale: float = 0.25
    weight_decay: float = 1e-2
    warmup_epochs: int = 2
    eval_every: int = 2
    early_stopping_patience: int = 4
    eval_score_threshold: float = 0.20
    nms_iou_threshold: float = 0.55
    min_class_ap50_gate: float = 0.15
    # Sesuaikan resolusi input dengan crop ROI asli (<= 640 px) agar tidak upscaling 2x
    # yang memicu VRAM paging di GPU 4 GB (default HF 800x1333 memboroskan ~4x memori).
    shortest_edge: int = 480
    longest_edge: int = 640
    freeze_text_backbone: bool = True
    seed: int = DEFAULT_SEED


class GoldDinoDataset(Dataset):
    """Dataset PyTorch untuk fine-tuning Grounding DINO dari list `GoldFrame`."""

    def __init__(self, frames: list[GoldFrame], *, horizontal_flip: bool = False) -> None:
        self.frames = frames
        self.horizontal_flip = horizontal_flip

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, index: int) -> dict:
        frame = self.frames[index]
        image = Image.open(frame.image_path).convert("RGB")
        width, height = image.size
        do_flip = self.horizontal_flip and random.random() < 0.5
        if do_flip:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        annotations = []
        for box in frame.boxes:
            x1, y1, x2, y2 = box.box_xyxy
            if do_flip:
                x1, x2 = width - x2, width - x1
            bw, bh = x2 - x1, y2 - y1
            if bw < 1.0 or bh < 1.0:
                continue
            annotations.append(
                {
                    "bbox": [x1, y1, bw, bh],
                    "category_id": box.class_id,
                    "area": bw * bh,
                    "iscrowd": 0,
                }
            )
        return {
            "frame_stem": frame.frame_stem,
            "image": image,
            "target": {"image_id": index, "annotations": annotations},
        }


def compute_balanced_sample_weights(frames: list[GoldFrame]) -> list[float]:
    """Hitung bobot sampling per frame agar frame dengan kelas minoritas muncul lebih seimbang."""
    class_counts: Counter[int] = Counter()
    for frame in frames:
        for box in frame.boxes:
            class_counts[box.class_id] += 1
    inv_freq = {cid: 1.0 / max(count, 1) for cid, count in class_counts.items()}

    weights: list[float] = []
    for frame in frames:
        if not frame.boxes:
            weights.append(0.5)
            continue
        # Bobot frame ditentukan oleh kelas paling langka yang hadir di frame tersebut.
        frame_weight = max(inv_freq.get(box.class_id, 1.0) for box in frame.boxes)
        weights.append(frame_weight)
    mean_w = sum(weights) / max(len(weights), 1)
    return [w / max(mean_w, 1e-12) for w in weights]


def decode_dino_span_detections(
    logits: torch.Tensor,
    pred_boxes: torch.Tensor,
    input_ids: torch.Tensor,
    *,
    image_width: int,
    image_height: int,
    score_threshold: float = 0.15,
    nms_iou_threshold: float = 0.55,
    num_classes: int = len(CLASS_NAMES),
) -> list[Detection]:
    """Decode output Grounding DINO memakai span token `build_label_maps` (tanpa substring parsing).

    Args:
        logits: Tensor `(1, num_queries, seq_len)` atau `(num_queries, seq_len)`.
        pred_boxes: Tensor `(1, num_queries, 4)` dalam format `cx, cy, w, h` ternormalisasi `[0, 1]`.
        input_ids: Tensor `(1, seq_len)`.
    """
    if logits.ndim == 2:
        logits = logits.unsqueeze(0)
    if pred_boxes.ndim == 2:
        pred_boxes = pred_boxes.unsqueeze(0)
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)

    label_map = build_label_maps(logits, input_ids)[0].to(logits.device, dtype=logits.dtype)
    if label_map.shape[0] != num_classes:
        raise ValueError(
            f"Jumlah segmen prompt ({label_map.shape[0]}) != jumlah kelas ({num_classes}). "
            f"Periksa DINO_COMBINED_PROMPT: {DINO_COMBINED_PROMPT!r}"
        )

    probs = logits[0].sigmoid()  # (num_queries, seq_len)
    span_lengths = label_map.sum(dim=1).clamp(min=1.0)  # (num_classes,)
    # Skor per kelas = rata-rata probabilitas token di dalam segmen kelas tersebut.
    class_scores = (probs @ label_map.T) / span_lengths.unsqueeze(0)  # (num_queries, num_classes)

    best_scores, best_classes = class_scores.max(dim=1)
    keep_mask = best_scores >= score_threshold
    if not bool(keep_mask.any()):
        return []

    kept_boxes_cxcywh = pred_boxes[0][keep_mask].detach().cpu().numpy()
    kept_scores = best_scores[keep_mask].detach().cpu().numpy()
    kept_classes = best_classes[keep_mask].detach().cpu().numpy()
    kept_probs = class_scores[keep_mask].detach().cpu().numpy()

    raw_detections: list[Detection] = []
    for box_norm, score, cid, prob_vec in zip(kept_boxes_cxcywh, kept_scores, kept_classes, kept_probs):
        cx, cy, bw, bh = box_norm
        x1 = max(0.0, min(float(image_width), (cx - bw / 2.0) * image_width))
        y1 = max(0.0, min(float(image_height), (cy - bh / 2.0) * image_height))
        x2 = max(0.0, min(float(image_width), (cx + bw / 2.0) * image_width))
        y2 = max(0.0, min(float(image_height), (cy + bh / 2.0) * image_height))
        if x2 - x1 < 2.0 or y2 - y1 < 2.0:
            continue
        raw_detections.append(
            Detection(
                class_id=int(cid),
                score=float(score),
                box_xyxy=(round(float(x1), 2), round(float(y1), 2), round(float(x2), 2), round(float(y2), 2)),
                class_probs=tuple(round(float(p), 5) for p in prob_vec),
            )
        )
    return apply_class_agnostic_nms(raw_detections, iou_threshold=nms_iou_threshold)


def apply_class_agnostic_nms(detections: list[Detection], *, iou_threshold: float = 0.55) -> list[Detection]:
    """Suppress duplikasi bbox yang tumpang tindih (termasuk konflik Standar vs TidakStandar di lampu sama)."""
    if not detections:
        return []
    ordered = sorted(detections, key=lambda d: d.score, reverse=True)
    accepted: list[Detection] = []
    for det in ordered:
        cand_arr = np.asarray([det.box_xyxy], dtype=np.float64)
        if accepted:
            acc_arr = np.asarray([a.box_xyxy for a in accepted], dtype=np.float64)
            if float(box_iou_matrix(cand_arr, acc_arr).max()) > iou_threshold:
                continue
        accepted.append(det)
    return accepted


@torch.inference_mode()
def predict_dino_on_frames(
    model,
    processor,
    frames: list[GoldFrame] | list[dict],
    *,
    device: str,
    score_threshold: float = 0.10,
    nms_iou_threshold: float = 0.55,
    root_dir: Path | None = None,
) -> dict[str, list[Detection]]:
    """Jalankan inferensi Grounding DINO dengan span decoding pada daftar frame."""
    model.eval()
    predictions: dict[str, list[Detection]] = {}
    for item in frames:
        if isinstance(item, GoldFrame):
            stem = item.frame_stem
            img_path = item.image_path
        else:
            stem = item["frame_stem"]
            p = Path(item["image_path"])
            img_path = p if p.is_absolute() else (root_dir / p if root_dir else p)

        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
            width, height = rgb.size
            inputs = processor(images=rgb, text=DINO_COMBINED_PROMPT, return_tensors="pt").to(device)
            outputs = model(**inputs)
            dets = decode_dino_span_detections(
                outputs.logits,
                outputs.pred_boxes,
                inputs["input_ids"],
                image_width=width,
                image_height=height,
                score_threshold=score_threshold,
                nms_iou_threshold=nms_iou_threshold,
            )
        predictions[stem] = dets
    return predictions


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_grounding_dino_teacher(
    train_frames: list[GoldFrame],
    val_frames: list[GoldFrame],
    output_dir: Path,
    *,
    config: DinoTrainConfig | None = None,
) -> dict:
    """Fine-tune Grounding DINO-tiny di split `train` gold dan pilih checkpoint dari `val mAP@50`."""
    cfg = config or DinoTrainConfig()
    summary_path = output_dir / "teacher_summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if not (output_dir / "best_checkpoint").exists():
            raise FileNotFoundError(f"Summary exists but best checkpoint is missing: {output_dir}")
        print(f"[SKIP] Reusing completed Teacher run: {summary_path}")
        return summary
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Preserving existing incomplete Teacher artifacts in {output_dir}; use a new output directory."
        )
    _seed_everything(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if not train_frames or not val_frames:
        raise ValueError("Fine-tuning Teacher membutuhkan frame gold train dan val yang tidak kosong.")

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / "best_checkpoint"

    processor = AutoProcessor.from_pretrained(cfg.model_id)
    processor.image_processor.size = {
        "shortest_edge": int(cfg.shortest_edge),
        "longest_edge": int(cfg.longest_edge),
    }
    model = AutoModelForZeroShotObjectDetection.from_pretrained(cfg.model_id).to(device)

    # Validasi awal: pastikan prompt disjoint terpetakan ke tepat 5 segmen di tokenizer.
    probe_ids = processor.tokenizer(text=DINO_COMBINED_PROMPT, return_tensors="pt")["input_ids"]
    probe_map = build_label_maps(torch.zeros((1, 1, probe_ids.shape[1])), probe_ids)[0]
    if probe_map.shape[0] != len(CLASS_NAMES):
        raise RuntimeError(
            f"Tokenizer memetakan prompt ke {probe_map.shape[0]} kelas, diharapkan {len(CLASS_NAMES)}."
        )

    if cfg.freeze_text_backbone:
        for param in model.model.text_backbone.parameters():
            param.requires_grad = False

    backbone_params, head_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "backbone" in name:
            backbone_params.append(param)
        else:
            head_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": head_params, "lr": cfg.learning_rate},
            {"params": backbone_params, "lr": cfg.learning_rate * cfg.backbone_lr_scale},
        ],
        weight_decay=cfg.weight_decay,
    )

    def lr_lambda(epoch_idx: int) -> float:
        if epoch_idx < cfg.warmup_epochs:
            return float(epoch_idx + 1) / max(cfg.warmup_epochs, 1)
        progress = (epoch_idx - cfg.warmup_epochs) / max(cfg.epochs - cfg.warmup_epochs, 1)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    train_dataset = GoldDinoDataset(train_frames, horizontal_flip=True)
    sample_weights = compute_balanced_sample_weights(train_frames)
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(train_frames),
        replacement=True,
    )

    def collate_fn(batch: list[dict]) -> dict:
        image_inputs = processor.image_processor(
            images=[item["image"] for item in batch],
            annotations=[item["target"] for item in batch],
            return_tensors="pt",
        )
        labels = [
            {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in lbl.items()}
            for lbl in image_inputs.pop("labels")
        ]
        text_inputs = processor.tokenizer(
            text=[DINO_COMBINED_PROMPT] * len(batch),
            padding=True,
            return_tensors="pt",
        )
        merged = {**image_inputs, **text_inputs}
        return {"inputs": {k: v.to(device) for k, v in merged.items()}, "labels": labels}

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        sampler=sampler,
        collate_fn=collate_fn,
    )
    val_targets = {
        frame.frame_stem: [(b.class_id, b.box_xyxy) for b in frame.boxes] for frame in val_frames
    }

    history: list[dict] = []
    best_val_map50 = -1.0
    best_val_metrics: dict | None = None
    best_epoch = 0
    stale_evals = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        steps = 0

        for step, batch in enumerate(train_loader, start=1):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                output = model(**batch["inputs"], labels=batch["labels"])
                loss = output.loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Loss non-finite pada epoch {epoch} step {step}: {loss.item()}")

            scaler.scale(loss / cfg.grad_accum_steps).backward()
            if step % cfg.grad_accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm=1.0
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            total_loss += float(loss.detach().cpu())
            steps += 1

        scheduler.step()
        avg_train_loss = total_loss / max(steps, 1)
        row: dict = {
            "epoch": epoch,
            "lr": round(optimizer.param_groups[0]["lr"], 8),
            "train_loss": round(avg_train_loss, 4),
            "val_mAP50": None,
            "val_f1_macro": None,
        }

        should_eval = (epoch % cfg.eval_every == 0) or (epoch == cfg.epochs)
        if should_eval:
            val_preds = predict_dino_on_frames(
                model,
                processor,
                val_frames,
                device=device,
                score_threshold=0.05,
                nms_iou_threshold=cfg.nms_iou_threshold,
            )
            val_metrics = evaluate_detections(
                val_preds,
                val_targets,
                score_thresholds=cfg.eval_score_threshold,
            )
            val_map50 = val_metrics["overall"]["mAP50"]
            val_f1 = val_metrics["overall"]["f1_macro"]
            row["val_mAP50"] = val_map50
            row["val_f1_macro"] = val_f1
            print(
                f"[Teacher DINO] epoch {epoch:02d}/{cfg.epochs} | "
                f"train_loss={avg_train_loss:.3f} | val_mAP50={val_map50:.4f} | val_F1={val_f1:.4f}"
            )
            if val_map50 > best_val_map50:
                best_val_map50 = val_map50
                best_val_metrics = val_metrics
                best_epoch = epoch
                stale_evals = 0
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(checkpoint_dir)
                processor.save_pretrained(checkpoint_dir)
            else:
                stale_evals += 1
                if stale_evals >= cfg.early_stopping_patience:
                    print(f"[Teacher DINO] Early stopping di epoch {epoch} (best epoch {best_epoch}).")
                    history.append(row)
                    with (output_dir / "train_progress.jsonl").open("a", encoding="utf-8") as log_f:
                        log_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    break
        else:
            print(f"[Teacher DINO] epoch {epoch:02d}/{cfg.epochs} | train_loss={avg_train_loss:.3f}")

        history.append(row)
        with (output_dir / "train_progress.jsonl").open("a", encoding="utf-8") as log_f:
            log_f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if device == "cuda":
            torch.cuda.empty_cache()

    if best_val_metrics is None:
        raise RuntimeError("Training Teacher tidak menghasilkan evaluasi validation.")

    collapsed_classes = [
        item["class_name"]
        for item in best_val_metrics["per_class"]
        if item["ap50"] < cfg.min_class_ap50_gate
    ]
    gate_passed = len(collapsed_classes) == 0

    summary = {
        "model_id": cfg.model_id,
        "prompt_phrases": list(DINO_PROMPT_PHRASES),
        "combined_prompt": DINO_COMBINED_PROMPT,
        "device": device,
        "best_epoch": best_epoch,
        "best_val_mAP50": best_val_map50,
        "val_metrics": best_val_metrics,
        "validation_gate": {
            "min_class_ap50_gate": cfg.min_class_ap50_gate,
            "passed": gate_passed,
            "collapsed_classes": collapsed_classes,
        },
        "history": history,
    }
    with summary_path.open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    return summary
