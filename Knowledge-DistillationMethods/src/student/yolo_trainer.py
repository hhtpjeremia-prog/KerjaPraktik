"""Dataset builder distilled dan trainer Student YOLO11n (baseline gold-only vs distilled)."""

from __future__ import annotations

import json
import csv
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch

from src.artifact_safety import refuse_partial_output_dir
from src.config import CLASS_NAMES, DEFAULT_SEED, ProjectPaths, to_relative_posix
from src.data.gold_dataset import GoldBox, GoldFrame, link_or_copy, write_yolo_data_yaml, xyxy_to_yolo_line


@dataclass
class YoloTrainConfig:
    weights: str = "yolo11n.pt"
    epochs: int = 80
    imgsz: int = 640
    batch: int = 8
    patience: int = 20
    workers: int = 0
    seed: int = DEFAULT_SEED
    warmup_epochs: float = 3.0
    cos_lr: bool = False
    lrf: float = 0.01
    resume: bool = False
    # Augmentasi fotometrik DIBATASI agar sinyal terang/warna lampu tidak rusak.
    hsv_h: float = 0.005
    hsv_s: float = 0.15
    hsv_v: float = 0.15
    fliplr: float = 0.5
    mosaic: float = 0.5
    flipud: float = 0.0
    degrees: float = 0.0
    translate: float = 0.1
    scale: float = 0.5
    shear: float = 0.0
    perspective: float = 0.0
    mixup: float = 0.0
    cutmix: float = 0.0
    copy_paste: float = 0.0
    multi_scale: float = 0.0
    # Untuk mode distilled: ulangi referensi frame gold agar bobot gold > pseudo (equivalen λ < 1).
    gold_repeat_factor: int = 2


def build_distilled_yolo_dataset(
    gold_by_split: dict[str, list[GoldFrame]],
    pseudo_manifest: dict,
    output_dir: Path,
    *,
    gold_repeat_factor: int = 2,
    project_root: Path | None = None,
) -> dict:
    """Bangun dataset YOLO `distilled` = `gold train (diulang)` + `filtered pseudo train`.

    Split `val` dan `test` 100% murni data gold manusia (tidak pernah tersentuh pseudo-label).
    """
    if pseudo_manifest.get("status") != "complete":
        raise ValueError("Pseudo manifest belum berstatus complete.")
    if gold_repeat_factor < 1:
        raise ValueError("gold_repeat_factor minimal 1.")

    root = project_root or ProjectPaths().root
    marker = output_dir / "distilled_dataset_manifest.json"
    if marker.is_file():
        print(f"[SKIP] Reusing existing distilled dataset: {marker}")
        return json.loads(marker.read_text(encoding="utf-8"))
    refuse_partial_output_dir(output_dir, marker)
    for split_name in ("train", "val", "test"):
        img_dir = output_dir / "images" / split_name
        lbl_dir = output_dir / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for stale in img_dir.glob("*.png"):
            stale.unlink()
        for stale in lbl_dir.glob("*.txt"):
            stale.unlink()
        (output_dir / "labels" / f"{split_name}.cache").unlink(missing_ok=True)

    # 1. Tulis val & test 100% dari gold
    for split_name in ("val", "test"):
        for frame in gold_by_split[split_name]:
            dst_img = output_dir / "images" / split_name / f"{frame.frame_stem}.png"
            dst_lbl = output_dir / "labels" / split_name / f"{frame.frame_stem}.txt"
            link_or_copy(frame.image_path, dst_img)
            lines = [xyxy_to_yolo_line(box, frame.width, frame.height) for box in frame.boxes]
            dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    # 2. Tulis gold train (dengan pengulangan terkontrol agar bobot gold > pseudo)
    gold_stems = {f.frame_stem for f in gold_by_split["train"]}
    gold_train_counts: Counter[str] = Counter()
    gold_written = 0
    for rep in range(gold_repeat_factor):
        suffix = "" if rep == 0 else f"__goldrep{rep}"
        for frame in gold_by_split["train"]:
            out_stem = f"{frame.frame_stem}{suffix}"
            dst_img = output_dir / "images" / "train" / f"{out_stem}.png"
            dst_lbl = output_dir / "labels" / "train" / f"{out_stem}.txt"
            link_or_copy(frame.image_path, dst_img)
            lines = [xyxy_to_yolo_line(box, frame.width, frame.height) for box in frame.boxes]
            dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            gold_written += 1
            if rep == 0:
                for b in frame.boxes:
                    gold_train_counts[b.class_name] += 1

    # 3. Tambahkan pseudo-label HANYA untuk split train yang tidak bertabrakan dengan gold
    pseudo_counts: Counter[str] = Counter()
    pseudo_written = 0
    for rec in pseudo_manifest.get("frames", []):
        if rec.get("split") != "train":
            raise ValueError(f"Pseudo-label non-train terdeteksi: {rec.get('frame_stem')}")
        stem = rec["frame_stem"]
        if stem in gold_stems:
            continue
        src_img = root / rec["image_path"]
        if not src_img.exists():
            raise FileNotFoundError(f"Gambar pseudo-label tidak ditemukan: {src_img}")
        width, height = int(rec["width"]), int(rec["height"])
        lines = []
        for det in rec.get("detections", []):
            cid = int(det["class_id"])
            cname = CLASS_NAMES[cid]
            box = GoldBox(class_name=cname, class_id=cid, box_xyxy=tuple(float(v) for v in det["box_xyxy"]))
            lines.append(xyxy_to_yolo_line(box, width, height))
            pseudo_counts[cname] += 1
        if not lines:
            continue
        dst_img = output_dir / "images" / "train" / f"{stem}.png"
        dst_lbl = output_dir / "labels" / "train" / f"{stem}.txt"
        link_or_copy(src_img, dst_img)
        dst_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
        pseudo_written += 1

    yaml_path = write_yolo_data_yaml(output_dir)
    manifest = {
        "status": "complete",
        "class_names": list(CLASS_NAMES),
        "data_yaml": to_relative_posix(yaml_path, root),
        "gold_repeat_factor": gold_repeat_factor,
        "train_gold_unique_frames": len(gold_by_split["train"]),
        "train_gold_effective_frames": gold_written,
        "train_pseudo_frames": pseudo_written,
        "val_gold_frames": len(gold_by_split["val"]),
        "test_gold_frames": len(gold_by_split["test"]),
        "gold_train_boxes_unique": {name: int(gold_train_counts[name]) for name in CLASS_NAMES},
        "pseudo_train_boxes": {name: int(pseudo_counts[name]) for name in CLASS_NAMES},
    }
    (output_dir / "distilled_dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def build_multi_source_yolo_dataset(
    gold_by_split: dict[str, list[GoldFrame]],
    output_dir: Path,
    *,
    hitl_frames: list[GoldFrame] | None = None,
    pseudo_manifest: dict | None = None,
    gold_repeat_factor: int = 2,
    hitl_repeat_factor: int = 1,
    project_root: Path | None = None,
) -> dict:
    """Bangun dataset YOLO train = Gold (diulang) + HITL (opsional) + Auto-Pseudo (opsional).

    `val` dan `test` selalu 100% murni Gold. Stem antar sumber wajib saling disjoint.
    """
    if gold_repeat_factor < 1 or hitl_repeat_factor < 1:
        raise ValueError("repeat factor minimal 1.")
    root = project_root or ProjectPaths().root
    hitl_frames = list(hitl_frames or [])
    pseudo_frames = list((pseudo_manifest or {}).get("frames", []))
    if pseudo_manifest is not None and pseudo_manifest.get("status") != "complete":
        raise ValueError("Pseudo manifest belum berstatus complete.")

    marker = output_dir / "multi_source_dataset_manifest.json"
    if marker.is_file():
        print(f"[SKIP] Reusing existing multi-source dataset: {marker}")
        return json.loads(marker.read_text(encoding="utf-8"))
    refuse_partial_output_dir(output_dir, marker)

    gold_stems = {f.frame_stem for f in gold_by_split["train"]}
    hitl_stems = {f.frame_stem for f in hitl_frames}
    pseudo_stems = {r["frame_stem"] for r in pseudo_frames}
    heldout_stems = {f.frame_stem for s in ("val", "test") for f in gold_by_split[s]}
    if gold_stems & hitl_stems:
        raise ValueError("Stem HITL bertabrakan dengan Gold train.")
    if pseudo_stems & (gold_stems | hitl_stems):
        raise ValueError("Stem pseudo-label bertabrakan dengan Gold/HITL.")
    if (hitl_stems | pseudo_stems) & heldout_stems:
        raise ValueError("Kebocoran: HITL/pseudo memuat frame val/test.")

    for split_name in ("train", "val", "test"):
        img_dir = output_dir / "images" / split_name
        lbl_dir = output_dir / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for stale in img_dir.glob("*.png"):
            stale.unlink()
        for stale in lbl_dir.glob("*.txt"):
            stale.unlink()
        (output_dir / "labels" / f"{split_name}.cache").unlink(missing_ok=True)

    def _write(frame: GoldFrame, split_name: str, out_stem: str) -> None:
        link_or_copy(frame.image_path, output_dir / "images" / split_name / f"{out_stem}.png")
        lines = [xyxy_to_yolo_line(b, frame.width, frame.height) for b in frame.boxes]
        (output_dir / "labels" / split_name / f"{out_stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )

    for split_name in ("val", "test"):
        for frame in gold_by_split[split_name]:
            _write(frame, split_name, frame.frame_stem)

    gold_counts: Counter[str] = Counter()
    hitl_counts: Counter[str] = Counter()
    pseudo_counts: Counter[str] = Counter()
    effective = {"gold": 0, "hitl": 0, "pseudo": 0}

    for rep in range(gold_repeat_factor):
        suffix = "" if rep == 0 else f"__goldrep{rep}"
        for frame in gold_by_split["train"]:
            _write(frame, "train", f"{frame.frame_stem}{suffix}")
            effective["gold"] += 1
            if rep == 0:
                gold_counts.update(b.class_name for b in frame.boxes)
    for rep in range(hitl_repeat_factor):
        suffix = "" if rep == 0 else f"__hitlrep{rep}"
        for frame in hitl_frames:
            _write(frame, "train", f"{frame.frame_stem}{suffix}")
            effective["hitl"] += 1
            if rep == 0:
                hitl_counts.update(b.class_name for b in frame.boxes)

    for rec in pseudo_frames:
        if rec.get("split") != "train":
            raise ValueError(f"Pseudo-label non-train terdeteksi: {rec.get('frame_stem')}")
        src_img = root / rec["image_path"]
        if not src_img.exists():
            raise FileNotFoundError(f"Gambar pseudo-label tidak ditemukan: {src_img}")
        width, height = int(rec["width"]), int(rec["height"])
        lines = []
        for det in rec.get("detections", []):
            cid = int(det["class_id"])
            cname = CLASS_NAMES[cid]
            box = GoldBox(class_name=cname, class_id=cid, box_xyxy=tuple(float(v) for v in det["box_xyxy"]))
            lines.append(xyxy_to_yolo_line(box, width, height))
            pseudo_counts[cname] += 1
        if not lines:
            continue
        link_or_copy(src_img, output_dir / "images" / "train" / f"{rec['frame_stem']}.png")
        (output_dir / "labels" / "train" / f"{rec['frame_stem']}.txt").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        effective["pseudo"] += 1

    yaml_path = write_yolo_data_yaml(output_dir)
    manifest = {
        "status": "complete",
        "class_names": list(CLASS_NAMES),
        "data_yaml": to_relative_posix(yaml_path, root),
        "gold_repeat_factor": gold_repeat_factor,
        "hitl_repeat_factor": hitl_repeat_factor,
        "train_gold_unique_frames": len(gold_by_split["train"]),
        "train_hitl_unique_frames": len(hitl_frames),
        "train_effective_frames": effective,
        "val_gold_frames": len(gold_by_split["val"]),
        "test_gold_frames": len(gold_by_split["test"]),
        "gold_train_boxes_unique": {n: int(gold_counts[n]) for n in CLASS_NAMES},
        "hitl_train_boxes_unique": {n: int(hitl_counts[n]) for n in CLASS_NAMES},
        "pseudo_train_boxes": {n: int(pseudo_counts[n]) for n in CLASS_NAMES},
    }
    (output_dir / "multi_source_dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def train_yolo_student(
    data_yaml: Path,
    output_dir: Path,
    *,
    run_name: str,
    config: YoloTrainConfig | None = None,
) -> dict:
    """Latih model Student YOLO11n pada `data_yaml` 2-kelas dan simpan artefak ringkas."""
    from ultralytics import YOLO

    cfg = config or YoloTrainConfig()
    device = 0 if torch.cuda.is_available() else "cpu"
    summary_path = output_dir / "train_summary.json"
    if summary_path.is_file():
        print(f"[SKIP] Reusing completed Student run: {summary_path}")
        return json.loads(summary_path.read_text(encoding="utf-8"))
    run_dir = output_dir / run_name
    resume_checkpoint = run_dir / "weights" / "last.pt"
    if cfg.resume:
        if not resume_checkpoint.is_file():
            raise FileNotFoundError(f"Cannot resume Student run; last checkpoint missing: {resume_checkpoint}")
    else:
        refuse_partial_output_dir(output_dir, summary_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(resume_checkpoint) if cfg.resume else cfg.weights)
    model.train(
        data=str(data_yaml.resolve()),
        epochs=cfg.epochs,
        imgsz=cfg.imgsz,
        batch=cfg.batch,
        patience=cfg.patience,
        warmup_epochs=cfg.warmup_epochs,
        cos_lr=cfg.cos_lr,
        lrf=cfg.lrf,
        resume=cfg.resume,
        workers=cfg.workers,
        seed=cfg.seed,
        device=device,
        project=str(output_dir.resolve()),
        name=run_name,
        exist_ok=True,
        hsv_h=cfg.hsv_h,
        hsv_s=cfg.hsv_s,
        hsv_v=cfg.hsv_v,
        fliplr=cfg.fliplr,
        flipud=cfg.flipud,
        degrees=cfg.degrees,
        translate=cfg.translate,
        scale=cfg.scale,
        shear=cfg.shear,
        perspective=cfg.perspective,
        mosaic=cfg.mosaic,
        mixup=cfg.mixup,
        cutmix=cfg.cutmix,
        copy_paste=cfg.copy_paste,
        multi_scale=cfg.multi_scale,
        verbose=True,
    )

    best_weights = output_dir / run_name / "weights" / "best.pt"
    if not best_weights.exists():
        raise FileNotFoundError(f"Bobot best.pt tidak terbentuk: {best_weights}")

    # Salin salinan stabil ke `<output_dir>/best.pt` agar mudah dirujuk skrip evaluasi.
    stable_best = output_dir / "best.pt"
    if stable_best.exists():
        raise FileExistsError(f"Preserving existing Student weights: {stable_best}")
    shutil.copy2(best_weights, stable_best)

    # Validasi cepat pada split val
    eval_model = YOLO(str(stable_best))
    val_res = eval_model.val(
        data=str(data_yaml.resolve()),
        split="val",
        imgsz=cfg.imgsz,
        batch=cfg.batch,
        device=device,
        verbose=False,
    )
    results_csv = run_dir / "results.csv"
    completed_epochs = cfg.epochs
    if results_csv.is_file():
        with results_csv.open(encoding="utf-8-sig", newline="") as handle:
            completed_epochs = sum(1 for _ in csv.DictReader(handle))
    summary = {
        "run_name": run_name,
        "weights_init": cfg.weights,
        "best_weights": stable_best.name,
        "model_size_mb": round(stable_best.stat().st_size / (1024 * 1024), 2),
        "epochs": completed_epochs,
        "epochs_configured": cfg.epochs,
        "imgsz": cfg.imgsz,
        "batch": cfg.batch,
        "lr_schedule": {
            "warmup_epochs": cfg.warmup_epochs,
            "cos_lr": cfg.cos_lr,
            "lrf": cfg.lrf,
        },
        "lr_schedule": {
            "warmup_epochs": cfg.warmup_epochs,
            "cos_lr": cfg.cos_lr,
            "lrf": cfg.lrf,
        },
        "val_overall": {
            "precision": round(float(val_res.box.mp), 4),
            "recall": round(float(val_res.box.mr), 4),
            "mAP50": round(float(val_res.box.map50), 4),
            "mAP50_95": round(float(val_res.box.map), 4),
        },
    }
    with summary_path.open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    return summary
