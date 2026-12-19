from pathlib import Path
import sys

import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import build_report_dataset_bundle as bundle

OUT = HERE / "datasets" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
CAMERAS = {
    "bogor-kab-bappenda1": ("Simpang Bappenda 1", "Train", "#286a9b"),
    "bogor-kab-bappenda3": ("Simpang Bappenda 3", "Train", "#286a9b"),
    "bogor-kab-pemda2": ("Simpang Pemda 2", "Validasi", "#b88012"),
    "bogor-kab-bappenda2": ("Simpang Bappenda 2", "Test", "#8b5aa5"),
    "bogor-kab-pdam2": ("Simpang PDAM 2", "Test", "#8b5aa5"),
}

def camera_frames():
    gold = bundle.load_all_gold_frames(bundle.PATHS)
    samples = {}
    for split in bundle.SPLITS:
        for frame in gold[split]:
            samples.setdefault(frame.camera_id, frame)
    return samples

def full_frame_split():
    samples = camera_frames()
    rois = bundle.load_roi_config(bundle.PATHS.roi_config_path)
    fig, axes = plt.subplots(2, 3, figsize=(16, 11.5))
    fig.patch.set_facecolor("#f7f9fb")
    for ax, (camera, (name, split, color)) in zip(axes.flat, CAMERAS.items()):
        frame = samples[camera]
        video = next(bundle.PATHS.videos_dir.glob(f"*{camera}*.mp4"))
        cap = cv2.VideoCapture(str(video))
        cap.set(cv2.CAP_PROP_POS_FRAMES, bundle.frame_index(frame.frame_stem))
        ok, bgr = cap.read()
        cap.release()
        if not ok:
            raise RuntimeError(f"Could not decode representative frame: {frame.frame_stem}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        ax.imshow(rgb)
        polygon = bundle.resolve_roi_polygon(rois.get(camera), w, h)
        if polygon:
            ax.add_patch(Polygon(polygon, closed=True, facecolor="#00c853", edgecolor="#00c853", alpha=.20, linewidth=2.5))
            ax.plot([p[0] for p in polygon + [polygon[0]]], [p[1] for p in polygon + [polygon[0]]], color="#00c853", lw=2.3)
        ax.set_title(f"{name}\n{split.upper()}  |  {w} × {h}", color=color, fontsize=12, weight="bold", pad=8)
        ax.axis("off")
    ax = axes.flat[-1]
    ax.axis("off")
    ax.text(.02, .95, "Legenda visual", transform=ax.transAxes, fontsize=13, weight="bold", va="top")
    ax.add_patch(plt.Rectangle((.03, .75), .18, .07, transform=ax.transAxes, color="#00c853", alpha=.55))
    ax.text(.26, .785, "Poligon = ROI yang membatasi area pengamatan", transform=ax.transAxes, fontsize=9.3, va="center")
    for y, title, desc, c in [(.59, "TRAIN", "Bappenda 1 dan Bappenda 3", "#286a9b"), (.43, "VALIDASI", "Pemda 2", "#b88012"), (.27, "TEST", "Bappenda 2 dan PDAM 2", "#8b5aa5")]:
        ax.add_patch(FancyBboxPatch((.03, y), .21, .09, transform=ax.transAxes, boxstyle="round,pad=.01", facecolor=c, edgecolor=c))
        ax.text(.135, y + .045, title, transform=ax.transAxes, ha="center", va="center", color="white", fontsize=8.5, weight="bold")
        ax.text(.29, y + .045, desc, transform=ax.transAxes, va="center", fontsize=9.2)
    ax.text(.03, .05, "Setiap aliran kamera ditetapkan utuh ke satu split.\nCitra menampilkan frame sumber penuh; overlay ROI\nmenunjukkan wilayah yang dipakai untuk crop dataset.", transform=ax.transAxes, fontsize=9, color="#37474f", linespacing=1.4)
    fig.suptitle("Titik CCTV, Frame Penuh, ROI, dan Split Dataset", fontsize=17, weight="bold", y=.99)
    fig.tight_layout(rect=(0, 0, 1, .96), h_pad=2.6, w_pad=1.0)
    path = OUT / "fig08_fullframe_kamera_roi_split.png"
    if path.exists():
        raise FileExistsError(path)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)

def split_rationale():
    fig, ax = plt.subplots(figsize=(14, 6.5))
    ax.set_xlim(0, 14); ax.set_ylim(0, 6.5); ax.axis("off")
    fig.patch.set_facecolor("#f7f9fb")
    ax.set_title("Mengapa Kelima Titik CCTV Ditempatkan pada Split Tersebut?", fontsize=16, weight="bold", pad=16)
    cards = [
        (.3, "TRAIN · 1.191 frame", "Bappenda 1 + Bappenda 3", "Kedua aliran menjadi sumber pembelajaran.\nAgregasi memuat 195 Gold, 277 koreksi\nputaran pertama, dan 719 koreksi\nputaran kedua.", "#286a9b"),
        (4.9, "VALIDASI · 345 frame", "Pemda 2", "Aliran ini dipisahkan dari train untuk\nvalidasi. Isinya 79 Gold dan 266 frame\nyang dikoreksi pada putaran kedua; tidak\ndicampur ke train.", "#b88012"),
        (9.5, "TEST · 254 frame", "Bappenda 2 + PDAM 2", "Kedua aliran ditahan untuk evaluasi akhir.\nSeluruh frame test berlabel Gold manual;\ntidak ada HITL atau pseudo-label yang\ndicampurkan ke split ini.", "#8b5aa5"),
    ]
    for x, title, cams, body, color in cards:
        ax.add_patch(FancyBboxPatch((x, 2.1), 4.2, 3.4, boxstyle="round,pad=.04,rounding_size=.1", facecolor="white", edgecolor=color, linewidth=2))
        ax.add_patch(FancyBboxPatch((x, 4.8), 4.2, .7, boxstyle="round,pad=.04,rounding_size=.1", facecolor=color, edgecolor=color))
        ax.text(x+.18, 5.15, title, fontsize=11.5, weight="bold", color="white", va="center")
        ax.text(x+.2, 4.42, cams, fontsize=11, weight="bold", color="#263238", va="center")
        ax.text(x+.2, 4.02, body, fontsize=9.7, color="#37474f", va="top", linespacing=1.5)
    ax.text(7, 1.5, "Aturan pembagian", ha="center", fontsize=11, weight="bold")
    ax.text(7, 1.05, "Split ditetapkan per ID aliran kamera, bukan dengan mengacak frame dari video yang sama ke train, validasi, dan test.", ha="center", fontsize=9.8, color="#37474f")
    ax.text(7, .43, "Batas interpretasi: koordinat Bappenda 1–3 berimpit dan perekaman dilakukan berurutan. Pemisahan ini menahan aliran kamera, tetapi tidak membuktikan generalisasi ke lokasi geografis yang sepenuhnya independen.", ha="center", fontsize=8.7, color="#6b3e2e", wrap=True)
    fig.tight_layout()
    path = OUT / "fig07_alasan_split_kamera.png"
    if path.exists():
        raise FileExistsError(path)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)

def correction_examples():
    stages = [("overlay FM pertama", "overlay koreksi pertama", "Putaran pertama"), ("overlay FM kedua", "overlay koreksi kedua", "Putaran kedua")]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.patch.set_facecolor("#f7f9fb")
    for row, (fm_dir, hitl_dir, title) in enumerate(stages):
        fm = HERE / "datasets" / "overlay" / fm_dir / "train"
        hitl = HERE / "datasets" / "overlay" / hitl_dir / "train"
        ids = sorted(p.stem for p in fm.glob("*.jpg") if (hitl / f"{p.stem}.jpg").is_file())
        if not ids:
            raise RuntimeError(f"No shared frame IDs for {title}")
        counts = []
        for stem in ids:
            n = len((fm / f"{stem}.jpg").read_bytes()) + len((hitl / f"{stem}.jpg").read_bytes())
            counts.append((n, stem))
        stem = max(counts)[1]
        for col, (folder, label) in enumerate(((fm_dir, "Proposal FM"), (hitl_dir, "Hasil koreksi manusia"))):
            ax = axes[row, col]
            ax.imshow(Image.open(HERE / "datasets" / "overlay" / folder / "train" / f"{stem}.jpg"))
            ax.set_title(f"{title} · {label}\nID frame sama: {stem}", fontsize=9.5, weight="bold")
            ax.axis("off")
    fig.suptitle("Perbandingan Proposal dan Koreksi pada Frame yang Sama", fontsize=15, weight="bold", y=.99)
    fig.tight_layout(rect=(0, 0, 1, .96), h_pad=1.6)
    path = OUT / "fig05_contoh_proposal_koreksi.png"
    if path.exists():
        raise FileExistsError(path)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    full_frame_split()
    split_rationale()
    correction_examples()
    print("Generated fig05, fig06, fig07 under", OUT)
