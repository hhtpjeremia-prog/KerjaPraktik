# Arsitektur Sistem — Distillation Pseudo-Labeling 2-Kelas (Grounding DINO-tiny → YOLO11n)

Dokumen ini menjelaskan desain arsitektur bersih untuk judul **"Pendeteksi Objek Lampu Kendaraan Tidak Standar dengan Metode Distillation Pseudo-Labeling"** dengan kontrak **2 kelas (`Standar`, `TidakStandar`)** sesuai revisi dosen.

## Diagram Alur Pipeline

```mermaid
flowchart TD
    A["1. Data CCTV & Split per Kamera<br/>(group_split.csv + roi_config.json)"] --> B["D_L: Gold Manual (2 Kelas: Standar, TidakStandar)<br/>Train 195 · Val 79 · Test 254 (Beku) · Pantulan = Background"]
    A --> C["D_U: Unlabeled Train Only<br/>(kamera bappenda1 & bappenda3, gap >= 30 frame, dedup dHash)"]

    B --> D["2. Baseline Student (Kontrol)<br/>YOLO11n dilatih HANYA di D_L"]
    B --> E["3. Fine-tune Teacher<br/>Grounding DINO-tiny (Prompt Disjoint: normal headlight / glaring dim colored lamp)"]

    E --> F{"Validation Gate (Val 79 frame)<br/>AP@50 Standar & TidakStandar lolos?"}
    F -- Tidak --> E
    F -- Ya --> G["4. Proposal Pseudo-Label pada D_U (NB06)<br/>Kalibrasi Threshold per Kelas + Class-Cap Balancing"]
    C --> G

    G --> H["4b. Audit Visual & Kurasi HITL Interaktif (NB06b)<br/>(24 sampel grid + review/edit/tambah/hapus bbox di notebook)"]
    H --> I["5. Distillation Training<br/>Student YOLO11n pada D_L (repeat 2x) + Curated Pseudo D_U"]
    B --> I

    D --> J["6. Evaluasi Ablasi di Holdout Test (254 frame)<br/>mAP@50 · P/R/F1 · Reflection-FP Audit · Ukuran (MB) · FPS"]
    E --> J
    I --> J
```

## Perbaikan Kunci Dibanding Infrastruktur Lama

| Masalah di Infra Lama (`NewStyle`) | Solusi di `Revisi-KP` |
|---|---|
| **Taksonomi 5 kelas terlalu terpecah** (Mobil/Motor + `PantulanCahaya` ikut menyeret mAP overall) | Disederhanakan sesuai revisi dosen menjadi **2 kelas (`Standar`, `TidakStandar`)** lewat mapping otomatis dari `annotations.json`. Sampel `Standar` di train naik dari 135/288 menjadi **423 box**. `PantulanCahaya` otomatis menjadi *Background* dan tetap diaudit lewat **Reflection-FP Rate**. |
| **Komponen di luar judul menumpuk** (SAM 2 per frame, ResNet18 redundan, e-means FAISS, ByteTrack line-crossing 1.482 baris) | Dipangkas total: fokus murni pada **Object Detection + Teacher→Student Distillation** (`Grounding DINO-tiny` → `YOLO11n`). Saat inferensi, hanya `YOLO11n` ringan yang berjalan. |
| **Grounding DINO kolaps di kelas `Standar`** akibat prompt tumpang tindih (`standard` vs `non-standard`) & parsing string BPE | 1) Prompt 100% disjoint (`normal headlight` vs `glaring dim colored lamp` — nol token bersama).<br/>2) **Span-level logit decoding** memakai `build_label_maps`.<br/>3) `WeightedRandomSampler` + **Validation Gate `mAP@50` per kelas**. |
| **Pseudo-label bias merusak rasio kelas (42:1)** | **High-precision threshold calibration** per kelas di `val` + **class-cap balancing** + **audit grid 24 sampel** + `gold_repeat_factor`. |
| **Bug label test 3-kelas lama** (`ground_truth/yolo/labels/*.txt` tidak sinkron dengan model) | Dataset YOLO `train`, `val`, dan `test` diekspor ulang langsung dari `annotations.json` kanonis dengan unit test otomatis. |
| **Anti-pattern kode dalam string builder `.ipynb` + 89 GB storage** | Paket Python standar (`src/`, `scripts/`, `tests/`), 100% path relatif, tanpa sampah backup. |
