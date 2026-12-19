# Flowchart Offline Distillation ? Revisi-KP (Gemini + Implementasi Aktual)

Dokumen ini mencatat alur yang sudah diterapkan untuk Teacher Grounding DINO v3 ? Student YOLO11n, sekaligus membedakan cache yang sudah ada dari format yang akan dipakai jika ekspor baru dibuat. Data test tetap holdout dan tidak dipakai untuk training atau cache distilasi.

## Flowchart aktual

```mermaid
flowchart TD
    subgraph DATA[Data dan kurasi]
        VIDEO[Video CCTV] --> CLEAN[Cleaning, ROI, deduplikasi, sampling]
        CLEAN --> GOLD[Gold train / val]
        CLEAN --> TEST[Gold test holdout]
        CLEAN --> HITL[HITL v1 dan v2: train reviewed]
        CLEAN --> HITLVAL[HITL v2 val]
        STORE[HITL store: active box, deleted box, rejected frame, provenance] --> HITL
        STORE --> HITLVAL
    end

    subgraph TEACHER[NB06e ? Teacher v3 dan cache]
        GOLD --> TTRAIN[Fine-tune dari checkpoint Teacher v2]
        HITL --> TTRAIN
        GOLD --> VAL[Validasi Teacher: Gold val + HITL v2 val]
        HITLVAL --> VAL
        TTRAIN --> CKPT[Teacher v3 best checkpoint]
        VAL --> CKPT
        CKPT --> RAWINF[Inferensi sekali pada HITL train]
        HITL --> RAWINF
        RAWINF --> RAW[(996 frame train-only: logits 900?256, pred_boxes 900?4, input_ids)]
        RAW --> RAWM[Manifest: prompt persis, checkpoint, class order, split]
    end

    subgraph VERIFY[NB06e2 ? Verifikasi cache sebelum NB07]
        RAW --> DECODE[Decode pred_boxes dan span token]
        HITL --> OVERLAY[Overlay box Teacher, HITL aktif/hapus, crop asli]
        DECODE --> OVERLAY
        DECODE --> PROC[Proyeksi ke canvas AutoProcessor dan area padding]
        PROC --> HUMAN[Inspeksi visual posisi box]
        OVERLAY --> HUMAN
    end

    subgraph PREP[NB07 PREP ? Target distilasi offline]
        RAW --> SPAN[Pemetaan token berdasarkan delimiter prompt]
        SPAN --> AGG[Mean logit per kelas untuk target KD]
        SPAN --> PROB[Mean sigmoid per kelas untuk confidence dan kelas prediksi]
        PROB --> FILTER[Confidence floor 0.20 + NMS 0.55]
        FILTER --> JOIN[Join ke frame reviewed HITL train]
        HITL --> JOIN
        JOIN --> DECIDE{Bukti manusia untuk query Teacher?}
        DECIDE -->|Active box IoU ? 0.50 dan kelas sama| POS[Target positif: soft class target + teacher box]
        DECIDE -->|Active box cocok, kelas beda| IGNORE[Diabaikan untuk KD; label manusia tetap masuk supervised]
        DECIDE -->|Explicit deleted box IoU ? 0.50| NEG[Target negatif: class target 0; tanpa box loss]
        DECIDE -->|Tidak cocok atau ambigu| IGNORE
        STORE --> DECIDE
        STORE --> REJECT[Frame-level rejected dikeluarkan dari KD]
    end

    subgraph STUDENT[NB07 TRAIN ? YOLO11n]
        GOLD --> SUPDATA[Supervised dataset: Gold + HITL v1/v2 + pseudo D_U2]
        HITL --> SUPDATA
        SUPDATA --> IMAGE[Citra penuh masuk ke YOLO]
        IMAGE --> FWD[YOLO forward: dense grid multi-skala]
        SUPDATA --> SUP[Supervised YOLO loss dari label .txt]
        FWD --> SUP
        POS --> MATCH[Matching spasial tetap: pusat grid stride minimum di dalam box Teacher; pilih titik bebas terdekat]
        NEG --> MATCH
        FWD --> KDCLS[KD class: BCE-with-logits bertemperatur, T=2]
        MATCH --> KDCLS
        FWD --> KDBOX[KD box: CIoU berbobot confidence Teacher]
        MATCH --> KDBOX
        SUP --> TOTAL[L = L_supervised + 0.5 L_KD-cls + 1.5 L_KD-box]
        KDCLS --> TOTAL
        KDBOX --> TOTAL
        TOTAL --> BACK[Backward memperbarui Student]
        BACK --> FWD
        GOLDONLY[Gold tanpa cache Teacher] --> NO_CACHE[has_teacher_cache = False]
        NO_CACHE --> SUPONLY[Supervised loss saja; tidak ada KD]
        SUP --> SUPONLY
    end

    subgraph EVAL[NB08 dan NB09]
        GOLD --> SVAL[Val memilih checkpoint Student]
        SVAL --> REPORT[NB08 evaluasi Teacher v1/v2/v3 dan Student kontrol HITL, supervised matched baseline, dan KD pada test holdout]
        REPORT --> VIDEOOUT[NB09 inferensi video dan dashboard]
    end
```

## Pemetaan prompt dan tensor cache

Prompt yang tercatat pada manifest adalah:

```text
normal headlight. glaring dim colored lamp.
```

Tokenizer checkpoint menghasilkan span kelas Standar `normal`, `head`, `##light` dan span TidakStandar `glaring`, `dim`, `colored`, `lamp`. Token titik serta `[CLS]`/`[SEP]` bukan bagian skor kelas. Untuk setiap kelas, PREP menghitung dua ringkasan yang berbeda:

- **Mean logits mentah** dipakai sebagai target soft KD setelah sigmoid dan temperatur.
- **Mean sigmoid probabilities** dipakai untuk confidence floor serta pilihan kelas query.

Sampel `.pt` cache yang sudah ada diperiksa: `logits (900, 256)`, `pred_boxes (900, 4)`, dan `input_ids (11,)`. Cache 996 frame memiliki split `train` saja. Cache saat ini belum menyimpan `orig_size_wh` atau `image_path` di dalam `.pt`; ukuran dan path sumber diperoleh lewat HITL store. Ekspor baru NB06e menyimpan metadata ukuran `[width, height]` dan path gambar. Cache yang sudah ada tidak diubah.

## Aturan matching dan loss

- **Positive KD:** query Teacher harus cocok dengan box HITL aktif pada IoU minimal `0.50`, dan kelas Teacher harus sama dengan kelas HITL.
- **Negative KD:** hanya query yang cocok dengan box yang secara eksplisit ditandai `deleted`; tidak ada negative yang disimpulkan hanya karena tidak menemukan anotasi.
- **Konflik atau tidak cocok:** diabaikan untuk KD. Label Gold/HITL tetap memberi supervised loss.
- **Frame ditolak:** dikeluarkan dari PREP KD.
- **Matching ke YOLO:** memakai pusat grid dari stride terkecil yang berada di dalam box Teacher, lalu memilih titik grid bebas terdekat. Matching ini tidak bergantung pada IoU box prediksi Student pada epoch awal.
- **Loss:** BCE-with-logits bertemperatur untuk kelas, CIoU berbobot confidence Teacher untuk box positif, dan supervised YOLO loss dari label manusia. Box yang dihapus manusia hanya memberi KD class-negative.
- **Augmentasi:** augmentasi geometri dimatikan untuk eksperimen KD agar cache box tetap selaras; augmentasi fotometrik HSV tetap aktif. Letterbox diterapkan konsisten saat target dipetakan ke batch Student.
- **Jadwal LR agar ablasi adil:** Student baseline A, kontrol B, dan distilled C memakai 60 epoch, batch 8, warmup linear 3 epoch, lalu decay linear (`cos_lr=False`, `lrf=0.01`). NB07 memeriksa `args.yaml` baseline sebelum menjalankan B/C.

Metode ini adalah offline knowledge distillation karena target logits/box Teacher yang dicache ikut memberi loss Student, berdampingan dengan supervised loss. Ini bukan KL divergence: implementasi KD kelas memakai BCE-with-logits terhadap soft target sigmoid Teacher.

## Status notebook dan hasil

| Tahap | Isi | Status / efek rerun |
|---|---|---|
| NB06e | Train Teacher v3 lalu ekspor raw cache HITL train | Teacher v3 dan 996 cache selesai. Manifest lengkap dipakai ulang; cache parsial tidak ditimpa. |
| NB06e2 | Overlay crop asli, box HITL, box Teacher, dan canvas AutoProcessor | Verifikasi visual koordinat/padding; output disimpan pada folder run unik. Periksa figur sebelum NB07. |
| NB07 Run A | Student baseline Gold | Checkpoint baseline yang sudah ada dipakai apa adanya. |
| NB07 Run B | Kontrol supervised Gold + HITL v1/v2 | Training output lengkap dipakai ulang; output parsial menyebabkan proses berhenti. |
| NB07 Run C | Gold + HITL + pseudo D_U2 dan KD Teacher v3 | PREP membuat cache target turunan; training output lengkap dipakai ulang, output parsial tidak ditimpa. |
| NB08 | Perbandingan model pada test holdout | Tabel/figur lengkap dipakai ulang; test tidak masuk training. |
| NB09 | Video inference dan dashboard | Manifest video lengkap dipakai ulang; folder parsial tidak ditimpa. |

NB06f menyimpan visual audit di folder dengan ID run unik di `outputs/nb06f_visual_audit/`; hasil run baru tidak menimpa folder run sebelumnya dan boleh dibuang jika tidak diperlukan.

**Catatan Jupyter:** menjalankan cell akan mengganti output cell yang tersimpan di notebook. Perlindungan artefak file tidak menjamin output cell tetap identik; cell deterministik yang melewati hasil lengkap biasanya menampilkan kembali ringkasan yang sama.

## Batas yang belum divalidasi

- Notebook Run KD pertama gagal karena class model lokal tidak bisa di-pickle; audit `results.csv` juga menemukan loss NaN akibat agregasi logits ikut membaca token padding. Perbaikan memakai class model/loss level modul, agregasi hanya pada token span valid, PREP cache versi baru, dan output terpisah `outputs/student_distilled_yolo11n_kd_v2/`. Artefak parsial lama di `outputs/student_distilled_yolo11n/` dipertahankan. Smoke training 1 epoch pada subset kecil berhasil dengan semua loss finite; training final belum dijalankan.
- Overlay NB06e2 perlu dilihat langsung untuk memastikan posisi box pada crop dan canvas AutoProcessor.
- Ambang confidence `0.20`, IoU `0.50`, temperatur `2`, dan bobot `0.5/1.5` adalah konfigurasi eksperimen saat ini, bukan klaim parameter optimal.
- Cache logits tidak mencakup Gold-only frame; itu memang jalur supervised-only, bukan kekurangan cache.
