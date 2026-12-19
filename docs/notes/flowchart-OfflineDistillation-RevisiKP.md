# Flowchart Offline Distillation — Revisi-KP

Dokumen ini menggambarkan rancangan offline distillation untuk pasangan **Teacher Grounding DINO v3** dan **Student YOLO11n**, dengan label Gold/HITL sebagai supervisi manusia.

## Alur utama

```mermaid
flowchart TD
    subgraph PREP[Persiapan data — sampling dan kurasi yang sudah ada]
        V[Video CCTV] --> F[Frame train terpilih]
        F --> G[Gold train + label manusia]
        F --> H[HITL train: proposal Teacher ditinjau/dikoreksi manusia]
        H --> Y[Label HITL final]
        H --> X[Gambar HITL train]
    end

    subgraph TEACHER[NB06e — Teacher v3 dan cache target, dikerjakan sebelum Student]
        G --> TT[Fine-tune Teacher v3]
        Y --> TT
        TV[Gold val + HITL v2 val] --> CK[Pilih checkpoint Teacher v3]
        TT --> CK
        X --> INFER[Inferensi Teacher v3 yang sudah dibekukan]
        CK --> INFER
        INFER --> CACHE[(Simpan per frame: logits token/query + pred_boxes + prompt/token mapping)]
    end

    subgraph STUDENT[NB07 — training Student offline]
        IMG[Gambar train: Gold + HITL + pseudo yang diizinkan] --> YOLO[Student YOLO11n forward]
        YOLO --> SP[Prediksi kelas + bounding box Student]
        Y --> SUP[Target manusia Gold/HITL]
        G --> SUP
        SP --> MATCH[Cocokkan deteksi Teacher dan Student]
        CACHE --> MATCH
        SUP --> PRIORITY[Label manusia mengatasi konflik Teacher]
        MATCH --> PRIORITY
        SP --> LSUP[Supervised detection loss YOLO]
        SUP --> LSUP
        PRIORITY --> LKD[Distillation loss pada prediksi yang cocok dan valid]
        LSUP --> TOTAL[Total loss = supervised loss + λ × distillation loss]
        LKD --> TOTAL
        TOTAL --> BACK[Backpropagation memperbarui bobot Student saja]
        BACK --> YOLO
    end

    subgraph EVAL[Evaluasi — terpisah dari training]
        VAL[Val: Gold val + HITL v2 val] --> SELECT[Pilih/kalibrasi Student]
        TEST[Test holdout beku] --> FINAL[Evaluasi akhir NB08 saja]
    end
```

## Apa yang masuk ke mana

| Artefak | Peran |
|---|---|
| Gambar train | Input forward pass Student |
| Label Gold/HITL final | Target supervised detection loss |
| Logits mentah Teacher v3 dan `pred_boxes` yang disimpan | Target tambahan untuk distillation loss setelah pemetaan kelas dan pencocokan box |
| Label val | Validasi/pemilihan checkpoint; tidak menghasilkan gradien training |
| Data test | Evaluasi akhir saja; tidak dipakai melatih Teacher/Student, membuat target training, atau memilih checkpoint |

## Aturan koreksi HITL

- Teacher target hanya memberi sinyal distilasi setelah deteksinya bisa dipasangkan dengan prediksi Student.
- Jika manusia mengubah kelas/box, menambahkan objek, atau menghapus proposal, label HITL menjadi acuan. Proposal Teacher yang bertentangan tidak boleh dipaksakan sebagai target.
- Proposal Teacher yang cocok dan tidak bertentangan dapat memberi sinyal distilasi tambahan.
- Frame Gold/HITL yang tidak memiliki cache Teacher tetap dapat digunakan dengan supervised loss saja.

## Batas implementasi yang belum ditetapkan

Diagram ini menetapkan arsitektur konseptual, bukan rumus final. Grounding DINO menghasilkan skor per token/span dan box per query; YOLO menghasilkan prediksi deteksi dalam representasi berbeda. Karena itu:

1. Tentukan pemetaan token/span Grounding DINO menjadi dua kelas proyek.
2. Tentukan cara mencocokkan box/query Teacher dengan prediksi Student (misalnya IoU matching dengan aturan kelas).
3. Tentukan bentuk distillation loss dan bobot `λ`; jangan menganggap softmax-KL klasifikasi langsung cocok untuk output detector ini.
4. Simpan metadata prompt, preprocessing, ukuran gambar, dan versi checkpoint agar target dapat direproduksi.

**Definisi metode:** alur ini menjadi offline knowledge distillation jika target Teacher yang dicache benar-benar dipakai NB07 dalam loss Student. Jika logits hanya diubah menjadi label kelas/box keras lalu dipakai sebagai anotasi biasa, alurnya adalah pseudo-labeling dengan koreksi HITL.
