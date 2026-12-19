# Blueprint Presentasi Seminar Hasil Kerja Praktek (Standar Big-3 Consulting)

---

## Bagian 1: Sistem Desain & Palet Warna (Anti-AI-Slop Guardrails)

Gunakan spesifikasi visual berikut sebagai instruksi wajib bagi *agent* pembuat slide agar hasil akhir terlihat seperti dek konsultasi manajemen tingkat eksekutif (McKinsey/BCG), bukan template generatif AI:

### 1. Palet Warna Fungsional (Aturan Proporsi 60-30-10)

* **Primary Ground (60% — Latar Mayoritas Slide):** Warm Alabaster `#F8F7F4` dan Pure Paper `#FFFFFF`. *(Wajib digunakan pada Slide 2 hingga Slide 11 untuk keterbacaan proyektor tinggi).*
* **Structural Primary / Dark Ground (30% — Teks Utama & Slide Pembuka/Penutup):** Deep Prussian Ink `#10243E`. *(Hanya digunakan sebagai latar penuh pada Slide 1 dan Slide 12).*
* **Functional Pop Accent (10% — Garis Aksen, Angka Sorotan, Pemisah):** Signal Amber `#C86D1F`.
* **Semantic Data Colors (Khusus Grafik & Kotak Anotasi):**
* Kelas 0 (`Standar`): Forest Emerald `#1E6B52`
* Kelas 1 (`TidakStandar`): Crimson Alert `#B83227`
* Split `Train` / `Validasi` / `Test`: Prussian `#10243E` / Amber `#C86D1F` / Muted Plum `#6B4C7A`


* **Neutral Typography & Hairlines:** Charcoal Body `#2D3748`, Muted Caption `#5A6577`, Garis Pembatas Tipis (1px) `#DCE1E7`.

### 2. Tipografi & Aturan Tata Letak (Anti-Slop Rules)

* **Pasangan Font:** `Plus Jakarta Sans` (Bold/ExtraBold untuk *Action Title* & angka besar) + `Inter` (Regular/Medium untuk isi) + `JetBrains Mono` (khusus parameter teknis seperti `dHash`, `SSIM`, dan format `.txt` YOLO).
* **Batas Kepadatan Teks:** Maksimal **40–50 kata per slide**. Gunakan frasa padat (*fragment grammar*), dilarang menulis paragraf naratif panjang di dalam kotak.
* **Larangan Pola Web/AI Generik:**
* Dilarang memakai *background* gelap/neon pada seluruh slide.
* Dilarang memakai *pill badge* (label oval warna-warni seperti `"TAHAP 01"`), *gradient text*, *drop shadow* tebal, atau *border* kartu berwarna tebal di sisi kiri/atas.
* Setiap slide wajib memiliki **1 elemen dominan** (angka besar, diagram alur, matriks perbandingan, atau grafik batang) dengan minimal **35–40% ruang kosong (whitespace)**.



---

## Bagian 2: Urutan Slide Deck (12 Slide — Alur SCR & Pyramid Principle)

### Slide 1: Halaman Judul (Cover Slide)

* **Layout:** Editorial Left-Aligned (Latar Gelap `#10243E`, garis aksen vertikal `#C86D1F`).
* **Kicker:** SEMINAR HASIL KERJA PRAKTEK — SM234701
* **Judul Utama:** Penyusunan Dataset Citra Lampu Kendaraan Malam Hari Berbasis Anotasi Human-in-the-Loop dan Deduplikasi dHash–SSIM dari Rekaman CCTV Lalu Lintas
* **Metadata Penyusun:**
* **Jeremia Hasiholan Hutapea** (NRP 5002231171) — Departemen Matematika, FSAD ITS
* **Instansi:** Dinas Komunikasi dan Informatika Kabupaten Bogor (Bidang Persandian dan Statistik)
* **Pembimbing:** Dr. Budi Setiyono, S.Si., M.T. (ITS) & Ananto Prasetyo, S.T., M.I.R. (Diskominfo Kab. Bogor) | 2026



---

### Slide 2: Ringkasan Eksekutif (Executive Summary — Kerangka SCR)

* **Action Title:** Pipeline HITL dan dHash–SSIM menghasilkan 1.790 frame teraudit bebas kebocoran data dari 67.790 frame CCTV mentah
* **Layout:** Split Horizontal — Atas: 3 Blok Alur SCR (*Situation–Complication–Resolution*); Bawah: 3 Angka Metrik Utama (*Stat Row*).
* **Konten Utama:**
* **Situation:** Diskominfo Kab. Bogor memiliki rekaman CCTV ATCS malam hari (5 titik kamera, 67.790 frame) yang belum terstruktur untuk analitika visual.
* **Complication:** Dominasi frame statis berulang, pendaran cahaya malam (*glare* & pantulan aspal), serta mahalnya pelabelan manual berisiko menurunkan kualitas dataset.
* **Resolution:** Pemangkasan latar via Polygon ROI, deduplikasi dua tahap (`dHash` + `SSIM`), akselerasi label `Grounding DINO-tiny` dengan koreksi manusia (HITL), dan pemisahan split berbasis ID kamera.


* **Sorotan Angka (Hero Metrics):**
* **1.790 Frame** terkurasi (reduksi 97,4% dari frame mentah)
* **16.894 Bounding Box** dalam format YOLO 2-kelas
* **0% Kebocoran Split** dengan isolasi *Test* 100% manual



---

### Slide 3: Konteks Instansi & Batasan Ruang Lingkup

* **Action Title:** Pekerjaan berfokus pada rekayasa tata kelola dataset visual teraudit untuk mendukung analitika data non-tradisional Diskominfo
* **Layout:** Two-Column Asymmetric Split (40% Konteks Instansi / 60% Matriks In-Scope vs Out-of-Scope).
* **Konten Utama:**
* **Peran Unit Penempatan (Bidang Persandian & Statistik):**
* Bertindak sebagai Walidata Daerah dalam ekosistem Satu Data Kabupaten Bogor.
* Mengeksplorasi rekaman CCTV ATCS sebagai sumber data kuantitatif objektif.


* **Batasan Ruang Lingkup Tugas Khusus:**
* **Termasuk (In-Scope):** Akuisisi HLS tanpa re-encode, Polygon ROI, sampling deterministik, anotasi 2-kelas (`Standar` vs `TidakStandar`), dan ekspor label `.txt` YOLO.
* **Di Luar Lingkup (Out-of-Scope):** Pelatihan/evaluasi model detektor akhir, pelacakan kendaraan (*tracking*), dasbor *real-time*, serta penentuan kepatuhan hukum lalu lintas.





---

### Slide 4: Tiga Hambatan Teknis pada Data CCTV Lalu Lintas Malam Hari

* **Action Title:** Penyusunan dataset malam hari terkendala derau optik aspal, redundansi kamera statis, dan risiko kebocoran evaluasi
* **Layout:** 3-Column Structured Problem Matrix (Tanpa kartu berborder tebal; gunakan nomor besar `#C86D1F` dan garis pemisah tipis).
* **Konten Utama:**
* **01 | Derau Optik & Pantulan Aspal:** Kontras tinggi lampu depan memicu *glare* dan pantulan cahaya di permukaan aspal yang menyerupai objek lampu asli.
* **02 | Redundansi Frame Kamera Statis:** Dari 67.790 frame rekaman malam, mayoritas frame berurutan nyaris identik, sementara kejadian lampu tidak standar muncul sesaat.
* **03 | Biaya Anotasi & Kebocoran Split:** Pelabelan manual penuh memakan waktu lama, sedangkan pemisahan acak per frame berisiko membocorkan latar identik ke data uji.



---

### Slide 5: Arsitektur Pipeline Penyusunan Dataset End-to-End

* **Action Title:** Enam tahapan terintegrasi menjamin keterlacakan data dari aliran video mentah hingga paket siap latih YOLO
* **Layout:** Horizontal Process Flow Diagram (6 simpul berurutan dengan cabang mekanisme *Retensi Manual* dan *Isolasi Test*).
* **Konten Utama:**
1. **Akuisisi HLS:** 5 aliran CCTV malam (2 Okt 2026, 18.57–19.44 WIB) via FFmpeg *stream copy*.
2. **Polygon ROI:** Masking area non-jalan & *crop* maksimal `640px`.
3. **Sampling & Deduplikasi:** *Stratified seed* tetap + filter `dHash` & `SSIM` + retensi kejadian langka.
4. **Anotasi 3-Tahap:** 528 *Gold Awal* → proposal `Grounding DINO` (2 putaran) → koreksi HITL.
5. **Camera-Group Split:** Pemisahan ketat berdasarkan ID kamera (`Train`, `Validasi`, `Test`).
6. **Verifikasi & Ekspor:** Audit integritas pasangan citra–label `.txt` dan `data.yaml`.



---

### Slide 6: Akuisisi Video & Pembatasan Area Pengamatan (Polygon ROI)

* **Action Title:** Lima titik kamera ATCS menghasilkan 67.790 frame yang difokuskan ke badan jalan menggunakan poligon ROI
* **Layout:** Split (Kiri: Tabel Spesifikasi 5 Kamera ATCS; Kanan: Visualisasi Perbandingan Frame Penuh vs Masking Polygon ROI).
* **Konten Utama (Tabel Data):**
* **Simpang Bappenda 1 (`Train`):** `704×576` | 15.000 frame | 600,0 dtk
* **Simpang Bappenda 3 (`Train`):** `640×480` | 15.000 frame | 600,0 dtk
* **Simpang Pemda 2 (`Validasi`):** `640×480` | 7.840 frame | 313,6 dtk
* **Simpang Bappenda 2 (`Test`):** `640×480` | 15.000 frame | 600,0 dtk
* **Simpang PDAM 2 (`Test`):** `640×360` | 14.950 frame | 600,0 dtk


* **Poin Teknis ROI:** Piksel di luar poligon jalan di-mask hitam untuk mengeliminasi lampu bangunan/trotoar, lalu di-*crop* hingga sisi terpanjang `640px` tanpa distorsi rasio aspek.

---

### Slide 7: Sampling Deterministik & Penyaringan Kemiripan dHash–SSIM

* **Action Title:** Kombinasi filter dHash–SSIM dan retensi manual memangkas duplikat kamera statis tanpa kehilangan kejadian langka
* **Layout:** Comparison Columns + Parameter Summary Table.
* **Konten Utama:**
* **Penyaringan Otomatis 2-Tahap:**
* **Tahap 1 — dHash 64-bit:** Membandingkan gradien intensitas grayscale `9×8` via jarak Hamming ($d_H$) sebagai penyaring cepat *(menolak 312 kandidat pada putaran 1)*.
* **Tahap 2 — SSIM Lokal:** Mengukur luminansi, kontras, dan struktur pada ROI `160×120` *(menolak 9 kandidat halus yang lolos dHash)*.


* **Parameter per Batch:**
* *Pool Train Awal:* Gap ≥ 30 frame | Tolak $d_H \le 4$ atau $\text{SSIM} \ge 0,92$
* *Pool Train Putaran 2:* Gap ≥ 6 frame | Tolak $d_H \le 2$ atau $\text{SSIM} \ge 0,965$
* *Pool Validasi:* Gap ≥ 8 frame | Tolak $d_H \le 2$ atau $\text{SSIM} \ge 0,95$


* **Pengecualian Terkendali (Retensi Manual):** Operator dapat mempertahankan frame berjarak dekat ($\Delta = 1$ frame) apabila memuat kejadian lampu langka yang krusial.



---

### Slide 8: Taksonomi Kelas Operasional & Kebijakan Pantulan Aspal

* **Action Title:** Skema dua kelas biner memisahkan karakteristik visual lampu utama sekaligus menolak pantulan aspal sebagai latar negatif
* **Layout:** 3-Column Visual Taxonomy Grid (Menampilkan potongan contoh nyata dari Gambar 3.3 laporan).
* **Konten Utama:**
* **Kelas 0 — `Standar` (ID: 0 | Kotak Hijau):** Cahaya putih atau kuning terarah dengan intensitas wajar; tanpa pendaran silau ekstrem.
* **Kelas 1 — `TidakStandar` (ID: 1 | Kotak Merah):** Pendaran silau berlebih (*glare*), lampu sangat redup/mati sebelah, atau warna menyimpang (biru, merah, strobo).
* **Latar Belakang — `PantulanCahaya` (Diabaikan):** Kilau cahaya lampu pada permukaan aspal basah/kering tidak diberi label target agar detektor belajar menolaknya sebagai *false positive*.



---

### Slide 9: Akselerasi Anotasi Bertahap Berbasis Human-in-the-Loop (HITL)

* **Action Title:** Dua putaran proposal Grounding DINO yang dikoreksi manusia memperluas dataset 3,4 kali lipat dari baseline manual
* **Layout:** Waterfall / Progression Chart + Provenance Tag Breakdown.
* **Konten Utama:**
* **Alur Ekspansi Data:**
* **Baseline (*Gold Awal*):** 528 frame manual murni (`195 Train`, `79 Val`, `254 Test`).
* **Putaran 1 (HITL v1):** Fine-tune `Grounding DINO-tiny` (*disjoint prompt* + NMS) → 278 proposal *Train* → **277 frame** lolos kurasi manusia.
* **Putaran 2 (HITL v2):** Re-fine-tune model → 992 proposal (`726 Train`, `266 Val`) → **985 frame** lolos kurasi (`719 Train`, `266 Val`).


* **Audit Provenance Tingkat Kotak (`hitl_store.json`):** Setiap bounding box mencatat status eksplisit (`pseudo`, `edited`, `manual`, `deleted`) sehingga tidak ada proposal model mentah yang masuk tanpa tinjauan manusia.



---

### Slide 10: Strategi Pembagian Data Berbasis Kamera & Audit Integritas

* **Action Title:** Pemisahan dataset berdasarkan identitas kamera mencegah kebocoran frame dan menjaga kemurnian evaluasi uji
* **Layout:** Horizontal Stacked Bar (Target 65/20/15 vs Aktual 66,5/19,3/14,2) + 3-Pillar Split Allocation.
* **Konten Utama:**
* **Train — 1.191 Frame (66,5% | Target 65%):** Kamera *Bappenda 1* + *Bappenda 3* (195 Gold Awal + 277 HITL R1 + 719 HITL R2).
* **Validasi — 345 Frame (19,3% | Target 20%):** Kamera *Pemda 2* (79 Gold Awal + 266 HITL R2; terpisah total dari aliran *Train*).
* **Test — 254 Frame (14,2% | Target 15%):** Kamera *Bappenda 2* + *PDAM 2* (**100% Gold Manual Murni**; nol campur tangan HITL maupun pelatihan).
* **Verifikasi Otomatis:** Validasi pasangan 1-ke-1 citra–`.txt`, koordinat ternormalisasi $[0,1]^4$, serta irisan himpunan kamera antar-split $\mathcal{C}_i \cap \mathcal{C}_j = \emptyset$.



---

### Slide 11: Komposisi Kelas Bounding Box & Temuan Class Prior Shift

* **Action Title:** Pergeseran dominasi kelas terjadi antara split latih (64% Standar) dan split uji (65,4% TidakStandar)
* **Layout:** Grouped Bar Chart (Distribusi 16.894 Bounding Box) + Key Analytical Callout.
* **Konten Utama (Data Tabel 4.3):**
* **Train (9.468 box):** `Standar` 6.056 (64,0%) vs `TidakStandar` 3.412 (36,0%)
* **Validasi (5.273 box):** `Standar` 3.506 (66,5%) vs `TidakStandar` 1.767 (33,5%)
* **Test (2.153 box):** `Standar` 744 (34,6%) vs `TidakStandar` 1.409 (65,4%)
* **Total Keseluruhan:** **16.894 bounding box** (`10.306 Standar` | `6.588 TidakStandar`)


* **Implikasi Pemodelan (So What?):** Pergeseran prior kelas (*class prior shift*) akibat perbedaan sudut pandang kamera uji menuntut pembobotan *loss* per kelas, kalibrasi *threshold* di validasi, dan evaluasi berbasis `AP@50` / `F1-score` per kelas pada tahap pelatihan model lanjutan.

---

### Slide 12: Keterbatasan Metodologis & Rekomendasi Pengembangan Lanjutan

* **Action Title:** Generalisasi lintas lokasi geografis dan pengukuran kesepakatan antar-anotator menjadi prioritas pengembangan berikutnya
* **Layout:** Closing Dark Slide (`#10243E`) — Split 2 Kolom (Kiri: 3 Keterbatasan Dataset; Kanan: 4 Rekomendasi Konkret).
* **Konten Utama:**
* **Keterbatasan yang Diakui Secara Eksplisit:**
1. **Koordinat Berimpit:** Kamera *Bappenda 1–3* berada pada area simpang berdekatan dan direkam berurutan (menjamin isolasi aliran kamera, namun belum membuktikan generalisasi geografis independen).
2. **Satu Sesi Malam:** Rekaman berasal dari satu rentang malam (2 Okt 2026), belum mencakup variasi hujan deras atau lokasi lintas kecamatan.
3. **Kategori Visual Operasional:** Pelabelan berbasis tampilan citra CCTV, bukan pengukuran fotometri lux fisik kendaraan.


* **Rekomendasi Tindak Lanjut:**
1. **Logging Deduplikasi Penuh:** Menyimpan skor $d_H$, SSIM, dan alasan penolakan setiap kandidat sejak awal sampling.
2. **Uji Inter-Annotator Agreement:** Melibatkan anotator ganda pada sampel uji untuk mengukur konsistensi batas kelas.
3. **Ekspansi Spasial & Cuaca:** Menambah rekaman dari simpang terpisah secara geografis dan kondisi cuaca beragam.
4. **Pelatihan Detektor Ringan:** Melatih arsitektur YOLO ringan dengan tetap mempertahankan isolasi *Test* manual murni.