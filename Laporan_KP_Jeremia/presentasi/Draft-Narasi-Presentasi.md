# Draft Narasi Presentasi Seminar Hasil Kerja Praktek (Slide 1 hingga Slide 29)

**Judul:** Penyusunan Dataset Citra Lampu Kendaraan Malam Hari Berbasis Anotasi *Human-in-the-Loop* dan Deduplikasi *dHash-SSIM* dari Rekaman CCTV Lalu Lintas  
**Pemakalah:** Jeremia Hasiholan Hutapea (NRP 5002231171, Departemen Matematika, FSAD ITS)  
**Instansi:** Dinas Komunikasi dan Informatika Kabupaten Bogor (Bidang Persandian dan Statistik)  
**Pembimbing:** Dr. Budi Setiyono, S.Si., M.T. (ITS) dan Ananto Prasetyo, S.T., M.I.R. (Diskominfo Kab. Bogor)  
**Total Durasi Target:** **15 menit 00 detik** (slot presentasi 12 sampai 15 menit)

---

## Ringkasan Alokasi Waktu (Pacing)

| Segmen | Slide | Judul Ringkas | Target Waktu |
| :--- | :---: | :--- | :---: |
| Pembukaan & Ringkasan | 1 hingga 2 | Sampul, Ringkasan Eksekutif Dua Pilar (SCR + 4 Metrik) | 1 mnt 45 dtk |
| Timeline & Masalah | 3 hingga 4 | Gantt Chart, SOTK Diskominfo & Media KP, Hambatan Teknis | 1 mnt 20 dtk |
| Arsitektur, Scraping & ROI | 5 hingga 8 | Pipeline End-to-End, Scraping HLS & 5 Kamera, Sampling Frame, Polygon ROI | 2 mnt 00 dtk |
| Deduplikasi & Sampling | 9 hingga 15 | Mekanisme dHash-SSIM, 4 Kasus Nyata, dHash Kasus 1 & 2, Kernel SSIM, Manual Override, Distribusi | 3 mnt 00 dtk |
| Taksonomi & HITL | 16 hingga 17 | Taksonomi 2 Kelas, Akselerasi HITL | 1 mnt 15 dtk |
| Progresi BBox & Test | 18 hingga 21 | Bappenda 1, Bappenda 3, Pemda 2, Isolasi Split Test | 1 mnt 40 dtk |
| Format & Prior Shift | 22 hingga 23 | Split & Format `.txt` YOLO, *Class Prior Shift* | 1 mnt 15 dtk |
| Kuantifikasi & Uji 5 CCTV | 24 hingga 28 | Distilasi FPS & ByteTrack, Chi-Square, Exposure MWU, Kecepatan & Rate, Prioritas Survei | 2 mnt 05 dtk |
| Penutup | 29 | Empat Keterbatasan & Terima Kasih | 0 mnt 40 dtk |
| **Total** | **29 Slide** | **Alur Lengkap Seminar Hasil KP** | **15 mnt 00 dtk** |

---

## Slide 1: Sampul & Motivasi Awal *(Target: 0:40)*

**Poin Kunci:**
- Salam pembuka kepada penguji dan kedua pembimbing (ITS dan Diskominfo Kab. Bogor).
- Dua pilar saling terhubung: penyusunan dataset teraudit (*"Label the unlabeled data."*) serta kuantifikasi dan uji statistika 5 titik CCTV untuk mendukung keputusan survei lapangan Pemkot/Diskominfo.

**Naskah Baca:**
> Selamat pagi/siang Bapak dan Ibu penguji serta dosen pembimbing yang saya hormati. Saya Jeremia Hasiholan Hutapea, mahasiswa Departemen Matematika FSAD ITS dengan NRP 5002231171. Pada kesempatan ini saya memaparkan hasil Kerja Praktek saya di Dinas Komunikasi dan Informatika Kabupaten Bogor, Bidang Persandian dan Statistik, berjudul **"Penyusunan Dataset Citra Lampu Kendaraan Malam Hari Berbasis Anotasi *Human-in-the-Loop* dan Deduplikasi *dHash-SSIM* dari Rekaman CCTV Lalu Lintas"**.
>
> Proyek ini berangkat dari gagasan utama ***"Label the unlabeled data."*** yang diperluas menjadi dua pilar: membangun dataset citra lampu kendaraan malam hari yang teraudit dari rekaman CCTV mentah, lalu memanfaatkannya untuk kuantifikasi dan uji statistika lintas lima titik kamera guna mendukung prioritas survei lapangan Pemkot/Diskominfo.

**Transisi:** *"Gambaran utuh kedua pilar tersebut terangkum dalam kerangka ringkasan eksekutif pada slide kedua."*

---

## Slide 2: Ringkasan Eksekutif (Kerangka SCR) *(Target: 1:05)*

**Poin Kunci:**
- *Situation*: Diskominfo Kab. Bogor belum memiliki data terstruktur untuk menganalisis tren kendaraan berlampu tidak standar; tersedia 67.790 frame CCTV ATCS malam hari (5 titik kamera) yang belum berlabel maupun terkuantifikasi sebagai bukti penentuan prioritas survei Pemkot/Diskominfo.
- *Complication*: pelabelan manual penuh berjalan lambat (~68 dtk/frame) dan *auto-labeling* mentah rentan *glare* maupun pantulan aspal; split acak per frame berisiko menimbulkan *data leakage* antar-frame pada kamera statis; model *Teacher v3* terlalu lambat (3,63 FPS) untuk pemrosesan video kontinu tanpa distilasi.
- *Resolution*: *pipeline* terpadu (ROI + *dHash-SSIM*, *Grounding DINO-tiny* + audit HITL, isolasi split berbasis ID kamera, distilasi ke Student YOLO11n + ByteTrack 2-kelas, serta uji Chi-Square, Mann-Whitney U, dan peringkat survei) menghasilkan **1.790 Frame Teraudit** (reduksi 97,4%), **16.894 Bounding Box** (39,5% koreksi/tambah HITL), **0% Kebocoran Split** (Test 100% manual murni), kecepatan anotasi **~3× Lebih Cepat** (68 menjadi 23 dtk/frame), serta kuantifikasi **5.109 Track** pada 33.895 frame (**25,93% `TidakStandar`**, **$\chi^2 = 44{,}73$**, dan **Prioritas #1 Pemda 2** dengan skor **0,9422**).

**Naskah Baca:**
> Melalui kerangka *Situation, Complication, dan Resolution*, kondisi awalnya berawal dari ketiadaan data terstruktur maupun bukti kuantitatif di Diskominfo Kabupaten Bogor untuk menganalisis tren kendaraan berlampu tidak standar dan menentukan prioritas survei lapangan. Meski tersedia **67.790 frame** rekaman CCTV ATCS malam hari dari lima titik kamera, seluruh frame tersebut masih polos tanpa label.
>
> Tiga kendala langsung muncul. Pelabelan manual dari nol menyita waktu sekitar **68 detik per frame**, sementara *auto-labeling* mentah mudah terjebak *glare* dan pantulan aspal. Pembagian data acak per frame berisiko membocorkan latar jalan yang sama ke data uji, dan *Teacher v3* hanya berjalan pada kecepatan **3,63 FPS** sehingga terlalu lambat untuk memproses puluhan ribu frame video.
>
> Untuk menjawabnya, kami membangun alur terpadu dari *Filtering* ROI dan *dHash-SSIM*, *pre-labeling* *Grounding DINO-tiny*, audit *Human-in-the-Loop*, hingga isolasi partisi berbasis ID kamera. Pilar pertama menghasilkan **1.790 frame teraudit**, **16.894 *bounding box***, **0% kebocoran split**, dan laju anotasi **~3 kali lebih cepat** dari 68 menjadi 23 detik per frame. Selanjutnya pada pilar kedua, distilasi ke *Student YOLO11n* (69,75 FPS) yang dipadukan dengan *ByteTrack* dua kelas pada 33.895 frame menghasilkan **5.109 track valid**, proporsi `TidakStandar` sebesar **25,93%**, uji Chi-Square signifikan dengan **$\chi^2 = 44{,}73$**, serta peringkat **Prioritas #1 pada Simpang Pemda 2** dengan skor **0,9422**.

**Transisi:** *"Seluruh capaian tersebut dikerjakan selama lima bulan Kerja Praktek seperti terlihat pada lini masa di slide berikutnya."*

---

## Slide 3: Timeline & Dokumentasi Kegiatan KP *(Target: 0:45)*

**Poin Kunci:**
- *Gantt chart* 5 tahapan (`JUL | AGU | SEP | OKT | NOV`):
  1. **Orientasi & Buku Stat.** (`JUL sampai AGU`, *on-site* 13 Jul sampai 31 Agu di Diskominfo Kab. Bogor).
  2. **Scraping Data CCTV** (`SEP`, pengambilan aliran CCTV malam hari).
  3. **ROI, Dedup & Wave 0** (`OKT`, 528 frame kurasi manual awal murni tanpa proposal model, ~68 dtk/frame).
  4. **Wave 1 & 2 (`DINO -> HITL`)** (`OKT sampai NOV`, 277 frame Wave 1 + 985 frame Wave 2 dalam 8 jam, ~23 dtk/frame).
  5. **Audit & Format YOLO** (`NOV`, verifikasi split antar-kamera & label `.txt`).
- Di kiri bawah tampil bagan **Struktur Organisasi Diskominfo Kab. Bogor** (SOTK) tempat Bidang Persandian dan Statistik bernaung.
- Sisi kanan menampilkan kolase 6 dokumentasi kegiatan (*on-site* Diskominfo, GIF rapat koordinasi, dua GIF *dashboard* Excel analisis survei, foto tim, serta video singkat *muted* di bingkai polaroid tengah-kanan).

**Naskah Baca:**
> Slide ini menyajikan lini masa lima bulan Kerja Praktek bersama struktur organisasi Diskominfo Kabupaten Bogor di kiri bawah dan dokumentasi lapangan di sisi kanan. Kegiatan dimulai dengan fase *on-site* pada **Juli hingga Agustus 2026** untuk orientasi tata kelola data serta dukungan penyusunan *Buku Statistik Sektoral*, seperti tampak pada cuplikan rapat dan olah *dashboard* Excel di kolase kanan. Pada bulan **September**, saya melanjutkan pengambilan rekaman CCTV ATCS, lalu memasuki **Oktober** untuk tahap *Polygon ROI*, deduplikasi *dHash-SSIM*, dan **Wave 0** yang mengkurasi **528 frame** secara manual penuh pada kecepatan ~68 detik per frame.
>
> Memasuki akhir **Oktober hingga November**, tahap keempat menjalankan **Wave 1** (Proposal DINO R1 dan Kurasi HITL R1) serta **Wave 2** (Proposal DINO R2 dan Kurasi HITL R2) sehingga **1.262 frame** tambahan selesai dalam **8 jam** kerja efektif (~23 detik per frame). Rangkaian ini ditutup pada bulan **November** melalui audit partisi dan finalisasi format dataset YOLO.

**Transisi:** *"Di balik jadwal tersebut, rekaman malam hari menyimpan tiga persoalan teknis utama yang harus diselesaikan oleh arsitektur sistem."*

---

## Slide 4: Identifikasi Hambatan Teknis *(Target: 0:40)*

**Poin Kunci:**
1. Derau optik malam hari (*glare* dan pantulan cahaya di aspal basah).
2. Redundansi ekstrem kamera statis pada 67.790 frame.
3. Biaya anotasi manual penuh dan risiko kebocoran data jika split dilakukan acak per frame.

**Naskah Baca:**
> Rekaman CCTV malam hari memunculkan tiga hambatan teknis yang saling berkaitan. Pertama, **derau optik**, karena pendaran silau dan pantulan lampu di permukaan aspal basah sering menyerupai lampu kendaraan dan memicu deteksi palsu, ditambah gangguan lampu reklame di pinggir jalan. Kedua, **redundansi ekstrem** dari kamera yang terpasang statis, sehingga puluhan ribu frame berurutan nyaris kembar.
>
> Ketiga, **biaya anotasi dan risiko kebocoran data**: menggambar kotak secara manual pada ribuan frame terlalu lambat, sementara membagi data latih dan uji secara acak per frame akan membocorkan latar jalan yang sama ke set pengujian.

**Transisi:** *"Untuk menjawab ketiga persoalan itu, saya menyusun arsitektur pipeline enam tahap pada slide 5."*

---

## Slide 5: Arsitektur Pipeline End-to-End *(Target: 0:45)*

**Poin Kunci:**
- 6 tahapan terintegrasi dari video HLS hingga paket YOLO teraudit.
- Benang merah ***"Label the unlabeled data."*** di jalur pipeline (Tahap 1 sampai 6).

**Naskah Baca:**
> Diagram alir ini merangkum enam tahapan terintegrasi yang menerjemahkan prinsip ***"Label the unlabeled data."*** dari hulu ke hilir.
>
> Tahap 1 melakukan akuisisi aliran HLS tanpa *re-encode*. Tahap 2 menerapkan *Polygon ROI* untuk memfokuskan gambar pada badan jalan, lalu Tahap 3 menyaring duplikat dengan filter bertingkat *dHash* dan *SSIM* sambil tetap menyediakan jalur retensi manual bagi kejadian lampu langka. Tahap 4 menjalankan anotasi tiga gelombang: **Wave 0** (kurasi manual awal 528 frame tanpa proposal model), **Wave 1** (Proposal DINO R1 dan Kurasi HITL R1), dan **Wave 2** (Proposal DINO R2 dan Kurasi HITL R2). Akhirnya, Tahap 5 memisahkan partisi *Train, Validasi, dan Test* berbasis ID kamera sebelum Tahap 6 mengaudit pasangan citra dan label `.txt` format YOLO.

**Transisi:** *"Pembahasan rinci dimulai dari Tahap 1 dan 2, yaitu proses scraping HLS, pemetaan lima kamera, dan penyaringan awal sebelum Polygon ROI."*

---

## Slide 6: Proses Scraping HLS & Pemilihan 5 Titik CCTV *(Target: 0:35)*

**Poin Kunci:**
- Akuisisi 2 Oktober 2026 pukul **18.57 hingga 19.44 WIB** pada koridor utama **Bogor, Depok, dan Cibinong** menggunakan **`FFmpeg -c copy -an`** (HLS *stream copy* tanpa *re-encode* dan tanpa audio).
- Total **67.790 frame** (**2.713,6 detik**) dari 5 titik kamera dalam tata letak **zig-zag 2 baris** (3 kamera di baris atas, 2 kamera di baris bawah; Pemda 2 berakhir lebih awal pada 313,6 detik).
- Pemetaan *camera-disjoint* sejak awal: **Train** (Bappenda 1 & 3), **Validasi** (Pemda 2), **Test** (Bappenda 2 & PDAM 2, 100% manual murni).

**Naskah Baca:**
> Diagram zig-zag dua baris ini merinci proses *scraping* lima aliran CCTV ATCS pada **2 Oktober 2026** pukul **18.57 hingga 19.44 WIB** di koridor utama Bogor, Depok, dan Cibinong. Kelima aliran HLS direkam berurutan memakai **`FFmpeg -c copy -an`** agar video asli tersimpan utuh tanpa *re-encode* dan tanpa kanal audio, menghasilkan total **67.790 frame** atau **2.713,6 detik**.
>
> Kelima kamera dipetakan dengan skema *camera-disjoint* sejak awal. Pada baris atas, **Bappenda 1** (600,0 detik; 15.000 frame; 704×576; 18.57.59 WIB) dan **Bappenda 3** (600,0 detik; 15.000 frame; 640×480; 19.18.42 WIB) masuk ke partisi **Train** sebagai basis Wave 0 hingga Wave 2, sementara **Pemda 2** (313,6 detik karena aliran berakhir lebih awal; 7.840 frame; 640×480; 19.39.06 WIB) diisolasi ke **Validasi** untuk kalibrasi *threshold*. Pada baris bawah, **Bappenda 2** (600,0 detik; 15.000 frame; 640×480; 19.08.17 WIB) dan **PDAM 2** (600,0 detik; 14.950 frame; resolusi 640×360 dengan sudut sorot lebih rendah; 19.28.54 WIB) dikunci penuh di partisi **Test** melalui Wave 0 murni tanpa proposal model.

**Transisi:** *"Setelah kelima video tersimpan, sistem lebih dulu memangkas jumlah kandidat lewat sampling temporal pada slide 7 sebelum memotong ROI."*

---

## Slide 7: Pre-Filtering: Tahap Sampling Frame Temporal *(Target: 0:25)*

**Poin Kunci:**
- *Pre-filtering* deterministik pada video mentah **25 fps** sebelum tahap *Polygon ROI*: kandidat baru dipilih hanya jika jarak temporalnya memenuhi aturan **Gap Min** (**Wave 0 $\ge 30$ frame / 1,20 dtk**, **Wave 2 Train $\ge 6$ frame / 0,24 dtk**, **Wave 2 Val $\ge 8$ frame / 0,32 dtk**).
- Contoh nyata Bappenda 1: **`f_2`** ($\Delta = 2$ frame / $0{,}08\text{ dtk}$) langsung **dilewati** sebelum *Polygon ROI*, sementara **`f_30`** ($\Delta = 30$ frame / $1{,}20\text{ dtk}$) **dipilih** untuk diteruskan ke *masking* dan *crop* ROI.

**Naskah Baca:**
> Tahap penyaringan paling awal adalah **Sampling Frame Temporal** secara deterministik pada video mentah **25 fps**. Alih-alih mengolah seluruh 67.790 frame, sistem hanya meloloskan kandidat jika jarak temporalnya memenuhi batas **Gap Min**: minimal **30 frame** (1,20 detik) pada Wave 0, **6 frame** (0,24 detik) pada Wave 2 Train, dan **8 frame** (0,32 detik) pada Wave 2 Validasi.
>
> Contoh nyata di bagian bawah menunjukkan cara kerjanya pada Bappenda 1. Kandidat **`f_2`** yang hanya berjarak 2 frame atau 0,08 detik dari `f_0` langsung dilewati sebelum proses *masking*, sedangkan **`f_30`** yang berjarak 30 frame dengan pergeseran kendaraan yang jelas diteruskan ke tahap *Polygon ROI*.

**Transisi:** *"Kandidat yang lolos sampling temporal kemudian dibersihkan area non-jalannya menggunakan Polygon ROI pada slide 8."*

---

## Slide 8: Pembatasan Area Pengamatan (Polygon ROI) *(Target: 0:30)*

**Poin Kunci:**
- Kisi visual **2×3** (`fig02_kamera_roi_split_v20.png`): lima sel pertama menampilkan poligon ROI tiap titik kamera sesuai warna partisi *Train*, *Validasi*, dan *Test*, sedangkan **Slot 6** merangkum **Kebijakan Teknis Polygon ROI**.
- Area di luar poligon badan jalan diberi masker hitam `(0,0,0)` (membuang lampu toko, reklame, dan trotoar), lalu dipotong mengikuti persegi pembatas terkecil hingga sisi terpanjang maksimal **640 piksel** tanpa distorsi rasio aspek.

**Naskah Baca:**
> Agar anotator dan detektor tidak terganggu lampu reklame maupun bangunan di pinggir jalan, kami menggambar **Polygon ROI** untuk masing-masing kamera guna menghitamkan area di luar badan jalan dengan nilai `(0,0,0)`. Potongan tersebut lalu diskalakan dengan sisi terpanjang maksimal **640 piksel** tanpa mengubah rasio aspek kendaraan.
>
> Kisi *2×3* ini memperlihatkan poligon ROI kelima kamera sesuai warna partisi *Train*, *Validasi*, dan *Test*, beserta ringkasan kebijakan teknisnya pada panel keenam. Dengan demikian, kandidat dari 67.790 frame mentah siap masuk ke penyaringan duplikat bertingkat.

**Transisi:** *"Pada slide 9, kita masuk ke mekanisme filter dHash dan SSIM untuk menyaring frame yang masih hampir identik."*

---

## Slide 9: Sampling & Deduplikasi (1/7): Mekanisme Filter dHash & SSIM *(Target: 0:30)*

**Poin Kunci:**
- Diagram alur 5 tahap lengkap: **Sampling Frame (*Gap Min* / Interval Tetap)** $\rightarrow$ **Polygon ROI** $\rightarrow$ **Filter dHash ($8\times 9$ `int16`)** $\rightarrow$ **Filter SSIM ($11\times 11$ Gaussian)** $\rightarrow$ **Retensi Manual / Pool Kurasi (`manual_override`)**.
- Ringkasan **4 Skenario Keputusan Filter** (Kasus 1: Frame 60 vs 90 ditolak dHash; Kasus 2: Frame 1800 vs 1830 ditolak SSIM; Kasus 3: Frame 270 vs 300 lolos otomatis; Kasus 4: Frame 11.636 vs 11.643 *manual override*) dalam kisi 2×2 di bagian bawah.

**Naskah Baca:**
> Untuk menyaring frame berulang secara efisien, alur penyaringan berjalan dari **Sampling Frame** dan **Polygon ROI** menuju dua lapis filter otomatis. Lapisan pertama adalah **dHash 64-bit (`8×9 int16`)** yang bekerja dalam hitungan mikrodetik untuk membuang pasangan yang nyaris identik, lalu lapisan kedua memverifikasi struktur lokal dengan **SSIM berjendela Gaussian $11\times 11$** pada ukuran seragam **$160\times 120$**.
>
> Jika suatu frame tertolak aturan otomatis padahal merekam lampu tidak standar yang langka, operator tetap dapat menyelamatkannya lewat jalur **Retensi Manual (`manual_override`)** sebelum masuk ke *Pool Kurasi*. Empat skenario keputusan di bagian bawah merangkum seluruh jalur tersebut, dan contoh citra nyatanya tersaji pada slide 10.

**Transisi:** *"Slide 10 memperlihatkan keempat pasangan frame nyata tersebut dari kamera Simpang Bappenda 1."*

---

## Slide 10: Sampling & Deduplikasi (2/7): 4 Contoh Kasus Nyata Bappenda 1 *(Target: 0:30)*

**Poin Kunci:**
- 4 pasang *frame* nyata Bappenda 1 (`src/data/roi.py`):
  1. **Frame 60 vs Frame 90** ($\Delta=30$): $d_H = 3 \le 4$ $\rightarrow$ **Ditolak dHash** tanpa perlu SSIM.
  2. **Frame 1800 vs Frame 1830** ($\Delta=30$): $d_H = 5 > 4$ (lolos dHash), tetapi $\text{SSIM} = 0{,}9551 \ge 0{,}92$ $\rightarrow$ **Ditolak SSIM**.
  3. **Frame 270 vs Frame 300** ($\Delta=30$): $d_H = 9 > 4$ dan $\text{SSIM} = 0{,}8740 < 0{,}92$ $\rightarrow$ **Lolos Otomatis**.
  4. **Frame 11.636 vs Frame 11.643** ($\Delta=7 < 30$): $d_H = 4$, $\text{SSIM} = 0{,}8775$, tertolak otomatis namun **Dipertahankan Operator (`manual_override`)** karena memuat lampu langka.

**Naskah Baca:**
> Tampilan *2×2* ini menyajikan empat pasangan frame nyata dari Simpang Bappenda 1 yang dihitung langsung dengan fungsi di `src/data/roi.py`, seluruhnya pada jarak sampling **$\Delta = 30$ frame** untuk kasus otomatis. Pada **Kasus 1**, Frame 60 dan Frame 90 langsung ditolak oleh *dHash* karena jarak Hamming-nya hanya **3 bit** ($d_H = 3 \le 4$), sehingga sistem tidak perlu menghitung SSIM. Pada **Kasus 2**, Frame 1800 dan Frame 1830 lolos *dHash* ($d_H = 5 > 4$), tetapi tertahan di lapis kedua karena skor **SSIM-nya 0,9551** ($\ge 0{,}92$).
>
> Sebaliknya, pada **Kasus 3**, Frame 270 dan Frame 300 lolos kedua penyaring dengan $d_H = 9$ dan skor SSIM **0,8740** ($< 0{,}92$). Sementara pada **Kasus 4**, Frame 11.643 sebenarnya tertolak otomatis karena hanya berjarak **7 frame** dari Frame 11.636, namun dipertahankan oleh operator melalui **`manual_override`** karena merekam contoh lampu tidak standar yang jarang melintas.

**Transisi:** *"Proses di balik layar yang membuat dHash bisa menolak atau meloloskan kandidat dalam hitungan mikrodetik ditunjukkan pada slide 11."*

---

## Slide 11: Sampling & Deduplikasi (3/7): Visualisasi Teknikal dHash, Kasus 1 (Ditolak) *(Target: 0:20)*

> **Catatan:** Diagram visual layar penuh khusus Kasus 1 (Frame 60 vs Frame 90, $\Delta = 30$). Bacakan alur 4 langkah dari kiri ke kanan.

**Poin Kunci:**
- Alur: **2 Input ROI Frames** (`Frame 60` vs `Frame 90`, $\Delta = 30$, selang $1{,}2\text{ dtk}$) $\rightarrow$ **Resize $8\times 9$ & `uint8 -> int16`** (`src/data/roi.py:77`) $\rightarrow$ **Gradien Horizontal $8\times 8$ (64 bit)** $\rightarrow$ **XOR & Jarak Hamming $d_H = 3 \le 4$ (Ditolak)**.

**Naskah Baca:**
> Diagram ini membedah empat langkah kerja *Difference Hash* pada **Kasus 1**, yang membandingkan **Frame 60 dan Frame 90** ($\Delta = 30$ frame, selang **1,2 detik**) pada potongan ROI Bappenda 1. Kedua gambar diperkecil ke matriks grayscale **$8 \times 9$ piksel** dan dikonversi dari **`uint8` ke `int16`** sesuai `src/data/roi.py` baris 77 agar pengurangan piksel bebas dari *unsigned underflow*.
>
> Selanjutnya, setiap piksel dibandingkan dengan tetangga kanannya sehingga terbentuk peta gradien biner **$8 \times 8$ (64 bit)**. Saat kedua peta tersebut di-**XOR**, hanya ada **3 bit yang berbeda** ($d_H = 3 \le 4$), sehingga Frame 90 langsung ditolak dalam hitungan mikrodetik tanpa menjalankan SSIM.

**Transisi:** *"Pada slide 12, kita lihat pasangan berjarak 30 frame yang pergerakan kendaraannya cukup besar untuk lolos ke tahap SSIM."*

---

## Slide 12: Sampling & Deduplikasi (4/7): Visualisasi Teknikal dHash, Kasus 2 (Lolos ke SSIM) *(Target: 0:20)*

> **Catatan:** Diagram visual layar penuh khusus Kasus 2 (Frame 270 vs Frame 300, $\Delta = 30$).

**Poin Kunci:**
- Alur: **Frame 270 vs Frame 300** ($\Delta = 30$, selang $1{,}2\text{ dtk}$) $\rightarrow$ **Resize $8\times 9$ (`int16`)** $\rightarrow$ **Gradien $8\times 8$** $\rightarrow$ **XOR menghasilkan $d_H = 9 > 4$ (Lolos ke SSIM)**.

**Naskah Baca:**
> Pada **Kasus 2**, sistem membandingkan **Frame 270 dan Frame 300** yang sama-sama berjarak **$\Delta = 30$ frame** (1,2 detik) melalui tahapan reduksi $8 \times 9$ `int16` dan gradien biner $8 \times 8$ yang identik. Karena arus kendaraan bergeser lebih signifikan, operasi **XOR** mencatat **9 bit yang berbeda** ($d_H = 9 > 4$). Nilai yang melampaui ambang 4 bit ini membuat kandidat Frame 300 diteruskan ke uji struktural **SSIM**.

**Transisi:** *"Namun lolos dari dHash belum menjamin perbedaan visualnya cukup berarti; cara kerja SSIM menyaring kasus perbatasan dijelaskan pada slide 13."*

---

## Slide 13: Sampling & Deduplikasi (5/7): Kernel Gaussian & SSIM Spasial *(Target: 0:35)*

> **Catatan:** Slide ini menggunakan visual penuh dari panel 1 ke panel 3. Fokuskan penjelasan pada alur **2 frame $160\times 120$ $\rightarrow$ kernel Gaussian $11\times 11$ $\rightarrow$ peta kemiripan spasial SSIM $\rightarrow$ skor 0,9551**.

**Poin Kunci:**
- Panel 1: 2 frame ROI $160 \times 120$ grayscale yang lolos dHash (**Frame 1800 vs Frame 1830**, $\Delta = 30$ frame / $1{,}2\text{ dtk}$, $d_H = 5 > 4$).
- Panel 2: Kernel Gaussian $11 \times 11$ ($\sigma = 1{,}5$), pusat **7,1%**, $3\times 3 = 47{,}9\%$, $5\times 5 = 82{,}9\%$, bebas *blocking* dibanding *box filter* datar ($1/11 = 0{,}091$).
- Panel 3: Peta kemiripan spasial SSIM ($C_1=6{,}50$; $C_2=58{,}52$) menghasilkan skor rata-rata **0,9551 $\ge$ 0,92** $\rightarrow$ ditolak sebagai *near-duplicate*; pembanding lolos **Frame 270 vs 300** ($\Delta = 30$, **SSIM = 0,8740** `< 0,92`).

**Naskah Baca:**
> Slide ini menguraikan tiga tahap perhitungan *Structural Similarity Index* atau **SSIM** pada fungsi `compute_ssim`. Di **panel kiri**, dua frame kandidat yang lolos *dHash*, yaitu **Frame 1800 dan Frame 1830** ($\Delta = 30$ frame atau 1,2 detik, dengan $d_H = 5$), disiapkan dalam format ROI grayscale berukuran **$160 \times 120$ piksel**.
>
> Di **panel tengah**, kedua citra dipindai dengan **jendela spasial Gaussian $11 \times 11$** ($\sigma = 1{,}5$). Berbeda dari *box filter* datar berbobot seragam $0{,}091$ yang memicu artefak kotak di tepi lampu, bobot Gaussian memusat sebesar **7,1%** di titik tengah (area $3 \times 3$ menyumbang 47,9% dan $5 \times 5$ menyumbang 82,9%), lalu melandai halus ke tepi untuk meniru fokus mata manusia.
>
> Di **panel kanan**, rumus SSIM dengan konstanta stabilisator malam $C_1 = 6{,}50$ dan $C_2 = 58{,}52$ menghasilkan **peta kemiripan spasial**: kuning terang menandakan latar jalan yang identik ($\approx 1{,}0$), sementara biru-ungu gelap menandai pergeseran kendaraan. Rata-rata peta antara Frame 1800 dan 1830 mencapai **SSIM = 0,9551** ($\ge 0{,}92$), sehingga Frame 1830 ditolak sebagai *near-duplicate*, berbeda dari pasangan lolos **Frame 270 vs 300** yang mencatat **SSIM = 0,8740**.

**Transisi:** *"Di luar aturan otomatis tersebut, slide 14 memperlihatkan alasan operator tetap perlu menyelamatkan kejadian langka secara manual."*

---

## Slide 14: Sampling & Deduplikasi (6/7): Manual Override (Kejadian Langka) *(Target: 0:25)*

**Poin Kunci:**
- Kasus 4 (`Frame 11.636 Existing` vs `Frame 11.643 Manual Override`, Bappenda 1 ROI $527\times 440\text{ px}$).
- Secara otomatis **tertolak aturan Gap Min** ($\Delta = 7 < 30$ frame, ~0,28 dtk) dan **$d_H = 4 \le 4$** (walaupun $\text{SSIM} = 0{,}8775 < 0{,}92$).
- **Dipertahankan Operator (`manual_override`)** karena merekam kendaraan berlampu `TidakStandar` langka agar variasi kelas minoritas tetap terjaga sebelum masuk pool kurasi Wave 1 dan 2.

**Naskah Baca:**
> Slide ini menyoroti jalur penyelamatan **Manual Override** pada Kasus 4 antara **Frame 11.636** yang sudah berada di pool utama dan kandidat **Frame 11.643** pada ROI Bappenda 1. Secara otomatis, kandidat ini gugur karena hanya berjarak **$\Delta = 7$ frame** (~0,28 detik), jauh di bawah batas *Gap Min* 30 frame, sekaligus mencatat $d_H = 4 \le 4$ meski nilai SSIM-nya turun ke **0,8775**.
>
> Saat peninjauan visual, operator melihat kemunculan kendaraan berlampu tidak standar yang sangat jarang melintas. Karena itu, frame ini dipertahankan melalui **`manual_override`** supaya ragam kelas minoritas tetap masuk ke dataset *Train* sebelum tahap anotasi Wave 1 dan 2.

**Transisi:** *"Hasil agregasi dari penyaringan otomatis dan jalur override di kelima kamera terangkum pada grafik distribusi di slide 15."*

---

## Slide 15: Sampling & Deduplikasi (7/7): Distribusi per Kamera *(Target: 0:30)*

**Poin Kunci:**
- **528 frame Wave 0** (kurasi manual awal): **161 lolos otomatis** + **367 `manual_override`** (khusus lampu tidak standar langka).
- Pool ekspansi: **Wave 1 meloloskan 279 frame** (277 teranotasi HITL R1; **312 ditolak via dHash + 9 ditolak via SSIM** terjadi pada kandidat yang **sudah lolos sampling `Gap Min >= 30` frame**); **Wave 2 menyiapkan 726 Train + 266 Val** (992 proposal DINO R2 menjadi 985 kurasi HITL R2).

**Naskah Baca:**
> Grafik batang ini merinci sebaran sampling pada lima titik kamera. Untuk himpunan **528 frame Wave 0** (kurasi manual awal tanpa proposal model), **161 frame** lolos secara otomatis, sedangkan **367 frame** diselamatkan lewat **`manual_override`** karena memuat kendaraan berlampu tidak standar yang kemunculannya singkat.
>
> Pada tahap ekspansi, **Wave 1** meloloskan **279 frame** (277 frame teranotasi pada putaran HITL R1). Perlu dicatat bahwa penolakan **312 kandidat oleh *dHash*** dan **9 kandidat oleh *SSIM*** di Wave 1 terjadi pada kandidat yang sebelumnya sudah lolos sampling **`Gap Min >= 30` frame**. Selanjutnya, **Wave 2** menyiapkan **726 frame *Train*** dan **266 frame *Validasi*** untuk putaran HITL kedua dengan hasil akhir **985 frame** terkurasi.

**Transisi:** *"Setelah kumpulan frame terpilih siap, tahap berikutnya menetapkan aturan pembagian kelas anotasi seperti tampak pada slide 16."*

---

## Slide 16: Taksonomi Kelas Operasional & Kebijakan Pantulan *(Target: 0:35)*

**Poin Kunci:**
- Strip legenda horizontal di atas: **[Hijau] Kelas 0: `Standar`**, **[Merah] Kelas 1: `TidakStandar`**, **[Abu] Latar Negatif: `Pantulan Aspal`**.
- Gambar visual kriteria kelas diperbesar penuh di bawah (`fig09_kriteria_kelas_lampu_clean.png`) agar perbedaan batas kelas mudah dibaca.

**Naskah Baca:**
> Anotasi memakai skema dua kelas operasional berbasis tampilan visual CCTV seperti terlihat pada strip legenda di atas dan contoh visual di bawahnya. **Kelas 0 (`Standar`, penanda hijau)** mencakup lampu utama putih atau kuning hangat yang terarah dengan intensitas wajar. **Kelas 1 (`TidakStandar`, penanda merah)** mencakup pendaran silau berlebih, lampu redup atau mati sebelah, serta warna menyimpang seperti biru atau strobo.
>
> Aturan penting ada pada penanda abu-abu: pantulan cahaya di permukaan aspal tidak diberi label target YOLO dan diperlakukan sebagai **latar belakang negatif** agar detektor terbiasa mengabaikannya. Catatan pantulan tetap kami simpan secara internal untuk kebutuhan audit.

**Transisi:** *"Dengan taksonomi biner ini, slide 17 mengukur seberapa besar percepatan anotasi yang dicapai metode Human-in-the-Loop."*

---

## Slide 17: Akselerasi Anotasi & Perbandingan Waktu (Manual vs HITL) *(Target: 0:45)*

**Poin Kunci:**
- Waktu per frame turun **~3× lebih cepat** (**68 menjadi 23 dtk/frame**); hasil frame **2,4× lebih banyak** (**1.262 vs 528 frame**).
- Provenance 13.110 kotak (`hitl_store.json` + `hitl_store_v2.json`): **60,5% `pseudo`** (7.929), 30,1% `edited` (3.946), 5,6% `deleted` (731), 3,8% `manual` (504).
- **Korelasi Teacher v3 (`Grounding DINO-tiny`, `teacher_v3_nb_log.png`)**: penerimaan **60,5%** selaras dengan log pelatihan epoch 20/20 (**`train_loss = 8,698`**, **`val_mAP50 = 0,5839`**, **`val_F1 = 0,6216`**).
- Benang merah ***"Label the unlabeled data."***: kerja manusia bergeser dari menggambar kotak dari nol menjadi memverifikasi proposal model.

**Naskah Baca:**
> Bagian kiri menampilkan perbandingan nyata antara proposal **Grounding DINO** dan hasil koreksi manusia pada **Wave 1** serta **Wave 2**, sementara sisi kanan merangkum metrik efisiensinya.
>
> Anotasi manual penuh pada **528 frame Wave 0** menyita rata-rata **68 detik per frame** karena seluruh kotak harus digambar dari nol. Ketika anotator memverifikasi proposal *Grounding DINO* pada **1.262 frame** (**277 di Wave 1** dan **985 di Wave 2**), lajunya naik sekitar **3 kali lebih cepat menjadi 23 detik per frame**, sehingga jumlah frame yang selesai melonjak **2,4 kali lebih banyak** hanya dalam **8 jam**. Prinsip ***"Label the unlabeled data."*** terwujud nyata saat peran anotator bergeser dari menggambar manual ke memverifikasi proposal.
>
> Dari **13.110 kotak** yang ditinjau, **60,5% (7.929 kotak)** langsung diterima tanpa ubah sebagai `pseudo`, **30,1%** dikoreksi koordinat atau kelasnya, **5,6%** deteksi palsu dihapus, dan **3,8%** ditambahkan manual. Sesuai log `teacher_v3_nb_log.png` di kanan bawah, tingkat penerimaan **60,5%** itu sejalan dengan performa **Teacher v3 (`Grounding DINO-tiny`)** pada epoch ke-20 yang mencatat **`train_loss = 8,698`**, **`val_mAP50 = 0,5839`**, dan **`val_F1 = 0,6216`**.

**Transisi:** *"Tiga slide berikutnya menunjukkan progresi visual 2×2 pada kamera Train dan Validasi, dimulai dari Bappenda 1 pada slide 18."*

---

## Slide 18: Progresi Visual BBox (1/3): Bappenda 1 (Train) *(Target: 0:28)*

**Poin Kunci:**
- Kamera Train **Simpang Bappenda 1** (`frame_000078`, $704\times 576$ px): **14 bbox final** (**10 `Standar` · 4 `TidakStandar`**).
- 4 panel 2×2: *Raw ROI $\rightarrow$ Proposal Grounding DINO $\rightarrow$ Koreksi HITL $\rightarrow$ Dataset Final*.

**Naskah Baca:**
> Slide ini menunjukkan progresi empat tahap dalam tata letak *2×2* pada kamera latih **Simpang Bappenda 1**. Pada panel kedua, proposal *Grounding DINO* masih cenderung memberi terlalu banyak label `TidakStandar` akibat pendaran silau lampu. Setelah diperiksa oleh anotator pada panel ketiga, kotak dan kelasnya diluruskan hingga menghasilkan **14 *bounding box* final** (10 `Standar` dan 4 `TidakStandar`) pada panel keempat.

**Transisi:** *"Pola koreksi serupa pada arus lalu lintas yang lebih padat terlihat di Simpang Bappenda 3 pada slide 19."*

---

## Slide 19: Progresi Visual BBox (2/3): Bappenda 3 (Train) *(Target: 0:28)*

**Poin Kunci:**
- Kamera Train **Simpang Bappenda 3** (`frame_002994`, $640\times 480$ px): **22 bbox final** (**14 `Standar` · 8 `TidakStandar`**).
- Menjaga batas kotak tetap stabil pada lalu lintas malam padat dan lampu majemuk berdekatan.

**Naskah Baca:**
> Kamera latih kedua, **Simpang Bappenda 3**, merekam lalu lintas malam yang lebih padat dengan banyak sumber cahaya berdekatan. Proses koreksi *Human-in-the-Loop* merapikan batas kotak antar-kendaraan jarak menengah agar tidak saling tumpang tindih, sehingga menghasilkan **22 *bounding box* final** (14 `Standar` dan 8 `TidakStandar`).

**Transisi:** *"Berbeda dari dua kamera latih tersebut, Simpang Pemda 2 pada slide 20 ditempatkan khusus di partisi Validasi."*

---

## Slide 20: Progresi Visual BBox (3/3): Pemda 2 (Validasi) *(Target: 0:27)*

**Poin Kunci:**
- Kamera Validasi **Simpang Pemda 2** (`frame_006984`, $640\times 480$ px): **21 bbox final** (**13 `Standar` · 8 `TidakStandar`**).
- Terisolasi dari data *Train* untuk kalibrasi *threshold* dan pemilihan *checkpoint* terbaik.

**Naskah Baca:**
> Pada partisi *Validasi*, **Simpang Pemda 2** diolah terpisah dari kamera latih dan mencatat **21 *bounding box* final** (13 `Standar` dan 8 `TidakStandar`) pada contoh frame ini. Konsistensi koreksi HITL di kamera ini menjadi tolok ukur objektif ketika mengkalibrasi *threshold* detektor sebelum evaluasi pada data *Test*.

**Transisi:** *"Sementara itu, partisi Test pada slide 21 mendapat protokol isolasi yang lebih ketat agar evaluasinya bebas dari bias model."*

---

## Slide 21: Progresi Visual BBox: Isolasi Split Test *(Target: 0:27)*

**Poin Kunci:**
- Ringkasan penuh di bawah gambar: **254 frame Test (160 Bappenda 2 + 94 PDAM 2) · 2.153 bbox (744 Standar + 1.409 TidakStandar) · Wave 0 (100% kurasi manual murni tanpa proposal model)**.
- **Nol bias *Foundation Model*** saat menguji generalisasi sudut kamera baru.

**Naskah Baca:**
> Untuk split *Test*, kami memberlakukan isolasi penuh pada kamera **Bappenda 2 (160 frame)** dan **PDAM 2 (94 frame)**. Seperti tercantum pada ringkasan di bawah gambar, seluruh **254 frame Test** dengan **2.153 *bounding box*** (744 `Standar` dan 1.409 `TidakStandar`) hanya melewati **Wave 0**, yaitu **100% kurasi manual murni** tanpa bantuan proposal *Grounding DINO*, demi menjamin nol bias *Foundation Model* saat model diuji pada sudut pandang kamera baru.

**Transisi:** *"Proporsi akhir ketiga partisi dan format keluaran label YOLO dapat dilihat pada slide 22."*

---

## Slide 22: Strategi Pembagian Data & Format Label YOLO `.txt` *(Target: 0:45)*

**Poin Kunci:**
- Proporsi aktual **1.790 frame**: **66,5% Train** (1.191), **19,3% Val** (345), **14,2% Test** (254), sangat dekat dengan target 65/20/15, dengan konsistensi warna split (**Train `#285D78`**, **Validasi `#C86D1F`**, **Test `#5B3E7A`**).
- Format label `.txt` YOLO ternormalisasi: `<class_id> <x_center> <y_center> <width> <height>` pada rentang $[0,1]^4$ dengan kelas biner `0 = Standar`, `1 = TidakStandar`, disertai cuplikan nyata berkas `atcs_bogor-kab-bappenda1_20261002_185759_frame_000078.txt`.

**Naskah Baca:**
> Pemisahan berbasis ID kamera menghasilkan proporsi aktual dari **1.790 frame** yang sangat dekat dengan target 65/20/15: **66,5% Train** (1.191 frame dari 195 Wave 0, 277 Wave 1, dan 719 Wave 2 di Bappenda 1 dan 3), **19,3% Validasi** (345 frame dari 79 Wave 0 dan 266 Wave 2 di Pemda 2), serta **14,2% Test** (254 frame Wave 0 manual murni di Bappenda 2 dan PDAM 2).
>
> Di kiri bawah tercantum format standar label `.txt` YOLO dengan koordinat ternormalisasi $[0,1]^4$ (`<class_id> <x_center> <y_center> <width> <height>`) untuk kelas biner `0 = Standar` dan `1 = TidakStandar`, beserta contoh isi berkas nyata dari frame `000078` Bappenda 1 yang berpasangan satu banding satu dengan citranya.

**Transisi:** *"Dari 16.894 bounding box di ketiga partisi tersebut, kami menemukan satu gejala distribusi kelas yang perlu diperhatikan pada slide 23."*

---

## Slide 23: Komposisi Kelas & Temuan *Class Prior Shift* *(Target: 0:45)*

**Poin Kunci:**
- Total **16.894 bbox**: **10.306 `Standar` (61,0%)** dan **6.588 `TidakStandar` (39,0%)**.
- ***Class Prior Shift***: Train didominasi `Standar` (**64,0%**; Val **66,5%**), tetapi Test berbalik didominasi `TidakStandar` (**65,4%**) akibat perbedaan sudut pandang kamera uji.

**Naskah Baca:**
> Dataset final memuat **16.894 *bounding box*** yang terdiri atas **10.306 kelas `Standar` (61,0%)** dan **6.588 kelas `TidakStandar` (39,0%)**. Saat angka ini dipecah per partisi pada Tabel 4.3, muncul temuan analitis yang jelas berupa ***Class Prior Shift***.
>
> Partisi *Train* dan *Validasi* sama-sama didominasi kelas `Standar`, masing-masing **64,0%** dan **66,5%**. Sebaliknya, pada partisi *Test*, komposisi itu berbalik menjadi **65,4% `TidakStandar`** karena perbedaan sudut sorot kamera, jarak pandang, dan kondisi pencahayaan di Simpang Bappenda 2 serta PDAM 2.

**Transisi:** *"Setelah mengidentifikasi pergeseran distribusi kelas antar-partisi, slide 24 mulai memaparkan pilar kedua berupa distilasi detektor cepat dan kuantifikasi 5 titik CCTV."*

---

## Slide 24: Kuantifikasi & Perbandingan Model (1/5): Distilasi FPS & ByteTrack *(Target: 0:25)*

**Poin Kunci:**
- *Teacher v3* (`Grounding DINO-tiny`): **3,63 FPS** (`277,23 ms/frame`), 4.529 track, 506 *line-crossing* semua video (206 test).
- *Student Baseline* (`YOLO11n`): **61,43 FPS** (`17,17 ms/frame`), 6.860 track, 483 *line-crossing* (temporal F1 = 0,7523).
- *Student Distilled* (`YOLO11n`): **69,75 FPS** (`15,30 ms/frame`), **~19,2× lebih cepat** daripada *Teacher*, temporal precision 0,8374 (temporal F1 = 0,7516).
- Ringkasan *ByteTrack* 2-kelas (*Student Distilled*, filter `min_track_hits >= 3` di 33.895 frame / 45,23 menit): **5.109 track valid** (dari 6.310 track mentah), terdiri atas **3.784 `Standar`** dan **1.325 `TidakStandar`**.

**Naskah Baca:**
> Masuk ke pilar kuantifikasi pada lima titik CCTV, grafik ini membandingkan kecepatan inferensi tiga model pada **33.895 frame** rekaman kontinu dengan `stride = 2` atau total durasi **45,23 menit**. Model *Teacher v3* berbasis *Grounding DINO-tiny* hanya mencapai **3,63 FPS** (277,23 milidetik per frame), sehingga kurang praktis untuk pemantauan video harian.
>
> Setelah didistilasi ke arsitektur *YOLO11n*, *Student Baseline* melesat ke **61,43 FPS** dan **Student Distilled** mencapai **69,75 FPS** (15,30 milidetik per frame) atau sekitar **19,2 kali lebih cepat** daripada *Teacher* dengan presisi temporal yang lebih bersih sebesar 0,8374. Menggunakan keluaran *Student Distilled* dengan pelacakan *ByteTrack* dua kelas, sistem mencatat **5.109 track valid** dari 6.310 track mentah, terdiri dari **3.784 track `Standar`** dan **1.325 track `TidakStandar`**.

**Transisi:** *"Dari 5.109 track valid tersebut, slide 25 menguji sebaran proporsi kelas TidakStandar lintas lima kamera."*

---

## Slide 25: Kuantifikasi & Uji Statistika (2/5): Proporsi & Uji Chi-Square *(Target: 0:25)*

**Poin Kunci:**
- Proporsi agregat `TidakStandar`: **25,93%** (1.325 dari 5.109 track), 95% Wilson CI **`[24,75%, 27,15%]`**.
- Sebaran per kamera: **Bappenda 1** 31,09% (203/653), **Pemda 2** 29,26% (402/1.374), **Bappenda 2** 27,59% (301/1.091), **Bappenda 3** 22,12% (242/1.094), dan **PDAM 2** 19,73% (177/897).
- Uji Chi-Square independensi antar-5 kamera: **$\chi^2 = 44{,}73$**, $df = 4$, **$p = 4{,}53 \times 10^{-9}$**, **Cramér's $V = 0{,}0936$** (`min_expected_freq = 169,35`).

**Naskah Baca:**
> Secara agregat dari 5.109 track valid, proporsi kendaraan berlampu `TidakStandar` tercatat sebesar **25,93%** dengan interval kepercayaan Wilson 95% pada rentang **24,75% hingga 27,15%**. Saat dirinci per kamera, persentasenya berkisar dari **19,73%** di Simpang PDAM 2 hingga **31,09%** di Simpang Bappenda 1, dengan Pemda 2 berada di posisi kedua sebesar **29,26%**.
>
> Uji Chi-Square independensi lima kamera membuktikan perbedaan proporsi ini sangat signifikan secara statistika dengan nilai **$\chi^2 = 44{,}73$**, derajat bebas 4, dan **$p = 4{,}53 \times 10^{-9}$**. Meski signifikan, ukuran efek **Cramér's $V = 0{,}0936$** menunjukkan besarnya perbedaan antar-lokasi masih tergolong kecil sampai moderat.

**Transisi:** *"Selain jumlahnya, kami memeriksa seberapa padat arus kendaraan saat lampu TidakStandar melintas pada slide 26."*

---

## Slide 26: Kuantifikasi & Uji Statistika (3/5): Kepadatan Paparan (Mann-Whitney U) *(Target: 0:25)*

**Poin Kunci:**
- Kepadatan paparan (*Exposure Density*): agregat `TidakStandar` median **13,50** (`IQR 11,41`, mean 13,36, $n=1.325$) dibanding `Standar` median **12,52** (`IQR 9,97`, mean 12,75, $n=3.784$).
- Uji Mann-Whitney U keseluruhan: **$U = 2.633.848{,}5$**, **$p = 0{,}0060$**, **$r_{rb} = +0{,}0506$**.
- Perbedaan tingkat kamera paling kuat pada **PDAM 2** ($p = 2{,}40 \times 10^{-6}$, median 12,30 vs 9,82, $r_{rb} = +0{,}2286$) dan **Bappenda 3** ($p = 0{,}0105$, median 19,00 vs 16,04, $r_{rb} = +0{,}1077$).

**Naskah Baca:**
> Slide 26 menguji kepadatan paparan (*exposure density*), yaitu rata-rata jumlah kendaraan yang terdeteksi serempak selama sebuah track melintas. Karena sebaran datanya miring, pengujian memakai uji non-parametrik Mann-Whitney U. Secara keseluruhan, kelas `TidakStandar` memiliki median kepadatan paparan **13,50** dibanding `Standar` sebesar **12,52**, dengan nilai **$U = 2.633.848{,}5$**, **$p = 0{,}0060$**, dan korelasi rank-biserial **$r_{rb} = +0{,}0506$**.
>
> Pola perbedaan tersebut paling kuat muncul di **PDAM 2** dengan **$p = 2{,}40 \times 10^{-6}$** (median 12,30 berbanding 9,82) serta **Bappenda 3** dengan **$p = 0{,}0105$** (median 19,00 berbanding 16,04). Artinya, pada kedua titik itu, kemunculan lampu tidak standar cenderung terjadi saat simpang sedang lebih ramai sehingga potensi dampak silau bagi pengendara lain ikut meningkat.

**Transisi:** *"Selanjutnya, slide 27 menganalisis perbedaan kecepatan relatif dan laju kedatangan per menit di tiap titik."*

---

## Slide 27: Kuantifikasi & Uji Statistika (4/5): Kecepatan Relatif & Laju Kedatangan *(Target: 0:25)*

**Poin Kunci:**
- Pada **3.047 track bergerak** (559 `TidakStandar`, 2.488 `Standar`): median kecepatan `TidakStandar` **0,1807 ROI-H/s** dibanding `Standar` **0,1653 ROI-H/s** (Mann-Whitney $U = 745.206{,}0$, **$p = 0{,}0080$**, $r_{rb} = +0{,}0716$).
- Arah perbedaan lokal bergantung konteks lalu lintas: lebih cepat di **Pemda 2** ($p = 0{,}0116$; 0,1414 vs 0,1235) dan **PDAM 2** ($p = 0{,}0243$; 0,1965 vs 0,1710), tetapi lebih lambat di antrean padat **Bappenda 3** ($p = 0{,}0044$; 0,1012 vs 0,1390).
- Laju kedatangan `TidakStandar` tertinggi terjadi di **Pemda 2** sebesar **76,91 TS/menit** (total arus 262,88 track/menit; agregat 5 kamera 29,30 TS/menit).

**Naskah Baca:**
> Dari 5.109 track valid, kami menyaring **3.047 track bergerak** untuk membandingkan kecepatan relatif dalam satuan tinggi ROI per detik (`ROI-H/s`) bersama laju kedatangan per menit. Secara agregat, kelompok `TidakStandar` melintas lebih cepat dengan median **0,1807 ROI-H/s** dibanding `Standar` sebesar **0,1653 ROI-H/s** ($p = 0{,}0080$). Pada tingkat lokal, kelompok ini lebih cepat di **Pemda 2** ($p = 0{,}0116$) dan **PDAM 2** ($p = 0{,}0243$), namun justru lebih lambat di koridor antrean padat **Bappenda 3** ($p = 0{,}0044$).
>
> Dari sisi volume kedatangan pada panel kanan, **Simpang Pemda 2** mencatat laju tertinggi sejauh ini dengan **76,91 kendaraan `TidakStandar` per menit** dari total arus 262,88 track per menit, lebih dari dua kali lipat titik lainnya.

**Transisi:** *"Ketiga dimensi proporsi, laju kedatangan, dan kepadatan paparan tersebut digabungkan menjadi matriks prioritas survei pada slide 28."*

---

## Slide 28: Kuantifikasi & Keputusan Survei (5/5): Matriks Prioritas Pemkot/Diskominfo *(Target: 0:25)*

**Poin Kunci:**
- Skor komposit prioritas survei lapangan (normalisasi `share`, `rate`, dan `exposure`):
  1. **Pemda 2 = 0,9422** (`mean_rank = 1,67`; share 29,26%, rate 76,91 TS/mnt, exposure mean 17,07)
  2. **Bappenda 3 = 0,4400** (`mean_rank = 2,67`; share 22,12%, rate 24,20 TS/mnt, exposure mean 17,20)
  3. **Bappenda 2 = 0,3978** (`mean_rank = 3,00`; share 27,59%, rate 30,10 TS/mnt, exposure mean 9,94)
  4. **Bappenda 1 = 0,3480** (`mean_rank = 3,33`; share 31,09%, rate 20,30 TS/mnt, exposure mean 6,95)
  5. **PDAM 2 = 0,1922** (`mean_rank = 4,33`; share 19,73%, rate 17,70 TS/mnt, exposure mean 12,86)
- Diposisikan secara jujur sebagai ***early-warning screening*** untuk penjadwalan survei lapangan Pemkot/Diskominfo, bukan klaim kausalitas kecelakaan langsung.

**Naskah Baca:**
> Matriks pada slide 28 menggabungkan tiga indikator ternormalisasi, yaitu proporsi `TidakStandar`, laju kedatangan per menit, dan kepadatan paparan, menjadi skor komposit prioritas survei untuk Pemkot dan Diskominfo Kabupaten Bogor. Hasilnya menempatkan **Simpang Pemda 2** sebagai **Prioritas #1** dengan skor **0,9422**, disusul **Bappenda 3** (0,4400), **Bappenda 2** (0,3978), **Bappenda 1** (0,3480), dan **PDAM 2** (0,1922).
>
> Perlu ditegaskan bahwa peringkat ini merupakan perangkat ***early-warning screening*** guna mengarahkan jadwal peninjauan lapangan di titik dengan beban paparan dan laju pelanggaran visual tertinggi, bukan kesimpulan kausalitas langsung terhadap angka kecelakaan.

**Transisi:** *"Sebagai penutup, slide 29 merangkum empat keterbatasan metodologis dan cakupan observasi selama penyusunan tugas ini."*

---

## Slide 29: Penutup: Keterbatasan Metodologis & Terima Kasih *(Target: 0:40)*

**Poin Kunci:**
- **4 Keterbatasan Teknis & Cakupan**:
  1. **Standar Konversi Fotometri ke Piksel RGB**: belum adanya standar konversi satuan intensitas cahaya fisik (lumen atau lux) ke nilai piksel RGB pada video CCTV.
  2. **Kalibrasi Jangkauan Optimal Polygon ROI**: batas Polygon ROI belum dikalibrasi secara matang untuk jarak pandang optimal dalam membedakan lampu standar dan tidak standar.
  3. **Heterogenitas Kualitas Kamera & Rekayasa Lanjutan**: perbedaan resolusi (`360p` hingga `576p`), sudut sorot, dan sensor antarkamera masih menuntut rekayasa perangkat lunak lanjutan.
  4. **Cakupan 1 Malam (`2 Okt 2026`) & Proksi Kecepatan Piksel ROI**: observasi statistika berasal dari 1 malam (`45,23 menit`) sehingga bersifat *early-warning screening* lintas titik dan bukan tren pertumbuhan multi-bulan, dan kecepatan dihitung dalam satuan piksel `ROI-H/s` terfilter gerak tanpa kalibrasi homografi meter per detik.
- Pita penutup **Terima Kasih.** (**1.790 Frame Teraudit · 16.894 BBox · 5.109 Track 5 CCTV · 0% Kebocoran Split**).

**Naskah Baca:**
> Menutup pemaparan ini, kami mencatat empat keterbatasan secara terbuka. Pertama, belum ada **standar konversi fotometri ke piksel RGB** untuk memetakan satuan intensitas cahaya fisik seperti lumen atau lux ke nilai piksel video CCTV. Kedua, batas **Polygon ROI** belum dikalibrasi untuk jarak pandang optimal. Ketiga, **heterogenitas kualitas kamera** dari `360p` hingga `576p` serta perbedaan sudut sorot masih menuntut rekayasa perangkat lunak lanjutan.
>
> Keempat, dari sisi cakupan kuantitatif, uji statistika ini bersumber dari **satu sesi malam pada 2 Oktober 2026** selama **45,23 menit**, sehingga berfungsi sebagai skrining awal lintas titik dan bukan tren pertumbuhan multi-bulan, sementara pengukuran kecepatan memakai satuan piksel `ROI-H/s` terfilter gerak tanpa kalibrasi homografi meter per detik. Dengan **1.790 frame teraudit**, **16.894 *bounding box***, **5.109 track pada 5 CCTV**, dan **0% kebocoran split**, demikian laporan hasil Kerja Praktek saya. Terima kasih atas perhatian Bapak dan Ibu penguji serta dosen pembimbing.

---

## Catatan Cepat Tanya-Jawab (Antisipasi Penguji)

1. **Mengapa `uint8 -> int16` di dHash (Slide 11 dan 12)?**  
   Jika tetap bertipe `uint8`, pengurangan $G[r, c+1] - G[r, c]$ saat piksel kanan lebih gelap akan mengalami *wrap-around* ke nilai positif besar (misalnya `10 - 20 = 246`). Pada `roi.py:77`, kami memakai perbandingan langsung dan konversi `int16` agar aritmetika selisih selalu aman.
2. **Mengapa Gaussian $11\times 11$ ($\sigma=1{,}5$) pada SSIM (Slide 13)?**  
   Bobot Gaussian mencegah artefak *blocking* dari *box filter* datar ($1/11 = 0{,}091$), memusatkan 82,9% bobot pada area $5 \times 5$ tengah sesuai sistem visual manusia (Wang et al., 2004), serta menjaga kestabilan penyebut di aspal gelap lewat $C_1 = 6{,}50$ dan $C_2 = 58{,}52$.
3. **Mengapa *Class Prior Shift* muncul di Test (Slide 23)?**  
   Partisi disusun berbasis ID kamera, alih-alih diacak per frame, untuk mencegah kebocoran latar jalan yang statis. Kamera *Test* (Bappenda 2 dan PDAM 2) memiliki sudut sorot lebih rendah atau berhadapan langsung dengan arah lampu sehingga proporsi lampu yang tampak menyilaukan (`TidakStandar`) naik hingga 65,4%.
4. **Apa hubungan 60,5% `pseudo` HITL dengan Teacher v3 (Slide 17)?**  
   Secara empiris, sekitar 60,5% proposal *Grounding DINO* diterima langsung tanpa perubahan oleh anotator saat pelabelan. Ketika dataset final yang sama dipakai untuk mengevaluasi *Teacher v3* (`Grounding DINO-tiny`), log epoch 20/20 mencatat `train_loss = 8,698`, `val_mAP50 = 0,5839`, dan `val_F1 = 0,6216`, sehingga performa validasinya berada di kisaran 0,58 hingga 0,62.
5. **Mengapa skor prioritas #1 jatuh ke Pemda 2 meski proporsi tertinggi ada di Bappenda 1 (Slide 28)?**  
   Bappenda 1 memang memiliki proporsi tertinggi (31,09%), tetapi laju kedatangan `TidakStandar` hanya 20,30 track/menit dan kepadatan paparan rata-rata 6,95. Sebaliknya, Pemda 2 menggabungkan proporsi tinggi (29,26%), laju kedatangan tertinggi (76,91 track/menit), serta kepadatan paparan rata-rata 17,07 sehingga skor kompositnya mencapai 0,9422 sebagai target skrining survei nomor satu.
6. **Mengapa uji Mann-Whitney U dipakai untuk paparan dan kecepatan (Slide 26 dan 27)?**  
   Baik kepadatan paparan maupun kecepatan relatif `ROI-H/s` memiliki distribusi miring ke kanan (*skewed*) dengan pencilan antrean. Uji non-parametrik Mann-Whitney U membandingkan peringkat kedua kelompok tanpa mengasumsikan normalitas, lalu dilaporkan bersama ukuran efek *rank-biserial correlation* ($r_{rb}$) agar besarnya perbedaan tetap terbaca proporsional.
