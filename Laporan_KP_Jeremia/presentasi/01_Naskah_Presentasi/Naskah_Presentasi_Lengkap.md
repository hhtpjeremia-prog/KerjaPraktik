# Naskah Presentasi Lengkap Seminar Hasil Kerja Praktek (Slide 1 hingga Slide 24)

**Judul:** Penyusunan Dataset Citra Lampu Kendaraan Malam Hari Berbasis Anotasi *Human-in-the-Loop* dan Deduplikasi *dHash-SSIM* dari Rekaman CCTV Lalu Lintas  
**Pemakalah:** Jeremia Hasiholan Hutapea (NRP 5002231171, Departemen Matematika, FSAD ITS)  
**Instansi:** Dinas Komunikasi dan Informatika Kabupaten Bogor (Bidang Persandian dan Statistik)  
**Pembimbing:** Dr. Budi Setiyono, S.Si., M.T. (ITS) dan Ananto Prasetyo, S.T., M.I.R. (Diskominfo Kab. Bogor)  
**Total Durasi Target:** **14 menit 00 detik** (slot presentasi 12 sampai 15 menit)  
**Benang Merah Presentasi:** ***"Label the unlabeled data."***

---

## 1. Ringkasan Pacing 24 Slide (Target Total: 14 Menit 00 Detik)

### 1.1 Tabel Alokasi Waktu per Segmen

| Segmen | Slide | Judul Ringkas | Target Waktu |
| :--- | :---: | :--- | :---: |
| Pembukaan & Ringkasan | 1 hingga 2 | Sampul, Ringkasan Eksekutif (SCR + 4 Metrik) | 1 mnt 35 dtk |
| Timeline & Masalah | 3 hingga 4 | Gantt Chart, SOTK Diskominfo & Media KP, Hambatan Teknis | 1 mnt 25 dtk |
| Arsitektur, Scraping & ROI | 5 hingga 8 | Pipeline End-to-End, Scraping HLS & 5 Kamera, Sampling Frame, Polygon ROI | 2 mnt 10 dtk |
| Deduplikasi & Sampling | 9 hingga 15 | Mekanisme dHash-SSIM, 4 Kasus Nyata, dHash Kasus 1 & 2, Kernel SSIM, Manual Override, Distribusi | 3 mnt 20 dtk |
| Taksonomi & HITL | 16 hingga 17 | Taksonomi 2 Kelas, Akselerasi HITL | 1 mnt 20 dtk |
| Progresi BBox & Test | 18 hingga 21 | Bappenda 1, Bappenda 3, Pemda 2, Isolasi Split Test | 1 mnt 50 dtk |
| Format, Temuan & Penutup | 22 hingga 24 | Split & Format `.txt` YOLO, *Class Prior Shift*, Keterbatasan & Penutup | 2 mnt 20 dtk |
| **Total** | **24 Slide** | **Alur Lengkap Seminar Hasil KP** | **14 mnt 00 dtk** |

### 1.2 Peta Pacing Kumulatif per Slide

- **Menit 00.00 sampai 01.30:** Slide 1 (`0:40`) dan Slide 2 (`0:50`) -> Buka dengan konteks instansi, masalah utama, dan empat metrik capaian.
- **Menit 01.30 sampai 02.55:** Slide 3 (`0:45`) dan Slide 4 (`0:40`) -> Tunjukkan aktivitas lima bulan KP dan tiga persoalan teknis malam hari.
- **Menit 02.55 sampai 05.10:** Slide 5 (`0:45`), Slide 6 (`0:35`), Slide 7 (`0:25`), dan Slide 8 (`0:30`) -> Jelaskan alur pipeline enam tahap, akuisisi 5 kamera, *Gap Min*, dan *Polygon ROI*.
- **Menit 05.10 sampai 08.30:** Slide 9 (`0:30`), Slide 10 (`0:30`), Slide 11 (`0:20`), Slide 12 (`0:20`), Slide 13 (`0:35`), Slide 14 (`0:25`), dan Slide 15 (`0:30`) -> Uraikan filter bertingkat *dHash-SSIM*, jalur *manual override*, dan hasil sampling per kamera.
- **Menit 08.30 sampai 09.50:** Slide 16 (`0:35`) dan Slide 17 (`0:45`) -> Tegaskan aturan kelas biner, latar negatif pantulan aspal, dan akselerasi HITL 3 kali lipat.
- **Menit 09.50 sampai 11.40:** Slide 18 (`0:28`), Slide 19 (`0:28`), Slide 20 (`0:27`), dan Slide 21 (`0:27`) -> Perlihatkan hasil visual kotak di kamera *Train*, *Validasi*, dan isolasi ketat *Test*.
- **Menit 11.40 sampai 14.00:** Slide 22 (`0:45`), Slide 23 (`0:45`), dan Slide 24 (`0:50`) -> Tutup dengan proporsi split YOLO, temuan *Class Prior Shift*, serta tiga keterbatasan metodologis.

*(Catatan penyesuaian cepat: jika waktu tersisa menipis di tengah paparan, percepat Slide 11 dan 12 menjadi 15 detik per slide dan Slide 18 sampai 21 menjadi 20 detik per slide, sehingga Slide 22 sampai 24 tetap mendapat porsi penuh.)*

---

## 2. Panduan Penyampaian Singkat (Intonasi, Jeda, dan Interaksi Proyektor)

1. **Intonasi dan Penekanan Suara:**
   - Ucapkan kalimat pembuka dan benang merah ***"Label the unlabeled data."*** dengan nada tenang, mantap, dan sedikit lebih pelan agar langsung menancap di ingatan penguji.
   - Beri penekanan jelas setiap menyebut angka inti dataset: **67.790 frame**, **1.790 frame teraudit**, **97,4%**, **16.894 bounding box**, **39,5%**, **68 menjadi 23 detik per frame**, dan **65,4%**.
   - Untuk istilah teknis berbahasa Inggris seperti *Polygon ROI*, *Difference Hash*, *manual override*, dan *Class Prior Shift*, ucapkan secara natural tanpa bergegas, lalu langsung sambungkan dengan fungsi praktisnya.
2. **Pengaturan Jeda (*Pause*):**
   - Ambil jeda **0,5 detik** setiap selesai menyebut blok angka besar agar pendengar sempat mencerna skalanya.
   - Ambil jeda **1 detik** sambil menekan tombol lanjut sebelum membacakan **Kalimat Transisi** atau tepat setelah berpindah slide, sehingga transisi visual dan suara berjalan serempak.
3. **Cara Menunjuk Visual di Proyektor:**
   - Gunakan **telapak tangan terbuka** atau *laser pointer* dengan gerakan tenang. Hindari menggoyangkan *pointer* memutar terus-menerus di satu titik.
   - **Aturan 2 Detik:** menoleh dan menunjuk layar proyektor maksimal 2 detik untuk mengarahkan mata penguji ke panel yang dimaksud, lalu putar kembali pandangan wajah Anda ke arah penguji dan pembimbing saat menjelaskan maknanya.
   - Selalu tunjuk sesuai urutan baca diagram di slide: **kiri ke kanan** untuk alur pipeline (Slide 5, 7, 9, 11, 12, 13) dan **kiri atas -> kanan atas -> kiri bawah -> kanan bawah** untuk kisi *2x2* atau *2x3* (Slide 8, 10, 18, 19, 20).

---

## 3. Naskah Presentasi Lengkap (Slide 1 hingga Slide 24)

---

### Slide 1: Sampul & Motivasi Awal *(Target: 0:40)*

**Fokus Visual di Layar (Apa yang Harus Ditunjuk di Proyektor):**
- Arahkan pandangan ke judul utama di tengah atas dan nama pemakalah beserta afiliasi ITS serta Diskominfo Kabupaten Bogor.
- Tunjuk singkat kutipan motivasi utama ***"Label the unlabeled data."*** saat masuk ke paragraf kedua.

**Poin Kunci:**
- Salam pembuka kepada Bapak/Ibu penguji serta kedua pembimbing dari ITS dan Diskominfo Kabupaten Bogor.
- Identitas pemakalah (Jeremia Hasiholan Hutapea, NRP 5002231171, Departemen Matematika FSAD ITS) dan lokasi KP (Bidang Persandian dan Statistik, Diskominfo Kab. Bogor).
- Benang merah utama seluruh paparan: ***"Label the unlabeled data."***

**Naskah Baca:**
> Selamat pagi/siang Bapak dan Ibu penguji serta dosen pembimbing yang saya hormati. Saya Jeremia Hasiholan Hutapea, mahasiswa Departemen Matematika FSAD ITS dengan NRP 5002231171. Pada kesempatan ini saya memaparkan hasil Kerja Praktek saya di Dinas Komunikasi dan Informatika Kabupaten Bogor, Bidang Persandian dan Statistik, yang berjudul **"Penyusunan Dataset Citra Lampu Kendaraan Malam Hari Berbasis Anotasi *Human-in-the-Loop* dan Deduplikasi *dHash-SSIM* dari Rekaman CCTV Lalu Lintas"**.
>
> Proyek ini berangkat dari satu gagasan utama: ***"Label the unlabeled data."*** Kami ingin mengolah aliran rekaman CCTV lalu lintas yang semula mentah, kontinu, dan belum berlabel menjadi dataset citra teraudit untuk melatih detektor visi komputer.

**Kalimat Transisi:**
> *"Gambaran utuh mengenai masalah, solusi, dan capaian proyek ini terangkum dalam ringkasan eksekutif pada slide kedua."*

---

### Slide 2: Ringkasan Eksekutif (Kerangka SCR) *(Target: 0:50)*

**Fokus Visual di Layar (Apa yang Harus Ditunjuk di Proyektor):**
- Tunjuk kolom atau blok **Situation**, **Complication**, dan **Resolution** secara berurutan dari kiri ke kanan.
- Pada bagian **Resolution**, sapukan tangan ke alur `[Citra Tanpa Label] -> [Foundation Model] -> [Citra Berlabel]` dan sorot empat kartu metrik utama di bagian bawah/kanan (**1.790 Frame Teraudit**, **16.894 Bounding Box**, **0% Kebocoran Split**, **~3x Lebih Cepat**).

**Poin Kunci:**
- *Situation*: Diskominfo Kab. Bogor belum memiliki data terstruktur untuk menganalisis tren kendaraan berlampu tidak standar maupun mengkuantisasi pelanggaran visual jalan raya secara objektif; tersedia **67.790 frame** CCTV ATCS malam hari dari **5 titik kamera** yang belum berlabel.
- *Complication*: pelabelan manual penuh berjalan lambat (**~68 dtk/frame**); *auto-labeling* mentah rentan terhadap *label noise* (frame statis, *glare*, dan pantulan aspal); split acak berisiko menimbulkan *data leakage* antar-frame pada kamera yang sama.
- *Resolution*: *pipeline* 4 tahap (*Filtering* ROI + *dHash-SSIM*, *Pre-labeling* *Grounding DINO-tiny*, *Audit HITL*, dan *Isolasi Split* berbasis ID kamera) menghasilkan **1.790 Frame Teraudit** (reduksi **97,4%**), **16.894 Bounding Box** (**39,5%** koreksi/tambah HITL, **100%** audit manusia), **0% Kebocoran Split** (Test **100%** manual murni), serta kecepatan **~3x Lebih Cepat** (68 menjadi **23 dtk/frame**).

**Naskah Baca:**
> Melalui kerangka *Situation, Complication, dan Resolution*, kondisi awalnya berawal dari ketiadaan data terstruktur di Diskominfo Kabupaten Bogor untuk menganalisis tren kendaraan berlampu tidak standar dan mengkuantisasi pelanggaran visual jalan raya secara objektif. Meski tersedia **67.790 frame** rekaman CCTV ATCS malam hari dari lima titik kamera, seluruh frame tersebut masih polos tanpa label.
>
> Ada tiga kendala yang langsung muncul. Pelabelan manual dari nol menyita waktu sekitar **68 detik per frame**, *auto-labeling* mentah mudah terjebak *label noise* akibat frame statis maupun pantulan aspal, dan pembagian data acak per frame berisiko membocorkan latar jalan yang sama ke data uji.
>
> Untuk mengatasinya, kami merancang *pipeline* empat tahap: penyaringan *Polygon ROI* dan *dHash-SSIM*, *pre-labeling* dengan *Grounding DINO-tiny*, audit *Human-in-the-Loop* (HITL), serta isolasi partisi berbasis ID kamera. Alur ini mengubah citra polos melalui *Foundation Model* menjadi dataset siap pakai berisi **1.790 frame teraudit** setelah reduksi **97,4%**, lengkap dengan **16.894 *bounding box*** yang mencakup **39,5%** koreksi atau penambahan oleh anotator. Seluruh split mencatat **0% kebocoran** dengan partisi *Test* **100% manual murni**, sedangkan laju anotasi meningkat sekitar **3 kali lebih cepat** dari 68 menjadi **23 detik per frame**.

**Kalimat Transisi:**
> *"Seluruh capaian tersebut dikerjakan selama lima bulan Kerja Praktek seperti terlihat pada lini masa di slide berikutnya."*

---

### Slide 3: Timeline & Dokumentasi Kegiatan KP *(Target: 0:45)*

**Fokus Visual di Layar (Apa yang Harus Ditunjuk di Proyektor):**
- Tunjuk diagram **Gantt chart** lima bulan (`JUL | AGU | SEP | OKT | NOV`) di bagian kiri atas dari baris pertama hingga kelima.
- Tunjuk bagan **Struktur Organisasi Diskominfo Kab. Bogor (SOTK)** di kiri bawah saat menyebut Bidang Persandian dan Statistik.
- Sapukan pandangan/tangan ke **kolase 6 dokumentasi** di sisi kanan (foto *on-site*, GIF rapat koordinasi, dua GIF *dashboard* Excel analisis survei, foto tim, dan video singkat *muted* di bingkai polaroid tengah-kanan).

**Poin Kunci:**
- *Gantt chart* 5 tahapan (`JUL | AGU | SEP | OKT | NOV`):
  1. **Orientasi & Buku Stat.** (`JUL sampai AGU`, *on-site* 13 Jul sampai 31 Agu di Diskominfo Kab. Bogor).
  2. **Scraping Data CCTV** (`SEP`, pengambilan aliran CCTV malam hari).
  3. **ROI, Dedup & Wave 0** (`OKT`, **528 frame** kurasi manual awal murni tanpa proposal model, **~68 dtk/frame**).
  4. **Wave 1 & 2 (`DINO -> HITL`)** (`OKT sampai NOV`, **277 frame** Wave 1 + **985 frame** Wave 2 dalam **8 jam**, **~23 dtk/frame**).
  5. **Audit & Format YOLO** (`NOV`, verifikasi split antar-kamera & label `.txt`).
- Bagan SOTK Diskominfo Kab. Bogor di kiri bawah dan kolase 6 dokumentasi kegiatan di sisi kanan.

**Naskah Baca:**
> Slide ini menyajikan lini masa lima bulan Kerja Praktek bersama struktur organisasi Diskominfo Kabupaten Bogor di kiri bawah dan dokumentasi lapangan di sisi kanan. Kegiatan dimulai dengan fase *on-site* pada **13 Juli hingga 31 Agustus 2026** untuk orientasi tata kelola data serta dukungan penyusunan *Buku Statistik Sektoral*, seperti tampak pada cuplikan rapat koordinasi dan olah *dashboard* Excel di kolase kanan. Pada bulan **September**, saya melanjutkan pengambilan rekaman CCTV ATCS, lalu memasuki **Oktober** untuk tahap *Polygon ROI*, deduplikasi *dHash-SSIM*, dan **Wave 0** yang mengkurasi **528 frame** secara manual penuh pada kecepatan sekitar **68 detik per frame**.
>
> Memasuki akhir **Oktober hingga November**, tahap keempat menjalankan **Wave 1** (Proposal DINO R1 dan Kurasi HITL R1) serta **Wave 2** (Proposal DINO R2 dan Kurasi HITL R2) sehingga **1.262 frame** tambahan selesai dalam **8 jam** kerja efektif pada kecepatan sekitar **23 detik per frame**. Rangkaian ini ditutup pada bulan **November** melalui audit partisi dan finalisasi format dataset YOLO.

**Kalimat Transisi:**
> *"Di balik jadwal tersebut, rekaman malam hari menyimpan tiga persoalan teknis utama yang harus diselesaikan oleh arsitektur sistem."*

---

### Slide 4: Identifikasi Hambatan Teknis *(Target: 0:40)*

**Fokus Visual di Layar (Apa yang Harus Ditunjuk di Proyektor):**
- Tunjuk tiga kartu atau blok masalah secara berurutan dari satu ke tiga: **Derau Optik Malam Hari**, **Redundansi Ekstrem Kamera Statis**, dan **Biaya Anotasi Manual & Risiko Kebocoran Split**.

**Poin Kunci:**
1. Derau optik malam hari (*glare*, pantulan cahaya di aspal basah, dan gangguan lampu reklame pinggir jalan).
2. Redundansi ekstrem kamera statis pada **67.790 frame**.
3. Biaya anotasi manual penuh (**~68 dtk/frame**) dan risiko *data leakage* jika split dilakukan acak per frame.

**Naskah Baca:**
> Rekaman CCTV malam hari memunculkan tiga hambatan teknis yang saling berkaitan. Pertama, **derau optik**, karena pendaran silau dan pantulan lampu di permukaan aspal basah sering menyerupai lampu kendaraan dan memicu deteksi palsu, ditambah gangguan lampu reklame di pinggir jalan. Kedua, **redundansi ekstrem** dari kamera yang terpasang statis, sehingga puluhan ribu frame berurutan nyaris kembar.
>
> Ketiga, **biaya anotasi dan risiko kebocoran data**. Menggambar kotak secara manual pada ribuan frame terlalu lambat, sementara membagi data latih dan uji secara acak per frame akan membocorkan latar jalan yang sama ke set pengujian.

**Kalimat Transisi:**
> *"Untuk menjawab ketiga persoalan itu, saya menyusun arsitektur pipeline enam tahap pada slide 5."*

---

### Slide 5: Arsitektur Pipeline End-to-End *(Target: 0:45)*

**Fokus Visual di Layar (Apa yang Harus Ditunjuk di Proyektor):**
- Tunjuk diagram alir `fig01b_logika_pipeline_v19.png` secara berurutan dari **Tahap 1** sampai **Tahap 6**.
- Sorot cabang **Retensi Manual (`manual_override`)** di dekat Tahap 3 serta blok **3 Gelombang Anotasi (Wave 0, Wave 1, Wave 2)** di Tahap 4.

**Poin Kunci:**
- 6 tahapan terintegrasi dari akuisisi video HLS hingga paket dataset YOLO teraudit.
- Benang merah ***"Label the unlabeled data."*** mengikat Tahap 1 sampai Tahap 6.

**Naskah Baca:**
> Diagram alir ini merangkum enam tahapan terintegrasi yang menerjemahkan prinsip ***"Label the unlabeled data."*** dari hulu ke hilir.
>
> Tahap 1 melakukan akuisisi aliran HLS tanpa *re-encode*. Tahap 2 menerapkan *Polygon ROI* untuk memfokuskan gambar pada badan jalan, lalu Tahap 3 menyaring duplikat dengan filter bertingkat *dHash* dan *SSIM* sambil tetap menyediakan jalur retensi manual bagi kejadian lampu langka. Tahap 4 menjalankan anotasi tiga gelombang: **Wave 0** untuk kurasi manual awal **528 frame** tanpa proposal model, **Wave 1** untuk Proposal DINO R1 dan Kurasi HITL R1, serta **Wave 2** untuk Proposal DINO R2 dan Kurasi HITL R2. Akhirnya, Tahap 5 memisahkan partisi *Train, Validasi, dan Test* berbasis ID kamera sebelum Tahap 6 mengaudit pasangan citra dan label `.txt` format YOLO.

**Kalimat Transisi:**
> *"Pembahasan rinci dimulai dari Tahap 1 dan 2, yaitu proses scraping HLS, pemetaan lima kamera, dan penyaringan awal sebelum Polygon ROI."*

---

### Slide 6: Proses Scraping HLS & Pemilihan 5 Titik CCTV *(Target: 0:35)*

**Fokus Visual di Layar (Apa yang Harus Ditunjuk di Proyektor):**
- Tunjuk kotak perintah **`FFmpeg -c copy -an`** beserta stempel waktu akuisisi (**2 Oktober 2026, 18.57 hingga 19.44 WIB**) di bagian awal diagram.
- Tunjuk tata letak **zig-zag 2 baris** lima kamera: baris atas (**Bappenda 1**, **Bappenda 3** ke *Train*; **Pemda 2** ke *Validasi*) dan baris bawah (**Bappenda 2**, **PDAM 2** ke *Test*).

**Poin Kunci:**
- Akuisisi **2 Oktober 2026** pukul **18.57 hingga 19.44 WIB** pada koridor utama **Bogor, Depok, dan Cibinong** memakai **`FFmpeg -c copy -an`** (HLS *stream copy* tanpa *re-encode* dan tanpa audio).
- Total **67.790 frame** (**2.713,6 detik**) dari 5 titik kamera:
  - **Train:** Simpang Bappenda 1 (`600,0 dtk`; `15.000 frame`; `704x576`; `18.57.59 WIB`) & Simpang Bappenda 3 (`600,0 dtk`; `15.000 frame`; `640x480`; `19.18.42 WIB`).
  - **Validasi:** Simpang Pemda 2 (`313,6 dtk` berakhir lebih awal; `7.840 frame`; `640x480`; `19.39.06 WIB`).
  - **Test (100% manual murni):** Simpang Bappenda 2 (`600,0 dtk`; `15.000 frame`; `640x480`; `19.08.17 WIB`) & Simpang PDAM 2 (`600,0 dtk`; `14.950 frame`; `640x360` dengan sudut sorot lebih rendah; `19.28.54 WIB`).

**Naskah Baca:**
> Diagram zig-zag dua baris ini merinci proses *scraping* lima aliran CCTV ATCS pada **2 Oktober 2026** pukul **18.57 hingga 19.44 WIB** di koridor utama Bogor, Depok, dan Cibinong. Kelima aliran HLS direkam berurutan memakai **`FFmpeg -c copy -an`** agar video asli tersimpan utuh tanpa *re-encode* dan tanpa kanal audio, menghasilkan total **67.790 frame** atau **2.713,6 detik**.
>
> Kelima kamera dipetakan dengan skema *camera-disjoint* sejak awal. Pada baris atas, **Simpang Bappenda 1** (600,0 detik; 15.000 frame; 704x576; 18.57.59 WIB) dan **Simpang Bappenda 3** (600,0 detik; 15.000 frame; 640x480; 19.18.42 WIB) masuk ke partisi **Train** sebagai basis Wave 0 hingga Wave 2, sementara **Simpang Pemda 2** (313,6 detik karena aliran berakhir lebih awal; 7.840 frame; 640x480; 19.39.06 WIB) diisolasi ke **Validasi** untuk kalibrasi *threshold*. Pada baris bawah, **Simpang Bappenda 2** (600,0 detik; 15.000 frame; 640x480; 19.08.17 WIB) dan **Simpang PDAM 2** (600,0 detik; 14.950 frame; resolusi 640x360 dengan sudut sorot lebih rendah; 19.28.54 WIB) dikunci penuh di partisi **Test** melalui Wave 0 murni tanpa proposal model.

**Kalimat Transisi:**
> *"Setelah kelima video tersimpan, sistem lebih dulu memangkas jumlah kandidat lewat sampling temporal pada slide 7 sebelum memotong ROI."*

---

### Slide 7: Pre-Filtering: Tahap Sampling Frame Temporal *(Target: 0:25)*

**Fokus Visual di Layar (Apa yang Harus Ditunjuk di Proyektor):**
- Tunjuk blok aturan **Gap Min** di bagian atas untuk video **25 fps** (`Wave 0 >= 30 frame`, `Wave 2 Train >= 6 frame`, `Wave 2 Val >= 8 frame`).
- Tunjuk perbandingan contoh nyata Bappenda 1 di bagian bawah: **`f_2`** yang langsung ditolak/dilewati (`Δ = 2 frame`, `0,08 dtk`) dan **`f_30`** yang lolos (`Δ = 30 frame`, `1,20 dtk`).

**Poin Kunci:**
- *Pre-filtering* deterministik pada video mentah **25 fps** sebelum tahap *Polygon ROI*: kandidat dipilih hanya jika memenuhi **Gap Min** (**Wave 0 >= 30 frame / 1,20 dtk**, **Wave 2 Train >= 6 frame / 0,24 dtk**, **Wave 2 Val >= 8 frame / 0,32 dtk**).
- Contoh nyata Bappenda 1: **`f_2`** ($\Delta = 2$ frame / `0,08 dtk`) **dilewati** sebelum *Polygon ROI*, sedangkan **`f_30`** ($\Delta = 30$ frame / `1,20 dtk`) **dipilih** ke tahap *masking* dan *crop* ROI.

**Naskah Baca:**
> Tahap penyaringan paling awal adalah **Sampling Frame Temporal** secara deterministik pada video mentah **25 fps**. Alih-alih mengolah seluruh **67.790 frame**, sistem hanya meloloskan kandidat jika jarak temporalnya memenuhi batas **Gap Min**: minimal **30 frame** (1,20 detik) pada Wave 0, **6 frame** (0,24 detik) pada Wave 2 Train, dan **8 frame** (0,32 detik) pada Wave 2 Validasi.
>
> Contoh nyata di bagian bawah menunjukkan cara kerjanya pada Simpang Bappenda 1. Kandidat **`f_2`** yang hanya berjarak **2 frame** atau **0,08 detik** dari `f_0` langsung dilewati sebelum proses *masking*, sedangkan **`f_30`** yang berjarak **30 frame** dengan pergeseran kendaraan yang jelas diteruskan ke tahap *Polygon ROI*.

**Kalimat Transisi:**
> *"Kandidat yang lolos sampling temporal kemudian dibersihkan area non-jalannya menggunakan Polygon ROI pada slide 8."*

---

### Slide 8: Pembatasan Area Pengamatan (Polygon ROI) *(Target: 0:30)*

**Fokus Visual di Layar (Apa yang Harus Ditunjuk di Proyektor):**
- Tunjuk **kisi 2x3** (`fig02_kamera_roi_split_v20.png`): lima sel pertama yang memperlihatkan bentuk poligon badan jalan dan masker hitam `(0,0,0)` pada **Bappenda 1, Bappenda 3, Pemda 2, Bappenda 2, dan PDAM 2** sesuai warna partisinya.
- Akhiri dengan menunjuk **Slot 6 (kanan bawah)** yang berisi ringkasan **Kebijakan Teknis Polygon ROI**.

**Poin Kunci:**
- Kisi visual **2x3**: lima kamera sesuai warna partisi *Train*, *Validasi*, dan *Test*, sedangkan **Slot 6** merangkum kebijakan teknis.
- Area di luar poligon badan jalan diberi masker hitam **`(0,0,0)`** untuk membuang lampu toko, reklame, dan trotoar, lalu di-*crop* ke persegi pembatas terkecil hingga sisi terpanjang maksimal **640 piksel** tanpa distorsi rasio aspek.

**Naskah Baca:**
> Agar anotator dan detektor tidak terganggu lampu reklame maupun bangunan di pinggir jalan, kami menggambar **Polygon ROI** untuk masing-masing kamera guna menghitamkan area di luar badan jalan dengan nilai **`(0,0,0)`**. Potongan tersebut lalu diskalakan dengan sisi terpanjang maksimal **640 piksel** tanpa mengubah rasio aspek kendaraan.
>
> Kisi **2x3** ini memperlihatkan poligon ROI kelima kamera sesuai warna partisi *Train*, *Validasi*, dan *Test*, beserta ringkasan kebijakan teknisnya pada panel keenam. Dengan demikian, kandidat dari **67.790 frame** mentah siap masuk ke penyaringan duplikat bertingkat.

**Kalimat Transisi:**
> *"Pada slide 9, kita masuk ke mekanisme filter dHash dan SSIM untuk menyaring frame yang masih hampir identik."*

---

### Slide 9: Sampling & Deduplikasi (1/7): Mekanisme Filter dHash & SSIM *(Target: 0:30)*

**Fokus Visual di Layar (Apa yang Harus Ditunjuk di Proyektor):**
- Gerakkan tangan mengikuti diagram alur 5 tahap di bagian atas dari kiri ke kanan: **Sampling Frame (`Gap Min` / Interval Tetap)** -> **Polygon ROI** -> **Filter dHash (`8x9 int16`)** -> **Filter SSIM (`11x11` Gaussian)** -> **Retensi Manual / Pool Kurasi (`manual_override`)**.
- Tunjuk singkat **kisi 2x2 di bagian bawah** yang merangkum empat skenario keputusan filter.

**Poin Kunci:**
- Alur 5 tahap lengkap dari *Sampling Frame* hingga *Pool Kurasi* beserta jalur penyelamatan **`manual_override`**.
- Kisi **2x2** di bawah merangkum 4 skenario keputusan: Kasus 1 (ditolak dHash), Kasus 2 (ditolak SSIM), Kasus 3 (lolos otomatis), dan Kasus 4 (*manual override*).

**Naskah Baca:**
> Untuk menyaring frame berulang secara efisien, alur penyaringan berjalan dari **Sampling Frame** dan **Polygon ROI** menuju dua lapis filter otomatis. Lapisan pertama adalah **dHash 64-bit (`8x9 int16`)** yang bekerja dalam hitungan mikrodetik untuk membuang pasangan yang nyaris identik, lalu lapisan kedua memverifikasi struktur lokal dengan **SSIM berjendela Gaussian `11x11`** pada ukuran seragam **`160x120`**.
>
> Jika suatu frame tertolak aturan otomatis padahal merekam lampu tidak standar yang langka, operator tetap dapat menyelamatkannya lewat jalur **Retensi Manual (`manual_override`)** sebelum masuk ke *Pool Kurasi*. Empat skenario keputusan di bagian bawah merangkum seluruh jalur tersebut, dan contoh citra nyatanya tersaji pada slide 10.

**Kalimat Transisi:**
> *"Slide 10 memperlihatkan keempat pasangan frame nyata tersebut dari kamera Simpang Bappenda 1."*

---

### Slide 10: Sampling & Deduplikasi (2/7): 4 Contoh Kasus Nyata Bappenda 1 *(Target: 0:30)*

**Fokus Visual di Layar (Apa yang Harus Ditunjuk di Proyektor):**
- Tunjuk keempat kuadran **2x2** secara berurutan:
  1. Kiri atas (**Kasus 1:** Frame 60 vs 90, label ditolak dHash).
  2. Kanan atas (**Kasus 2:** Frame 1800 vs 1830, label ditolak SSIM).
  3. Kiri bawah (**Kasus 3:** Frame 270 vs 300, label lolos otomatis).
  4. Kanan bawah (**Kasus 4:** Frame 11.636 vs 11.643, label `manual_override`).

**Poin Kunci:**
- 4 pasang *frame* nyata Simpang Bappenda 1 (`src/data/roi.py`):
  1. **Frame 60 vs Frame 90** ($\Delta = 30$): $d_H = 3 \le 4$ -> **Ditolak dHash** tanpa perlu SSIM.
  2. **Frame 1800 vs Frame 1830** ($\Delta = 30$): $d_H = 5 > 4$ (lolos dHash), tetapi $\text{SSIM} = 0,9551 \ge 0,92$ -> **Ditolak SSIM**.
  3. **Frame 270 vs Frame 300** ($\Delta = 30$): $d_H = 9 > 4$ dan $\text{SSIM} = 0,8740 < 0,92$ -> **Lolos Otomatis**.
  4. **Frame 11.636 vs Frame 11.643** ($\Delta = 7 < 30$): $d_H = 4$, $\text{SSIM} = 0,8775$, tertolak otomatis namun **Dipertahankan Operator (`manual_override`)** karena memuat lampu langka.

**Naskah Baca:**
> Tampilan **2x2** ini menyajikan empat pasangan frame nyata dari Simpang Bappenda 1 yang dihitung langsung dengan fungsi di `src/data/roi.py`, seluruhnya pada jarak sampling **$\Delta = 30$ frame** untuk kasus otomatis. Pada **Kasus 1**, Frame 60 dan Frame 90 langsung ditolak oleh *dHash* karena jarak Hamming-nya hanya **3 bit** ($d_H = 3 \le 4$), sehingga sistem tidak perlu menghitung SSIM. Pada **Kasus 2**, Frame 1800 dan Frame 1830 lolos *dHash* ($d_H = 5 > 4$), tetapi tertahan di lapis kedua karena skor **SSIM-nya 0,9551** ($\ge 0,92$).
>
> Sebaliknya, pada **Kasus 3**, Frame 270 dan Frame 300 lolos kedua penyaring dengan $d_H = 9$ dan skor SSIM **0,8740** ($< 0,92$). Sementara pada **Kasus 4**, Frame 11.643 sebenarnya tertolak otomatis karena hanya berjarak **7 frame** dari Frame 11.636, namun dipertahankan oleh operator melalui **`manual_override`** karena merekam contoh lampu tidak standar yang jarang melintas.

**Kalimat Transisi:**
> *"Proses di balik layar yang membuat dHash bisa menolak atau meloloskan kandidat dalam hitungan mikrodetik ditunjukkan pada slide 11."*

---

### Slide 11: Sampling & Deduplikasi (3/7): Visualisasi Teknikal dHash, Kasus 1 (Ditolak) *(Target: 0:20)*

**Fokus Visual di Layar (Apa yang Harus Ditunjuk di Proyektor):**
- Ikuti empat langkah diagram layar penuh dari **kiri ke kanan**: dua gambar ROI (**Frame 60 vs Frame 90**), matriks **`8x9 int16`**, peta bit gradien **`8x8` (64 bit)**, lalu blok **XOR** dengan hasil **$d_H = 3 \le 4$ (Ditolak)**.

**Poin Kunci:**
- Diagram layar penuh **Kasus 1** (**Frame 60 vs Frame 90**, $\Delta = 30$, selang **1,2 detik**).
- Alur 4 langkah: **2 Input ROI Frames** -> **Resize `8x9` & `uint8 -> int16`** (`src/data/roi.py` baris 77) -> **Gradien Horizontal `8x8` (64 bit)** -> **XOR & Jarak Hamming $d_H = 3 \le 4$ (Ditolak)**.

**Naskah Baca:**
> Diagram ini membedah empat langkah kerja *Difference Hash* pada **Kasus 1**, yang membandingkan **Frame 60 dan Frame 90** ($\Delta = 30$ frame, selang **1,2 detik**) pada potongan ROI Bappenda 1. Kedua gambar diperkecil ke matriks grayscale **`8x9` piksel** dan dikonversi dari **`uint8` ke `int16`** sesuai `src/data/roi.py` baris 77 agar pengurangan piksel bebas dari *unsigned underflow*.
>
> Selanjutnya, setiap piksel dibandingkan dengan tetangga kanannya sehingga terbentuk peta gradien biner **`8x8` (64 bit)**. Saat kedua peta tersebut di-**XOR**, hanya ada **3 bit yang berbeda** ($d_H = 3 \le 4$), sehingga Frame 90 langsung ditolak dalam hitungan mikrodetik tanpa menjalankan SSIM.

**Kalimat Transisi:**
> *"Pada slide 12, kita lihat pasangan berjarak 30 frame yang pergerakan kendaraannya cukup besar untuk lolos ke tahap SSIM."*

---

### Slide 12: Sampling & Deduplikasi (4/7): Visualisasi Teknikal dHash, Kasus 2 (Lolos ke SSIM) *(Target: 0:20)*

**Fokus Visual di Layar (Apa yang Harus Ditunjuk di Proyektor):**
- Tunjuk pasangan input **Frame 270 vs Frame 300** di sebelah kiri, lalu lompat ke blok **XOR** di paling kanan untuk menunjukkan **9 bit yang berbeda ($d_H = 9 > 4$)** dan status **Lolos ke SSIM**.

**Poin Kunci:**
- Diagram layar penuh **Kasus 2** (**Frame 270 vs Frame 300**, $\Delta = 30$, selang **1,2 detik**).
- Alur 4 langkah: **Frame 270 vs Frame 300** -> **Resize `8x9` (`int16`)** -> **Gradien `8x8`** -> **XOR menghasilkan $d_H = 9 > 4$ (Lolos ke SSIM)**.

**Naskah Baca:**
> Pada **Kasus 2**, sistem membandingkan **Frame 270 dan Frame 300** yang sama-sama berjarak **$\Delta = 30$ frame** (**1,2 detik**) melalui tahapan reduksi `8x9` `int16` dan gradien biner `8x8` yang identik. Karena arus kendaraan bergeser lebih signifikan, operasi **XOR** mencatat **9 bit yang berbeda** ($d_H = 9 > 4$). Nilai yang melampaui ambang **4 bit** ini membuat kandidat Frame 300 diteruskan ke uji struktural **SSIM**.

**Kalimat Transisi:**
> *"Namun lolos dari dHash belum menjamin perbedaan visualnya cukup berarti; cara kerja SSIM menyaring kasus perbatasan dijelaskan pada slide 13."*

---

### Slide 13: Sampling & Deduplikasi (5/7): Kernel Gaussian & SSIM Spasial *(Target: 0:35)*

**Fokus Visual di Layar (Apa yang Harus Ditunjuk di Proyektor):**
- Tunjuk **Panel Kiri**: dua citra ROI grayscale `160x120` (**Frame 1800 vs Frame 1830**).
- Tunjuk **Panel Tengah**: kurva/matriks **Kernel Gaussian `11x11`** yang memusat di tengah dibanding *box filter* datar.
- Tunjuk **Panel Kanan**: **Peta Kemiripan Spasial SSIM** (warna kuning terang untuk latar mirip, biru-ungu gelap untuk objek bergerak) beserta skor **0,9551** dan pembanding **0,8740**.

**Poin Kunci:**
- **Panel 1:** 2 frame ROI `160x120` grayscale yang lolos dHash (**Frame 1800 vs Frame 1830**, $\Delta = 30$ frame / **1,2 detik**, $d_H = 5 > 4$).
- **Panel 2:** Kernel Gaussian **`11x11`** ($\sigma = 1,5$), pusat **7,1%**, `3x3` = **47,9%**, `5x5` = **82,9%**, bebas *blocking* dibanding *box filter* datar (`1/11 = 0,091`).
- **Panel 3:** Peta kemiripan spasial SSIM ($C_1 = 6,50$; $C_2 = 58,52$) menghasilkan skor rata-rata **0,9551 >= 0,92** -> ditolak sebagai *near-duplicate*; pembanding lolos **Frame 270 vs 300** ($\Delta = 30$, **SSIM = 0,8740** `< 0,92`).

**Naskah Baca:**
> Slide ini menguraikan tiga tahap perhitungan *Structural Similarity Index* atau **SSIM** pada fungsi `compute_ssim`. Di **panel kiri**, dua frame kandidat yang lolos *dHash*, yaitu **Frame 1800 dan Frame 1830** ($\Delta = 30$ frame atau **1,2 detik**, dengan $d_H = 5$), disiapkan dalam format ROI grayscale berukuran **`160x120` piksel**.
>
> Di **panel tengah**, kedua citra dipindai dengan **jendela spasial Gaussian `11x11`** ($\sigma = 1,5$). Berbeda dari *box filter* datar berbobot seragam **0,091** yang memicu artefak kotak di tepi lampu, bobot Gaussian memusat sebesar **7,1%** di titik tengah (area `3x3` menyumbang **47,9%** dan `5x5` menyumbang **82,9%**), lalu melandai halus ke tepi untuk meniru fokus mata manusia.
>
> Di **panel kanan**, rumus SSIM dengan konstanta stabilisator malam **$C_1 = 6,50$** dan **$C_2 = 58,52$** menghasilkan **peta kemiripan spasial**: kuning terang menandakan latar jalan yang identik ($\approx 1,0$), sementara biru-ungu gelap menandai pergeseran kendaraan. Rata-rata peta antara Frame 1800 dan 1830 mencapai **SSIM = 0,9551** ($\ge 0,92$), sehingga Frame 1830 ditolak sebagai *near-duplicate*, berbeda dari pasangan lolos **Frame 270 vs 300** yang mencatat **SSIM = 0,8740**.

**Kalimat Transisi:**
> *"Di luar aturan otomatis tersebut, slide 14 memperlihatkan alasan operator tetap perlu menyelamatkan kejadian langka secara manual."*

---

### Slide 14: Sampling & Deduplikasi (6/7): Manual Override (Kejadian Langka) *(Target: 0:25)*

**Fokus Visual di Layar (Apa yang Harus Ditunjuk di Proyektor):**
- Tunjuk perbandingan **Frame 11.636 Existing** dan **Frame 11.643 Manual Override** pada ROI Bappenda 1 (`527x440 px`).
- Sorot lingkaran atau kotak kendaraan berlampu tidak standar yang melintas di Frame 11.643 serta indikator metrik ($\Delta = 7$, $d_H = 4$, `SSIM = 0,8775`).

**Poin Kunci:**
- Kasus 4 (**Frame 11.636 Existing** vs **Frame 11.643 Manual Override**, Bappenda 1 ROI `527x440 px`).
- Otomatis **tertolak aturan Gap Min** ($\Delta = 7 < 30$ frame, ~**0,28 dtk**) dan **$d_H = 4 \le 4$** (walaupun $\text{SSIM} = 0,8775 < 0,92$).
- **Dipertahankan Operator (`manual_override`)** karena merekam kendaraan berlampu `TidakStandar` langka agar variasi kelas minoritas tetap terjaga sebelum masuk pool kurasi Wave 1 dan 2.

**Naskah Baca:**
> Slide ini menyoroti jalur penyelamatan **Manual Override** pada Kasus 4 antara **Frame 11.636** yang sudah berada di pool utama dan kandidat **Frame 11.643** pada ROI Simpang Bappenda 1. Secara otomatis, kandidat ini gugur karena hanya berjarak **$\Delta = 7$ frame** (~**0,28 detik**), jauh di bawah batas *Gap Min* **30 frame**, sekaligus mencatat $d_H = 4 \le 4$ meski nilai SSIM-nya turun ke **0,8775**.
>
> Saat peninjauan visual, operator melihat kemunculan kendaraan berlampu tidak standar yang sangat jarang melintas. Karena itu, frame ini dipertahankan melalui **`manual_override`** supaya ragam kelas minoritas tetap masuk ke dataset *Train* sebelum tahap anotasi Wave 1 dan 2.

**Kalimat Transisi:**
> *"Hasil agregasi dari penyaringan otomatis dan jalur override di kelima kamera terangkum pada grafik distribusi di slide 15."*

---

### Slide 15: Sampling & Deduplikasi (7/7): Distribusi per Kamera *(Target: 0:30)*

**Fokus Visual di Layar (Apa yang Harus Ditunjuk di Proyektor):**
- Tunjuk **grafik batang** per kamera (**Bappenda 1, Bappenda 3, Pemda 2, Bappenda 2, PDAM 2**) untuk membedakan porsi **Wave 0** (lolos otomatis vs `manual_override`) dan ekspansi **Wave 1 serta Wave 2**.
- Sorot catatan jumlah penolakan **312 dHash + 9 SSIM** pada Wave 1.

**Poin Kunci:**
- **528 frame Wave 0** (kurasi manual awal): **161 lolos otomatis** + **367 `manual_override`** (khusus lampu tidak standar langka).
- Pool ekspansi: **Wave 1 meloloskan 279 frame** (**277** teranotasi HITL R1; **312 ditolak via dHash + 9 ditolak via SSIM** pada kandidat yang sudah lolos sampling **`Gap Min >= 30` frame**); **Wave 2 menyiapkan 726 Train + 266 Val** (**992** proposal DINO R2 menjadi **985** kurasi HITL R2).

**Naskah Baca:**
> Grafik batang ini merinci sebaran sampling pada lima titik kamera. Untuk himpunan **528 frame Wave 0** sebagai kurasi manual awal tanpa proposal model, **161 frame** lolos secara otomatis, sedangkan **367 frame** diselamatkan lewat **`manual_override`** karena memuat kendaraan berlampu tidak standar yang kemunculannya singkat.
>
> Pada tahap ekspansi, **Wave 1** meloloskan **279 frame** dengan **277 frame** teranotasi pada putaran HITL R1. Perlu dicatat bahwa penolakan **312 kandidat oleh *dHash*** dan **9 kandidat oleh *SSIM*** di Wave 1 terjadi pada kandidat yang sebelumnya sudah lolos sampling **`Gap Min >= 30` frame**. Selanjutnya, **Wave 2** menyiapkan **726 frame *Train*** dan **266 frame *Validasi*** untuk putaran HITL kedua dengan hasil akhir **985 frame** terkurasi.

**Kalimat Transisi:**
> *"Setelah kumpulan frame terpilih siap, tahap berikutnya menetapkan aturan pembagian kelas anotasi seperti tampak pada slide 16."*

---

### Slide 16: Taksonomi Kelas Operasional & Kebijakan Pantulan *(Target: 0:35)*

**Fokus Visual di Layar (Apa yang Harus Ditunjuk di Proyektor):**
- Tunjuk **strip legenda horizontal** di bagian atas dari kiri ke kanan: **[Hijau] Kelas 0 `Standar`**, **[Merah] Kelas 1 `TidakStandar`**, dan **[Abu-abu] Latar Negatif `Pantulan Aspal`**.
- Turunkan tangan ke gambar visual besar `fig09_kriteria_kelas_lampu_clean.png` di bagian bawah untuk menunjukkan contoh visual pembeda lampu standar, silau/menyimpang, dan pantulan di aspal.

**Poin Kunci:**
- Strip legenda horizontal di atas: **[Hijau] Kelas 0: `Standar`**, **[Merah] Kelas 1: `TidakStandar`**, **[Abu] Latar Negatif: `Pantulan Aspal`**.
- Gambar visual kriteria kelas diperbesar penuh di bawah (`fig09_kriteria_kelas_lampu_clean.png`).
- Pantulan aspal tidak diberi label target YOLO dan dijadikan latar negatif agar detektor belajar mengabaikannya, sementara catatan pantulan disimpan secara internal untuk audit.

**Naskah Baca:**
> Anotasi memakai skema dua kelas operasional berbasis tampilan visual CCTV seperti terlihat pada strip legenda di atas dan contoh visual di bawahnya. **Kelas 0 (`Standar`, penanda hijau)** mencakup lampu utama putih atau kuning hangat yang terarah dengan intensitas wajar. **Kelas 1 (`TidakStandar`, penanda merah)** mencakup pendaran silau berlebih, lampu redup atau mati sebelah, serta warna menyimpang seperti biru atau strobo.
>
> Aturan penting ada pada penanda abu-abu: pantulan cahaya di permukaan aspal tidak diberi label target YOLO dan diperlakukan sebagai **latar belakang negatif** agar detektor terbiasa mengabaikannya. Catatan pantulan tetap kami simpan secara internal untuk kebutuhan audit.

**Kalimat Transisi:**
> *"Dengan taksonomi biner ini, slide 17 mengukur seberapa besar percepatan anotasi yang dicapai metode Human-in-the-Loop."*

---

### Slide 17: Akselerasi Anotasi & Perbandingan Waktu (Manual vs HITL) *(Target: 0:45)*

**Fokus Visual di Layar (Apa yang Harus Ditunjuk di Proyektor):**
- Tunjuk **sisi kiri**: perbandingan visual langsung antara proposal **Grounding DINO** dan hasil koreksi manusia pada **Wave 1** serta **Wave 2**.
- Tunjuk **sisi kanan atas**: angka percepatan **68 menjadi 23 detik per frame** (**~3x lebih cepat**) dan **1.262 vs 528 frame** (**2,4x lebih banyak** dalam **8 jam**).
- Tunjuk **sisi kanan bawah**: rincian *provenance* **13.110 kotak** (**60,5% `pseudo`**, **30,1% `edited`**, **5,6% `deleted`**, **3,8% `manual`**) dan cuplikan log **`teacher_v3_nb_log.png`** (`val_mAP50 = 0,5839`, `val_F1 = 0,6216`).

**Poin Kunci:**
- Waktu per frame turun **~3x lebih cepat** (**68 menjadi 23 dtk/frame**); hasil frame **2,4x lebih banyak** (**1.262 vs 528 frame** dalam **8 jam**).
- *Provenance* **13.110 kotak** (`hitl_store.json` + `hitl_store_v2.json`): **60,5% `pseudo`** (`7.929`), **30,1% `edited`** (`3.946`), **5,6% `deleted`** (`731`), **3,8% `manual`** (`504`).
- Korelasi **Teacher v3 (`Grounding DINO-tiny`, `teacher_v3_nb_log.png`)**: penerimaan **60,5%** selaras dengan log pelatihan epoch 20/20 (**`train_loss = 8,698`**, **`val_mAP50 = 0,5839`**, **`val_F1 = 0,6216`**).
- Benang merah ***"Label the unlabeled data."***: kerja manusia bergeser dari menggambar kotak dari nol menjadi memverifikasi proposal model.

**Naskah Baca:**
> Bagian kiri menampilkan perbandingan nyata antara proposal **Grounding DINO** dan hasil koreksi manusia pada **Wave 1** serta **Wave 2**, sementara sisi kanan merangkum metrik efisiensinya.
>
> Anotasi manual penuh pada **528 frame Wave 0** menyita rata-rata **68 detik per frame** karena seluruh kotak harus digambar dari nol. Ketika anotator memverifikasi proposal *Grounding DINO* pada **1.262 frame** (**277 di Wave 1** dan **985 di Wave 2**), lajunya naik sekitar **3 kali lebih cepat** menjadi **23 detik per frame**, sehingga jumlah frame yang selesai melonjak **2,4 kali lebih banyak** hanya dalam **8 jam**. Prinsip ***"Label the unlabeled data."*** terwujud nyata saat peran anotator bergeser dari menggambar manual ke memverifikasi proposal.
>
> Dari **13.110 kotak** yang ditinjau, **60,5%** (**7.929 kotak**) langsung diterima tanpa ubah sebagai `pseudo`, **30,1%** (**3.946 kotak**) dikoreksi koordinat atau kelasnya, **5,6%** (**731 kotak**) deteksi palsu dihapus, dan **3,8%** (**504 kotak**) ditambahkan manual. Sesuai log `teacher_v3_nb_log.png` di kanan bawah, tingkat penerimaan **60,5%** itu sejalan dengan performa **Teacher v3 (`Grounding DINO-tiny`)** pada epoch ke-20 yang mencatat **`train_loss = 8,698`**, **`val_mAP50 = 0,5839`**, dan **`val_F1 = 0,6216`**.

**Kalimat Transisi:**
> *"Tiga slide berikutnya menunjukkan progresi visual 2x2 pada kamera Train dan Validasi, dimulai dari Bappenda 1 pada slide 18."*

---

### Slide 18: Progresi Visual BBox (1/3): Bappenda 1 (Train) *(Target: 0:28)*

**Fokus Visual di Layar (Apa yang Harus Ditunjuk di Proyektor):**
- Tunjuk empat panel **2x2** pada kamera Train **Simpang Bappenda 1** (`frame_000078`, `704x576 px`):
  - Panel 1 (kiri atas): *Raw ROI* polos.
  - Panel 2 (kanan atas): Proposal *Grounding DINO* yang masih berlebih pada `TidakStandar`.
  - Panel 3 (kiri bawah): Koreksi HITL oleh anotator.
  - Panel 4 (kanan bawah): Dataset Final dengan **14 bbox** (**10 `Standar`** dan **4 `TidakStandar`**).

**Poin Kunci:**
- Kamera Train **Simpang Bappenda 1** (`frame_000078`, `704x576` px): **14 bbox final** (**10 `Standar`**, **4 `TidakStandar`**).
- Alur 4 panel **2x2**: *Raw ROI* -> *Proposal Grounding DINO* -> *Koreksi HITL* -> *Dataset Final*.

**Naskah Baca:**
> Slide ini menunjukkan progresi empat tahap dalam tata letak **2x2** pada kamera latih **Simpang Bappenda 1**. Pada panel kedua, proposal *Grounding DINO* masih cenderung memberi terlalu banyak label `TidakStandar` akibat pendaran silau lampu. Setelah diperiksa oleh anotator pada panel ketiga, kotak dan kelasnya diluruskan hingga menghasilkan **14 *bounding box* final** (**10 `Standar`** dan **4 `TidakStandar`**) pada panel keempat.

**Kalimat Transisi:**
> *"Pola koreksi serupa pada arus lalu lintas yang lebih padat terlihat di Simpang Bappenda 3 pada slide 19."*

---

### Slide 19: Progresi Visual BBox (2/3): Bappenda 3 (Train) *(Target: 0:28)*

**Fokus Visual di Layar (Apa yang Harus Ditunjuk di Proyektor):**
- Tunjuk panel Proposal vs Koreksi HITL di **Simpang Bappenda 3** (`frame_002994`, `640x480 px`) pada area kendaraan jarak menengah yang lampunya berdekatan.
- Sorot panel keempat sebagai hasil akhir **22 bbox final** (**14 `Standar`** dan **8 `TidakStandar`**).

**Poin Kunci:**
- Kamera Train **Simpang Bappenda 3** (`frame_002994`, `640x480` px): **22 bbox final** (**14 `Standar`**, **8 `TidakStandar`**).
- Merapikan batas kotak pada lalu lintas malam padat agar lampu berdekatan tetap terpisah rapi.

**Naskah Baca:**
> Kamera latih kedua, **Simpang Bappenda 3**, merekam lalu lintas malam yang lebih padat dengan banyak sumber cahaya berdekatan. Proses koreksi *Human-in-the-Loop* merapikan batas kotak antar-kendaraan jarak menengah agar tidak saling tumpang tindih, sehingga menghasilkan **22 *bounding box* final** (**14 `Standar`** dan **8 `TidakStandar`**).

**Kalimat Transisi:**
> *"Berbeda dari dua kamera latih tersebut, Simpang Pemda 2 pada slide 20 ditempatkan khusus di partisi Validasi."*

---

### Slide 20: Progresi Visual BBox (3/3): Pemda 2 (Validasi) *(Target: 0:27)*

**Fokus Visual di Layar (Apa yang Harus Ditunjuk di Proyektor):**
- Tunjuk label partisi **Validasi** pada header/panel **Simpang Pemda 2** (`frame_006984`, `640x480 px`).
- Tunjuk panel keempat yang memuat **21 bbox final** (**13 `Standar`** dan **8 `TidakStandar`**).

**Poin Kunci:**
- Kamera Validasi **Simpang Pemda 2** (`frame_006984`, `640x480` px): **21 bbox final** (**13 `Standar`**, **8 `TidakStandar`**).
- Terisolasi dari data *Train* untuk kalibrasi *threshold* dan pemilihan *checkpoint* terbaik.

**Naskah Baca:**
> Pada partisi *Validasi*, **Simpang Pemda 2** diolah terpisah dari kamera latih dan mencatat **21 *bounding box* final** (**13 `Standar`** dan **8 `TidakStandar`**) pada contoh frame ini. Konsistensi koreksi HITL di kamera ini menjadi tolok ukur objektif ketika mengkalibrasi *threshold* detektor sebelum evaluasi pada data *Test*.

**Kalimat Transisi:**
> *"Sementara itu, partisi Test pada slide 21 mendapat protokol isolasi yang lebih ketat agar evaluasinya bebas dari bias model."*

---

### Slide 21: Progresi Visual BBox: Isolasi Split Test *(Target: 0:27)*

**Fokus Visual di Layar (Apa yang Harus Ditunjuk di Proyektor):**
- Tunjuk kedua kamera uji di layar: **Simpang Bappenda 2** (`160 frame`) dan **Simpang PDAM 2** (`94 frame`).
- Arahkan tangan ke **pita ringkasan penuh di bawah gambar** yang memuat **254 frame Test**, **2.153 bbox**, dan status **Wave 0 (100% kurasi manual murni tanpa proposal model)**.

**Poin Kunci:**
- Ringkasan penuh di bawah gambar: **254 frame Test** (**160 Bappenda 2 + 94 PDAM 2**), **2.153 bbox** (**744 `Standar` + 1.409 `TidakStandar`**), **Wave 0 (100% kurasi manual murni tanpa proposal model)**.
- Menjamin **nol bias *Foundation Model*** saat menguji generalisasi pada sudut kamera baru.

**Naskah Baca:**
> Untuk split *Test*, kami memberlakukan isolasi penuh pada kamera **Simpang Bappenda 2** (**160 frame**) dan **Simpang PDAM 2** (**94 frame**). Seperti tercantum pada ringkasan di bawah gambar, seluruh **254 frame Test** dengan **2.153 *bounding box*** (**744 `Standar`** dan **1.409 `TidakStandar`**) hanya melewati **Wave 0**, yaitu **100% kurasi manual murni** tanpa bantuan proposal *Grounding DINO*, demi menjamin nol bias *Foundation Model* saat model diuji pada sudut pandang kamera baru.

**Kalimat Transisi:**
> *"Proporsi akhir ketiga partisi dan format keluaran label YOLO dapat dilihat pada slide 22."*

---

### Slide 22: Strategi Pembagian Data & Format Label YOLO `.txt` *(Target: 0:45)*

**Fokus Visual di Layar (Apa yang Harus Ditunjuk di Proyektor):**
- Tunjuk diagram batang/tabel proporsi split dengan warna konsisten (**Train `#285D78` 66,5%**, **Validasi `#C86D1F` 19,3%**, **Test `#5B3E7A` 14,2%**) dari total **1.790 frame**.
- Turunkan tangan ke **kiri bawah** pada blok sintaks `.txt` YOLO (`<class_id> <x_center> <y_center> <width> <height>`) dan cuplikan isi berkas nyata `atcs_bogor-kab-bappenda1_20261002_185759_frame_000078.txt`.

**Poin Kunci:**
- Proporsi aktual **1.790 frame**: **66,5% Train** (**1.191** frame dari **195** Wave 0 + **277** Wave 1 + **719** Wave 2 di Bappenda 1 dan 3), **19,3% Val** (**345** frame dari **79** Wave 0 + **266** Wave 2 di Pemda 2), **14,2% Test** (**254** frame Wave 0 manual murni di Bappenda 2 dan PDAM 2), dekat dengan target **65/20/15**.
- Format label `.txt` YOLO ternormalisasi $[0,1]^4$: `<class_id> <x_center> <y_center> <width> <height>`, dengan kelas biner `0 = Standar` dan `1 = TidakStandar`, berpasangan satu banding satu dengan citra ROI.

**Naskah Baca:**
> Pemisahan berbasis ID kamera menghasilkan proporsi aktual dari **1.790 frame** yang sangat dekat dengan target **65/20/15**: **66,5% Train** (**1.191 frame** dari 195 Wave 0, 277 Wave 1, dan 719 Wave 2 di Bappenda 1 dan Bappenda 3), **19,3% Validasi** (**345 frame** dari 79 Wave 0 dan 266 Wave 2 di Pemda 2), serta **14,2% Test** (**254 frame** Wave 0 manual murni di Bappenda 2 dan PDAM 2).
>
> Di kiri bawah tercantum format standar label `.txt` YOLO dengan koordinat ternormalisasi $[0,1]^4$ (`<class_id> <x_center> <y_center> <width> <height>`) untuk kelas biner `0 = Standar` dan `1 = TidakStandar`, beserta contoh isi berkas nyata dari frame `000078` Bappenda 1 yang berpasangan satu banding satu dengan citranya.

**Kalimat Transisi:**
> *"Dari 16.894 bounding box di ketiga partisi tersebut, kami menemukan satu gejala distribusi kelas yang perlu diperhatikan pada slide 23."*

---

### Slide 23: Komposisi Kelas & Temuan *Class Prior Shift* *(Target: 0:45)*

**Fokus Visual di Layar (Apa yang Harus Ditunjuk di Proyektor):**
- Tunjuk grafik komposisi kelas dan **Tabel 4.3** per partisi.
- Sorot kontras angka antara kolom **Train** (`64,0% Standar`) dan **Validasi** (`66,5% Standar`) melawan kolom **Test** (`65,4% TidakStandar`) sebagai bukti visual ***Class Prior Shift***.

**Poin Kunci:**
- Total **16.894 bbox**: **10.306 `Standar` (61,0%)** dan **6.588 `TidakStandar` (39,0%)**.
- ***Class Prior Shift*** (Tabel 4.3):
  - **Train:** `6.056` Standar (**64,0%**) vs `3.412` TidakStandar (**36,0%**), total `9.468` bbox.
  - **Validasi:** `3.506` Standar (**66,5%**) vs `1.767` TidakStandar (**33,5%**), total `5.273` bbox.
  - **Test:** `744` Standar (**34,6%**) vs `1.409` TidakStandar (**65,4%**), total `2.153` bbox.
- Pergeseran dipicu oleh perbedaan sudut sorot kamera, jarak pandang, dan kondisi pencahayaan di Bappenda 2 serta PDAM 2.

**Naskah Baca:**
> Dataset final memuat **16.894 *bounding box*** yang terdiri atas **10.306 kelas `Standar` (61,0%)** dan **6.588 kelas `TidakStandar` (39,0%)**. Saat angka ini dipecah per partisi pada Tabel 4.3, muncul temuan analitis yang jelas berupa ***Class Prior Shift***.
>
> Partisi *Train* dan *Validasi* sama-sama didominasi kelas `Standar`, masing-masing **64,0%** dan **66,5%**. Sebaliknya, pada partisi *Test*, komposisi itu berbalik menjadi **65,4% `TidakStandar`** karena perbedaan sudut sorot kamera, jarak pandang, dan kondisi pencahayaan di Simpang Bappenda 2 serta Simpang PDAM 2.

**Kalimat Transisi:**
> *"Sebagai penutup, slide 24 merangkum tiga keterbatasan metodologis yang kami catat selama penyusunan dataset."*

---

### Slide 24: Penutup: Keterbatasan Metodologis & Terima Kasih *(Target: 0:50)*

**Fokus Visual di Layar (Apa yang Harus Ditunjuk di Proyektor):**
- Tunjuk ketiga kartu keterbatasan metodologis satu per satu: **Standar Konversi Fotometri ke Piksel RGB**, **Kalibrasi Jangkauan Optimal Polygon ROI**, dan **Heterogenitas Kualitas Kamera & Rekayasa Lanjutan**.
- Arahkan pandangan ke pita penutup **Terima Kasih.** di bagian bawah yang menampilkan tiga angka kunci (**1.790 Frame Teraudit · 16.894 Bounding Box · 0% Kebocoran Split**), lalu tatap penguji dan pembimbing saat menutup presentasi.

**Poin Kunci:**
- **3 Keterbatasan Metodologis:**
  1. **Standar Konversi Fotometri ke Piksel RGB:** belum ada standar konversi satuan intensitas cahaya fisik (lumen atau lux) ke nilai piksel RGB pada video CCTV.
  2. **Kalibrasi Jangkauan Optimal Polygon ROI:** batas *Polygon ROI* belum dikalibrasi secara matang untuk jarak pandang optimal dalam membedakan lampu standar dan tidak standar.
  3. **Heterogenitas Kualitas Kamera & Rekayasa Lanjutan:** perbedaan resolusi (`360p` hingga `576p`), sudut sorot, dan sensor antarkamera masih menuntut rekayasa perangkat lunak lanjutan.
- Pita penutup **Terima Kasih.** (**1.790 Frame Teraudit · 16.894 Bounding Box · 0% Kebocoran Split**).

**Naskah Baca:**
> Menutup pemaparan ini, kami mencatat tiga keterbatasan metodologis secara terbuka. Pertama, belum ada **standar konversi fotometri ke piksel RGB** untuk memetakan satuan intensitas cahaya fisik seperti lumen atau lux ke nilai piksel video CCTV, sehingga pelabelan masih mengandalkan batas persepsi visual operasional. Kedua, terkait **kalibrasi jangkauan optimal Polygon ROI**, batas ROI yang dipakai belum dikalibrasi secara matang untuk jarak pandang optimal dalam membedakan lampu standar dan tidak standar. Ketiga, **heterogenitas kualitas kamera**, karena perbedaan resolusi dari `360p` hingga `576p`, sudut sorot, dan sensor antarkamera masih menuntut rekayasa perangkat lunak lanjutan.
>
> Dengan **1.790 frame teraudit**, **16.894 *bounding box***, dan **0% kebocoran split**, demikian laporan hasil Kerja Praktek saya. Terima kasih atas perhatian Bapak dan Ibu penguji serta dosen pembimbing.

**Kalimat Transisi (Penutup ke Sesi Tanya Jawab):**
> *"Waktu dan tempat saya kembalikan kepada moderator atau Bapak dan Ibu penguji untuk sesi tanya jawab."*
