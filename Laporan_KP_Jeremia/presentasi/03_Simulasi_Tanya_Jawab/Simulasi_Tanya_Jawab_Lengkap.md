# Simulasi Tanya Jawab Seminar Hasil Kerja Praktek (22 Skenario Lengkap)

**Judul Proyek:** Penyusunan Dataset Citra Lampu Kendaraan Malam Hari Berbasis Anotasi *Human-in-the-Loop* dan Deduplikasi *dHash-SSIM* dari Rekaman CCTV Lalu Lintas  
**Penyusun:** Jeremia Hasiholan Hutapea (NRP 5002231171, Departemen Matematika, FSAD ITS)  
**Instansi:** Dinas Komunikasi dan Informatika (Diskominfo) Kabupaten Bogor, Bidang Persandian dan Statistik  
**Pembimbing:** Dr. Budi Setiyono, S.Si., M.T. (ITS) dan Ananto Prasetyo, S.T., M.I.R. (Diskominfo Kab. Bogor)  

Panduan ini memuat **22 skenario tanya jawab** yang dibagi ke dalam lima kategori utama. Setiap butir disusun agar jawaban dapat diucapkan dalam **30 hingga 45 detik** secara lugas, alami, dan langsung merujuk pada nomor slide serta angka yang terverifikasi.

---

## Ringkasan Peta Soal (22 Skenario)

| Kategori | Cakupan Materi | Jumlah Soal | Kode |
| :--- | :--- | :---: | :---: |
| **Kategori A** | Konteks Instansi Diskominfo & Urgensi Masalah | 4 soal | A1 sampai A4 |
| **Kategori B** | Akuisisi HLS, *Camera-Disjoint Split*, & *Sampling Frame (`Gap Min`)* | 4 soal | B1 sampai B4 |
| **Kategori C** | *Polygon ROI*, *dHash*, *SSIM Kernel Gaussian `11×11`*, & *Manual Override* | 6 soal | C1 sampai C6 |
| **Kategori D** | Anotasi *Wave 0/1/2 HITL*, *Grounding DINO-tiny*, & Kebijakan Kelas | 4 soal | D1 sampai D4 |
| **Kategori E** | Format YOLO `.txt`, *Class Prior Shift*, & Keterbatasan Metodologis | 4 soal | E1 sampai E4 |

---

## Kategori A: Konteks Instansi Diskominfo & Urgensi Masalah (4 Soal)

### A1. Keterkaitan Kegiatan *On-Site* Juli sampai Agustus dengan Penyusunan Dataset CCTV
1. **Pertanyaan Penguji:** Pada Slide 3, kegiatan Juli sampai Agustus berfokus pada orientasi tata kelola data dan *Buku Statistik Sektoral*, lalu baru September sampai November mengerjakan dataset CCTV malam hari. Bagaimana benang merah antara kedua fase kerja praktek tersebut?
2. **Inti yang Sedang Diuji:** Koherensi antara peran Bidang Persandian dan Statistik di Diskominfo Kabupaten Bogor dengan kebutuhan sumber data visual non-tradisional.
3. **Jawaban Siap Ucap (30 sampai 45 detik, lugas & alami):**  
   Pada fase *on-site* tanggal 13 Juli hingga 31 Agustus 2026 di Bidang Persandian dan Statistik, saya membantu pengolahan *dashboard* Excel hasil survei untuk penyusunan *Buku Statistik Sektoral*. Dari proses itu terlihat bahwa data lalu lintas berbasis pengamatan visual belum terstruktur secara kuantitatif. Karena Diskominfo sudah memiliki aliran CCTV ATCS yang terus berjalan, pada September hingga November saya menyusun proyek lanjutan untuk mengubah rekaman video mentah menjadi dataset beranotasi. Dengan begitu, prinsip *"Label the unlabeled data"* langsung menjawab kebutuhan statistik sektoral dari sumber data visual.
4. **Rujukan Slide & Angka Kunci:**  
   - **Slide 2 & Slide 3**
   - *On-site*: **13 Juli hingga 31 Agustus 2026** (Bidang Persandian dan Statistik, *Buku Statistik Sektoral*, olah *dashboard* Excel).
   - Fase dataset: **September hingga November 2026** (**67.790 frame** mentah menjadi **1.790 frame** teraudit).

---

### A2. Mengapa Berhenti pada Dataset Teraudit, Bukan Langsung Melatih Detektor Akhir atau Dasbor *Real-Time*?
1. **Pertanyaan Penguji:** Sebagai mahasiswa matematika yang mengerjakan Kerja Praktek selama lima bulan, mengapa ruang lingkup Anda berhenti di dataset format YOLO dan tidak sekaligus menghasilkan aplikasi pemantauan *real-time* untuk Diskominfo?
2. **Inti yang Sedang Diuji:** Kejelasan batas ruang lingkup (*scope*), prinsip *data-centric AI*, dan kejujuran ilmiah terhadap kualitas data awal.
3. **Jawaban Siap Ucap (30 sampai 45 detik, lugas & alami):**  
   Kendala paling mendasar di awal adalah ketiadaan data latih dan data uji yang bersih untuk kondisi malam hari di Kabupaten Bogor. Jika langsung melatih detektor atau membangun dasbor sebelum data teraudit, kesalahan label dari pendaran cahaya dan kebocoran antar-frame justru akan menipu hasil evaluasi. Karena itu, ruang lingkup KP memang difokuskan pada rekayasa pipeline dataset dari **67.790 frame** mentah hingga menghasilkan **1.790 frame** dengan **16.894 *bounding box*** bebas kebocoran split. Setelah fondasi datanya tervalidasi, tahap pelatihan detektor maupun integrasi dasbor dapat dibangun di atas tolok ukur yang andal.
4. **Rujukan Slide & Angka Kunci:**  
   - **Slide 1, Slide 2, & Slide 5**
   - Benang merah: ***"Label the unlabeled data."***
   - Keluaran teraudit: **1.790 frame**, **16.894 *bounding box***, **0% kebocoran split**.

---

### A3. Mengapa Pelabelan Manual Penuh Ditinggalkan dan Mengapa *Auto-Labeling* Mentah Berbahaya?
1. **Pertanyaan Penguji:** Di Slide 2 dan Slide 4 Anda menolak pelabelan manual penuh maupun *auto-labeling* otomatis penuh. Mengapa kedua ekstrem itu sama-sama tidak layak untuk rekaman CCTV malam?
2. **Inti yang Sedang Diuji:** Pemahaman *trade-off* biaya anotasi manusia dan risiko *label noise* pada citra malam hari.
3. **Jawaban Siap Ucap (30 sampai 45 detik, lugas & alami):**  
   Pelabelan manual dari nol sangat berat karena satu frame berisi banyak kendaraan dan butuh rata-rata **68 detik per frame**, sehingga menyusun ribuan frame secara manual memakan waktu dan tenaga yang besar. Sebaliknya, jika kita membiarkan model bekerja otomatis tanpa audit manusia, model pada kondisi malam hari mudah keliru oleh *glare*, pantulan aspal basah, lampu reklame, serta puluhan ribu frame kamera statis yang berulang. Pendekatan *Human-in-the-Loop* mengambil jalan tengah: model memberi proposal awal, lalu manusia mengaudit **100%** frame agar kecepatannya naik sekitar tiga kali lipat tanpa mengorbankan ketepatan label.
4. **Rujukan Slide & Angka Kunci:**  
   - **Slide 2, Slide 4, & Slide 17**
   - Laju manual penuh (Wave 0): **~68 detik/frame** pada **528 frame**.
   - Laju HITL (Wave 1 & 2): **~23 detik/frame** (**~3× lebih cepat**), **100%** frame diaudit manusia, **39,5%** kotak mendapat koreksi, penambahan, atau penghapusan.

---

### A4. Nilai Guna Dataset Ini bagi Bidang Persandian dan Statistik serta Batas Klaim Hukumnya
1. **Pertanyaan Penguji:** Apakah hasil klasifikasi `Standar` dan `TidakStandar` pada dataset ini nantinya dapat dipakai langsung oleh instansi untuk menindak pelanggaran lalu lintas kendaraan di jalan?
2. **Inti yang Sedang Diuji:** Kesadaran etika data, batasan tata kelola instansi, dan pembedaan antara skrining visual dan pengukuran hukum.
3. **Jawaban Siap Ucap (30 sampai 45 detik, lugas & alami):**  
   Tidak untuk penindakan hukum atau tilang langsung, Pak/Bu. Label `Standar` dan `TidakStandar` pada dataset ini disusun berdasarkan penampakan visual di citra CCTV kompresi, seperti pendaran silau berlebih, lampu mati sebelah, atau warna menyimpang, belum melalui alat ukur fotometri bersertifikat. Bagi Bidang Persandian dan Statistik Diskominfo, nilai guna utamanya adalah sebagai baseline pemantauan tren lalu lintas malam dan indikator statistik sektoral wilayah. Jadi fungsinya adalah skrining analitis berbasis data visual, bukan alat bukti metrologi hukum.
4. **Rujukan Slide & Angka Kunci:**  
   - **Slide 2, Slide 16, & Slide 24**
   - Dua kelas operasional: `0 = Standar` (**10.306 kotak**) dan `1 = TidakStandar` (**6.588 kotak**).
   - Keterbatasan 1 (Slide 24): belum ada standar konversi satuan intensitas cahaya fisik (lumen/lux) ke piksel RGB.

---

## Kategori B: Akuisisi HLS, *Camera-Disjoint Split*, & *Sampling Frame (`Gap Min`)* (4 Soal)

### B1. Penggunaan `FFmpeg -c copy -an` dan Alasan Perekaman Berurutan (Tidak Serempak)
1. **Pertanyaan Penguji:** Mengapa Anda memakai opsi `FFmpeg -c copy -an` saat mengambil aliran HLS, dan mengapa kelima kamera direkam bergantian dari pukul 18.57 sampai 19.44 WIB, bukan serentak dalam satu jam yang sama?
2. **Inti yang Sedang Diuji:** Pengetahuan integritas sinyal video sumber, efisiensi penyimpanan, serta kejujuran terhadap kondisi akuisisi lapangan.
3. **Jawaban Siap Ucap (30 sampai 45 detik, lugas & alami):**  
   Opsi `-c copy` melakukan *stream copy* langsung dari aliran HLS tanpa *re-encode*, sehingga derau malam, detail pendaran lampu, dan kompresi asli kamera tetap utuh tanpa tambahan artefak baru. Opsi `-an` membuang kanal audio karena analisis lampu murni berbasis visual dan penghapusan audio meringankan ukuran berkas. Kelima titik kamera direkam berurutan pada **2 Oktober 2026** pukul **18.57 hingga 19.44 WIB** karena tiap aliran HLS diambil dalam sesi rekaman terpisah. Saya juga mencatat secara terbuka bahwa jeda sekitar 10 menit antar-kamera membuat identitas kamera ikut terkait dengan selisih waktu pengambilan tersebut.
4. **Rujukan Slide & Angka Kunci:**  
   - **Slide 6**
   - Tanggal & jam: **2 Oktober 2026**, **18.57 hingga 19.44 WIB** (koridor Bogor, Depok, Cibinong).
   - Perintah: **`FFmpeg -c copy -an`**.
   - Total mentah: **67.790 frame** (**2.713,6 detik** pada **25 fps**).

---

### B2. Pembedaan `67.790 Frame Raw` vs `1.790 Frame Final` (Reduksi 97,4%)
1. **Pertanyaan Penguji:** Dari **67.790 frame** mentah turun menjadi **1.790 frame** final, artinya berkurang **97,4%**. Apakah sekitar 66.000 frame yang hilang itu semuanya dibuang oleh filter *dHash* dan *SSIM*?
2. **Inti yang Sedang Diuji:** Ketelitian memahami alur penyusutan jumlah frame pada tiap tahap *pipeline* agar tidak salah mengatribusikan angka reduksi.
3. **Jawaban Siap Ucap (30 sampai 45 detik, lugas & alami):**  
   Tidak seluruhnya dibuang oleh *dHash* dan *SSIM*, Pak/Bu. Penyusutan **97,4%** dari **67.790** menjadi **1.790 frame** merupakan hasil gabungan dari penyaringan *Gap Min* dan seleksi kandidat terstruktur, baru kemudian disaring oleh *dHash-SSIM* serta audit kelayakan. Pada video **25 fps**, sebagian besar frame langsung gugur pada tahap *Sampling Frame Temporal* (`Gap Min`) sebelum gambar diproses sama sekali. Setelah itu, pada *pool* kandidat Wave 1 yang sudah lolos `Gap Min >= 30` frame, barulah *dHash* menolak **312 kandidat** dan *SSIM* menolak **9 kandidat**, sebelum masuk ke kurasi manusia hingga terkumpul **1.790 frame** final.
4. **Rujukan Slide & Angka Kunci:**  
   - **Slide 2, Slide 6, Slide 7, & Slide 15**
   - Total mentah: **67.790 frame** $\rightarrow$ Total final: **1.790 frame** (reduksi **97,4%**).
   - Wave 0: **528 frame**; Wave 1: **279 lolos** (dari *pool* pasca-`Gap Min >= 30` setelah **312 ditolak dHash** + **9 ditolak SSIM**) menjadi **277 HITL R1**; Wave 2: **992 proposal** menjadi **985 HITL R2**.

---

### B3. Mengapa *Sampling Frame (`Gap Min`)* Dijalankan Sebelum *Polygon ROI* dan Deduplikasi?
1. **Pertanyaan Penguji:** Pada Slide 7 Anda menekankan bahwa *Sampling Frame Temporal* (`Gap Min`) dijalankan lebih dulu sebelum *Polygon ROI* dan filter *dHash-SSIM*. Mengapa urutannya tidak dibalik agar ROI langsung memotong semua frame?
2. **Inti yang Sedang Diuji:** Efisiensi komputasi algoritmik dan pemahaman redundansi pada video 25 fps.
3. **Jawaban Siap Ucap (30 sampai 45 detik, lugas & alami):**  
   Secara hasil citra akhir keduanya sama, tetapi beban komputasinya jauh berbeda. Pengecekan *Gap Min* hanya membandingkan selisih indeks frame secara aritmetika `O(1)` tanpa membuka atau memproses piksel gambar. Pada laju **25 fps**, frame seperti `f_2` yang hanya berjarak 2 frame atau **0,08 detik** dari `f_0` nyaris tidak mengalami pergeseran kendaraan, sehingga langsung dilewati. Sebaliknya, `f_30` yang berjarak **1,20 detik** baru diteruskan ke *Polygon ROI* dan *dHash-SSIM*. Jika urutannya dibalik, komputer akan membuang waktu menjalankan *masking*, *crop*, dan konvolusi SSIM pada puluhan ribu frame yang sejak awal sudah pasti terlalu rapat.
4. **Rujukan Slide & Angka Kunci:**  
   - **Slide 7 & Slide 9**
   - Laju video: **25 fps** (0,04 detik per frame).
   - Aturan `Gap Min`: Wave 0 & 1 **`>= 30` frame (1,20 dtk)**, Wave 2 Train **`>= 6` frame (0,24 dtk)**, Wave 2 Validasi **`>= 8` frame (0,32 dtk)**.
   - Contoh Bappenda 1 (Slide 7): `f_2` ($\Delta = 2$, **0,08 dtk**) dilewati; `f_30` ($\Delta = 30$, **1,20 dtk**) dipilih.

---

### B4. Skema *Camera-Disjoint Split*, Pemda 2 Lebih Pendek, dan Koordinat Bappenda Berimpit
1. **Pertanyaan Penguji:** Pertama, mengapa durasi kamera Pemda 2 hanya setengahnya dari kamera lain, dan apakah koordinat Bappenda 1, 2, dan 3 yang berimpit berarti data *Test* sebenarnya masih bocor dari *Train*?
2. **Inti yang Sedang Diuji:** Kejujuran teknis terhadap kondisi streaming lapangan serta pembedaan antara *camera-stream leakage* dan generalisasi geografis.
3. **Jawaban Siap Ucap (30 sampai 45 detik, lugas & alami):**  
   Simpang Pemda 2 memang berhenti pada **313,6 detik** (**7.840 frame**) karena aliran HLS dari sumbernya terputus lebih awal sebelum genap 10 menit, dan kami biarkan apa adanya agar tetap mencerminkan data lapangan. Mengenai Bappenda 1, 2, dan 3, ketiganya memiliki aliran video, resolusi atau sudut sorot yang terpisah sehingga tidak ada satu frame pun dari aliran yang sama berada di dua partisi: artinya **0% kebocoran antar-aliran kamera**. Meski begitu, karena titik koordinatnya berimpit di simpang yang sama, kami menyatakan secara terbuka bahwa split ini menguji pergantian sudut kamera di koridor tersebut, bukan generalisasi ke kecamatan lain yang berjauhan.
4. **Rujukan Slide & Angka Kunci:**  
   - **Slide 2, Slide 6, & Slide 22**
   - Pemda 2 (Validasi): **313,6 detik**, **7.840 frame** mentah, **345 frame** final.
   - Bappenda 1 & 3 (Train): masing-masing **15.000 frame** mentah (**1.191 frame** final).
   - Bappenda 2 & PDAM 2 (Test): **15.000** + **14.950 frame** mentah (**254 frame** final, **0% kebocoran antar-kamera**).

---

## Kategori C: *Polygon ROI*, *dHash*, *SSIM Kernel Gaussian `11×11`*, & *Manual Override* (6 Soal)

### C1. Mengapa *Polygon ROI* Dimasker Hitam `(0,0,0)` dan Dibatasi Sisi Terpanjang 640 Piksel Tanpa *Stretch*?
1. **Pertanyaan Penguji:** Di Slide 8, mengapa area pengamatan harus berbentuk poligon dengan latar hitam `(0,0,0)`, lalu dipotong dan diskalakan ke sisi terpanjang maksimal 640 piksel alih-alih langsung di-*resize* ke 640×640?
2. **Inti yang Sedang Diuji:** Penanganan derau optik non-jalan dan penjagaan geometri objek lampu dari distorsi aspek rasio.
3. **Jawaban Siap Ucap (30 sampai 45 detik, lugas & alami):**  
   Pada sudut perspektif CCTV jalan raya, badan jalan berbentuk trapesium atau melengkung, sedangkan sudut atasnya sering dipenuhi lampu toko, reklame, dan rumah warga. Bentuk poligon memungkinkan kita membuang sumber cahaya pengganggu itu dengan menimpa area luarnya memakai piksel hitam `(0,0,0)`. Selanjutnya citra dipotong mengikuti persegi pembatas terkecil poligon dan diskalakan dengan `thumbnail` di `src/data/roi.py` agar sisi terpanjangnya maksimal **640 piksel** tanpa mengubah rasio aspek. Jika langsung ditarik paksa menjadi 640×640, bentuk pendaran lampu yang bulat akan menjadi gepeng atau lonjong sebelum dilihat anotator maupun *Grounding DINO*.
4. **Rujukan Slide & Angka Kunci:**  
   - **Slide 8 & Slide 22** (serta `src/data/roi.py` fungsi `crop_to_polygon` & `build_roi_crop`).
   - Warna masker luar poligon: **`(0, 0, 0)`**.
   - Sisi terpanjang maksimal: **`MAX_CROP_SIDE = 640` piksel**, menggunakan interpolasi `LANCZOS` dengan penyimpanan `offset_x`, `offset_y`, dan `scale`.

---

### C2. Mengapa Konversi `uint8 -> int16` di *dHash* dan Mengapa *dHash* Menyaring **312 Kandidat** Sebelum SSIM?
1. **Pertanyaan Penguji:** Di Slide 11 dan 12, mengapa pada fungsi `difference_hash` di `src/data/roi.py` baris 77 gambar `8×9` harus diubah dari `uint8` ke `int16`, dan mengapa *dHash* dijalankan lebih dulu hingga menolak **312 kandidat** sementara *SSIM* hanya menolak **9 kandidat** di Wave 1?
2. **Inti yang Sedang Diuji:** Ketelitian aritmetika tipe data piksel serta arsitektur *cascaded filtering* (penyaring cepat sebelum penyaring spasial).
3. **Jawaban Siap Ucap (30 sampai 45 detik, lugas & alami):**  
   Konversi ke `int16` pada `src/data/roi.py` baris 77 menjaga agar operasi perbandingan dan selisih gradien horizontal tidak terkena *unsigned underflow* tipe `uint8`, misalnya ketika piksel kanan bernilai `10` dan piksel kiri `20` yang pada `uint8` bisa berputar menjadi `246`. Lalu mengapa *dHash* ditaruh di depan? Karena *dHash* memampatkan gambar ke **64 bit** (`8×8` gradien) dan menghitung jarak Hamming lewat operasi **XOR** dalam hitungan mikrodetik. Pada *pool* Wave 1 yang sudah lolos `Gap Min >= 30` frame, mayoritas pasangan statis seperti Kasus 1 (`Frame 60 vs 90`, `Δ = 30`, $d_H = 3 \le 4$) langsung gugur sebanyak **312 kandidat** di tahap *dHash*, sehingga *SSIM* yang jauh lebih berat hanya perlu memeriksa sisa kasus perbatasan dan menyaring **9 kandidat**.
4. **Rujukan Slide & Angka Kunci:**  
   - **Slide 10, Slide 11, Slide 12, & Slide 15** (serta `src/data/roi.py:74-83`).
   - Ukuran reduksi *dHash*: **`8 × 9` piksel** (`DEDUP_HASH_SIZE = (9, 8)` di `src/config.py`), tipe **`int16`**, menghasilkan **64 bit**.
   - Kasus 1 (`Frame 60 vs 90`, `Δ = 30`): $d_H = 3 \le 4$ (**ditolak dHash**).
   - Kasus 3 (`Frame 270 vs 300`, `Δ = 30`): $d_H = 9 > 4$ (**lolos dHash**, dan $\text{SSIM} = 0{,}8740 < 0{,}92$ **lolos otomatis**).
   - Hasil Wave 1 pasca-`Gap Min >= 30`: **312 ditolak dHash**, **9 ditolak SSIM**, **279 lolos**.

---

### C3. Mengapa Memakai Kernel Gaussian `11×11` pada SSIM? (Pertanyaan Khusus Wajib)
1. **Pertanyaan Penguji:** Mengapa memakai kernel Gaussian `11×11` pada SSIM, apakah karena bobot ekornya baru mendekati nol atau ada alasan lain?
2. **Inti yang Sedang Diuji:** Pemahaman mendalam tentang hubungan antara simpangan baku $\sigma = 1{,}5$, aturan $3\sigma$, syarat simetri konvolusi ganjil $2r + 1$, konvensi literatur Wang et al. (2004), serta proporsi spasial pada citra `160×120`.
3. **Jawaban Siap Ucap (30 sampai 45 detik, lugas & alami):**  
   Betul Pak/Bu, salah satunya karena faktor ekor distribusi pada $\sigma = 1{,}5$, tetapi ada empat alasan yang saling mengikat. Pertama, menurut **aturan $3\sigma$**, hampir seluruh bobot Gaussian ($>99{,}7\%$) berada di dalam radius $3\sigma = 4{,}5$ piksel, sehingga pada radius $r = 5$ piksel ($3{,}33\sigma$) bobot ekornya sudah mendekati nol dan aman dipotong. Kedua, ukuran kernel harus **ganjil $2r + 1$** agar punya satu piksel pusat yang simetris; untuk $r = 5$, ukurannya tepat $2(5) + 1 = 11$, membentuk `11×11` dengan pusat **7,1%** dan **82,9%** di `5×5` tanpa artefak kotak *box filter* (`0,091`). Ketiga, kernel `11×11` ($\sigma = 1{,}5$) bersama $C_1 = 6{,}50$ dan $C_2 = 58{,}52$ merupakan **standar kanonik Wang et al. (2004)**. Keempat, pada resolusi **`160×120`**, jendela ini mencakup **6,9% lebar** dan **9,2% tinggi** gambar, cukup lokal menangkap pergeseran lampu namun stabil terhadap derau aspal gelap.
4. **Rujukan Slide & Angka Kunci:**  
   - **Slide 9 & Slide 13** (serta `src/data/roi.py:86-113`).
   - Resolusi kerja SSIM: **`160 × 120` piksel**; kernel Gaussian **`11 × 11`**, **$\sigma = 1{,}5$** ($r = 5$, $2r + 1 = 11$, $3\sigma = 4{,}5$).
   - Sebaran bobot: pusat **7,1%**, `3×3` = **47,9%**, `5×5` = **82,9%** (vs *box filter* datar $1/11 = 0{,}091$).
   - Stabilisator Wang et al. (2004): **`C_1 = 6,50`** (`(0,01 * 255)^2`) dan **`C_2 = 58,52`** (`(0,03 * 255)^2`).

---

### C4. Mengapa Kasus 2 (`Frame 1800 vs 1830`, `Δ = 30`) Lolos *dHash* ($d_H = 5$) tetapi Ditolak *SSIM* (`0,9551`)?
1. **Pertanyaan Penguji:** Pada Slide 10 dan Slide 13, `Frame 1800` dan `Frame 1830` sudah berjarak $\Delta = 30$ frame dan lolos *dHash* dengan $d_H = 5$. Mengapa *SSIM* tetap menolaknya dengan skor `0,9551`?
2. **Inti yang Sedang Diuji:** Memahami kelemahan *dHash* terhadap fluktuasi pencahayaan global dan peran *SSIM* dalam mengukur kemiripan struktur lokal jalan.
3. **Jawaban Siap Ucap (30 sampai 45 detik, lugas & alami):**  
   *dHash* hanya membandingkan gradien kecerahan kasar pada matriks `8×9` piksel. Jika ada sedikit kedipan cahaya lampu atau perubahan eksposur tipis di jalan, beberapa bit gradien di area perbatasan langsung berbalik sehingga jarak Hamming naik ke **`d_H = 5`** dan melewati batas `4` bit. Namun saat kedua frame ROI berukuran `160×120` diperiksa oleh *SSIM*, peta kemiripan spasialnya menunjukkan bahwa mayoritas struktur kendaraan dan latar jalan tidak berpindah berarti, dengan rata-rata skor **`0,9551`**, jauh di atas ambang tolak **`0,92`**. Karena itu `Frame 1830` tepat disaring sebagai *near-duplicate*, berbeda dari pasangan lolos `Frame 270 vs 300` yang skor *SSIM*-nya turun ke **`0,8740`**.
4. **Rujukan Slide & Angka Kunci:**  
   - **Slide 10 & Slide 13**
   - Kasus 2 (`Frame 1800 vs 1830`, `Δ = 30` / 1,2 dtk): $d_H = 5 > 4$ (lolos dHash), **$\text{SSIM} = 0{,}9551 \ge 0{,}92$** (**ditolak SSIM**).
   - Pembanding Kasus 3 (`Frame 270 vs 300`, `Δ = 30` / 1,2 dtk): $d_H = 9 > 4$, **$\text{SSIM} = 0{,}8740 < 0{,}92$** (**lolos otomatis**).

---

### C5. Mengapa Ambang `Gap Min`, `d_H`, dan `SSIM` Dilonggarkan pada Wave 2?
1. **Pertanyaan Penguji:** Pada Wave 1 Anda memakai `Gap Min >= 30`, tolak $d_H \le 4$, dan tolak $\text{SSIM} \ge 0{,}92$. Mengapa di Wave 2 berubah menjadi `Gap Min >= 6` (Train) dan `8` (Validasi) dengan $d_H \le 2$ dan $\text{SSIM} \ge 0{,}965$ atau $0{,}95$?
2. **Inti yang Sedang Diuji:** Rasional desain sampling bertahap (*multi-wave sampling*) saat menggali sampel tambahan dari rekaman berdurasi terbatas.
3. **Jawaban Siap Ucap (30 sampai 45 detik, lugas & alami):**  
   Pada Wave 1, targetnya adalah memetik sampel yang paling berjauhan waktu (`>= 1,20` detik) dan paling berbeda secara visual dari video sumber. Ketika kita masuk ke Wave 2 untuk menambah jumlah frame latih dan validasi dari video berdurasi sekitar 10 menit yang sama, kandidat tersisa memang berjarak lebih rapat (`Gap Min >= 6` frame untuk Train dan `>= 8` frame untuk Validasi). Jika ambang $\text{SSIM} \ge 0{,}92$ tetap dipaksakan pada jarak 0,24 detik, hampir semua kandidat baru akan terbuang habis. Dengan menaikkan batas penolakan *SSIM* menjadi **`0,965`** (Train) dan **`0,95`** (Validasi) serta **`d_H <= 2`**, sistem hanya membuang duplikat yang nyaris identik sambil tetap menambah variasi posisi kendaraan.
4. **Rujukan Slide & Angka Kunci:**  
   - **Slide 7, Slide 9, & Slide 15**
   - Wave 1 (Train Awal): `Gap Min >= 30` (1,20 dtk), tolak $d_H \le 4$, tolak $\text{SSIM} \ge 0{,}92$ $\rightarrow$ **279 lolos**.
   - Wave 2 Train: `Gap Min >= 6` (0,24 dtk), tolak $d_H \le 2$, tolak $\text{SSIM} \ge 0{,}965$ $\rightarrow$ **726 proposal** (**719 HITL R2**).
   - Wave 2 Validasi: `Gap Min >= 8` (0,32 dtk), tolak $d_H \le 2$, tolak $\text{SSIM} \ge 0{,}95$ $\rightarrow$ **266 proposal** (**266 HITL R2**).

---

### C6. Apakah *Manual Override* (`11.636 vs 11.643` dan 367 Frame Wave 0) Merusak Integritas Deduplikasi?
1. **Pertanyaan Penguji:** Pada Slide 14 dan 15, ada **367 frame** di Wave 0 yang masuk lewat `manual_override`, contohnya `Frame 11.643` yang hanya berjarak $\Delta = 7$ frame dari `11.636` dan punya $d_H = 4$. Bukankah *manual override* itu membiarkan data kembar masuk?
2. **Inti yang Sedang Diuji:** Keseimbangan antara pengendalian duplikat dan penyelamatan kejadian langka kelas minoritas (*rare-event retention*) secara akuntabel.
3. **Jawaban Siap Ucap (30 sampai 45 detik, lugas & alami):**  
   Tidak membiarkan frame kembar polos masuk, Pak/Bu. Pada Kasus 4 antara `Frame 11.636` dan `Frame 11.643` (ROI Bappenda 1 `527×440` piksel), meskipun jaraknya hanya **`Δ = 7` frame** (~0,28 detik) dan **`d_H = 4`**, skor **`SSIM`-nya sudah turun ke `0,8775`** (di bawah batas `0,92`), yang menandakan kendaraan berlampu tidak standar tersebut memang bergeser secara lokal. Jalur **`manual_override`** disediakan khusus saat kurasi manual awal Wave 0 untuk menyelamatkan **367 frame** berisi kejadian langka `TidakStandar` yang melintas sangat singkat, dan seluruh keputusannya dicatat eksplisit sebagai hasil kurasi operator.
4. **Rujukan Slide & Angka Kunci:**  
   - **Slide 10, Slide 14, & Slide 15**
   - Kasus 4 (`Frame 11.636 vs 11.643`, ROI `527×440` px): `Δ = 7` frame (~0,28 dtk) $< 30$, $d_H = 4 \le 4$, $\text{SSIM} = 0{,}8775 < 0{,}92$.
   - Komposisi Wave 0 (**528 frame**): **161 lolos otomatis** + **367 `manual_override`** (selain 3 kandidat kosong yang disisihkan).

---

## Kategori D: Anotasi *Wave 0/1/2 HITL*, *Grounding DINO-tiny*, & Kebijakan Kelas (4 Soal)

### D1. Mengapa Memakai `Grounding DINO-tiny` dengan *Disjoint Prompt* dan Bagaimana Alur *Fine-Tuning* Wave 0/1/2?
1. **Pertanyaan Penguji:** Mengapa Anda memilih `Grounding DINO-tiny` dengan *disjoint prompt* untuk *pre-labeling*, bukan langsung memakai YOLO bawaan COCO, dan bagaimana menjaga agar prosesnya tidak mencemari data *Test*?
2. **Inti yang Sedang Diuji:** Pemahaman *open-vocabulary detection*, pencegahan tumpang tindih skor token, serta disiplin pemisahan partisi selama siklus iteratif HITL.
3. **Jawaban Siap Ucap (30 sampai 45 detik, lugas & alami):**  
   Detektor YOLO standar hanya mengenal kelas umum seperti mobil atau motor, bukan pembedaan spesifik `Standar` dan `TidakStandar` pada sorot lampu malam. `Grounding DINO-tiny` bersifat *open-vocabulary* sehingga mampu menyelaraskan fitur visual dengan teks deskripsi, lalu kita *fine-tune* bertahap: Wave 1 dilatih dari data **Wave 0 (hanya Train dan Validasi)**, lalu Wave 2 dilatih ulang dari gabungan **Wave 0 + Wave 1**. Kami memakai *disjoint prompt* (`"normal headlight"` vs `"glaring dim colored lamp"`) agar tidak ada kata bersama yang membuat logit antar-kelas bertabrakan sebelum disaring *confidence threshold* dan *NMS*. Selama proses ini, partisi *Test* tidak pernah disentuh oleh pelatihan maupun proposal model.
4. **Rujukan Slide & Angka Kunci:**  
   - **Slide 5, Slide 17, & Slide 21** (serta `src/config.py:39-44`).
   - *Disjoint prompt*: `Standar` = `"normal headlight"`; `TidakStandar` = `"glaring dim colored lamp"`.
   - Siklus wave: Wave 0 (**528 frame**: 195 Train + 79 Val + 254 Test) $\rightarrow$ Wave 1 (**277 Train** HITL R1) $\rightarrow$ Wave 2 (**719 Train + 266 Val** HITL R2).

---

### D2. Mengapa Tidak Memakai Kelas Ketiga `PantulanCahaya` di Format YOLO?
1. **Pertanyaan Penguji:** Pada Slide 16 Anda menampilkan `Pantulan Aspal` sebagai penanda abu-abu dan menyimpannya di catatan internal, tetapi tidak memasukkannya sebagai kelas ketiga `PantulanCahaya` di label `.txt` YOLO. Mengapa tidak dilabeli saja sebagai kelas tersendiri?
2. **Inti yang Sedang Diuji:** Strategi desain taksonomi detektor objek dan pencegahan ambiguitas batas antara objek sumber cahaya dan pantulannya.
3. **Jawaban Siap Ucap (30 sampai 45 detik, lugas & alami):**  
   Sasaran detektor nantinya adalah mendeteksi objek lampu kendaraan (`Standar` dan `TidakStandar`), bukan mendeteksi pantulan aspal. Jika `PantulanCahaya` dijadikan kelas target ketiga di YOLO, batas kotak pantulan di jalan basah sering berimpit atau menyatu dengan sorot lampu utama di atasnya sehingga memicu kebingungan fitur dan kotak ganda saat pelatihan. Dengan menjadikannya **latar belakang negatif** (tanpa kotak label di `.txt`), fungsi kerugian pelatihan mendorong model untuk mengabaikan pendaran di aspal. Catatan pantulan tetap disimpan di arsip anotasi internal hanya untuk kebutuhan audit kesalahan (*false positive* pantulan) pada evaluasi lanjutan.
4. **Rujukan Slide & Angka Kunci:**  
   - **Slide 4 & Slide 16** (serta `src/config.py:19-31`).
   - Kelas aktif YOLO: **`0 = Standar`** dan **`1 = TidakStandar`**.
   - `PantulanCahaya`: dipetakan ke `None` (latar negatif pada ekspor YOLO, disimpan terpisah di arsip internal untuk audit).

---

### D3. Validasi Klaim Efisiensi `~3×` dan Bukti Audit Anotator pada `13.110` Kotak
1. **Pertanyaan Penguji:** Anda mengklaim proses HITL berjalan **~3 kali lebih cepat** (68 menjadi 23 detik per frame) dan menyelesaikan **1.262 frame** dalam **8 jam**. Dari mana kepastian bahwa anotator benar-benar memeriksa kotak dan tidak asal menekan tombol setuju?
2. **Inti yang Sedang Diuji:** Keterlacakan kualitas anotasi (*provenance tracking*) pada tingkat *bounding box* dan keabsahan klaim percepatan waktu.
3. **Jawaban Siap Ucap (30 sampai 45 detik, lugas & alami):**  
   Kecepatan meningkat dari rata-rata **68 detik/frame** pada 528 frame manual Wave 0 menjadi **23 detik/frame** saat memverifikasi **1.262 frame** Wave 1 dan 2 dalam **8 jam** kerja efektif (**2,4× lebih banyak** frame). Buktinya tercatat langsung di log *provenance* pada `hitl_store.json` dan `hitl_store_v2.json` atas **13.110 kotak** yang ditinjau. Tercatat **60,5%** (`7.929` kotak) diterima sebagai `pseudo`, sedangkan **39,5%** sisanya diubah aktif oleh anotator: **30,1%** (`3.946`) digeser atau dikoreksi kelasnya (`edited`), **5,6%** (`731`) deteksi palsu dihapus (`deleted`), dan **3,8%** (`504`) kotak terlewat digambar manual (`manual`).
4. **Rujukan Slide & Angka Kunci:**  
   - **Slide 2, Slide 17, Slide 18, Slide 19, & Slide 20**
   - Laju waktu: **68 dtk/frame** (Wave 0, 528 frame) $\rightarrow$ **23 dtk/frame** (~**3× lebih cepat**; Wave 1 & 2, **1.262 frame** dalam **8 jam**, **2,4×** volume Wave 0).
   - *Provenance* **13.110 kotak**: **60,5% `pseudo`** (7.929), **30,1% `edited`** (3.946), **5,6% `deleted`** (731), **3,8% `manual`** (504) $\rightarrow$ **39,5%** intervensi manusia, **100%** frame teraudit.

---

### D4. Membaca Metrik *Teacher v3* (`val_F1 = 0,6216`) dan Hubungannya dengan Penerimaan `60,5%`
1. **Pertanyaan Penguji:** Pada Slide 17 tertulis log *Teacher v3* (`Grounding DINO-tiny`) mencatat `train_loss = 8,698`, `val_mAP50 = 0,5839`, dan `val_F1 = 0,6216`. Mengapa angkanya hanya sekitar 0,62 dan bagaimana Anda memaknainya terhadap angka `60,5%` `pseudo`?
2. **Inti yang Sedang Diuji:** Interpretasi metrik evaluasi deteksi objek (`mAP50` dan `F1`) serta konsistensi antara hasil evaluasi model dan beban kerja koreksi manusia.
3. **Jawaban Siap Ucap (30 sampai 45 detik, lugas & alami):**  
   Angka validasi **Teacher v3** pada epoch ke-20 dari 20 memang berada di rentang **0,58 sampai 0,62** (`val_mAP50 = 0,5839` dan `val_F1 = 0,6216` dengan `train_loss = 8,698`), dan angka ini sangat konsisten dengan kenyataan di meja anotasi di mana **60,5%** proposal model diterima langsung tanpa ubah. Hal ini justru menegaskan posisi tepat *Foundation Model* dalam *pipeline* kita: skor di kisaran 0,60 cukup kuat untuk mengambil alih sekitar 60% pekerjaan kasar menggambar kotak, namun masih terlalu berisiko jika dibiarkan berjalan otomatis penuh tanpa koreksi **39,5%** dari anotator manusia.
4. **Rujukan Slide & Angka Kunci:**  
   - **Slide 17** (`teacher_v3_nb_log.png`, *kanvas perbandingan* `fig05_contoh_proposal_koreksi_clean.png`).
   - *Teacher v3* (epoch 20/20): **`train_loss = 8,698`**, **`val_mAP50 = 0,5839`**, **`val_F1 = 0,6216`**.
   - Tingkat penerimaan langsung di HITL: **60,5% `pseudo`** (**7.929** dari **13.110** kotak).

---

## Kategori E: Format YOLO `.txt`, *Class Prior Shift*, & Keterbatasan Metodologis (4 Soal)

### E1. Format Label `.txt` YOLO $[0,1]^4$, Rasio Split `66,5 / 19,3 / 14,2%`, dan Isolasi *Test*
1. **Pertanyaan Penguji:** Bagaimana format `.txt` YOLO menyatukan lima kamera beresolusi `360p` hingga `576p`, mengapa proporsinya tidak persis 65/20/15, dan mengapa partisi *Test* tidak boleh dibantu proposal model sama sekali?
2. **Inti yang Sedang Diuji:** Pemahaman normalisasi koordinat *scale-invariant*, konsekuensi *group-based splitting*, dan independensi set evaluasi akhir.
3. **Jawaban Siap Ucap (30 sampai 45 detik, lugas & alami):**  
   Setiap baris di berkas `.txt` menyimpan `<class_id> <x_center> <y_center> <width> <height>` yang telah ditranslasikan terhadap titik batas poligon ROI lalu dibagi lebar dan tinggi citra *crop* menjadi rentang ternormalisasi **$[0,1]^4$**. Karena berbasis proporsi relatif, perbedaan resolusi kamera (`640×360` hingga `704×576`) tidak merusak keselarasan kotak. Adapun rasio **66,5% Train (1.191), 19,3% Validasi (345), dan 14,2% Test (254)** muncul secara alami karena kita membagi per aliran kamera utuh agar tidak bocor, namun tetap sangat dekat dengan target 65/20/15. Khusus **254 frame Test** (**2.153 kotak**), seluruhnya dibuat lewat **Wave 0 manual murni** tanpa proposal *Grounding DINO* supaya pengujian detektor nanti bebas dari bias bentuk kotak model pembantu.
4. **Rujukan Slide & Angka Kunci:**  
   - **Slide 21 & Slide 22**
   - Format: `<class_id> <x_center> <y_center> <width> <height>` $\in [0,1]^4$, `0 = Standar`, `1 = TidakStandar`, berpasangan 1-ke-1 tanpa berkas yatim.
   - Proporsi **1.790 frame**: **Train 1.191 (66,5%)**, **Validasi 345 (19,3%)**, **Test 254 (14,2%)** (160 Bappenda 2 + 94 PDAM 2, Wave 0 manual murni).

---

### E2. Mengapa Partisi *Test* Didominasi `65,4%` Kelas `TidakStandar` (*Class Prior Shift*)?
1. **Pertanyaan Penguji:** Pada Slide 23, partisi *Train* didominasi `Standar` sebesar 64,0% dan *Validasi* sebesar 66,5%, tetapi di *Test* kelas `TidakStandar` justru mendominasi hingga **65,4%**. Mengapa bisa berbalik ekstrem seperti itu dan apa dampaknya saat melatih model?
2. **Inti yang Sedang Diuji:** Kemampuan menganalisis pergeseran distribusi kelas antar-kamera (*domain/prior shift*) dan merumuskan mitigasi evaluasinya.
3. **Jawaban Siap Ucap (30 sampai 45 detik, lugas & alami):**  
   Perubahan ini muncul akibat fenomena ***Class Prior Shift*** dari pemisahan kamera secara ketat, bukan karena kekeliruan pelabelan. Pada kamera *Test*, terutama **PDAM 2** (640×360 dengan sudut pemasangan lebih rendah) dan **Bappenda 2**, posisi kamera lebih sejajar atau berhadapan langsung dengan arah sorot lampu kendaraan yang melaju mendekat. Akibatnya, pendaran silau terlihat jauh lebih kuat di sensor kamera sehingga **1.409 dari 2.153 kotak** di *Test* (atau **65,4%**) masuk kategori `TidakStandar`. Untuk tahap pelatihan detektor berikutnya, temuan ini menuntut *class-weighted loss*, kalibrasi *confidence threshold* pada *Validasi*, serta evaluasi metrik per kelas seperti `AP@50` dan `F1-score` alih-alih akurasi total.
4. **Rujukan Slide & Angka Kunci:**  
   - **Slide 6, Slide 21, & Slide 23** (Tabel 4.3 laporan).
   - Total **16.894 bbox**: **10.306 `Standar` (61,0%)** dan **6.588 `TidakStandar` (39,0%)**.
   - Train (**9.468**): 6.056 `Standar` (**64,0%**) vs 3.412 `TidakStandar` (**36,0%**).
   - Validasi (**5.273**): 3.506 `Standar` (**66,5%**) vs 1.767 `TidakStandar` (**33,5%**).
   - Test (**2.153**): 744 `Standar` (**34,6%**) vs 1.409 `TidakStandar` (**65,4%**).

---

### E3. Keterbatasan Konversi Satuan Fotometri (Lumen/Lux) ke Piksel RGB
1. **Pertanyaan Penguji:** Pada Slide 24 Anda menyebut keterbatasan belum adanya standar konversi fotometri (lumen atau lux) ke nilai piksel RGB. Apakah berarti label `Standar` dan `TidakStandar` di dataset ini murni tebakan subjektif?
2. **Inti yang Sedang Diuji:** Pemahaman fisika citra digital CCTV (*auto-exposure*, kompresi video) dan pertanggungjawaban konsistensi aturan anotasi visual.
3. **Jawaban Siap Ucap (30 sampai 45 detik, lugas & alami):**  
   Bukan tebakan acak, Pak/Bu, karena seluruh anotator berpedoman pada kriteria visual operasional yang sama seperti pada Slide 16, seperti pendaran silau berlebih yang menutupi kontur sekitar, lampu redup atau mati sebelah, serta warna menyimpang. Namun secara keilmuan, kami tetap jujur mengakui bahwa nilai piksel RGB pada aliran video CCTV sudah melewati proses *auto-exposure*, penyesuaian sensor malam, dan kompresi HLS, sehingga satu tingkat lumen fisik dapat tampil berbeda antar-kamera. Karena itu, kami belum bisa memetakan ambang satuan lumen atau lux langsung ke nilai RGB piksel tanpa kalibrasi sensor di lapangan.
4. **Rujukan Slide & Angka Kunci:**  
   - **Slide 16 & Slide 24**
   - Keterbatasan 1 (Slide 24): **Standar Konversi Fotometri ke Piksel RGB** (belum ada pemetaan satuan intensitas cahaya fisik lumen/lux ke nilai intensitas piksel RGB pada video CCTV).

---

### E4. Keterbatasan *Polygon ROI* dan Heterogenitas Kamera serta Langkah Lanjut Pasca-KP
1. **Pertanyaan Penguji:** Selain konversi fotometri, Slide 24 juga mencatat keterbatasan kalibrasi jangkauan *Polygon ROI* dan heterogenitas kualitas kamera (`360p` hingga `576p`). Apa langkah perbaikan konkret yang Anda rekomendasikan setelah KP ini?
2. **Inti yang Sedang Diuji:** Kematangan berpikir rekayasa untuk pengembangan lanjutan baik di lingkungan akademik maupun operasional Diskominfo Kabupaten Bogor.
3. **Jawaban Siap Ucap (30 sampai 45 detik, lugas & alami):**  
   Ada tiga langkah konkret yang bisa langsung dilanjutkan di atas dataset ini. Pertama, mengkalibrasi batas jauh *Polygon ROI* per simpang berdasarkan jarak pandang efektif di mana sorot lampu masih terpisah jelas, sehingga objek terlalu jauh yang menyatu tidak memicu kebingungan kelas. Kedua, memperluas sampling ke lebih banyak simpang dengan variasi cuaca hujan serta jam malam berbeda agar model tidak bias terhadap sudut kamera tertentu dan *Class Prior Shift* berkurang. Ketiga, melatih detektor ringan seperti keluarga YOLO pada dataset **1.790 frame** ini dengan skema pembobotan kelas, lalu mengevaluasi kestabilannya pada kamera beresolusi heterogen dari **360p hingga 576p** sebelum diintegrasikan ke dasbor statistik Diskominfo.
4. **Rujukan Slide & Angka Kunci:**  
   - **Slide 6, Slide 8, Slide 23, & Slide 24**
   - Keterbatasan 2 (Slide 24): **Kalibrasi Jangkauan Optimal *Polygon ROI***.
   - Keterbatasan 3 (Slide 24): **Heterogenitas Kualitas Kamera & Rekayasa Lanjutan** (resolusi **360p hingga 576p**, sudut sorot, sensor antarkamera).
   - Aset siap pakai: **1.790 frame teraudit · 16.894 *bounding box* · 0% kebocoran split**.
