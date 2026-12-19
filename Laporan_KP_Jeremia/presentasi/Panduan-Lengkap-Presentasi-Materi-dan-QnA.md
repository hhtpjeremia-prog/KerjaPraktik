# Panduan Lengkap Presentasi, Penguasaan Materi, dan Simulasi Tanya Jawab Seminar Hasil Kerja Praktek

**Judul:** Penyusunan Dataset Citra Lampu Kendaraan Malam Hari Berbasis Anotasi *Human-in-the-Loop* dan Deduplikasi *dHash-SSIM* dari Rekaman CCTV Lalu Lintas  
**Pemakalah:** Jeremia Hasiholan Hutapea (NRP 5002231171, Departemen Matematika, FSAD ITS)  
**Instansi:** Dinas Komunikasi dan Informatika Kabupaten Bogor (Bidang Persandian dan Statistik)  
**Pembimbing:** Dr. Budi Setiyono, S.Si., M.T. (ITS) dan Ananto Prasetyo, S.T., M.I.R. (Diskominfo Kab. Bogor)  
**Total Durasi Target:** **14 menit 00 detik** (slot presentasi 12 sampai 15 menit)

---

## BAGIAN 1: Ringkasan Alokasi Waktu & Peta Alur 24 Slide

### 1.1 Tabel Alokasi Waktu (Pacing 24 Slide)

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

*(Catatan pacing: jumlah alokasi per slide di Bagian 3 juga dapat disesuaikan tipis di lapangan, misalnya mempercepat Slide 11 dan 12 masing-masing 20 detik serta Slide 18 sampai 21 sekitar 27 sampai 28 detik per slide agar total presentasi tetap berada di kisaran 14 menit.)*

### 1.2 Benang Merah Narasi: *"Label the unlabeled data."*

Seluruh 24 slide diikat oleh satu benang merah: ***"Label the unlabeled data."*** Kalimat ini bukan sekadar slogan pembuka, melainkan rangkuman alur rekayasa data dari kondisi nol menuju dataset siap latih:

1. **Titik Awal (Slide 1 sampai 4):** Rekaman CCTV ATCS malam hari berjumlah **67.790 frame** tersedia di Diskominfo Kabupaten Bogor, tetapi seluruhnya mentah dan polos tanpa label. Pelabelan manual dari nol terlalu lambat (~68 detik per frame), sedangkan pelabelan otomatis penuh rentan *label noise*.
2. **Penyaringan Cerdas (Slide 5 sampai 15):** Sebelum model atau manusia bekerja, frame dipangkas secara efisien menggunakan *Sampling Frame Temporal* (`Gap Min`), dibersihkan latar non-jalannya dengan *Polygon ROI*, dan disaring kembarannya memakai filter bertingkat *dHash-SSIM* plus jalur penyelamatan *Manual Override* untuk kejadian langka. Total frame turun **97,4%** menjadi **1.790 frame teraudit**.
3. **Pergeseran Peran Manusia lewat HITL (Slide 16 sampai 21):** Aturan kelas biner (`Standar` dan `TidakStandar`) dan latar negatif pantulan aspal ditetapkan pada **528 frame Wave 0** manual penuh. Setelah itu, *Foundation Model* (`Grounding DINO-tiny`) membangkitkan proposal awal pada Wave 1 dan Wave 2 sehingga peran manusia bergeser dari menggambar kotak dari nol menjadi memverifikasi proposal model (**~3× lebih cepat**, dari 68 menjadi **23 detik per frame**). Sementara itu, partisi *Test* dikunci **100% manual murni** tanpa campur tangan proposal model.
4. **Keluaran Siap Pakai & Kejujuran Ilmiah (Slide 22 sampai 24):** Seluruh **1.790 frame** dan **16.894 *bounding box*** dikemas ke format `.txt` YOLO dengan **0% kebocoran antar-kamera**. Di akhir paparan, temuan *Class Prior Shift* dan tiga keterbatasan metodologis disampaikan terbuka sebagai pijakan pengembangan berikutnya.

---

## BAGIAN 2: Penjelasan Materi Sejelas-Jelasnya (Bekal Pemahaman Mendalam)

### 2.1 Motivasi & Konteks Diskominfo Kabupaten Bogor

Kerja Praktek dilaksanakan di **Bidang Persandian dan Statistik, Dinas Komunikasi dan Informatika (Diskominfo) Kabupaten Bogor**. Pada fase *on-site* tanggal **13 Juli hingga 31 Agustus 2026**, kegiatan awal berfokus pada orientasi tata kelola data daerah dan dukungan penyusunan **Buku Statistik Sektoral** (termasuk rapat koordinasi dan pengolahan *dashboard* Excel hasil survei).

Dari pengalaman tersebut muncul kebutuhan lanjutan di bidang statistik sektoral dan pengelolaan data visual jalan raya. Selama ini, Diskominfo memiliki akses ke aliran video CCTV ATCS, tetapi belum memiliki data terstruktur untuk menganalisis tren kendaraan berlampu tidak standar maupun mengkuantisasi pelanggaran visual lalu lintas malam hari secara objektif. Video CCTV yang terus mengalir hanyalah berkas gambar bergerak tanpa metadata objek. Tanpa dataset beranotasi, sistem visi komputer tidak bisa dilatih untuk mengenali lampu standar dan lampu yang menyilaukan atau rusak secara otomatis.

### 2.2 Akuisisi HLS (`FFmpeg -c copy -an`) & Desain *Camera-Disjoint Split*

Pengambilan data dilakukan pada **2 Oktober 2026** pukul **18.57 hingga 19.44 WIB** dari lima titik kamera ATCS publik di koridor utama **Bogor, Depok, dan Cibinong**. Waktu petang menuju malam dipilih karena berdekatan dengan arus pulang kerja dan kondisi gelap menampakkan karakter sorot lampu kendaraan secara jelas. Perlu dipahami bahwa pemilihan jam ini bertujuan menghimpun variasi visual lampu pada kondisi pencahayaan rendah, bukan untuk menyimpulkan frekuensi pelanggaran harian secara statistik populasi.

Aliran *HTTP Live Streaming* (HLS) direkam berurutan satu per satu memakai perintah **`FFmpeg -c copy -an`**. Opsi `-c copy` (*stream copy*) menyalin bit video asli langsung ke berkas keluaran tanpa proses enkode ulang (*re-encode*) sehingga kualitas piksel asli, derau malam, dan kompresi bawaan CCTV tetap terjaga utuh. Opsi `-an` membuang kanal audio karena analisis lampu murni bersifat visual dan penghapusan audio menghemat ukuran berkas.

Total rekaman dari kelima kamera mencapai **67.790 frame** atau **2.713,6 detik** (pada laju **25 fps**), lalu disaring hingga menghasilkan **1.790 frame final** (**reduksi 97,4%**) dengan **16.894 *bounding box***. Sejak awal, kelima kamera dipetakan menggunakan skema *camera-disjoint split* agar seluruh frame dari kamera yang sama hanya berada di satu partisi:

| Partisi (Split) | Kamera | Resolusi | Durasi (detik) | Mulai (WIB) | Frame Mentah | Frame Final |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | Simpang Bappenda 1 | 704x576 | 600,0 | 18.57.59 | 15.000 | 1.191 (gabungan Bappenda 1 & 3) |
| **Train** | Simpang Bappenda 3 | 640x480 | 600,0 | 19.18.42 | 15.000 | *(termasuk di atas)* |
| **Validasi** | Simpang Pemda 2 | 640x480 | 313,6 | 19.39.06 | 7.840 | 345 |
| **Test** | Simpang Bappenda 2 | 640x480 | 600,0 | 19.08.17 | 15.000 | 160 |
| **Test** | Simpang PDAM 2 | 640x360 | 600,0 | 19.28.54 | 14.950 | 94 |
| **Total** | **5 aliran kamera** | **360p sampai 576p** | **2.713,6** | **18.57 hingga 19.44** | **67.790** | **1.790** |

*Catatan kritis mengenai Pemda 2 dan koordinat Bappenda:*
- **Pemda 2** berdurasi 313,6 detik (7.840 frame) karena aliran HLS dari sumbernya berakhir lebih awal sebelum 10 menit penuh.
- **PDAM 2** memiliki resolusi paling rendah (**640x360**) dengan sudut sorot kamera yang lebih rendah.
- Mengapa *camera-disjoint*? Jika 67.790 frame diacak per frame ke dalam *Train* dan *Test*, latar belakang jalan yang statis, tiang lampu, dan marka jalan yang nyaris identik akan muncul di kedua partisi. Akibatnya model terlihat akurat hanya karena menghafal latar (*data leakage*), bukan karena mengenali pola lampu. Meski demikian, metadata lokasi mencatat koordinat **Bappenda 1, Bappenda 2, dan Bappenda 3** yang berimpit pada simpang yang sama. Oleh karena itu, pemisahan ini menjamin **pemisahan identitas aliran kamera (0% kebocoran antar-aliran)**, namun tidak diklaim sebagai generalisasi geografis murni antar-kecamatan yang berjauhan. Selain itu, karena perekaman berjalan berurutan (bukan serempak), identitas kamera juga ikut terhubung dengan selisih waktu pengambilan sekitar 10 menit antar-titik.

### 2.3 Tahap *Sampling Frame* Deterministik (`Gap Min`) & Urutan Pipeline

Pada video **25 fps**, selang waktu antara satu frame dan frame berikutnya hanya **0,04 detik**. Dalam sepersekian detik, posisi mobil dan motor nyaris tidak bergeser, sehingga memproses semua frame langsung dengan operasi citra sangat boros komputasi.

Oleh sebab itu, tahap paling awal sebelum *Polygon ROI* dan deduplikasi adalah **Sampling Frame Temporal** dengan aturan **Gap Min** (jarak indeks minimum antar-frame terpilih pada kamera yang sama):
- **Wave 0 & Wave 1 (Pool Train Awal):** `Gap Min >= 30` frame (minimal **1,20 detik**).
- **Wave 2 Train:** `Gap Min >= 6` frame (minimal **0,24 detik**).
- **Wave 2 Validasi:** `Gap Min >= 8` frame (minimal **0,32 detik**).

Contoh nyatanya terlihat di **Bappenda 1**: apabila `f_0` sudah terpilih, kandidat **`f_2`** (`Δ = 2` frame atau **0,08 detik**) langsung **dilewati** tanpa perlu menyentuh proses gambar apa pun. Sebaliknya, **`f_30`** (`Δ = 30` frame atau **1,20 detik**) memenuhi batas minimal sehingga **dipilih** untuk masuk ke proses *Polygon ROI* dan deduplikasi.

Untuk ekspansi terstruktur pada Wave 1 dan Wave 2, sistem membentuk *pool* kandidat berdasarkan *Gap Min* tersebut, mengalokasikannya secara proporsional per kamera pada beberapa strata waktu, lalu memilihnya dengan generator acak ber-**`seed` tetap**. Cara ini bersifat **deterministik dan dapat diulang (*reproducible*)**: selama video sumber, nilai `seed`, dan berkas manifest sama, susunan kandidat yang keluar akan selalu sama.

*Mengapa Sampling Frame harus dijalankan sebelum Polygon ROI dan deduplikasi?*  
Karena pengecekan jarak indeks frame adalah operasi aritmetika sederhana `O(1)` yang langsung memangkas puluhan ribu frame berlebih. Jika *Polygon ROI* (masking, cropping, scaling) dan perhitungan *dHash/SSIM* dijalankan pada semua 67.790 frame terlebih dahulu, komputer akan membuang waktu memproses piksel dari frame yang sejak awal sudah pasti terlalu berdekatan secara temporal.

### 2.4 *Polygon ROI*

Kamera CCTV lalu lintas umumnya menyorot area yang luas, termasuk trotoar, toko, papan reklame, lampu rumah, dan pepohonan. Pada malam hari, lampu reklame atau teras toko sangat mudah menipu anotator manusia maupun detektor model.

Untuk menyingkirkannya, pada masing-masing dari lima kamera digambar **poligon ROI** (*Region of Interest*) mengikuti bentuk dan lekukan badan jalan yang menjadi jalur kendaraan. Mengapa berbentuk **poligon** dan bukan sekadar kotak persegi panjang? Karena jalan pada sudut perspektif kamera berbentuk trapesium atau melengkung, sehingga poligon jauh lebih akurat membuang sudut kiri-kanan atas yang berisi bangunan.

Langkah teknisnya ada dua:
1. **Masking hitam `(0,0,0)`:** seluruh piksel di luar area poligon badan jalan ditimpa warna hitam pekat `(0,0,0)`.
2. **Crop & Resizing tanpa distorsi:** citra dipotong mengikuti persegi panjang pembatas terkecil (*bounding rectangle*) yang mencakup seluruh poligon, lalu diskalakan sehingga **sisi terpanjangnya maksimal 640 piksel** sambil **mempertahankan rasio aspek asli**. Bentuk lampu bulat atau lonjong tidak tertarik atau gepeng karena tidak dipaksa menjadi kotak 640x640 sebelum anotasi. Selain itu, karena pergeseran koordinat crop terhadap frame penuh (`x_min, y_min`) tersimpan, kotak hasil anotasi tetap dapat dipetakan kembali ke frame CCTV utuh untuk keperluan visualisasi atau laporan.

### 2.5 Deduplikasi Bertingkat *dHash* & *SSIM Spasial*

Kandidat yang sudah lolos *Gap Min* dan dibersihkan dengan *Polygon ROI* belum tentu layak masuk dataset. Jika lampu merah sedang menyala atau arus kendaraan berhenti, frame yang berjarak 1,2 detik (`Δ = 30`) sekalipun masih tampak kembar. Untuk menyaringnya secara cepat namun akurat, sistem memakai dua lapis penyaringan bertingkat: **dHash** terlebih dahulu, baru **SSIM**.

#### Lapisan 1: *Difference Hash* (*dHash* 64-bit)
Tujuan *dHash* adalah membuang pasangan gambar yang perubahan kecerahan globalnya sangat minim dalam hitungan mikrodetik:
1. Citra ROI diubah ke skala abu-abu (*grayscale*) dan diperkecil menjadi matriks berukuran **`8 x 9` piksel** (8 baris, 9 kolom).
2. Tipe data piksel dikonversi dari **`uint8` ke `int16`** (sesuai implementasi di `src/data/roi.py` baris 77). Langkah ini krusial: pada tipe `uint8` (0 sampai 255), pengurangan piksel kanan yang lebih gelap daripada piksel kiri (misalnya `10 - 20`) akan mengalami *unsigned underflow* atau *wrap-around* menjadi `246`, yang dapat merusak komputasi selisih. Dengan `int16`, selisih negatif bernilai `-10` secara wajar.
3. Setiap piksel dibandingkan dengan tetangga kanannya pada baris yang sama: `h_{r,c} = 1` jika `G[r, c+1] >= G[r, c]`, dan `0` jika sebaliknya. Dari 8 baris dan 8 pasangan kolom terbentuk peta gradien biner **`8 x 8` = 64 bit**.
4. Dua sidik jari biner 64-bit dibandingkan menggunakan operasi **XOR** untuk menghitung **jarak Hamming ($d_H$)**, yakni jumlah posisi bit yang berbeda. Jika $d_H$ tidak melebihi ambang tolak, kandidat langsung gugur tanpa perlu menjalankan SSIM.

#### Lapisan 2: *Structural Similarity Index Measure* (*SSIM Spasial*)
Jika suatu pasangan lolos *dHash* ($d_H$ di atas ambang), bisa saja perbedaan bit muncul akibat perubahan cahaya kecil sementara struktur mobil di jalan nyaris sama. Di sinilah **SSIM** bekerja sebagai juri lapis kedua:
1. Dua citra ROI *grayscale* diseragamkan ukurannya menjadi **`160 x 120` piksel**.
2. Kedua citra dipindai dengan **jendela spasial kernel Gaussian `11 x 11`** ($\sigma = 1{,}5$). Mengapa Gaussian dan bukan *box filter* rata-rata biasa (`1/11 = 0,091` per bobot 1D atau seragam)? Karena *box filter* datar memicu artefak kotak (*blocking*) di sekitar titik lampu terang. Sebaliknya, bobot Gaussian memusat sebesar **7,1%** tepat di piksel pusat (**47,9%** pada area pusat `3x3` dan **82,9%** pada area `5x5`) lalu melandai halus ke pinggir, meniru cara mata manusia memfokuskan perhatian.
3. Pada setiap posisi jendela, SSIM menghitung tiga komponen: **luminansi** (rerata intensitas lokal $\mu$), **kontras** (variansi lokal $\sigma^2$), dan **struktur** (kovariansi lokal $\sigma_{XY}$), dengan konstanta stabilisator malam **`C_1 = 6,50`** dan **`C_2 = 58,52`** agar pembagian tetap stabil pada area aspal yang sangat gelap.
4. Rata-rata peta kemiripan spasial (kuning terang $\approx 1{,}0$ berarti latar identik; biru-ungu gelap berarti ada objek bergeser) menghasilkan skor SSIM akhir. Jika skor mencapai atau melampaui ambang *batch*, kandidat ditolak sebagai *near-duplicate*.

#### Parameter Ambang yang Berbeda per *Batch*

| *Batch* | Jarak Minimum (*Gap Min*) | Tolak *dHash* jika | Tolak *SSIM* jika | Hasil Masuk Kurasi |
| :--- | :---: | :---: | :---: | :--- |
| **Pool Train Awal (Wave 1)** | $\ge 30$ frame (1,20 dtk) | $d_H \le 4$ | $\text{SSIM} \ge 0{,}92$ | 279 proposal; 277 dikoreksi HITL R1 |
| **Pool Train Putaran 2 (Wave 2)** | $\ge 6$ frame (0,24 dtk) | $d_H \le 2$ | $\text{SSIM} \ge 0{,}965$ | 726 proposal; 719 dikoreksi HITL R2 |
| **Pool Validasi (Wave 2)** | $\ge 8$ frame (0,32 dtk) | $d_H \le 2$ | $\text{SSIM} \ge 0{,}95$ | 266 proposal; 266 dikoreksi HITL R2 |

*(Pada Wave 2, ambang kemiripan diperketat, yakni hanya menolak jika benar-benar sangat mirip seperti $d_H \le 2$ dan SSIM $\ge 0{,}965$, karena tujuan Wave 2 adalah memperkaya variasi kerapatan kandidat dari video yang sama setelah kandidat longgar pada Wave 1 terserap.)*

#### Tiga Contoh Nyata pada Jarak $\Delta = 30$ Frame (1,2 detik) di Bappenda 1
1. **Kasus 1 (`Frame 60 vs Frame 90`, $\Delta = 30$):** Perubahan lalu lintas sangat kecil sehingga jarak Hamming hanya **`d_H = 3` ($\le 4$)**. Frame 90 **langsung ditolak *dHash*** dalam hitungan mikrodetik tanpa menjalankan SSIM.
2. **Kasus 2 (`Frame 1800 vs Frame 1830`, $\Delta = 30$):** Pergeseran sedikit lebih terasa sehingga **`d_H = 5` ($> 4$)** dan lolos *dHash*. Namun saat dicek SSIM, struktur latarnya masih terlalu identik dengan skor **`SSIM = 0,9551` ($\ge 0{,}92$)**. Frame 1830 **ditolak *SSIM*** sebagai *near-duplicate*.
3. **Kasus 3 (`Frame 270 vs Frame 300`, $\Delta = 30$):** Pergerakan kendaraan cukup besar sehingga **`d_H = 9` ($> 4$)** dan skor **`SSIM = 0,8740` ($< 0{,}92$)**. Frame 300 **lolos otomatis** ke *pool* kurasi.

### 2.6 *Manual Override* & Hasil Penyaringan Wave 1

Aturan otomatis *Gap Min*, *dHash*, dan *SSIM* sangat bagus untuk membuang pengulangan kendaraan umum, tetapi memiliki satu kelemahan: **kejadian langka sering melintas sangat cepat**. Jika kendaraan berlampu `TidakStandar` (misalnya lampu strobo atau biru menyilaukan) melintas di antara dua frame yang relatif mirip latarnya, filter otomatis dapat membuangnya.

Untuk itu disediakan jalur **Retensi Manual (`manual_override`)** saat peninjauan operator, seperti pada **Kasus 4 (`Frame 11.636 Existing vs Frame 11.643 Manual Override`)** di ROI Bappenda 1 (527x440 px):
- Jarak temporalnya hanya **`Δ = 7` frame** (~0,28 detik), melanggar aturan `Gap Min >= 30`.
- Nilai *dHash*-nya hanya **`d_H = 4`** ($\le 4$), meskipun skor struktural lokalnya sudah turun ke **`SSIM = 0,8775`** ($< 0{,}92$).
- Secara otomatis kandidat ini tertolak, tetapi operator melihat kendaraan berlampu tidak standar yang jarang melintas sehingga **Frame 11.643 dipertahankan secara manual**. Setiap keputusan *override* dicatat eksplisit sebagai hasil kurasi operator, bukan keluaran deteksi otomatis kejadian langka.

**Hasil lengkap Wave 0, Wave 1, dan Wave 2:**
- **Wave 0 (Kurasi Manual Awal):** menghasilkan **528 frame** bersih (3 kandidat kosong tanpa objek relevan disisihkan). Dari 528 frame ini, **161 frame** lolos aturan otomatis dan **367 frame** diselamatkan melalui **`manual_override`** khusus untuk memperkaya contoh lampu tidak standar.
- **Wave 1 (Pool Train Awal):** pada kandidat yang **sudah lolos sampling `Gap Min >= 30` frame**, filter bertingkat menolak **312 kandidat oleh *dHash*** dan **9 kandidat oleh *SSIM***, lalu meloloskan **279 proposal** (278 frame masuk pembangkitan proposal R1, menghasilkan **277 frame** teranotasi pada HITL R1).
- **Wave 2 (Pool Ekspansi):** menyiapkan **726 frame *Train*** dan **266 frame *Validasi*** (**992** proposal DINO R2), yang setelah diaudit manusia menghasilkan **985 frame** kurasi HITL R2 (**719 Train** dan **266 Validasi**).

### 2.7 Taksonomi 2 Kelas, Kebijakan Pantulan Aspal/Glare, & Anotasi 3-Wave HITL

#### Taksonomi Kelas Operasional
Anotasi memakai **2 kelas target** berbasis tampilan visual pada citra CCTV malam:
1. **Kelas 0: `Standar` (penanda hijau):** lampu depan kendaraan (mobil maupun motor) berwarna putih atau kuning hangat yang terarah dengan intensitas wajar.
2. **Kelas 1: `TidakStandar` (penanda merah):** lampu dengan pendaran silau berlebih (*glare* berat yang menutupi kontur sekitar), lampu sangat redup atau mati sebelah, serta warna menyimpang seperti biru, merah di bagian depan, atau strobo.
3. **Latar Negatif: `PantulanCahaya` / Pantulan Aspal (penanda abu-abu):** cahaya lampu yang memantul di permukaan aspal basah atau mengilap **tidak diberi *bounding box* target YOLO**. Pantulan ini dibiarkan menjadi latar belakang negatif agar detektor belajar mengabaikan pantulan jalan dan tidak memicu alarm palsu. Meski tidak masuk ke berkas label YOLO, catatan pantulan tetap disimpan secara internal untuk keperluan audit.

#### Anotasi 3-Wave *Human-in-the-Loop* (HITL)
Anotasi dilakukan menggunakan kanvas interaktif berbasis Python (**`ipympl`** dan **`ipywidgets`**, `%matplotlib widget`) di Jupyter Notebook / VS Code dengan penyimpanan atomik (`annotations.json`, `hitl_store.json`, dan `hitl_store_v2.json`) dalam tiga gelombang:
- **Wave 0 (Manual Penuh):** **528 frame** (195 *Train* + 79 *Validasi* + 254 *Test*) digambar manual dari nol dengan kecepatan rata-rata **~68 detik per frame**. Himpunan ini menjadi acuan kualitas awal.
- **Wave 1 (DINO R1 -> HITL R1):** model *open-vocabulary* **`Grounding DINO-tiny`** di-*fine-tune* menggunakan data Wave 0 pada *Train* dan *Validasi* (**Test tidak pernah dilibatkan**). Model diberi teks *disjoint prompt* (deskripsi kata terpisah tanpa tumpang tindih token antara lampu standar dan tidak standar), lalu keluarannya disaring dengan *Confidence Thresholding* dan *Non-Maximum Suppression* (NMS) berbasis IoU. Proposal model pada 278 frame kemudian diaudit manusia menjadi **277 frame** HITL R1.
- **Wave 2 (DINO R2 -> HITL R2):** model di-*fine-tune* ulang menggunakan gabungan Wave 0 + Wave 1, lalu membangkitkan proposal pada 726 frame *Train* + 266 frame *Validasi* (992 frame), yang setelah diaudit manusia menghasilkan **985 frame** (719 *Train* + 266 *Validasi*).

#### Dampak Efisiensi & Korelasi *Teacher v3*
- **Percepatan waktu:** Wave 1 dan Wave 2 menyelesaikan **1.262 frame** (277 + 985) hanya dalam **8 jam** kerja efektif dengan laju **~23 detik per frame**, yaitu **~3 kali lebih cepat** dibanding 68 detik per frame pada Wave 0, dan menghasilkan **2,4 kali lebih banyak frame** dibanding Wave 0 (1.262 vs 528).
- **Audit *Provenance* 13.110 Kotak (`hitl_store.json` + `hitl_store_v2.json`):** setiap kotak yang keluar dari model ditinjau manusia lewat lima tindakan (pertahankan, geser/ubah ukuran, ganti kelas, hapus, tambah baru). Hasilnya:
  - **60,5% (`pseudo`)** = **7.929 kotak** diterima langsung tanpa ubah.
  - **30,1% (`edited`)** = **3.946 kotak** digeser koordinatnya, diubah ukurannya, atau dikoreksi kelasnya.
  - **5,6% (`deleted`)** = **731 kotak** deteksi palsu (termasuk pantulan aspal) dihapus.
  - **3,8% (`manual`)** = **504 kotak** lampu yang terlewat oleh model ditambahkan manual oleh anotator.
  - Secara ringkas, **39,5%** kotak mengalami koreksi/penambahan/penghapusan oleh manusia dan **100%** frame melewati audit manusia.
- **Korelasi dengan *Teacher v3* (`teacher_v3_nb_log.png`):** saat model **`Grounding DINO-tiny`** (Teacher v3) dievaluasi pada epoch ke-20 dari 20, log notebook mencatat **`train_loss = 8,698`**, **`val_mAP50 = 0,5839`**, dan **`val_F1 = 0,6216`**. Angka validasi di kisaran 0,58 hingga 0,62 ini konsisten dengan tingkat penerimaan proposal langsung di lapangan sebesar **60,5%**. Artinya, *Foundation Model* sudah cukup baik meringankan ~60% kerja kasar, namun belum cukup akurat untuk dibiarkan melabeli otomatis tanpa audit manusia karena masih ada ~39,5% kesalahan yang harus diperbaiki.

### 2.8 Format Label YOLO `.txt`, *Class Prior Shift*, & 3 Keterbatasan Metodologis

#### Struktur Label `.txt` YOLO & Proporsi Split
Setiap citra ROI berpasangan satu-ke-satu tanpa berkas yatim (*orphan*) dengan berkas `.txt` (contoh: `atcs_bogor-kab-bappenda1_20261002_185759_frame_000078.txt`). Tiap baris berisi satu objek dalam format ternormalisasi rentang $[0,1]^4$:

`<class_id> <x_center> <y_center> <width> <height>`

dengan `0 = Standar` dan `1 = TidakStandar`. Koordinat sudut `(x_1, y_1, x_2, y_2)` pada frame penuh terlebih dahulu ditranslasikan terhadap titik batas minimum poligon ROI (`x_min, y_min`), lalu dibagi lebar `W` dan tinggi `H` citra *crop* ROI:
`x_c = (x_1 + x_2) / (2W)`, `y_c = (y_1 + y_2) / (2H)`, `w = (x_2 - x_1) / W`, `h = (y_2 - y_1) / H`.
Representasi ternormalisasi $[0,1]^4$ ini bersifat *scale-invariant*, sehingga lima kamera beresolusi berbeda (`360p` hingga `576p`) dapat masuk ke jaringan detektor pada dimensi input seragam tanpa merusak posisi relatif objek.

Proporsi akhir **1.790 frame** sangat dekat dengan target perencanaan **65% / 20% / 15%**:
- **Train:** **1.191 frame (66,5%)** terdiri dari 195 Wave 0 + 277 Wave 1 + 719 Wave 2 (Bappenda 1 & 3).
- **Validasi:** **345 frame (19,3%)** terdiri dari 79 Wave 0 + 266 Wave 2 (Pemda 2).
- **Test:** **254 frame (14,2%)** seluruhnya Wave 0 manual murni (160 Bappenda 2 + 94 PDAM 2).

#### Komposisi Kelas & Temuan *Class Prior Shift*
Dari **16.894 *bounding box*** final, terdapat **10.306 `Standar` (61,0%)** dan **6.588 `TidakStandar` (39,0%)**. Namun ketika dirinci per partisi (Tabel 4.3), muncul fenomena ***Class Prior Shift***:

| Kelas | Train | Validasi | Test | Total |
| :--- | :---: | :---: | :---: | :---: |
| **`Standar` (ID 0)** | 6.056 (**64,0%**) | 3.506 (**66,5%**) | 744 (**34,6%**) | 10.306 (**61,0%**) |
| **`TidakStandar` (ID 1)** | 3.412 (**36,0%**) | 1.767 (**33,5%**) | 1.409 (**65,4%**) | 6.588 (**39,0%**) |
| **Total BBox** | **9.468** | **5.273** | **2.153** | **16.894** |

Pada *Train* (64,0%) dan *Validasi* (66,5%), kelas `Standar` mendominasi. Sebaliknya, pada *Test*, kelas **`TidakStandar` berbalik mendominasi hingga 65,4%** (1.409 dari 2.153 kotak). Penyebab utamanya adalah faktor sudut sorot kamera yang lebih rendah atau langsung berhadapan dengan arah datangnya sorot lampu di Bappenda 2 dan PDAM 2, perbedaan jarak pandang, serta kondisi lalu lintas malam di lokasi uji. Secara metodologis, pergeseran prior kelas ini menjadi temuan penting bagi tahap pelatihan detektor berikutnya (perlu *class-weighted loss*, kalibrasi *confidence threshold* pada validasi, serta evaluasi per kelas seperti AP@50 dan F1-score, bukan sekadar akurasi menyeluruh).

#### 3 Keterbatasan Metodologis
1. **Belum adanya standar konversi fotometri ke piksel RGB:** pelabelan kelas lampu masih mengandalkan persepsi visual operasional pada citra CCTV karena belum ada pemetaan terkalibrasi dari satuan intensitas cahaya fisik (lumen atau lux) ke nilai intensitas piksel RGB pada video kompresi ATCS.
2. **Belum matangnya kalibrasi jangkauan optimal *Polygon ROI*:** batas poligon yang dipakai saat ini memfokuskan badan jalan untuk membuang gangguan tepi, tetapi belum dikalibrasi secara matang untuk menentukan jarak pandang optimal di mana lampu standar dan tidak standar masih dapat dibedakan secara konsisten.
3. **Heterogenitas kualitas kamera & rekayasa perangkat lunak lanjutan:** variasi resolusi (`360p` hingga `576p`), sudut pemasangan, karakteristik sensor malam antarkamera (serta koordinat Bappenda yang berimpit dan perekaman berurutan) menuntut penyesuaian arsitektur dan rekayasa perangkat lunak lanjutan agar stabil saat diterapkan ke lebih banyak simpang.

---

## BAGIAN 3: Naskah Presentasi Lengkap (Slide 1 hingga Slide 24)

### Slide 1: Sampul & Motivasi Awal *(Target: 0:40)*

**Poin Kunci:**
- Salam pembuka kepada penguji dan kedua pembimbing (ITS dan Diskominfo Kab. Bogor).
- Benang merah utama: ***"Label the unlabeled data."***

**Naskah Baca:**
> Selamat pagi/siang Bapak dan Ibu penguji serta dosen pembimbing yang saya hormati. Saya Jeremia Hasiholan Hutapea, mahasiswa Departemen Matematika FSAD ITS dengan NRP 5002231171. Pada kesempatan ini saya memaparkan hasil Kerja Praktek saya di Dinas Komunikasi dan Informatika Kabupaten Bogor, Bidang Persandian dan Statistik, berjudul **"Penyusunan Dataset Citra Lampu Kendaraan Malam Hari Berbasis Anotasi *Human-in-the-Loop* dan Deduplikasi *dHash-SSIM* dari Rekaman CCTV Lalu Lintas"**.
>
> Proyek ini berangkat dari satu gagasan utama: ***"Label the unlabeled data."*** Kami ingin mengolah aliran rekaman CCTV lalu lintas yang semula mentah, kontinu, dan belum berlabel menjadi dataset citra teraudit untuk melatih detektor visi komputer.

**Transisi:** *"Gambaran utuh mengenai masalah, solusi, dan capaian proyek ini terangkum dalam ringkasan eksekutif pada slide kedua."*

---

### Slide 2: Ringkasan Eksekutif (Kerangka SCR) *(Target: 0:50)*

**Poin Kunci:**
- *Situation*: Diskominfo Kab. Bogor belum memiliki data terstruktur untuk menganalisis tren kendaraan berlampu tidak standar maupun mengkuantisasi pelanggaran visual jalan raya secara objektif; tersedia 67.790 frame CCTV ATCS malam hari (5 titik kamera) yang belum berlabel.
- *Complication*: pelabelan manual penuh berjalan lambat dan mahal (~68 dtk/frame); *auto-labeling* mentah rentan terhadap *label noise* (frame statis, *glare*, dan pantulan aspal); split acak berisiko menimbulkan *data leakage* antar-frame pada kamera yang sama.
- *Resolution*: *pipeline* 4 tahap (*Filtering* ROI + *dHash-SSIM*, *Pre-labeling* *Grounding DINO-tiny*, *Audit HITL*, dan *Isolasi Split* berbasis ID kamera) dengan alur `[Citra Tanpa Label] -> [Foundation Model] -> [Citra Berlabel]` menghasilkan **1.790 Frame Teraudit** (reduksi 97,4%), **16.894 Bounding Box** (39,5% koreksi/tambah HITL, 100% audit manusia), **0% Kebocoran Split** (Test 100% manual murni), serta kecepatan **~3× Lebih Cepat** (68 menjadi 23 dtk/frame).

**Naskah Baca:**
> Melalui kerangka *Situation, Complication, dan Resolution*, kondisi awalnya berawal dari ketiadaan data terstruktur di Diskominfo Kabupaten Bogor untuk menganalisis tren kendaraan berlampu tidak standar dan mengkuantisasi pelanggaran visual jalan raya secara objektif. Meski tersedia **67.790 frame** rekaman CCTV ATCS malam hari dari lima titik kamera, seluruh frame tersebut masih polos tanpa label.
>
> Ada tiga kendala yang langsung muncul. Pelabelan manual dari nol menyita waktu sekitar **68 detik per frame**, *auto-labeling* mentah mudah terjebak *label noise* akibat frame statis maupun pantulan aspal, dan pembagian data acak per frame berisiko membocorkan latar jalan yang sama ke data uji.
>
> Untuk mengatasinya, kami merancang *pipeline* empat tahap: penyaringan *Polygon ROI* dan *dHash-SSIM*, *pre-labeling* dengan *Grounding DINO-tiny*, audit *Human-in-the-Loop* (HITL), serta isolasi partisi berbasis ID kamera. Alur ini mengubah citra polos melalui *Foundation Model* menjadi dataset siap pakai berisi **1.790 frame teraudit** setelah reduksi **97,4%**, lengkap dengan **16.894 *bounding box*** yang mencakup 39,5% koreksi atau penambahan oleh anotator. Seluruh split mencatat **0% kebocoran** dengan partisi *Test* 100% manual murni, sedangkan laju anotasi meningkat sekitar **3 kali lebih cepat** dari 68 menjadi **23 detik per frame**.

**Transisi:** *"Seluruh capaian tersebut dikerjakan selama lima bulan Kerja Praktek seperti terlihat pada lini masa di slide berikutnya."*

---

### Slide 3: Timeline & Dokumentasi Kegiatan KP *(Target: 0:45)*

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

### Slide 4: Identifikasi Hambatan Teknis *(Target: 0:40)*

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

### Slide 5: Arsitektur Pipeline End-to-End *(Target: 0:45)*

**Poin Kunci:**
- 6 tahapan terintegrasi dari video HLS hingga paket YOLO teraudit.
- Benang merah ***"Label the unlabeled data."*** di jalur pipeline (Tahap 1 sampai 6).

**Naskah Baca:**
> Diagram alir ini merangkum enam tahapan terintegrasi yang menerjemahkan prinsip ***"Label the unlabeled data."*** dari hulu ke hilir.
>
> Tahap 1 melakukan akuisisi aliran HLS tanpa *re-encode*. Tahap 2 menerapkan *Polygon ROI* untuk memfokuskan gambar pada badan jalan, lalu Tahap 3 menyaring duplikat dengan filter bertingkat *dHash* dan *SSIM* sambil tetap menyediakan jalur retensi manual bagi kejadian lampu langka. Tahap 4 menjalankan anotasi tiga gelombang: **Wave 0** (kurasi manual awal 528 frame tanpa proposal model), **Wave 1** (Proposal DINO R1 dan Kurasi HITL R1), dan **Wave 2** (Proposal DINO R2 dan Kurasi HITL R2). Akhirnya, Tahap 5 memisahkan partisi *Train, Validasi, dan Test* berbasis ID kamera sebelum Tahap 6 mengaudit pasangan citra dan label `.txt` format YOLO.

**Transisi:** *"Pembahasan rinci dimulai dari Tahap 1 dan 2, yaitu proses scraping HLS, pemetaan lima kamera, dan penyaringan awal sebelum Polygon ROI."*

---

### Slide 6: Proses Scraping HLS & Pemilihan 5 Titik CCTV *(Target: 0:35)*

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

### Slide 7: Pre-Filtering: Tahap Sampling Frame Temporal *(Target: 0:25)*

**Poin Kunci:**
- *Pre-filtering* deterministik pada video mentah **25 fps** sebelum tahap *Polygon ROI*: kandidat baru dipilih hanya jika jarak temporalnya memenuhi aturan **Gap Min** (**Wave 0 $\ge 30$ frame / 1,20 dtk**, **Wave 2 Train $\ge 6$ frame / 0,24 dtk**, **Wave 2 Val $\ge 8$ frame / 0,32 dtk**).
- Contoh nyata Bappenda 1: **`f_2`** ($\Delta = 2$ frame / $0{,}08\text{ dtk}$) langsung **dilewati** sebelum *Polygon ROI*, sementara **`f_30`** ($\Delta = 30$ frame / $1{,}20\text{ dtk}$) **dipilih** untuk diteruskan ke *masking* dan *crop* ROI.

**Naskah Baca:**
> Tahap penyaringan paling awal adalah **Sampling Frame Temporal** secara deterministik pada video mentah **25 fps**. Alih-alih mengolah seluruh 67.790 frame, sistem hanya meloloskan kandidat jika jarak temporalnya memenuhi batas **Gap Min**: minimal **30 frame** (1,20 detik) pada Wave 0, **6 frame** (0,24 detik) pada Wave 2 Train, dan **8 frame** (0,32 detik) pada Wave 2 Validasi.
>
> Contoh nyata di bagian bawah menunjukkan cara kerjanya pada Bappenda 1. Kandidat **`f_2`** yang hanya berjarak 2 frame atau 0,08 detik dari `f_0` langsung dilewati sebelum proses *masking*, sedangkan **`f_30`** yang berjarak 30 frame dengan pergeseran kendaraan yang jelas diteruskan ke tahap *Polygon ROI*.

**Transisi:** *"Kandidat yang lolos sampling temporal kemudian dibersihkan area non-jalannya menggunakan Polygon ROI pada slide 8."*

---

### Slide 8: Pembatasan Area Pengamatan (Polygon ROI) *(Target: 0:30)*

**Poin Kunci:**
- Kisi visual **2×3** (`fig02_kamera_roi_split_v20.png`): lima sel pertama menampilkan poligon ROI tiap titik kamera sesuai warna partisi *Train*, *Validasi*, dan *Test*, sedangkan **Slot 6** merangkum **Kebijakan Teknis Polygon ROI**.
- Area di luar poligon badan jalan diberi masker hitam `(0,0,0)` (membuang lampu toko, reklame, dan trotoar), lalu dipotong mengikuti persegi pembatas terkecil hingga sisi terpanjang maksimal **640 piksel** tanpa distorsi rasio aspek.

**Naskah Baca:**
> Agar anotator dan detektor tidak terganggu lampu reklame maupun bangunan di pinggir jalan, kami menggambar **Polygon ROI** untuk masing-masing kamera guna menghitamkan area di luar badan jalan dengan nilai `(0,0,0)`. Potongan tersebut lalu diskalakan dengan sisi terpanjang maksimal **640 piksel** tanpa mengubah rasio aspek kendaraan.
>
> Kisi *2×3* ini memperlihatkan poligon ROI kelima kamera sesuai warna partisi *Train*, *Validasi*, dan *Test*, beserta ringkasan kebijakan teknisnya pada panel keenam. Dengan demikian, kandidat dari 67.790 frame mentah siap masuk ke penyaringan duplikat bertingkat.

**Transisi:** *"Pada slide 9, kita masuk ke mekanisme filter dHash dan SSIM untuk menyaring frame yang masih hampir identik."*

---

### Slide 9: Sampling & Deduplikasi (1/7): Mekanisme Filter dHash & SSIM *(Target: 0:30)*

**Poin Kunci:**
- Diagram alur 5 tahap lengkap: **Sampling Frame (*Gap Min* / Interval Tetap)** $\rightarrow$ **Polygon ROI** $\rightarrow$ **Filter dHash ($8\times 9$ `int16`)** $\rightarrow$ **Filter SSIM ($11\times 11$ Gaussian)** $\rightarrow$ **Retensi Manual / Pool Kurasi (`manual_override`)**.
- Ringkasan **4 Skenario Keputusan Filter** (Kasus 1: Frame 60 vs 90 ditolak dHash; Kasus 2: Frame 1800 vs 1830 ditolak SSIM; Kasus 3: Frame 270 vs 300 lolos otomatis; Kasus 4: Frame 11.636 vs 11.643 *manual override*) dalam kisi 2×2 di bagian bawah.

**Naskah Baca:**
> Untuk menyaring frame berulang secara efisien, alur penyaringan berjalan dari **Sampling Frame** dan **Polygon ROI** menuju dua lapis filter otomatis. Lapisan pertama adalah **dHash 64-bit (`8×9 int16`)** yang bekerja dalam hitungan mikrodetik untuk membuang pasangan yang nyaris identik, lalu lapisan kedua memverifikasi struktur lokal dengan **SSIM berjendela Gaussian $11\times 11$** pada ukuran seragam **$160\times 120$**.
>
> Jika suatu frame tertolak aturan otomatis padahal merekam lampu tidak standar yang langka, operator tetap dapat menyelamatkannya lewat jalur **Retensi Manual (`manual_override`)** sebelum masuk ke *Pool Kurasi*. Empat skenario keputusan di bagian bawah merangkum seluruh jalur tersebut, dan contoh citra nyatanya tersaji pada slide 10.

**Transisi:** *"Slide 10 memperlihatkan keempat pasangan frame nyata tersebut dari kamera Simpang Bappenda 1."*

---

### Slide 10: Sampling & Deduplikasi (2/7): 4 Contoh Kasus Nyata Bappenda 1 *(Target: 0:30)*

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

### Slide 11: Sampling & Deduplikasi (3/7): Visualisasi Teknikal dHash, Kasus 1 (Ditolak) *(Target: 0:20)*

**Poin Kunci:**
- Diagram visual layar penuh khusus Kasus 1 (Frame 60 vs Frame 90, $\Delta = 30$); alur 4 langkah dari kiri ke kanan: **2 Input ROI Frames** (`Frame 60` vs `Frame 90`, $\Delta = 30$, selang $1{,}2\text{ dtk}$) $\rightarrow$ **Resize $8\times 9$ & `uint8 -> int16`** (`src/data/roi.py:77`) $\rightarrow$ **Gradien Horizontal $8\times 8$ (64 bit)** $\rightarrow$ **XOR & Jarak Hamming $d_H = 3 \le 4$ (Ditolak)**.

**Naskah Baca:**
> Diagram ini membedah empat langkah kerja *Difference Hash* pada **Kasus 1**, yang membandingkan **Frame 60 dan Frame 90** ($\Delta = 30$ frame, selang **1,2 detik**) pada potongan ROI Bappenda 1. Kedua gambar diperkecil ke matriks grayscale **$8 \times 9$ piksel** dan dikonversi dari **`uint8` ke `int16`** sesuai `src/data/roi.py` baris 77 agar pengurangan piksel bebas dari *unsigned underflow*.
>
> Selanjutnya, setiap piksel dibandingkan dengan tetangga kanannya sehingga terbentuk peta gradien biner **$8 \times 8$ (64 bit)**. Saat kedua peta tersebut di-**XOR**, hanya ada **3 bit yang berbeda** ($d_H = 3 \le 4$), sehingga Frame 90 langsung ditolak dalam hitungan mikrodetik tanpa menjalankan SSIM.

**Transisi:** *"Pada slide 12, kita lihat pasangan berjarak 30 frame yang pergerakan kendaraannya cukup besar untuk lolos ke tahap SSIM."*

---

### Slide 12: Sampling & Deduplikasi (4/7): Visualisasi Teknikal dHash, Kasus 2 (Lolos ke SSIM) *(Target: 0:20)*

**Poin Kunci:**
- Diagram visual layar penuh khusus Kasus 2 (Frame 270 vs Frame 300, $\Delta = 30$).
- Alur: **Frame 270 vs Frame 300** ($\Delta = 30$, selang $1{,}2\text{ dtk}$) $\rightarrow$ **Resize $8\times 9$ (`int16`)** $\rightarrow$ **Gradien $8\times 8$** $\rightarrow$ **XOR menghasilkan $d_H = 9 > 4$ (Lolos ke SSIM)**.

**Naskah Baca:**
> Pada **Kasus 2**, sistem membandingkan **Frame 270 dan Frame 300** yang sama-sama berjarak **$\Delta = 30$ frame** (1,2 detik) melalui tahapan reduksi $8 \times 9$ `int16` dan gradien biner $8 \times 8$ yang identik. Karena arus kendaraan bergeser lebih signifikan, operasi **XOR** mencatat **9 bit yang berbeda** ($d_H = 9 > 4$). Nilai yang melampaui ambang 4 bit ini membuat kandidat Frame 300 diteruskan ke uji struktural **SSIM**.

**Transisi:** *"Namun lolos dari dHash belum menjamin perbedaan visualnya cukup berarti; cara kerja SSIM menyaring kasus perbatasan dijelaskan pada slide 13."*

---

### Slide 13: Sampling & Deduplikasi (5/7): Kernel Gaussian & SSIM Spasial *(Target: 0:35)*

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

### Slide 14: Sampling & Deduplikasi (6/7): Manual Override (Kejadian Langka) *(Target: 0:25)*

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

### Slide 15: Sampling & Deduplikasi (7/7): Distribusi per Kamera *(Target: 0:30)*

**Poin Kunci:**
- **528 frame Wave 0** (kurasi manual awal): **161 lolos otomatis** + **367 `manual_override`** (khusus lampu tidak standar langka).
- Pool ekspansi: **Wave 1 meloloskan 279 frame** (277 teranotasi HITL R1; **312 ditolak via dHash + 9 ditolak via SSIM** terjadi pada kandidat yang **sudah lolos sampling `Gap Min >= 30` frame**); **Wave 2 menyiapkan 726 Train + 266 Val** (992 proposal DINO R2 menjadi 985 kurasi HITL R2).

**Naskah Baca:**
> Grafik batang ini merinci sebaran sampling pada lima titik kamera. Untuk himpunan **528 frame Wave 0** (kurasi manual awal tanpa proposal model), **161 frame** lolos secara otomatis, sedangkan **367 frame** diselamatkan lewat **`manual_override`** karena memuat kendaraan berlampu tidak standar yang kemunculannya singkat.
>
> Pada tahap ekspansi, **Wave 1** meloloskan **279 frame** (277 frame teranotasi pada putaran HITL R1). Perlu dicatat bahwa penolakan **312 kandidat oleh *dHash*** dan **9 kandidat oleh *SSIM*** di Wave 1 terjadi pada kandidat yang sebelumnya sudah lolos sampling **`Gap Min >= 30` frame**. Selanjutnya, **Wave 2** menyiapkan **726 frame *Train*** dan **266 frame *Validasi*** untuk putaran HITL kedua dengan hasil akhir **985 frame** terkurasi.

**Transisi:** *"Setelah kumpulan frame terpilih siap, tahap berikutnya menetapkan aturan pembagian kelas anotasi seperti tampak pada slide 16."*

---

### Slide 16: Taksonomi Kelas Operasional & Kebijakan Pantulan *(Target: 0:35)*

**Poin Kunci:**
- Strip legenda horizontal di atas: **[Hijau] Kelas 0: `Standar`**, **[Merah] Kelas 1: `TidakStandar`**, **[Abu] Latar Negatif: `Pantulan Aspal`**.
- Gambar visual kriteria kelas diperbesar penuh di bawah (`fig09_kriteria_kelas_lampu_clean.png`) agar perbedaan batas kelas mudah dibaca.

**Naskah Baca:**
> Anotasi memakai skema dua kelas operasional berbasis tampilan visual CCTV seperti terlihat pada strip legenda di atas dan contoh visual di bawahnya. **Kelas 0 (`Standar`, penanda hijau)** mencakup lampu utama putih atau kuning hangat yang terarah dengan intensitas wajar. **Kelas 1 (`TidakStandar`, penanda merah)** mencakup pendaran silau berlebih, lampu redup atau mati sebelah, serta warna menyimpang seperti biru atau strobo.
>
> Aturan penting ada pada penanda abu-abu: pantulan cahaya di permukaan aspal tidak diberi label target YOLO dan diperlakukan sebagai **latar belakang negatif** agar detektor terbiasa mengabaikannya. Catatan pantulan tetap kami simpan secara internal untuk kebutuhan audit.

**Transisi:** *"Dengan taksonomi biner ini, slide 17 mengukur seberapa besar percepatan anotasi yang dicapai metode Human-in-the-Loop."*

---

### Slide 17: Akselerasi Anotasi & Perbandingan Waktu (Manual vs HITL) *(Target: 0:45)*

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

### Slide 18: Progresi Visual BBox (1/3): Bappenda 1 (Train) *(Target: 0:28)*

**Poin Kunci:**
- Kamera Train **Simpang Bappenda 1** (`frame_000078`, $704\times 576$ px): **14 bbox final** (**10 `Standar` · 4 `TidakStandar`**).
- 4 panel 2×2: *Raw ROI $\rightarrow$ Proposal Grounding DINO $\rightarrow$ Koreksi HITL $\rightarrow$ Dataset Final*.

**Naskah Baca:**
> Slide ini menunjukkan progresi empat tahap dalam tata letak *2×2* pada kamera latih **Simpang Bappenda 1**. Pada panel kedua, proposal *Grounding DINO* masih cenderung memberi terlalu banyak label `TidakStandar` akibat pendaran silau lampu. Setelah diperiksa oleh anotator pada panel ketiga, kotak dan kelasnya diluruskan hingga menghasilkan **14 *bounding box* final** (10 `Standar` dan 4 `TidakStandar`) pada panel keempat.

**Transisi:** *"Pola koreksi serupa pada arus lalu lintas yang lebih padat terlihat di Simpang Bappenda 3 pada slide 19."*

---

### Slide 19: Progresi Visual BBox (2/3): Bappenda 3 (Train) *(Target: 0:28)*

**Poin Kunci:**
- Kamera Train **Simpang Bappenda 3** (`frame_002994`, $640\times 480$ px): **22 bbox final** (**14 `Standar` · 8 `TidakStandar`**).
- Menjaga batas kotak tetap stabil pada lalu lintas malam padat dan lampu majemuk berdekatan.

**Naskah Baca:**
> Kamera latih kedua, **Simpang Bappenda 3**, merekam lalu lintas malam yang lebih padat dengan banyak sumber cahaya berdekatan. Proses koreksi *Human-in-the-Loop* merapikan batas kotak antar-kendaraan jarak menengah agar tidak saling tumpang tindih, sehingga menghasilkan **22 *bounding box* final** (14 `Standar` dan 8 `TidakStandar`).

**Transisi:** *"Berbeda dari dua kamera latih tersebut, Simpang Pemda 2 pada slide 20 ditempatkan khusus di partisi Validasi."*

---

### Slide 20: Progresi Visual BBox (3/3): Pemda 2 (Validasi) *(Target: 0:27)*

**Poin Kunci:**
- Kamera Validasi **Simpang Pemda 2** (`frame_006984`, $640\times 480$ px): **21 bbox final** (**13 `Standar` · 8 `TidakStandar`**).
- Terisolasi dari data *Train* untuk kalibrasi *threshold* dan pemilihan *checkpoint* terbaik.

**Naskah Baca:**
> Pada partisi *Validasi*, **Simpang Pemda 2** diolah terpisah dari kamera latih dan mencatat **21 *bounding box* final** (13 `Standar` dan 8 `TidakStandar`) pada contoh frame ini. Konsistensi koreksi HITL di kamera ini menjadi tolok ukur objektif ketika mengkalibrasi *threshold* detektor sebelum evaluasi pada data *Test*.

**Transisi:** *"Sementara itu, partisi Test pada slide 21 mendapat protokol isolasi yang lebih ketat agar evaluasinya bebas dari bias model."*

---

### Slide 21: Progresi Visual BBox: Isolasi Split Test *(Target: 0:27)*

**Poin Kunci:**
- Ringkasan penuh di bawah gambar: **254 frame Test (160 Bappenda 2 + 94 PDAM 2) · 2.153 bbox (744 Standar + 1.409 TidakStandar) · Wave 0 (100% kurasi manual murni tanpa proposal model)**.
- **Nol bias *Foundation Model*** saat menguji generalisasi sudut kamera baru.

**Naskah Baca:**
> Untuk split *Test*, kami memberlakukan isolasi penuh pada kamera **Bappenda 2 (160 frame)** dan **PDAM 2 (94 frame)**. Seperti tercantum pada ringkasan di bawah gambar, seluruh **254 frame Test** dengan **2.153 *bounding box*** (744 `Standar` dan 1.409 `TidakStandar`) hanya melewati **Wave 0**, yaitu **100% kurasi manual murni** tanpa bantuan proposal *Grounding DINO*, demi menjamin nol bias *Foundation Model* saat model diuji pada sudut pandang kamera baru.

**Transisi:** *"Proporsi akhir ketiga partisi dan format keluaran label YOLO dapat dilihat pada slide 22."*

---

### Slide 22: Strategi Pembagian Data & Format Label YOLO `.txt` *(Target: 0:45)*

**Poin Kunci:**
- Proporsi aktual **1.790 frame**: **66,5% Train** (1.191), **19,3% Val** (345), **14,2% Test** (254), sangat dekat dengan target 65/20/15, dengan konsistensi warna split (**Train `#285D78`**, **Validasi `#C86D1F`**, **Test `#5B3E7A`**).
- Format label `.txt` YOLO ternormalisasi: `<class_id> <x_center> <y_center> <width> <height>` pada rentang $[0,1]^4$ dengan kelas biner `0 = Standar`, `1 = TidakStandar`, disertai cuplikan nyata berkas `atcs_bogor-kab-bappenda1_20261002_185759_frame_000078.txt`.

**Naskah Baca:**
> Pemisahan berbasis ID kamera menghasilkan proporsi aktual dari **1.790 frame** yang sangat dekat dengan target 65/20/15: **66,5% Train** (1.191 frame dari 195 Wave 0, 277 Wave 1, dan 719 Wave 2 di Bappenda 1 dan 3), **19,3% Validasi** (345 frame dari 79 Wave 0 dan 266 Wave 2 di Pemda 2), serta **14,2% Test** (254 frame Wave 0 manual murni di Bappenda 2 dan PDAM 2).
>
> Di kiri bawah tercantum format standar label `.txt` YOLO dengan koordinat ternormalisasi $[0,1]^4$ (`<class_id> <x_center> <y_center> <width> <height>`) untuk kelas biner `0 = Standar` dan `1 = TidakStandar`, beserta contoh isi berkas nyata dari frame `000078` Bappenda 1 yang berpasangan satu banding satu dengan citranya.

**Transisi:** *"Dari 16.894 bounding box di ketiga partisi tersebut, kami menemukan satu gejala distribusi kelas yang perlu diperhatikan pada slide 23."*

---

### Slide 23: Komposisi Kelas & Temuan *Class Prior Shift* *(Target: 0:45)*

**Poin Kunci:**
- Total **16.894 bbox**: **10.306 `Standar` (61,0%)** dan **6.588 `TidakStandar` (39,0%)**.
- ***Class Prior Shift***: Train didominasi `Standar` (**64,0%**; Val **66,5%**), tetapi Test berbalik didominasi `TidakStandar` (**65,4%**) akibat perbedaan sudut pandang kamera uji.

**Naskah Baca:**
> Dataset final memuat **16.894 *bounding box*** yang terdiri atas **10.306 kelas `Standar` (61,0%)** dan **6.588 kelas `TidakStandar` (39,0%)**. Saat angka ini dipecah per partisi pada Tabel 4.3, muncul temuan analitis yang jelas berupa ***Class Prior Shift***.
>
> Partisi *Train* dan *Validasi* sama-sama didominasi kelas `Standar`, masing-masing **64,0%** dan **66,5%**. Sebaliknya, pada partisi *Test*, komposisi itu berbalik menjadi **65,4% `TidakStandar`** karena perbedaan sudut sorot kamera, jarak pandang, dan kondisi pencahayaan di Simpang Bappenda 2 serta PDAM 2.

**Transisi:** *"Sebagai penutup, slide 24 merangkum tiga keterbatasan metodologis yang kami catat selama penyusunan dataset."*

---

### Slide 24: Penutup: Keterbatasan Metodologis & Terima Kasih *(Target: 0:50)*

**Poin Kunci:**
- **3 Keterbatasan Teknis**:
  1. **Standar Konversi Fotometri ke Piksel RGB**: belum adanya standar konversi satuan intensitas cahaya fisik (lumen atau lux) ke nilai piksel RGB pada video CCTV.
  2. **Kalibrasi Jangkauan Optimal Polygon ROI**: batas Polygon ROI belum dikalibrasi secara matang untuk jarak pandang optimal dalam membedakan lampu standar dan tidak standar.
  3. **Heterogenitas Kualitas Kamera & Rekayasa Lanjutan**: perbedaan resolusi (`360p` hingga `576p`), sudut sorot, dan sensor antarkamera masih menuntut rekayasa perangkat lunak lanjutan.
- Pita penutup **Terima Kasih.** (**1.790 Frame Teraudit · 16.894 Bounding Box · 0% Kebocoran Split**).

**Naskah Baca:**
> Menutup pemaparan ini, kami mencatat tiga keterbatasan metodologis secara terbuka. Pertama, belum ada **standar konversi fotometri ke piksel RGB** untuk memetakan satuan intensitas cahaya fisik seperti lumen atau lux ke nilai piksel video CCTV, sehingga pelabelan masih mengandalkan batas persepsi visual operasional. Kedua, terkait **kalibrasi jangkauan optimal Polygon ROI**, batas ROI yang dipakai belum dikalibrasi secara matang untuk jarak pandang optimal dalam membedakan lampu standar dan tidak standar. Ketiga, **heterogenitas kualitas kamera**, karena perbedaan resolusi dari `360p` hingga `576p`, sudut sorot, dan sensor antarkamera masih menuntut rekayasa perangkat lunak lanjutan.
>
> Dengan **1.790 frame teraudit**, **16.894 *bounding box***, dan **0% kebocoran split**, demikian laporan hasil Kerja Praktek saya. Terima kasih atas perhatian Bapak dan Ibu penguji serta dosen pembimbing.

---

## BAGIAN 4: Simulasi Tanya Jawab (16 Pertanyaan Penguji & Pembimbing + Jawaban Siap Ucap)

### Kategori A: Akuisisi, *Sampling Frame*, & *Polygon ROI*

#### A1. Mengapa memakai `FFmpeg -c copy -an` dan merekam berurutan?
- **Pertanyaan Penguji:** Mengapa Anda memakai opsi `-c copy -an` saat *scraping* HLS dan mengapa kelima kamera direkam berurutan pukul 18.57 hingga 19.44 WIB, bukan serempak?
- **Inti yang Diuji:** Pemahaman integritas bit video asli, efisiensi penyimpanan, serta kesadaran terhadap kendala akuisisi *single-stream*.
- **Jawaban Siap Ucap:** Opsi `-c copy` menyalin aliran video HLS asli tanpa *re-encode*, sehingga kita tidak menambah artefak kompresi baru maupun mengubah pendaran lampu di video sumber. Opsi `-an` membuang kanal audio karena informasi suara tidak diperlukan untuk deteksi visual lampu. Perekaman dilakukan berurutan antarkamera pada pukul 18.57 hingga 19.44 WIB karena tiap aliran HLS diakses per sesi yang terpisah; hal ini juga kami catat secara terbuka bahwa perbedaan waktu sekitar sepuluh menit antar-kamera dapat ikut memengaruhi kondisi lalu lintas malamnya.

#### A2. Mengapa *Sampling Frame* dijalankan sebelum *Polygon ROI* dan deduplikasi?
- **Pertanyaan Penguji:** Di Slide 7 Anda menekankan *Sampling Frame Temporal* dijalankan sebelum *Polygon ROI* dan filter *dHash-SSIM*. Apa bedanya jika dibalik?
- **Inti yang Diuji:** Efisiensi komputasi dan logika desain *pipeline* pada data video berkecepatan 25 fps.
- **Jawaban Siap Ucap:** Secara hasil citra akhir keduanya sama, tetapi secara komputasi jauh berbeda. Pada video 25 fps, frame yang berjarak 2 frame (`f_2`) hanya berselang 0,08 detik dari `f_0`, sehingga hampir pasti identik. Dengan mengecek indeks *Gap Min* terlebih dahulu (`>= 30` pada Wave 0 dan 1, `>= 6` pada Train Wave 2, `>= 8` pada Val Wave 2), kita langsung membuang mayoritas frame hanya lewat perbandingan angka indeks sebelum menyentuh operasi gambar yang mahal seperti *masking* poligon, *crop*, *resize*, dan perhitungan SSIM.

#### A3. Mengapa *Polygon ROI* dimask `(0,0,0)` dan sisi terpanjang dibatasi 640 px?
- **Pertanyaan Penguji:** Mengapa ROI berbentuk poligon lalu area luarnya dihitamkan `(0,0,0)` dan sisi terpanjangnya dibatasi maksimal 640 piksel tanpa *stretch* menjadi 640x640?
- **Inti yang Diuji:** Penanganan derau latar jalan serta penjagaan geometri objek lampu dari distorsi aspek rasio.
- **Jawaban Siap Ucap:** Kamera lalu lintas menangkap area di luar badan jalan seperti reklame, lampu toko, dan trotoar. Poligon mampu mengikuti perspektif badan jalan yang menyempit atau melengkung lebih akurat daripada persegi panjang biasa, lalu area luarnya dihitamkan `(0,0,0)` agar tidak memicu *false positive*. Setelah itu kita potong ke persegi pembatas terkecil dan diskalakan ke sisi terpanjang maksimal 640 piksel tanpa mengubah rasio aspek, supaya bentuk pendaran lampu tidak menjadi gepeng atau lonjong. Penyesuaian ke ukuran input tetap jaringan saraf cukup dilakukan oleh *letterbox* saat pelatihan model nanti.

#### A4. Mengapa durasi Pemda 2 dan resolusi PDAM 2 berbeda dengan kamera lain?
- **Pertanyaan Penguji:** Simpang Pemda 2 hanya 313,6 detik (7.840 frame) dan Simpang PDAM 2 hanya 640x360. Apakah perbedaan ini merusak validitas dataset?
- **Inti yang Diuji:** Kejujuran data lapangan dan sifat *scale-invariance* pada format label YOLO.
- **Jawaban Siap Ucap:** Durasi Pemda 2 terhenti pada 313,6 detik karena aliran HLS sumbernya memang terputus lebih awal, sementara PDAM 2 memiliki resolusi bawaan 640x360 dengan sudut sorot lebih rendah. Kondisi itu tidak merusak validitas dataset karena seluruh koordinat anotasi disimpan dalam format YOLO ternormalisasi $[0,1]^4$ terhadap ukuran *crop* masing-masing, sehingga tetap *scale-invariant*. Justru keberadaan kamera 360p di partisi *Test* menguji ketahanan model pada resolusi heterogen yang realistis di lapangan.

---

### Kategori B: Deduplikasi *dHash-SSIM* & *Manual Override*

#### B1. Mengapa konversi `uint8 -> int16` di *dHash* dan tidak langsung memakai SSIM?
- **Pertanyaan Penguji:** Mengapa pada *dHash* (`src/data/roi.py:77`) matriks `8x9` dikonversi ke `int16`, dan mengapa tidak langsung memakai SSIM saja untuk menyaring duplikat?
- **Inti yang Diuji:** Ketelitian aritmetika tipe data citra dan konsep *cascaded filtering* (filter cepat sebelum filter akurat).
- **Jawaban Siap Ucap:** Jika tetap bertipe `uint8`, pengurangan piksel kanan yang lebih gelap dari piksel kiri (misalnya `10 - 20`) akan mengalami *unsigned underflow* menjadi `246`, yang dapat mengacaukan arah gradien. Konversi ke `int16` memastikan selisih negatif tetap valid. Lalu mengapa tidak langsung SSIM? Karena SSIM menghitung rerata, variansi, dan kovariansi berjendela `11x11` pada gambar `160x120`, yang jauh lebih berat. *dHash* bekerja dalam hitungan mikrodetik via operasi **XOR** 64-bit; pada Wave 1 saja, *dHash* langsung menyaring **312 kandidat** (`d_H <= 4`, seperti Frame 60 vs 90 dengan `d_H = 3`) sehingga SSIM hanya perlu mengaudit kasus perbatasan seperti Frame 1800 vs 1830.

#### B2. Mengapa kernel Gaussian `11x11` ($\sigma = 1{,}5$) dan konstanta $C_1, C_2$ di SSIM?
- **Pertanyaan Penguji:** Pada Slide 13, mengapa SSIM dijalankan pada resolusi `160x120` dengan kernel Gaussian `11x11`, bukan *box filter* biasa, dan apa fungsi konstanta $C_1 = 6{,}50$ serta $C_2 = 58{,}52$?
- **Inti yang Diuji:** Pemahaman matematis di balik rumus SSIM (Wang et al., 2004) pada citra malam hari yang gelap.
- **Jawaban Siap Ucap:** Penyeragaman ke `160x120` membuat ukuran perbandingan seragam antarkamera dan cukup cepat untuk memindai struktur lokal. Kernel Gaussian `11x11` ($\sigma = 1{,}5$) memusatkan 7,1% bobot di pusat, 47,9% di area `3x3`, dan 82,9% di area `5x5` agar selaras dengan fokus visual manusia sekaligus mencegah artefak kotak (*blocking*) di tepi lampu yang muncul jika memakai *box filter* datar (`0,091`). Sementara itu, $C_1 = 6{,}50$ dan $C_2 = 58{,}52$ adalah konstanta stabilisator agar penyebut $\mu_X^2 + \mu_Y^2 + C_1$ dan $\sigma_X^2 + \sigma_Y^2 + C_2$ tidak mendekati nol di area aspal malam yang sangat gelap.

#### B3. Mengapa ambang `d_H` dan `SSIM` berubah di Wave 2?
- **Pertanyaan Penguji:** Pada Wave 1 ambangnya $d_H \le 4$ dan $\text{SSIM} \ge 0{,}92$, tetapi di Wave 2 berubah menjadi $d_H \le 2$ dan $\text{SSIM} \ge 0{,}965$ (Train) atau $0{,}95$ (Val). Mengapa standarnya tidak dibuat seragam?
- **Inti yang Diuji:** Pemahaman strategi *sampling* bertingkat ketika menggali variasi tambahan dari sumber video berdurasi terbatas.
- **Jawaban Siap Ucap:** Ambang pada Wave 1 dibuat lebih ketat untuk mengambil sampel paling berbeda dan tersebar di awal (`Gap Min >= 30` frame). Ketika kita masuk ke Wave 2 untuk menambah jumlah frame latih dan validasi dari video berdurasi 10 menit yang sama, kandidat baru memang lebih rapat (`Gap Min >= 6` pada Train dan `>= 8` pada Val). Jika ambang $\text{SSIM} \ge 0{,}92$ tetap dipaksakan, hampir semua kandidat baru akan terbuang sehingga jumlah data tidak bertambah. Dengan menaikkan batas penolakan SSIM ke `0,965` (Train) dan `0,95` (Val) serta `d_H <= 2`, sistem hanya membuang duplikat yang nyaris identik sambil tetap meloloskan variasi posisi kendaraan baru.

#### B4. Apakah *Manual Override* (`11.636 vs 11.643`) tidak merusak aturan deduplikasi?
- **Pertanyaan Penguji:** Pada Slide 14, Frame 11.643 hanya berjarak 7 frame dari Frame 11.636 dan punya `d_H = 4`. Jika tetap diloloskan lewat `manual_override`, bukankah itu memasukkan duplikat ke data *Train*?
- **Inti yang Diuji:** Keseimbangan antara pencegahan duplikat dan penanganan ketimpangan kelas langka (*rare-event retention*).
- **Jawaban Siap Ucap:** Tidak sampai merusak keragaman karena pada pasangan itu nilai `SSIM`-nya sudah turun ke **0,8775** (di bawah batas `0,92`), yang menandakan posisi kendaraan berlampu tidak standar tersebut memang bergeser di area lokal jalan meskipun perubahan globalnya kecil (`d_H = 4`). Selain itu, *manual override* hanya dilakukan di himpunan kurasi manual awal (367 frame pada Wave 0) untuk menyelamatkan kelas minoritas `TidakStandar` yang kemunculannya sangat singkat agar model latih punya contoh yang cukup.

---

### Kategori C: Anotasi *Wave 0/1/2 HITL*, *Grounding DINO*, & Kebijakan Kelas

#### C1. Mengapa memakai *Grounding DINO-tiny* dengan *disjoint prompt*?
- **Pertanyaan Penguji:** Mengapa memilih *Grounding DINO-tiny* sebagai pembangkit proposal anotasi dan mengapa harus memakai *disjoint prompt*, bukan langsung memakai detektor YOLO yang sudah ada?
- **Inti yang Diuji:** Konsep *open-vocabulary object detection* dan pencegahan tumpang tindih skor token antar-kelas.
- **Jawaban Siap Ucap:** Detektor YOLO standar hanya mengenal kategori bawaan COCO seperti *car* atau *motorcycle*, bukan kelas spesifik `Standar` dan `TidakStandar` lampu kendaraan malam hari. *Grounding DINO-tiny* adalah model *open-vocabulary* yang dapat menyelaraskan fitur visual dengan deskripsi teks (*prompt*), lalu kita *fine-tune* pada 528 frame Wave 0 (*Train* dan *Validasi*). Kita memakai *disjoint prompt* atau deskripsi tanpa kata yang sama antar-kelas agar skor kesamaan per rentang token (*span-level logit*) tidak saling bertabrakan antara lampu standar dan tidak standar, sebelum akhirnya disaring lagi memakai *confidence threshold* dan *NMS*.

#### C2. Bagaimana memastikan anotator HITL tidak sekadar menyetujui proposal model secara pasif?
- **Pertanyaan Penguji:** Kecepatan naik ~3 kali lipat menjadi 23 detik per frame pada 1.262 frame. Apa buktinya bahwa anotator benar-benar mengaudit kualitas kotak, bukan sekadar menekan "terima semua"?
- **Inti yang Diuji:** Audit *provenance* pada level *bounding box* dan keterlacakan kualitas data.
- **Jawaban Siap Ucap:** Buktinya tercatat langsung di berkas `hitl_store.json` dan `hitl_store_v2.json` untuk **13.110 kotak** yang ditinjau. Memang **60,5%** (`7.929` kotak) diterima sebagai `pseudo`, tetapi sisanya **39,5%** mengalami tindakan aktif manusia: **30,1%** (`3.946` kotak) digeser koordinatnya atau diubah kelasnya (`edited`), **5,6%** (`731` kotak) dihapus karena deteksi palsu (`deleted`), dan **3,8%** (`504` kotak) digambar baru karena terlewat model (`manual`). Jumlah frame final Wave 1 juga menyusut dari 278 proposal menjadi 277 frame dan Wave 2 dari 992 menjadi 985 frame karena frame tanpa objek valid disisihkan.

#### C3. Apa kaitan angka 60,5% `pseudo` dengan metrik *Teacher v3* (`val_mAP50 = 0,5839`)?
- **Pertanyaan Penguji:** Di Slide 17 Anda menghubungkan tingkat penerimaan 60,5% dengan metrik Teacher v3 (`train_loss = 8,698`, `val_mAP50 = 0,5839`, `val_F1 = 0,6216`). Bagaimana membaca hubungan kedua angka itu?
- **Inti yang Diuji:** Konsistensi antara pengalaman kurasi empiris di lapangan dan metrik evaluasi kuantitatif model pembantu.
- **Jawaban Siap Ucap:** Angka 60,5% adalah ukuran empiris dari seberapa sering proposal *Grounding DINO* langsung disetujui anotator tanpa perubahan selama Wave 1 dan 2. Ketika performa *Teacher v3* (`Grounding DINO-tiny`) dievaluasi pada epoch ke-20, skor `val_mAP50 = 0,5839` dan `val_F1 = 0,6216` memang berada tepat di rentang 58% sampai 62%. Keselarasan ini menunjukkan dua hal: secara teknis model pembantu sudah cukup stabil memangkas sekitar 60% pekerjaan menggambar kotak, namun skor di kisaran 0,60 juga membuktikan bahwa pelabelan otomatis murni masih berisiko tinggi dan audit *Human-in-the-Loop* tetap wajib dilakukan.

#### C4. Mengapa pantulan cahaya di aspal dijadikan latar negatif?
- **Pertanyaan Penguji:** Di kondisi hujan atau aspal basah, pantulan cahaya di jalan bisa sangat terang. Mengapa tidak diberi kelas ketiga `PantulanCahaya` saja di format YOLO?
- **Inti yang Diuji:** Strategi desain taksonomi deteksi objek dan manajemen *false positive* pada latar belakang.
- **Jawaban Siap Ucap:** Tujuan utama dataset ini adalah mendeteksi objek lampu kendaraan (`Standar` dan `TidakStandar`), bukan mendeteksi tekstur aspal. Jika pantulan jalan diberi label kelas target sendiri, model berisiko bingung membedakan batas pantulan yang menyatu dengan sorot lampu di depannya dan menghasilkan kotak ganda. Dengan membiarkan pantulan aspal tanpa label YOLO (*background* negatif), proses *loss* pelatihan memaksa detektor belajar bahwa pola cahaya di permukaan aspal harus diabaikan. Meski demikian, catatan mengenai pantulan tetap kami simpan di dokumentasi internal untuk keperluan audit kesalahan model.

---

### Kategori D: Evaluasi Split, *Class Prior Shift*, Keterbatasan, & Implementasi di Diskominfo

#### D1. Mengapa rasio split menjadi 66,5 / 19,3 / 14,2% dan Test harus 100% manual murni?
- **Pertanyaan Penguji:** Mengapa rasio akhirnya 66,5% / 19,3% / 14,2% dan bukan tepat 65 / 20 / 15%? Lalu mengapa partisi *Test* dilarang keras melewati proses HITL?
- **Inti yang Diuji:** Pemahaman *camera-disjoint splitting* dan independensi set pengujian dari *bias* model pembantu.
- **Jawaban Siap Ucap:** Karena unit pembagiannya adalah aliran kamera utuh, bukan frame acak. Dua kamera untuk *Train* (Bappenda 1 dan 3), satu untuk *Validasi* (Pemda 2), dan dua untuk *Test* (Bappenda 2 dan PDAM 2) masing-masing memiliki jumlah frame akhir yang berbeda setelah penyaringan, sehingga komposisi nyatanya mendarat di **66,5% / 19,3% / 14,2%**, sangat dekat dengan target 65/20/15. Untuk *Test*, seluruh **254 frame** (160 Bappenda 2 dan 94 PDAM 2) dikunci **100% manual murni** dari Wave 0 tanpa proposal *Grounding DINO*, agar evaluasi akhir benar-benar mengukur kemampuan detektor pada anotasi manusia yang independen dan bebas dari bias preferensi kotak milik *Foundation Model*.

#### D2. Bagaimana menyikapi koordinat Bappenda 1, 2, dan 3 yang berimpit?
- **Pertanyaan Penguji:** Di Bab IV laporan tertulis bahwa metadata koordinat Bappenda 1, 2, dan 3 sama atau berimpit. Apakah itu berarti *Test* sebenarnya masih bocor dari *Train*?
- **Inti yang Diuji:** Perbedaan antara kebocoran aliran video (*frame/camera-stream leakage*) dan klaim generalisasi geografis.
- **Jawaban Siap Ucap:** Tidak terjadi kebocoran aliran frame karena kamera Bappenda 1, 2, dan 3 memiliki sudut sorot dan aliran video masing-masing yang terpisah, sehingga $\mathcal{C}_{\mathrm{train}} \cap \mathcal{C}_{\mathrm{test}} = \emptyset$. Namun, kami menyampaikan secara jujur sebagai catatan metodologis bahwa karena titik koordinat simpangnya berimpit, pemisahan ini menjamin **nol kebocoran antar-aliran kamera**, tetapi belum dapat diklaim sebagai bukti generalisasi ke lokasi geografis baru yang berjauhan secara spasial.

#### D3. Mengapa terjadi *Class Prior Shift* ekstrem pada Test dan bagaimana mengatasinya?
- **Pertanyaan Penguji:** Di *Train* kelas `Standar` 64,0% dan di *Validasi* 66,5%, tetapi di *Test* kelas `TidakStandar` berbalik menjadi 65,4%. Apakah dataset ini cacat atau tidak seimbang?
- **Inti yang Diuji:** Pemahaman fenomena *domain/prior shift* pada data CCTV nyata dan implikasinya pada pelatihan model *deep learning*.
- **Jawaban Siap Ucap:** Itu bukan cacat pelabelan, melainkan temuan empiris nyata yang kami sebut ***Class Prior Shift***. Kamera uji (terutama PDAM 2 dan Bappenda 2) memiliki sudut sorot lebih rendah atau lebih berhadapan langsung dengan arah lampu kendaraan yang datang, sehingga lampu standar sekalipun lebih sering tampak menyilaukan atau masuk kriteria `TidakStandar` hingga mencapai **65,4%** (1.409 dari 2.153 kotak). Pada tahap pelatihan detektor lanjutan nanti, temuan ini justru memberi panduan jelas: jangan hanya mengandalkan akurasi total, melainkan gunakan *class-weighted loss*, kalibrasi *confidence threshold* pada set *Validasi*, serta evaluasi metrik per kelas seperti AP@50 dan F1-score.

#### D4. Seberapa siap dataset ini diimplementasikan di Diskominfo Kab. Bogor mengingat adanya 3 keterbatasan?
- **Pertanyaan Penguji (atau Pembimbing Diskominfo):** Bapak/Ibu di Diskominfo ingin menggunakan sistem ini untuk pemantauan rutin. Dengan adanya tiga keterbatasan di Slide 24, terutama belum adanya konversi lumen/lux ke piksel RGB, apakah dataset ini sudah bermanfaat?
- **Inti yang Diuji:** Nilai guna praktis bagi instansi, batasan klaim ilmiah, dan peta jalan pengembangan selanjutnya.
- **Jawaban Siap Ucap:** Dataset ini sudah langsung bermanfaat sebagai **baseline deteksi visual awal dan *pipeline* kerja** untuk memantau tren indikasi kendaraan berlampu tidak standar di CCTV ATCS, sesuai tujuan awal *"Label the unlabeled data"*. Namun, kami menegaskan bahwa label `TidakStandar` di sini adalah kategori skrining visual citra CCTV, bukan alat ukur fotometri bersertifikat untuk penindakan hukum atau tilang langsung. Untuk penerapan operasional yang lebih luas di Diskominfo Kabupaten Bogor, langkah lanjutan berikutnya adalah menstandardisasi kalibrasi jangkauan ROI per simpang, menguji model detektor YOLO pada kondisi cuaca dan kamera yang lebih beragam, serta mengintegrasikan hasil deteksi ke *dashboard* statistik sektoral Bidang Persandian dan Statistik.
