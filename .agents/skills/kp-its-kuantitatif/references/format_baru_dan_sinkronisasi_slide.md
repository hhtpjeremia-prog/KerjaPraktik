# Konvensi `FormatBaru` LaTeX ITS dan Sinkronisasi Materi Slide-Deck-v21

Dokumen ini menjadi rujukan tunggal untuk menyelaraskan struktur, aturan tata letak LaTeX, pemetaan bab laporan Kerja Praktek (KP), serta seluruh angka dan detail teknis dataset yang telah diverifikasi pada `Penjelasan_Materi_Lengkap.md` (Slide-Deck-v21).

---

## 1. Konvensi Resmi LaTeX `FormatBaru` (`Laporan_KP_Jeremia/FormatLaporan/FormatBaru/`)

Seluruh konvensi di bawah diverifikasi langsung dari berkas `files/KP-ITS.cls`, `Kerja_Praktek.tex`, `files/KP-data.tex`, `files/itsbib.sty`, dan `files/daftarPustaka.bib`.

### 1.1 Kelas Dokumen, Kertas, Margin, dan Tipografi
- **Kelas dokumen**: `\documentclass{files/KP-ITS}`, yang memuat kelas `book` dengan opsi `[a5paper,11pt,twoside,openright,final]`.
- **Spesifikasi cetak fisik** (tercatat pada templat `Kerja_Praktek.tex` Bab 1): kertas HVS 80 gram ukuran **A5 (`148 mm × 210 mm`)** dengan ketebalan sampul lunak (*soft cover*) maksimal `1 mm`.
- **Margin halaman isi**: `\RequirePackage[hmargin={2.5cm,2cm},vmargin={2.5cm,2.5cm}]{geometry}` (margin dalam/kiri `2,5 cm`, luar/kanan `2 cm`, atas `2,5 cm`, bawah `2,5 cm`).
- **Margin sampul & lembar judul** (`\Cover`, `\LembarJudul`, `\TitlePage`): `\newgeometry{left=2.5cm, right=2cm, top=0.75cm, bottom=2cm}`.
- **Tipografi & spasi**: paket font `lmodern` ukuran `11pt`, spasi tunggal (`\setstretch{1}` pada `\BagianAwal` dan `\BagianInti`; `\renewcommand{\baselinestretch}{1}`).
- **Indentasi paragraf**: `\setlength{\parindent}{1cm}` dengan paket `indentfirst` aktif, sehingga paragraf pertama di bawah judul bab maupun subbab tetap menjorok `1 cm`.
- **Pemenggalan kata & perataan**: `\lefthyphenmin=10`, `\righthyphenmin=10`, `\sloppy`.
- **Halaman ganjil/genap**: opsi `twoside,openright` memaksa bab baru dimulai pada halaman ganjil melalui `\cleardoublepage` (halaman genap kosong memakai `\thispagestyle{empty}`).

### 1.2 Pengaturan Header/Footer (`fancyhdr`)
- Di dalam `KP-ITS.cls`, perintah `\BagianAwal` dan `\BagianInti` mengaktifkan `\pagestyle{fancy}`, mengosongkan header/footer (`\fancyhf{}`), lalu meletakkan nomor halaman di sisi luar bawah:
  - Halaman ganjil: `\fancyfoot[R]{\ifthenelse{\isodd{\value{page}}}{\thepage}{}}`
  - Halaman genap: `\fancyfoot[L]{\ifthenelse{\isodd{\value{page}}}{}{\thepage}}`
- Pada `Kerja_Praktek.tex` juga dicontohkan `\usepackage{fancyhdr}`, `\renewcommand{\headrulewidth}{0pt}`, `\fancyhf{}`, dan `\cfoot{\thepage}`. Catatan teknis: deklarasi `\cfoot{\thepage}` di *preamble* akan tertimpa oleh `\BagianAwal` dan `\BagianInti` di `KP-ITS.cls`; gunakan standar bawaan `KP-ITS.cls` kecuali ada instruksi khusus penempatan tengah bawah setelah `\BagianInti`.

### 1.3 Format Caption, Penomoran, dan Rujukan Internal
- **Paket caption**: `\usepackage[labelsep=quad]{caption}` dan `\usepackage{subcaption}`.
- **Pelabelan otomatis bahasa Indonesia** (`KP-ITS.cls`): `\figurename` = `Gambar`, `\tablename` = `Tabel`, `\chaptername` = `BAB`, `\appendixname` = `Lampiran`.
- **Posisi `\caption`**:
  - **Tabel**: `\caption{...}` dan `\label{tab:...}` wajib diletakkan **di atas** lingkungan `tabular` / `tabularx`.
  - **Gambar**: `\caption{...}` dan `\label{fig:...}` wajib diletakkan **di bawah** `\includegraphics`.
- **Penomoran per bab**:
  - Persamaan: `(\arabic{chapter}.\arabic{equation})`, dirujuk dengan `Persamaan~\eqref{eq:...}`.
  - Gambar: `Gambar \arabic{chapter}.\arabic{figure}`, dirujuk dengan `Gambar~\ref{fig:...}`.
  - Tabel: `Tabel \arabic{chapter}.\arabic{table}`, dirujuk dengan `Tabel~\ref{tab:...}`.
  - Teorema/Definisi: `\arabic{chapter}.\arabic{thm}` / `\arabic{chapter}.\arabic{defn}`.
- **Kapitalisasi judul** (konvensi `Kerja_Praktek.tex`):
  - Judul `\section`, judul tabel, dan judul gambar memakai **huruf kapital pada setiap awal kata kecuali kata sambung**.
  - Judul `\subsection` memakai **huruf kapital pada kata pertama saja**.
- **Aturan pemanggilan di teks**: selalu diawali label jenisnya, misalnya `Subbab~3.2`, `Persamaan~\eqref{eq:ssim}`, `Tabel~\ref{tab:split}`, atau `Gambar~\ref{fig:roi}`.

### 1.4 Gaya Sitasi (`itsbib`) dan `files/daftarPustaka.bib`
- Macro `\DaftarPustaka` di `KP-ITS.cls` menetapkan:
  - `\bibliographystyle{files/itsbib}`
  - `\bibliography{files/daftarPustaka}`
- Menggunakan `har2nat` bersama `files/itsbib.sty` (turunan gaya Harvard *author-year* dengan kata penghubung `dan`).
- **Perintah sitasi**:
  - `\cite{kunci}` untuk sitasi di dalam kurung pada akhir/tengah kalimat, misalnya `... deteksi kecelakaan \cite{chen2025so}.`
  - `\citet{kunci}` untuk sitasi naratif ketika nama penulis menjadi subjek kalimat, misalnya `\citet{wijaya2026hybrid} mengusulkan ...`
- **Format entri BibTeX** (`files/daftarPustaka.bib`): gunakan tipe standar (`@article`, `@book`, `@inproceedings`, `@misc`). Untuk rujukan web (`@misc`), sertakan `howpublished = {\url{...}}` dan `note = {(Diakses: Tanggal Bulan Tahun)}`.

### 1.5 Aturan Sampul, Bagian Awal, dan Larangan Logo Perusahaan
- **Sampul & Lembar Judul hanya memakai logo ITS**:
  - `\Cover` menggunakan latar biru ITS (`blueITS`, `RGB 0,103,172`) dengan teks putih dan gambar **`figs/logoITSBiru.png`**.
  - `\LembarJudul` dan `\TitlePage` menggunakan **`figs/logoITS`** dengan pita biru horizontal.
  - **DILARANG keras** menambahkan `figs/logoPerusahaan.png` pada `\Cover`, `\LembarJudul`, atau `\TitlePage` (meskipun berkas gambar tersebut tersedia di folder bawaan templat).
- **Urutan `\BagianAwal`** di `Kerja_Praktek.tex`:
  1. `\input{files/KP-data}` (memuat `\Judul`, `\JudulEng`, `\Nama`, `\NRP`, `\TempatKP`, `\KotaAlamatKP`, `\Tahun`, `\TanggalDisetujui`, `\ApprovalDate`, `\Pembimbing`, `\NIPPembimbing`, `\PembimbingLapangan`, `\JabatanPembimbingLapangan`, `\Kadep`, `\NIPKadep`, `\KodeMataKuliah`).
  2. `\BagianAwal` $\to$ `\Cover` $\to$ `\LembarJudul` $\to$ `\TitlePage`.
  3. `\LembarPengesahanI` $\to$ `\ApprovalSheetI` $\to$ `\LembarPengesahanII` $\to$ `\ApprovalSheetII` (atau versi pindaian `\...File`).
  4. `\LembarOrisinalitas` $\to$ `\OriginalitySheet`.
  5. **Tanpa Abstrak**: templat secara eksplisit mencatat `--- Kerja Praktek Tidak Perlu Abstrak`.
  6. `\KataPengantar` $\to$ `\DaftarIsi\raggedbottom` $\to$ `\DaftarGambar` $\to$ `\DaftarTabel` $\to$ `\DaftarSimbol`.
- **Akhir dokumen**: `\DaftarPustaka`, `\DaftarLampiran` (kode program, logbook, dan data pendukung), serta `\Biodata{figs/fotoMahasiswa}` (pasfoto warna `4 × 6 cm` di sudut kiri atas).

---

## 2. Pemetaan Bab yang Direkomendasikan (`BAB 1`–`BAB 5`)

Laporan menggabungkan **Pilar A (Rekayasa Dataset Teraudit)** dan **Pilar B (Pemodelan Detektor & Analisis Kuantitatif/Statistika di 5 Titik CCTV)** untuk Diskominfo Kabupaten Bogor.

### 2.1 Pembingkaian Etis Urgensi Berita Lokal di `BAB 1`
Berita mengenai maraknya balap liar malam hari serta modifikasi lampu depan tidak standar (silau berlebih, strobo, berwarna menyimpang, atau mati sebelah) di Kabupaten Bogor **hanya boleh diposisikan sebagai**:
1. **Motivasi kebijakan (*policy motivation*)**: menjelaskan mengapa Bidang Persandian dan Statistik Diskominfo membutuhkan indikator visual yang dapat dihitung dari aliran CCTV *Area Traffic Control System* (ATCS).
2. **Kebutuhan skrining peringatan dini (*early-warning screening*)**: membantu pemantauan indikasi awal pada ruang jalan malam secara objektif tanpa bergantung pada pengamatan manual terus-menerus.

**Batasan klaim yang wajib dijaga di `BAB 1` hingga `BAB 5`**:
- **Tidak mengklaim kausalitas**: tidak menyatakan bahwa lampu tidak standar *menyebabkan* balap liar atau kecelakaan lalu lintas.
- **Tidak mengklaim pertumbuhan atau tren populasi**: rekaman berasal dari 1 malam (`2 Oktober 2026`, `18.57–19.44 WIB`, ~10 menit per titik), bukan deret waktu harian/bulanan.
- **Tidak mengklaim alat ukur fotometri**: label masih berupa skrining persepsi visual operasional, bukan instrumen lumen/lux bersertifikat untuk penindakan tilang langsung.

### 2.2 Peta Struktur `BAB 1`–`BAB 5`
1. **`BAB 1 PENDAHULUAN`**:
   - *1.1 Latar Belakang*: tugas statistik sektoral di Bidang Persandian dan Statistik Diskominfo Kab. Bogor; keterbatasan video CCTV ATCS mentah (deretan piksel tak terstruktur); motivasi kebijakan isu lampu kendaraan malam tidak standar sebagai skrining peringatan dini; prinsip *"Label the unlabeled data"* dan rancangan dual-pilar.
   - *1.2 Rumusan Masalah*: perumusan masalah Pilar A (konstruksi dataset bebas kebocoran data dan redundansi) dan Pilar B (kuantifikasi serta uji beda statistik antar-5 titik CCTV dan validasi distilasi terhadap *Test*).
   - *1.3 Tujuan Kerja Praktek*: Tujuan Umum (mengenali sistem kerja di Diskominfo Kab. Bogor) dan Tujuan Khusus (menyelesaikan Pilar A dan Pilar B dengan landasan matematika dan statistika).
   - *1.4 Batasan Masalah* & *1.5 Manfaat* (bagi Instansi, Departemen Matematika ITS, dan Mahasiswa).
2. **`BAB 2 GAMBARAN UMUM`**:
   - Profil dan sejarah singkat Diskominfo Kabupaten Bogor, struktur organisasi (menyoroti Bidang Persandian dan Statistik), serta kegiatan instansi (*on-site* 13 Juli–31 Agustus 2026: dukungan Buku Statistik Sektoral, koordinasi, pengolahan data survei).
3. **`BAB 3 PELAKSANAAN KERJA PRAKTEK DAN METODOLOGI`**:
   - *3.1 Pelaksanaan Kerja Praktek*: jadwal, waktu, tempat, dan ringkasan *logbook*.
   - *3.2 Metodologi Penyusunan Dataset Teraudit (Pilar A)*: protokol akuisisi HLS (`FFmpeg -c copy -an`), spesifikasi 5 kamera, *camera-disjoint split*, `Gap Min` sebelum *Polygon ROI*, normalisasi ROI `640 px`, deduplikasi berjenjang `dHash 8×9 int16` dan `SSIM 160×120` (kernel Gaussian `11×11` $\sigma=1{,}5$ & aturan $3\sigma$), `manual_override`, taksonomi 2 kelas + kebijakan latar negatif `PantulanCahaya`, anotasi 3-Wave HITL dengan `Grounding DINO-tiny`, dan format YOLO `.txt`.
   - *3.3 Metodologi Pemodelan Detektor dan Analisis Statistika (Pilar B)*: arsitektur pelatihan/evaluasi (*Teacher v3*, *Student Baseline*, *Student Distilled* YOLO11n pada `1.191 / 345 / 254`), pelacakan multi-objek `BYTETracker` dengan `track_id` unik dan *virtual gate* terkalibrasi, definisi operasional variabel (*Exposure Density* $E_i$, kecepatan relatif *virtual gate*), serta perumusan hipotesis Uji *Chi-Square* independensi antar-5 titik dan Uji *Mann-Whitney U* (`TidakStandar` vs `Standar`).
4. **`BAB 4 HASIL DAN PEMBAHASAN`**:
   - *4.1 Hasil Penyusunan dan Audit Dataset (Pilar A)*: neraca penyaringan `67.790` $\to$ `1.790` frame, contoh nyata `Δ=30` dan `manual_override`, audit *provenance* `13.110` kotak beserta korelasinya dengan log *Teacher v3*, distribusi `16.894` *bounding box*, dan temuan *Class Prior Shift* pada *Test*.
   - *4.2 Hasil Evaluasi Detektor dan Uji Statistika 5 Titik CCTV (Pilar B)*: metrik perbandingan *Teacher v3* vs *Student Baseline* vs *Student Distilled* pada *Test*, hasil *counting* lintas-garis `BYTETracker` di 5 titik CCTV, hasil Uji *Chi-Square* proporsi antar-5 titik, analisis *Exposure Density* & Uji *Mann-Whitney U*, kecepatan relatif *virtual gate*, serta validasi terhadap himpunan *Test* manual murni.
   - *4.3 Keterbatasan Metodologis dan Implikasi Kebijakan*: uraian jujur 3 keterbatasan metodologis dan rekomendasi pemanfaatan hasil sebagai skrining peringatan dini bagi Diskominfo Kab. Bogor.
5. **`BAB 5 PENUTUP`**:
   - *5.1 Kesimpulan*: ringkasan capaian terukur Pilar A dan Pilar B yang menjawab Tujuan Khusus tanpa klaim kausalitas maupun klaim pertumbuhan.
   - *5.2 Saran*: tindak lanjut operasional untuk Diskominfo Kab. Bogor dan perbaikan teknis untuk mengatasi 3 keterbatasan metodologis.

---

## 3. Daftar Detail Dataset Terverifikasi dari Slide-Deck-v21 (`Penjelasan_Materi_Lengkap.md`) untuk Disinkronkan

Setiap penulisan ulang atau revisi naskah LaTeX wajib memastikan seluruh fakta berikut tercantum konsisten:

### 3.1 Akuisisi HLS dan Spesifikasi 5 Kamera ATCS
- **Waktu perekaman**: `2 Oktober 2026`, pukul `18.57–19.44 WIB` (petang menuju malam, arus pulang kerja), laju `25 fps`.
- **Perintah akuisisi**: `ffmpeg -i <url_stream_hls> -c copy -an <output.mp4>` (`-c copy` menjaga *bitstream* H.264/AVC asli beserta *glare* dan derau sensor malam tanpa *re-encode*; `-an` membuang kanal audio).
- **Total rekaman mentah**: `67.790` frame (`2.713,6` detik) dari 5 titik kamera:
  1. **Simpang Bappenda 1 (*Train*)**: `704×576`, `600,0` dtk, mulai `18.57.59`, `15.000` frame mentah.
  2. **Simpang Bappenda 3 (*Train*)**: `640×480`, `600,0` dtk, mulai `19.18.42`, `15.000` frame mentah (gabungan *Train* final = `1.191` frame).
  3. **Simpang Pemda 2 (*Validasi*)**: `640×480`, `313,6` dtk (`~5,2` menit karena aliran HLS server sumber terputus lebih awal), mulai `19.39.06`, `7.840` frame mentah, `345` frame final.
  4. **Simpang Bappenda 2 (*Test*)**: `640×480`, `600,0` dtk, mulai `19.08.17`, `15.000` frame mentah, `160` frame final.
  5. **Simpang PDAM 2 (*Test*)**: `640×360` (resolusi bawaan lebih rendah dan sudut sorot lebih rendah menghadap datangnya kendaraan), `600,0` dtk, mulai `19.28.54`, `14.950` frame mentah, `94` frame final.
- **Pemisahan *Camera-Disjoint* dan catatan kejujuran spasial**:
  $$\mathcal{C}_{\mathrm{train}} \cap \mathcal{C}_{\mathrm{val}} = \emptyset, \quad \mathcal{C}_{\mathrm{train}} \cap \mathcal{C}_{\mathrm{test}} = \emptyset, \quad \mathcal{C}_{\mathrm{val}} \cap \mathcal{C}_{\mathrm{test}} = \emptyset$$
  Menjamin `0%` kebocoran identitas aliran kamera beserta sudut sorotnya; namun koordinat Bappenda 1, Bappenda 2, dan Bappenda 3 berimpit pada simpang yang sama dan kelima kamera direkam berurutan (~10 menit selisih), sehingga tidak diklaim sebagai generalisasi geografis murni antarkecamatan berjauhan.

### 3.2 Urutan Pipeline: `Gap Min` sebelum *Polygon ROI*
- Pada laju `25 fps`, selang antarframe berurutan ialah $\Delta t = 1/25 = 0{,}04$ detik (pergeseran kendaraan ~44 cm pada 40 km/jam).
- **`Gap Min` dijalankan paling hulu sebelum *Polygon ROI*** karena hanya melakukan perbandingan aritmetika indeks integer berbiaya $O(1)$ (`idx_kandidat - idx_terakhir >= Gap Min`), sehingga ribuan frame rapat langsung gugur sebelum menyentuh operasi citra berat (*decode*, *masking* poligon, *crop*, *resize*, *dHash*, dan *SSIM*).
- **Kebijakan ambang `Gap Min`**:
  - Wave 0 & Wave 1 (*Pool Train* Awal): $\ge 30$ frame (`1,20` detik).
  - Wave 2 *Train*: $\ge 6$ frame (`0,24` detik).
  - Wave 2 *Validasi*: $\ge 8$ frame (`0,32` detik).
- **Sampling terstratifikasi deterministik**: kandidat lolos `Gap Min` dialokasikan proporsional per strata waktu dan diacak memakai *seed* tetap `DEFAULT_SEED = 20261127` (`src/config.py`).

### 3.3 *Polygon ROI* dan Normalisasi Resolusi (`src/data/roi.py`)
- Poligon minimal 3 titik sudut di-clamp ke batas dimensi frame, dipotong ke *bounding rectangle* terkecil, dan area di luar poligon di-mask ke hitam pekat RGB `(0, 0, 0)` agar lampu toko/reklame tidak memicu *false positive*.
- Normalisasi memakai `thumbnail((640, 640), Image.Resampling.LANCZOS)` sehingga **sisi terpanjang maksimal `640 px`** sambil **mempertahankan rasio aspek asli** (tanpa *stretch*), serta mengembalikan `(resized, offset_x, offset_y, scale)`.

### 3.4 Deduplikasi Bertingkat: *dHash* `8×9 int16` dan *SSIM `160×120`* (Gaussian `11×11`, $\sigma=1{,}5$)
- **Tahap 1 — *dHash* `8×9 int16` (`src/data/roi.py:74-83`)**:
  - Citra ROI diubah ke *grayscale* (`convert("L")`) lalu diperkecil dengan Lanczos ke `DEDUP_HASH_SIZE = (9, 8)` dalam konvensi `(lebar, tinggi)` Pillow $\to$ matriks NumPy **`8 baris × 9 kolom`**.
  - Tipe data wajib dikonversi ke **`int16`** (bukan `uint8`) untuk mencegah *unsigned underflow* (*wrap-around*), misalnya `10 - 20 = 246` pada `uint8` alih-alih `-10` pada `int16`.
  - Perbandingan horizontal `resized[:, 1:] >= resized[:, :-1]` menghasilkan matriks biner `8 × 8 = 64 bit`. Jarak Hamming $d_H(h_a, h_b) = \sum_{i=1}^{64} \mathbb{I}(h_{a,i} \neq h_{b,i})$ dihitung via `(int(hash_a) ^ int(hash_b)).bit_count()`.
- **Tahap 2 — *SSIM Spasial `160×120`* (`src/data/roi.py:86-113`)**:
  - Citra ROI *grayscale* diseragamkan ke ukuran `160 × 120` bertipe `float64` via `cv2.INTER_AREA`.
  - Konstanta stabilisator malam hari ($L = 255$) untuk menghindari pembagian mendekati nol pada aspal gelap/masker hitam `(0,0,0)`:
    $$C_1 = (0{,}01 \times 255)^2 = 6{,}5025 \approx 6{,}50, \qquad C_2 = (0{,}03 \times 255)^2 = 58{,}5225 \approx 58{,}52$$
    ditambah penjagaan `np.maximum(denominator, 1e-12)`.
  - **Mengapa kernel Gaussian `11×11` ($\sigma = 1{,}5$) dan aturan $3\sigma$**:
    - Menghindari artefak kotak (*blocking*) akibat *box filter* seragam saat melintasi sorot lampu terang di aspal gelap; kernel Gaussian memusatkan bobot `7,1%` di pusat, `47,9%` di area `3×3`, dan `82,9%` di area `5×5`.
    - Menurut aturan $3\sigma$ pada distribusi normal, jangkauan $3\sigma = 3 \times 1{,}5 = 4{,}5$ piksel dibulatkan ke atas menjadi jari-jari diskret $r = 5$ piksel (bobot tepi $\exp(-5^2 / (2 \cdot 1{,}5^2)) = \exp(-25/4{,}5) \approx 0{,}0038 < 0{,}4\%$), sehingga dimensi matriks menjadi $N = 2r + 1 = 2(5) + 1 = \mathbf{11 \times 11}$.
  - **Ambang lintas *batch***:
    - Wave 1 (*Pool Train* Awal): tolak jika $d_H \le 4$ atau $\mathrm{SSIM} \ge 0{,}92$.
    - Wave 2 *Train*: tolak jika $d_H \le 2$ atau $\mathrm{SSIM} \ge 0{,}965$.
    - Wave 2 *Validasi*: tolak jika $d_H \le 2$ atau $\mathrm{SSIM} \ge 0{,}95$.

### 3.5 Kasus Nyata $\Delta = 30$ dan *Manual Override* di Simpang Bappenda 1
- **Kasus 1 (`Frame 60 vs Frame 90`, $\Delta = 30$)**: $d_H = 3 \le 4 \implies$ **ditolak *dHash*** sebelum SSIM.
- **Kasus 2 (`Frame 1800 vs Frame 1830`, $\Delta = 30$)**: $d_H = 5 > 4$ (lolos *dHash*), tetapi $\mathrm{SSIM} = 0{,}9551 \ge 0{,}92 \implies$ **ditolak *SSIM***.
- **Kasus 3 (`Frame 270 vs Frame 300`, $\Delta = 30$)**: $d_H = 9 > 4$ dan $\mathrm{SSIM} = 0{,}8740 < 0{,}92 \implies$ **lolos otomatis**.
- **Kasus 4 *Manual Override* (`Frame 11.636 vs Frame 11.643`, ROI Bappenda 1 `527×440 px`)**: jarak $\Delta = 7$ frame (`~0,28` dtk, gugur oleh `Gap Min >= 30`) dan $d_H = 4 \le 4$ (gugur oleh *dHash*), tetapi $\mathrm{SSIM} = 0{,}8775 < 0{,}92$ akibat adanya kendaraan berlampu `TidakStandar` langka; operator mempertahankannya secara eksplisit melalui **`manual_override`**.

### 3.6 Terminologi `Wave 0/1/2` HITL, Neraca Penyaringan, dan *Teacher v3*
- **Aturan terminologi ketat**: seluruh laporan wajib memakai penamaan **`Wave 0`**, **`Wave 1`**, dan **`Wave 2`** berbasis *Human-in-the-Loop* (HITL). Istilah lama berlabel logam mulia maupun klaim persentase nol HITL **tidak boleh digunakan** di bagian mana pun pada naskah.
- **Neraca penyaringan frame (`67.790` $\to$ `1.790`, reduksi `97,4%`)**:
  1. **Wave 0 (Kurasi & Anotasi Manual Penuh, `528` frame)**: setelah `3` kandidat kosong disisihkan, terdiri atas `161` frame lolos aturan otomatis + `367` frame `manual_override`. Sebaran: `195` *Train* (`136` Bappenda 1 + `59` Bappenda 3), `79` *Validasi* (Pemda 2), dan `254` *Test* (`160` Bappenda 2 + `94` PDAM 2). Laju manual penuh `~68` detik/frame. **Seluruh `254` frame *Test* (`2.153` kotak) berasal dari Wave 0 manual murni** tanpa pernah tersentuh proposal model.
  2. **Wave 1 (`DINO R1` $\to$ `HITL R1`, `277` frame *Train*)**: pada kandidat yang lolos `Gap Min >= 30`, filter bertingkat menolak **`312` kandidat via *dHash*** dan **`9` kandidat via *SSIM***, meloloskan `279` proposal (`278` masuk DINO R1 $\to$ `277` frame teraudit HITL R1).
  3. **Wave 2 (`DINO R2` $\to$ `HITL R2`, `985` frame)**: menyiapkan `726` *Train* (`Gap Min >= 6`) + `266` *Validasi* (`Gap Min >= 8`) = `992` frame untuk DINO R2 $\to$ **`985` frame** teraudit (`719` *Train* + `266` *Validasi*).
  4. **Total Final**: $528 + 277 + 985 = \mathbf{1.790\text{ frame}}$ (`1.191` *Train* `66,5%`, `345` *Validasi* `19,3%`, `254` *Test* `14,2%`).
- **Akselerasi & Audit *Provenance* (`13.110` kotak pada Wave 1 + Wave 2)**:
  - `1.262` frame (`277 + 985`) selesai dalam `8 jam` (`~23` detik/frame; percepatan `~3×` dengan jumlah frame `2,4×` lebih banyak dibanding Wave 0).
  - Rincian `13.110` kotak (`hitl_store.json` + `hitl_store_v2.json`): `7.929` `pseudo` (`60,5%`), `3.946` `edited` (`30,1%`), `731` `deleted` (`5,6%`), dan `504` `manual` (`3,8%`); total `39,5%` intervensi perbaikan aktif manusia dan `100%` frame ditinjau manusia.
- **Korelasi dengan *Teacher v3* (`Grounding DINO-tiny`)**:
  - Memakai *disjoint prompt* (`"normal headlight"` untuk `Standar`, `"glaring dim colored lamp"` untuk `TidakStandar`), *Confidence Thresholding*, dan *Non-Maximum Suppression* (NMS).
  - Evaluasi epoch ke-20 dari 20 mencatat `train_loss = 8,698`, `val_mAP50 = 0,5839`, dan **`val_F1 = 0,6216`**, konsisten secara empiris dengan rasio penerimaan langsung `pseudo = 60,5%`.

### 3.7 Taksonomi, *Class Prior Shift*, dan Tiga Keterbatasan Metodologis
- **Taksonomi & Label YOLO `.txt`**: kelas `0 = Standar`, kelas `1 = TidakStandar`; `PantulanCahaya` diperlakukan sebagai latar belakang negatif (tidak ditulis ke `.txt` YOLO, hanya dicatat di `annotations.json` internal). Koordinat kotak dinormalisasi relatif terhadap dimensi *crop* ROI $(W, H)$ ke $(x_c, y_c, w, h) \in [0, 1]^4$.
- **Distribusi `16.894` *bounding box* dan *Class Prior Shift***:
  - Total: `10.306` `Standar` (`61,0%`) dan `6.588` `TidakStandar` (`39,0%`).
  - *Train* (`9.468` kotak): `6.056` `Standar` (`64,0%`) vs `3.412` `TidakStandar` (`36,0%`).
  - *Validasi* (`5.273` kotak): `3.506` `Standar` (`66,5%`) vs `1.767` `TidakStandar` (`33,5%`).
  - *Test* (`2.153` kotak): **`744` `Standar` (`34,6%`) vs `1.409` `TidakStandar` (`65,4%`)**. Pembalikan prior kelas ini dipicu oleh sudut sorot lebih rendah/berhadapan langsung, jarak pandang, dan kepadatan lalu lintas pada kamera Bappenda 2 dan PDAM 2, sehingga evaluasi wajib melaporkan metrik per kelas (`AP@50`, `F1-score`) serta mempertimbangkan *class-weighted loss* dan kalibrasi ambang pada *Validasi*.
- **Tiga keterbatasan metodologis wajib**:
  1. **Belum adanya standar konversi fotometri (lumen/lux) ke piksel RGB** pada video kompresi ATCS, sehingga keluaran sistem berfungsi sebagai skrining tren visual, bukan alat ukur fotometri bersertifikat untuk tilang langsung.
  2. **Belum matangnya kalibrasi jangkauan optimal *Polygon ROI*** untuk menentukan jarak pandang pasti di mana lampu standar dan tidak standar masih terbedakan secara konsisten.
  3. **Heterogenitas kualitas kamera (`360p`–`576p`) dan kebutuhan rekayasa perangkat lunak lanjutan**, mencakup perbedaan sudut pasang, sensor malam, koordinat Bappenda yang berimpit serta perekaman berurutan sebelum diperluas ke lebih banyak simpang Diskominfo Kabupaten Bogor.
