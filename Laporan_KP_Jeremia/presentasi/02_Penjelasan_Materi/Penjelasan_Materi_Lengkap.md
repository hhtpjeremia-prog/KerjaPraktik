# Buku Pegangan Materi Teknis: Penyusunan Dataset Citra Lampu Kendaraan Malam Hari Berbasis Anotasi *Human-in-the-Loop* dan Deduplikasi *dHash-SSIM*

Dokumen ini disusun sebagai pendalaman teknis menyeluruh untuk seluruh materi Kerja Praktek di Dinas Komunikasi dan Informatika (Diskominfo) Kabupaten Bogor. Fokus utamanya adalah membedah setiap tahapan alur kerja dari rekaman video CCTV mentah hingga menjadi dataset YOLO teraudit, lengkap dengan intuisi, dasar matematis, contoh perhitungan nyata dari `src/data/roi.py`, serta neraca penyaringan data.

---

## 1. Motivasi, Konteks Diskominfo Kab. Bogor, dan Prinsip *"Label the unlabeled data"*

Kerja Praktek dilaksanakan pada **Bidang Persandian dan Statistik, Dinas Komunikasi dan Informatika (Diskominfo) Kabupaten Bogor**. Selama fase *on-site* pada **13 Juli hingga 31 Agustus 2026**, kegiatan berfokus pada orientasi tata kelola data daerah dan dukungan penyusunan **Buku Statistik Sektoral**, termasuk rapat koordinasi serta pengolahan *dashboard* Excel dari data survei.

Dari pekerjaan statistik sektoral tersebut muncul pertanyaan praktis: bagaimana pemerintah daerah dapat memantau dan mengkuantisasi indikasi pelanggaran lampu kendaraan pada malam hari secara objektif? Diskominfo sudah memiliki akses terhadap aliran video CCTV *Area Traffic Control System* (ATCS). Masalahnya, rekaman CCTV yang terus mengalir tidak bisa langsung masuk ke dalam tabel statistik atau *dashboard* analitik.

Secara teknis, berkas video hanyalah deretan piksel warna yang berubah setiap sepersekian detik tanpa struktur objek. Di dalamnya tidak tercatat berapa banyak kendaraan yang melintas, mana lampu depan yang normal, dan mana lampu yang menyilaukan, mati sebelah, atau berwarna menyimpang. Tanpa dataset yang teranotasi dengan benar, algoritma visi komputer tidak dapat dilatih untuk mengubah rekaman visual menjadi angka statistik yang dapat dihitung.

Di sinilah prinsip utama proyek ini berpijak: ***"Label the unlabeled data."*** Kalimat ini merangkum perjalanan mengubah **67.790 frame** rekaman CCTV malam yang semula polos tanpa label menjadi **1.790 frame teraudit** berisi **16.894 *bounding box*** siap latih:

1. **Menggambar manual seluruhnya terlalu mahal dan lambat:** pada pengujian awal (Wave 0), anotasi dari nol memakan waktu rata-rata **~68 detik per frame**. Jika diterapkan ke puluhan ribu frame yang nyaris kembar, tenaga anotator akan habis sia-sia.
2. **Mengandalkan pelabelan otomatis penuh berisiko tinggi:** detektor otomatis mentah mudah terkecoh oleh ratusan frame identik saat lampu merah, pendaran papan reklame, serta pantulan lampu di aspal basah (*label noise*).
3. **Solusi berjenjang:** sistem terlebih dahulu memangkas redundansi waktu (*Gap Min*), membersihkan latar non-jalan (*Polygon ROI*), menyaring frame kembar (*dHash* lalu *SSIM*) sambil menyelamatkan kejadian langka (*Manual Override*), lalu memanfaatkan model pembantu (`Grounding DINO-tiny`) untuk membuat proposal kotak yang seluruhnya diaudit ulang oleh manusia (*Human-in-the-Loop*).

---

## 2. Akuisisi HLS (`FFmpeg -c copy -an`) dan Desain *Camera-Disjoint Split*

### 2.1 Protokol Perekaman Video Sumber

Pengambilan data dilakukan pada **2 Oktober 2026** pukul **18.57 hingga 19.44 WIB** dari lima titik kamera ATCS publik pada koridor lalu lintas utama **Bogor, Depok, dan Cibinong**. Pemilihan rentang petang menuju malam hari bertujuan menghimpun variasi visual sorot lampu kendaraan dalam kondisi pencahayaan rendah pada arus pulang kerja, bukan untuk menyimpulkan frekuensi pelanggaran harian secara statistik populasi.

Kelima aliran *HTTP Live Streaming* (HLS) direkam berurutan satu per satu dalam sesi terpisah menggunakan perintah:

```bash
ffmpeg -i <url_stream_hls> -c copy -an <output.mp4>
```

Dua flag pada perintah tersebut memegang peran teknis penting:

- **`-c copy` (*stream copy*):** menyalin *bitstream* video H.264/AVC asli langsung ke wadah berkas tanpa melakukan dekode lalu enkode ulang (*re-encode*). Dengan cara ini, tingkat *glare*, derau sensor malam hari, dan artefak kompresi bawaan CCTV tetap utuh seperti kondisi siaran aslinya.
- **`-an` (*audio none*):** membuang seluruh kanal audio karena klasifikasi visual lampu kendaraan tidak memerlukan suara, sekaligus menghemat ukuran berkas penyimpanan.

### 2.2 Spesifikasi Lengkap Lima Kamera

Seluruh rekaman berjalan pada laju **25 frame per detik (fps)** dengan total **67.790 frame** atau **2.713,6 detik**. Rincian karakteristik kelima aliran kamera disajikan pada tabel berikut.

| Partisi (Split) | Titik Kamera | Resolusi | Durasi (detik) | Mulai (WIB) | Frame Mentah | Frame Final |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | Simpang Bappenda 1 | `704×576` | `600,0` | `18.57.59` | `15.000` | `1.191` (gabungan Bappenda 1 & 3) |
| **Train** | Simpang Bappenda 3 | `640×480` | `600,0` | `19.18.42` | `15.000` | *(termasuk pada baris di atas)* |
| **Validasi** | Simpang Pemda 2 | `640×480` | `313,6` | `19.39.06` | `7.840` | `345` |
| **Test** | Simpang Bappenda 2 | `640×480` | `600,0` | `19.08.17` | `15.000` | `160` |
| **Test** | Simpang PDAM 2 | `640×360` | `600,0` | `19.28.54` | `14.950` | `94` |
| **Total** | **5 aliran kamera** | **360p sampai 576p** | **2.713,6** | **18.57 hingga 19.44** | **67.790** | **1.790** |

Ada dua kondisi lapangan penting yang tercatat secara eksplisit pada tabel di atas:

1. **Mengapa Simpang Pemda 2 berdurasi 313,6 detik (~5,2 menit) atau 7.840 frame?** Aliran HLS dari server sumber Simpang Pemda 2 terputus lebih awal sebelum genap 10 menit (`600` detik). Nilai `313,6 detik × 25 fps = 7.840 frame` merupakan durasi aktual yang berhasil terekam.
2. **Mengapa Simpang PDAM 2 beresolusi 360p (`640×360`)?** Kualitas siaran bawaan kamera PDAM 2 memang lebih rendah dibanding empat kamera lain (`480p` dan `576p`), disertai sudut pemasangan yang lebih rendah menghadap arah datangnya kendaraan. Keberadaan kamera `360p` pada partisi *Test* justru menjadi uji ketahanan nyata terhadap heterogenitas kamera ATCS.

### 2.3 Pembedaan Tegas: 67.790 Frame Mentah vs 1.790 Frame Teraudit Final

Dalam membaca neraca dataset, angka **frame mentah** tidak boleh tertukar dengan angka **frame teraudit final**:

- **Himpunan Video Mentah (67.790 frame):**
  - **Train Mentah:** `15.000 + 15.000 = 30.000` frame (Bappenda 1 & Bappenda 3).
  - **Validasi Mentah:** `7.840` frame (Pemda 2).
  - **Test Mentah:** `15.000 + 14.950 = 29.950` frame (Bappenda 2 & PDAM 2).
- **Himpunan Teraudit Final (1.790 frame, reduksi 97,4%):**
  - **Train Final:** `1.191` frame (`66,5%`).
  - **Validasi Final:** `345` frame (`19,3%`).
  - **Test Final:** `254` frame (`14,2%`, yakni `160` frame Bappenda 2 + `94` frame PDAM 2).

### 2.4 Desain *Camera-Disjoint Split* dan Catatan Kejujuran Spasial

Pada kamera CCTV statis, latar belakang jalan, posisi tiang lampu, marka jalan, dan sudut bangunan tidak pernah berpindah. Jika `67.790` frame dikocok dan dibagi secara acak per frame ke *Train* dan *Test*, frame berjarak sepersekian detik dari kamera yang sama akan muncul di kedua partisi. Model nantinya akan terlihat sangat akurat hanya karena menghafal latar jalan (*data leakage*), bukan karena benar-benar mengenali karakteristik lampu kendaraan.

Untuk menutup celah kebocoran tersebut, proyek menerapkan ***camera-disjoint split*** sejak awal:

$$\mathcal{C}_{\mathrm{train}} \cap \mathcal{C}_{\mathrm{val}} = \emptyset, \quad \mathcal{C}_{\mathrm{train}} \cap \mathcal{C}_{\mathrm{test}} = \emptyset, \quad \mathcal{C}_{\mathrm{val}} \cap \mathcal{C}_{\mathrm{test}} = \emptyset$$

Artinya, seluruh frame dari satu ID aliran kamera hanya berada pada satu partisi saja (**0% kebocoran antar-aliran kamera**). Meski demikian, metadata lokasi mencatat bahwa koordinat **Bappenda 1, Bappenda 2, dan Bappenda 3** berimpit pada simpang yang sama, serta kelima kamera direkam berurutan dengan selisih sekitar 10 menit antar-titik. Oleh karena itu, pemisahan ini menjamin **pemisahan penuh identitas aliran kamera beserta sudut sorotnya**, namun tidak diklaim sebagai bukti generalisasi geografis murni antar-kecamatan yang berjauhan.

---

## 3. Tahap *Sampling Frame* Deterministik (`Gap Min`)

Pada laju **25 fps**, selang waktu antara dua frame berturut-turut hanyalah:

$$\Delta t = \frac{1}{25\text{ frame/detik}} = 0{,}04\text{ detik}$$

Dalam waktu 0,04 detik, kendaraan berkecepatan 40 km/jam (`~11,1 m/s`) hanya bergeser sekitar `44 cm`. Memproses seluruh `67.790` frame melalui pemotongan poligon dan perhitungan kemiripan citra akan membuang waktu komputasi untuk ribuan frame yang sudah pasti nyaris identik.

### 3.1 Mengapa Dijalankan Sebelum *Polygon ROI* dan Deduplikasi?

Pemeriksaan jarak indeks frame (`idx_kandidat - idx_terakhir >= Gap Min`) adalah operasi aritmetika integer berbiaya **`O(1)`**. Menempatkan tahap ini di posisi paling hulu memberikan dua keuntungan langsung:

1. Mayoritas frame yang terlalu berdekatan langsung gugur sebelum menyentuh operasi citra yang berat (*decode* gambar, *masking* poligon, *crop*, *resizing*, *dHash*, dan *SSIM*).
2. Hasil penyaringan citra tetap identik, tetapi waktu proses turun drastis.

### 3.2 Kebijakan `Gap Min` Lintas Gelombang

Jarak minimum antar-frame terpilih pada kamera yang sama disesuaikan dengan kebutuhan kerapatan kandidat di tiap gelombang:

| Gelombang / *Pool* | Batas `Gap Min` | Selang Waktu Minimum | Tujuan Kebijakan |
| :--- | :---: | :---: | :--- |
| **Wave 0 & Wave 1 (*Pool Train* Awal)** | `>= 30` frame | `1,20` detik | Mengambil sampel awal yang tersebar luas dan bebas pengulangan rapat. |
| **Wave 2 *Train*** | `>= 6` frame | `0,24` detik | Memperkaya variasi kepadatan dan posisi kendaraan baru dari video 10 menit yang sama. |
| **Wave 2 *Validasi*** | `>= 8` frame | `0,32` detik | Menambah keragaman sampel validasi Pemda 2 (`7.840` frame) tanpa tumpang tindih berlebihan. |

**Contoh konkret pada Simpang Bappenda 1 (Wave 0/1):**
Misalkan `f_0` telah dipilih sebagai acuan awal:
- Kandidat **`f_2`** memiliki selisih $\Delta = 2 - 0 = 2$ frame (`0,08` detik). Karena $2 < 30$, `f_2` langsung **dilewati** pada tahap indeks tanpa pernah dimuat ke memori gambar.
- Kandidat **`f_30`** memiliki selisih $\Delta = 30 - 0 = 30$ frame (`1,20` detik). Karena $30 \ge 30$, `f_30` **dipilih** untuk masuk ke tahap *Polygon ROI* dan uji kemiripan.

### 3.3 Pengambilan Sampel Terstratifikasi dan Deterministik

Untuk *pool* ekspansi Wave 1 dan Wave 2, kandidat yang lolos `Gap Min` dialokasikan secara proporsional per kamera ke dalam beberapa strata waktu, lalu diacak memakai generator angka acak ber-**`seed` tetap** (`DEFAULT_SEED = 20261127` pada `src/config.py`). Dengan mekanisme ini, selama berkas video sumber, nilai `seed`, dan berkas manifest sama, sistem akan selalu menghasilkan urutan kandidat yang identik (*reproducible*).

---

## 4. *Polygon ROI* dan Normalisasi Resolusi

Kamera ATCS tidak hanya merekam badan jalan, melainkan juga trotoar, papan reklame, etalase toko, lampu teras rumah, dan pepohonan. Pada malam hari, lampu neon toko dan lampu taman memiliki warna serta pendaran yang sangat mirip dengan sorot lampu kendaraan, sehingga rentan menipu anotator maupun model detektor.

### 4.1 Mengapa Berbentuk Poligon, Bukan Persegi Panjang?

Akibat perspektif kamera CCTV yang terpasang tinggi di sudut simpang, badan jalan tampak menyempit ke arah cakrawala membentuk trapesium atau jalur melengkung. Jika memakai potongan persegi panjang sederhana, sudut kiri atas dan kanan atas akan tetap menyisakan bangunan dan reklame pinggir jalan. Dengan **poligon ROI (*Region of Interest*)**, titik-titik sudut dapat mengikuti kontur badan jalan tiap kamera secara presisi.

### 4.2 Implementasi Teknis (`src/data/roi.py`)

Tahap *Polygon ROI* diimplementasikan pada fungsi `resolve_roi_polygon`, `crop_to_polygon`, dan `build_roi_crop` di `src/data/roi.py` dengan alur berikut:

1. **Validasi koordinat poligon (`resolve_roi_polygon`):** membaca daftar titik poligon tiap kamera (minimal 3 titik sudut) dan membatasi koordinat agar tidak keluar dari batas dimensi frame (`[0, frame_width]` dan `[0, frame_height]`).
2. **Pemotongan batas terkecil & *masking* `(0,0,0)` (`crop_to_polygon`):**
   - Menghitung kotak pembatas terkecil (*bounding rectangle*) dari poligon: $(x_1, y_1) = (\min x, \min y)$ dan $(x_2, y_2) = (\max x, \max y)$.
   - Memotong citra asli ke wilayah $(x_1, y_1, x_2, y_2)$, lalu membentuk masker biner seukuran potongan tersebut di mana bagian dalam poligon bernilai `255` dan bagian luarnya `0`.
   - Menempelkan citra potongan ke kanvas RGB baru berwarna hitam pekat **`(0, 0, 0)`** menggunakan masker poligon. Seluruh area di luar badan jalan otomatis menjadi piksel hitam murni.
3. **Normalisasi sisi terpanjang `640 px` tanpa distorsi (`build_roi_crop`):**
   - Citra hasil *masking* diskalakan menggunakan `resized.thumbnail((640, 640), Image.Resampling.LANCZOS)`.
   - Fungsi `thumbnail` memastikan **sisi terpanjang (lebar atau tinggi) maksimal `640 piksel`** sambil **mempertahankan rasio aspek asli**. Bentuk pendaran lampu tidak dipaksa direnggangkan (*stretch*) menjadi kotak `640×640` agar geometri bundar atau lonjong sorot lampu tidak terdistorsi sebelum anotasi.
   - Fungsi mengembalikan `(resized, offset_x, offset_y, scale)` sehingga setiap koordinat kotak pada ruang *crop* tetap dapat dipetakan kembali ke koordinat frame CCTV penuh untuk dokumentasi dan audit visual.

---

## 5. Deduplikasi Tahap 1: *Difference Hash (dHash)* `8×9 int16`

Setelah frame lolos `Gap Min` dan dipotong ke area *Polygon ROI*, masih ada masalah lalu lintas statis. Jika lampu merah menyala atau arus kendaraan macet, dua frame yang terpisah 1,2 detik ($\Delta = 30$) tetap terlihat hampir kembar. Untuk menyaringnya tanpa membebani CPU/GPU, deduplikasi memakai mekanisme bertingkat (*cascaded filtering*): penyaringan super cepat dengan **dHash** terlebih dahulu, baru pemeriksaan struktural lokal dengan **SSIM**.

### 5.1 Cara Kerja Langkah demi Langkah (`src/data/roi.py:74-83`)

Fungsi `difference_hash` dan `hamming_distance` pada `src/data/roi.py` bekerja dalam empat langkah:

1. **Konversi *grayscale* dan *resize* ke `8×9`:**
   Citra ROI diubah ke skala abu-abu (`convert("L")`) lalu diperkecil memakai filter *Lanczos* ke ukuran `DEDUP_HASH_SIZE = (9, 8)` dalam konvensi `(lebar, tinggi)` Pillow. Ketika diubah menjadi array NumPy, dimensinya menjadi **`8 baris × 9 kolom`** piksel. Penurunan resolusi ekstrem ini sengaja membuang detail kecil dan hanya menyisakan pola gradien cahaya makro.
2. **Konversi tipe data `uint8` ke `int16` (`src/data/roi.py:77`):**
   Baris kode `resized = np.asarray(pil_gray.resize(hash_size, Image.Resampling.LANCZOS), dtype=np.int16)` merupakan penjagaan numerik yang krusial. Nilai piksel gambar standar bertipe `uint8` (bilangan bulat tak bertanda dari `0` sampai `255`). Jika dilakukan pengurangan langsung antara piksel kanan yang lebih gelap dan piksel kiri yang lebih terang, misalnya `10 - 20`, aritmetika `uint8` mengalami *unsigned underflow* (*wrap-around*) dan menghasilkan `246` alih-alih `-10`. Dengan `int16` (rentang `-32.768` sampai `32.767`), arah dan selisih gradien negatif bernilai `-10` secara sah tanpa risiko *overflow*.
3. **Perbandingan piksel horizontal menjadi 64 bit:**
   Baris `diff = resized[:, 1:] >= resized[:, :-1]` membandingkan setiap piksel dengan tetangga kanannya pada baris yang sama:
   $$h_{r,c} = \mathbb{I}(G_{r, c+1} \ge G_{r, c}), \quad r \in \{1,\dots,8\},\; c \in \{1,\dots,8\}$$
   Karena ada `8` baris dan `9` kolom, perbandingan berpasangan pada tiap baris menghasilkan `8` nilai biner, sehingga terbentuk matriks gradien biner **`8 × 8` = 64 bit** yang dikemas ke satu integer 64-bit: `sum(1 << i for i, bit in enumerate(diff.reshape(-1)) if bit)`.
4. **Perhitungan *Hamming Distance* ($d_H$):**
   Dua hash `hash_a` dan `hash_b` dibandingkan menggunakan operasi **XOR** tingkat bit:
   ```python
   (int(hash_a) ^ int(hash_b)).bit_count()
   ```
   Secara matematis:
   $$d_H(h_a, h_b) = \sum_{i=1}^{64} \mathbb{I}(h_{a,i} \neq h_{b,i})$$
   Operasi XOR menghasilkan bit `1` hanya pada posisi yang berbeda. Jumlah bit `1` itulah jarak Hamming $d_H \in [0, 64]$. Jika $d_H$ tidak melampaui ambang tolak, kandidat langsung dibuang dalam hitungan mikrodetik tanpa perlu memanggil SSIM.

### 5.2 Contoh Nyata pada Simpang Bappenda 1 ($\Delta = 30$, Ambang Wave 1: Tolak jika $d_H \le 4$)

- **Kasus 1 (`Frame 60 vs Frame 90`, $\Delta = 30$ frame / `1,2` detik):** lalu lintas hampir tidak berubah sehingga hanya ada 3 posisi bit yang berbeda (**$d_H = 3 \le 4$**). Frame 90 **langsung ditolak *dHash*** sebelum menjalankan SSIM.
- **Kasus 3 (`Frame 270 vs Frame 300`, $\Delta = 30$ frame / `1,2` detik):** kendaraan melaju cukup jauh sehingga pola gradien berubah di 9 posisi bit (**$d_H = 9 > 4$**). Frame 300 **lolos *dHash*** menuju uji SSIM, dan di tahap berikutnya juga mencatat `SSIM = 0,8740 < 0,92` sehingga **lolos otomatis** ke *pool* kurasi.

---

## 6. Deduplikasi Tahap 2: *SSIM Spasial* dan Mengapa Kernel Gaussian `11×11` ($\sigma = 1,5$)

### 6.1 Keterbatasan *dHash* pada Kasus Perbatasan

Walaupun sangat cepat, *dHash* hanya merangkum gambar ke dalam `8×8` perbandingan gradien kasar. Terkadang perubahan kecil cahaya lampu jalan atau pergeseran tipis satu motor membuat beberapa bit di sekitar nilai ambang ikut berbalik, sehingga $d_H$ melewati batas tolak padahal tampilan keseluruhan jalan masih sama.

Hal ini terlihat pada **Kasus 2 (`Frame 1800 vs Frame 1830`, $\Delta = 30$ frame)** di Bappenda 1:
- Jarak Hamming-nya tercatat **$d_H = 5 > 4$**, sehingga berhasil **lolos *dHash***.
- Ketika diuji pada lapis kedua, skor struktur lokalnya mencapai **`SSIM = 0,9551 >= 0,92`**. Frame 1830 akhirnya **ditolak *SSIM*** sebagai *near-duplicate*.

### 6.2 Cara Kerja `compute_ssim` (`src/data/roi.py:86-113`)

Fungsi `compute_ssim` mengimplementasikan *Structural Similarity Index Measure* (Wang et al., 2004):

1. **Penyeragaman ukuran ke `160 × 120` piksel:**
   Kedua citra ROI *grayscale* diubah menjadi dimensi seragam `(160, 120)` bertipe `float64` menggunakan interpolasi `cv2.INTER_AREA`. Penyeragaman ini membuat waktu komputasi konsisten di kelima kamera dan menyelaraskan skala spasial jendela evaluasi.
2. **Tiga komponen evaluasi lokal:**
   Pada setiap jendela lokal, SSIM membandingkan dua citra $X$ dan $Y$ melalui tiga aspek:
   - **Luminansi:** kemiripan rerata intensitas lokal ($\mu_X, \mu_Y$).
   - **Kontras:** kemiripan simpangan baku / variansi lokal ($\sigma_X^2, \sigma_Y^2$).
   - **Struktur:** kemiripan pola tepi dan bentuk melalui kovariansi lokal ($\sigma_{XY}$).
   Ketiga komponen tersebut digabungkan menjadi rumus indeks lokal:
   $$\mathrm{SSIM}(X,Y) = \frac{(2\mu_X\mu_Y + C_1)(2\sigma_{XY} + C_2)}{(\mu_X^2 + \mu_Y^2 + C_1)(\sigma_X^2 + \sigma_Y^2 + C_2)}$$
3. **Konstanta stabilisator malam hari (`C_1 = 6,50` dan `C_2 = 58,52`):**
   Pada citra malam, sebagian besar area poligon berupa aspal gelap dan latar masker hitam `(0,0,0)` dengan nilai $\mu \approx 0$ dan $\sigma^2 \approx 0$. Tanpa konstanta stabilisator, penyebut rumus dapat mendekati nol dan meledakkan nilai rasio. Sesuai implementasi standar pada rentang piksel $L = 255$:
   $$C_1 = (0{,}01 \times 255)^2 = 6{,}5025 \approx 6{,}50, \qquad C_2 = (0{,}03 \times 255)^2 = 58{,}5225 \approx 58{,}52$$
   Pada kode `src/data/roi.py`, penyebut juga dijaga dengan `np.maximum(denominator, 1e-12)`.
4. **Skor akhir:** nilai pada seluruh peta spasial SSIM `160×120` dirata-ratakan (`ssim_map.mean()`) ke rentang `[-1, 1]`. Area kuning terang ($\approx 1{,}0$) pada peta menandakan latar jalan yang identik, sedangkan area biru-ungu gelap menandakan kendaraan yang berpindah posisi.

### 6.3 Mengapa Memakai Kernel Gaussian `11×11` ($\sigma = 1,5$) dan Aturan $3\sigma$?

Untuk menghitung $\mu_X$, $\mu_Y$, $\sigma_X^2$, $\sigma_Y^2$, dan $\sigma_{XY}$ di setiap piksel, `compute_ssim` memindai gambar menggunakan `cv2.GaussianBlur(..., (11, 11), 1.5)`, bukan rata-rata persegi biasa (*box filter*).

**Alasan visual (Gaussian vs *Box Filter*):**
- Pada *box filter* datar berukuran 11, setiap elemen 1D memiliki bobot seragam `1/11 = 0,091` dari pusat hingga ujung jendela. Ketika jendela melintasi titik sorot lampu yang sangat terang di atas aspal gelap, perubahan tepi yang mendadak memicu **artefak kotak (*blocking*)** pada peta kemiripan lokal.
- Sebaliknya, **kernel Gaussian 2D `11×11` ($\sigma = 1{,}5$)** memusatkan bobot paling tinggi tepat di titik tengah (**7,1%** pada piksel pusat, **47,9%** pada area `3×3` pusat, dan **82,9%** pada area `5×5` pusat), lalu melandai mulus mendekati nol ke arah pinggir. Pola pembobotan radial yang halus ini meniru cara fokus fovea mata manusia sekaligus mencegah artefak kotak.

**Penjelasan matematis ukuran `11×11` melalui aturan $3\sigma$:**
Dalam statistika distribusi normal (Gaussian), hampir seluruh energi dan massa distribusi berada di dalam jarak $\pm 3\sigma$ dari pusatnya (~99,7% pada distribusi 1D kontinu). Pada parameter standar Wang et al. (2004), simpangan baku ditetapkan sebesar **$\sigma = 1{,}5$ piksel**:

1. **Menghitung jangkauan $3\sigma$:**
   $$3\sigma = 3 \times 1{,}5 = 4{,}5\text{ piksel}$$
2. **Pembulatan ke kisi piksel diskret:**
   Karena indeks kisi piksel harus berupa bilangan bulat, batas jarak `4,5` piksel dibulatkan ke atas menjadi jari-jari jendela **$r = 5$ piksel** ke setiap sisi dari titik pusat (mencakup offset $\{-5, -4, \dots, 0, \dots, +4, +5\}$).
3. **Verifikasi bobot tepi pada $r = 5$:**
   Pada jarak $d = 5$ piksel dari pusat, nilai fungsi Gaussian unnormalized sudah menyusut mendekati nol:
   $$\exp\!\left(-\frac{5^2}{2 \cdot 1{,}5^2}\right) = \exp\!\left(-\frac{25}{4{,}5}\right) \approx 0{,}0038$$
   Angka `0,0038` (kurang dari `0,4%` terhadap puncak pusat `1,0`) menunjukkan bahwa ekor kurva Gaussian sudah cukup terpotong bersih di tepi radius $r = 5$ tanpa membuang informasi signifikan. Jika memakai radius lebih kecil seperti $r = 4$ (`9×9`), ekor distribusi pada `4,5` piksel masih terpotong; sebaliknya jika diperbesar menjadi $r = 6$ (`13×13`), komputasi bertambah namun bobot tepinya sudah nyaris nol.
4. **Ukuran matriks akhir:**
   Dengan radius $r = 5$ di sisi kiri/atas, $r = 5$ di sisi kanan/bawah, ditambah $1$ piksel tepat di pusat, dimensi jendela menjadi:
   $$N = 2r + 1 = 2(5) + 1 = 11 \implies \mathbf{11 \times 11}$$

### 6.4 Mengapa Ambang `dHash` dan `SSIM` Berbeda per *Batch*?

| *Batch* | Jarak Minimum (*Gap Min*) | Tolak *dHash* jika | Tolak *SSIM* jika | Hasil Masuk Kurasi |
| :--- | :---: | :---: | :---: | :--- |
| **Pool Train Awal (Wave 1)** | `>= 30` frame (`1,20` dtk) | $d_H \le 4$ | $\mathrm{SSIM} \ge 0{,}92$ | `279` proposal; `277` dikoreksi HITL R1 |
| **Pool Train Putaran 2 (Wave 2)** | `>= 6` frame (`0,24` dtk) | $d_H \le 2$ | $\mathrm{SSIM} \ge 0{,}965$ | `726` proposal; `719` dikoreksi HITL R2 |
| **Pool Validasi (Wave 2)** | `>= 8` frame (`0,32` dtk) | $d_H \le 2$ | $\mathrm{SSIM} \ge 0{,}95$ | `266` proposal; `266` dikoreksi HITL R2 |

Pada Wave 1, tujuannya menyaring sampel yang paling berbeda di awal sehingga ambang dibuat relatif ketat ($\mathrm{SSIM} \ge 0{,}92$). Saat memasuki Wave 2 untuk menggali tambahan frame dari rekaman berdurasi terbatas yang sama dengan `Gap Min` lebih rapat (`6` dan `8` frame), mempertahankan batas `0,92` akan menggugurkan hampir seluruh kandidat baru. Karena itu, batas penolakan diperketat ke `0,965` (Train) dan `0,95` (Validasi) serta $d_H \le 2$ agar sistem hanya membuang duplikat yang benar-benar identik sambil meloloskan posisi kendaraan baru.

---

## 7. *Manual Override* dan Neraca Penyaringan

### 7.1 Mengapa Jalur *Manual Override* Diperlukan?

Filter otomatis (*Gap Min*, *dHash*, dan *SSIM*) bekerja sangat baik untuk memangkas kendaraan umum berlampu standar. Namun, kendaraan dengan lampu tidak standar yang langka (misalnya lampu strobo, warna biru, atau kilau ekstrem) sering hanya melintas beberapa frame di antara latar jalan yang relatif mirip. Jika hanya tunduk pada filter otomatis, sampel kelas minoritas tersebut akan terbuang.

Oleh sebab itu, pada tahap kurasi manual awal disediakan mekanisme **Retensi Manual (`manual_override`)** yang mencatat secara eksplisit bahwa suatu frame diselamatkan oleh keputusan operator, bukan oleh detektor otomatis kejadian langka.

### 7.2 Studi Kasus Nyata: `Frame 11.636 vs Frame 11.643` (ROI Bappenda 1 `527×440 px`)

Pada **Kasus 4**, `Frame 11.636` sudah tersimpan di *pool* utama, lalu operator meninjau kandidat **`Frame 11.643`**:
1. **Jarak temporal:** $\Delta = 11.643 - 11.636 = 7$ frame (~`0,28` detik). Secara aturan otomatis `Gap Min >= 30`, kandidat ini langsung gugur.
2. **Skor *dHash*:** **$d_H = 4 \le 4$**, ikut tertolak oleh batas *dHash*.
3. **Skor *SSIM*:** turun ke **`0,8775 < 0,92`**, yang sebenarnya menandakan adanya pergeseran objek lokal di badan jalan walaupun gradien globalnya mirip.
4. **Keputusan operator:** karena `Frame 11.643` merekam kendaraan berlampu `TidakStandar` yang jarang muncul, operator mempertahankannya melalui **`manual_override`** agar variasi kelas minoritas tetap terjaga di *Train*.

### 7.3 Neraca Lengkap Penyaringan Data (Wave 0, Wave 1, dan Wave 2)

Penelusuran jumlah frame dari kondisi mentah hingga dataset final dapat dirangkum sebagai berikut:

1. **Video Mentah:** `67.790` frame dari 5 kamera (`30.000 Train` + `7.840 Validasi` + `29.950 Test`).
2. **Wave 0 (Kurasi Manual Awal):** menghasilkan **528 frame** bersih (setelah `3` kandidat kosong tanpa objek relevan disisihkan):
   - **161 frame** lolos aturan otomatis (`Gap Min >= 30`, $d_H > 4$).
   - **367 frame** diselamatkan melalui **`manual_override`** untuk memperkaya contoh lampu tidak standar langka.
   - Sebaran partisi Wave 0: **195 Train** (`136` Bappenda 1 + `59` Bappenda 3), **79 Validasi** (Pemda 2), dan **254 Test** (`160` Bappenda 2 + `94` PDAM 2).
3. **Wave 1 (*Pool Train* Awal):** pada kandidat yang **sudah lolos sampling `Gap Min >= 30` frame**, penyaringan bertingkat menolak **312 kandidat via *dHash*** dan **9 kandidat via *SSIM***, sehingga meloloskan **279 proposal** (`278` frame masuk pembangkitan proposal DINO R1, menghasilkan **277 frame** teranotasi pada HITL R1).
4. **Wave 2 (*Pool* Ekspansi):** menyiapkan **726 frame *Train*** (`Gap Min >= 6`) dan **266 frame *Validasi*** (`Gap Min >= 8`), total **992** frame untuk pembangkitan proposal DINO R2. Setelah diaudit manusia pada HITL R2, diperoleh **985 frame** (`719 Train` + `266 Validasi`).
5. **Total Dataset Teraudit Final:**
   $$528\text{ (Wave 0)} + 277\text{ (Wave 1)} + 985\text{ (Wave 2)} = \mathbf{1.790\text{ frame}}$$
   Angka ini mencerminkan pengurangan redundansi sebesar **97,4%** dari `67.790` frame mentah.

---

## 8. Taksonomi 2 Kelas, Kebijakan Pantulan Aspal, dan Anotasi 3-Wave HITL

### 8.1 Taksonomi Operasional 2 Kelas dan Kebijakan Latar Negatif

Seluruh anotasi akhir dikemas ke dalam **2 kelas target aktif** berbasis tampilan visual pada citra CCTV malam (`src/config.py`):

| ID Kelas | Nama Kelas | Penanda Visual | Kriteria Operasional pada Citra CCTV |
| :---: | :--- | :--- | :--- |
| **`0`** | **`Standar`** | Hijau | Lampu depan kendaraan (mobil atau motor) berwarna putih atau kuning hangat yang terarah dengan intensitas wajar. |
| **`1`** | **`TidakStandar`** | Merah | Lampu dengan pendaran silau berlebih (*glare* berat yang menutupi kontur sekitar), lampu sangat redup atau mati sebelah, serta warna menyimpang seperti biru, merah di bagian depan, atau strobo. |
| *None* | `PantulanCahaya` (Latar Negatif) | Abu-abu (internal) | Pantulan sorot lampu pada permukaan aspal basah atau mengilap **tidak diberi *bounding box* YOLO**. |

**Mengapa pantulan aspal tidak dijadikan kelas ke-3?**
Tujuan detektor adalah mengenali sumber lampu pada kendaraan, bukan mengklasifikasikan permukaan aspal. Apabila pantulan jalan diberi *bounding box* kelas tersendiri, detektor berisiko bingung membedakan batas pantulan yang menyatu dengan pendaran lampu di atasnya dan memicu kotak deteksi ganda. Dengan membiarkannya tanpa label target di file `.txt` YOLO, fungsi *loss* pelatihan memaksa model mengabaikan pantulan aspal sebagai latar belakang negatif. Meski begitu, catatan `PantulanCahaya` tetap disimpan terpisah pada log internal (`annotations.json`) untuk mengaudit tingkat *false positive* pantulan saat evaluasi model.

### 8.2 Alur Anotasi 3-Wave *Human-in-the-Loop* (HITL)

Anotasi dilakukan pada kanvas interaktif Python berbasis **`ipympl`** dan **`ipywidgets`** (`%matplotlib widget`) di Jupyter Notebook / VS Code dengan penyimpanan atomik pada `annotations.json`, `hitl_store.json`, dan `hitl_store_v2.json`. Prosesnya berjalan dalam tiga gelombang:

1. **Wave 0 (Manual Penuh, 528 frame):**
   Anotator menggambar kotak dari nol untuk `195` frame *Train*, `79` frame *Validasi*, dan `254` frame *Test*. Kecepatan rata-ratanya **~68 detik per frame**. Himpunan ini menjadi basis awal sekaligus menjaga **partisi *Test* 100% manual murni** tanpa pernah tersentuh proposal model.
2. **Wave 1 (DINO R1 lalu HITL R1, 277 frame *Train*):**
   Model *open-vocabulary* **`Grounding DINO-tiny`** di-*fine-tune* menggunakan data Wave 0 dari *Train* dan *Validasi* (**Test tidak pernah dilibatkan**). Model diberi *disjoint prompt* (`"normal headlight"` untuk `Standar` dan `"glaring dim colored lamp"` untuk `TidakStandar`) tanpa token kata bersama agar skor kesamaan antar-kelas tidak saling bertabrakan. Keluaran model disaring dengan *Confidence Thresholding* dan *Non-Maximum Suppression* (NMS) berbasis IoU:
   $$\mathrm{IoU}(B_i, B_j) = \frac{|B_i \cap B_j|}{|B_i \cup B_j|}$$
   Proposal pada `278` frame *Train* kemudian diaudit manusia menjadi **277 frame** HITL R1.
3. **Wave 2 (DINO R2 lalu HITL R2, 985 frame *Train* + *Validasi*):**
   Model di-*fine-tune* ulang menggunakan gabungan data teraudit Wave 0 + Wave 1, lalu membangkitkan proposal pada `726` frame *Train* dan `266` frame *Validasi* (`992` frame). Setelah audit manusia, tersaring menjadi **985 frame** (`719 Train` + `266 Validasi`).

### 8.3 Akselerasi Waktu, Audit *Provenance* 13.110 Kotak, dan Konteks Log *Teacher v3*

Penerapan *Human-in-the-Loop* menghasilkan percepatan kerja yang terukur sekaligus tetap menjaga kendali mutu di tangan manusia:

- **Percepatan ~3 kali lipat:** pengerjaan **1.262 frame** pada Wave 1 dan Wave 2 (`277 + 985`) selesai dalam **8 jam** kerja efektif dengan laju **~23 detik per frame**, dibandingkan **~68 detik per frame** pada Wave 0 manual penuh, dan menghasilkan **2,4 kali lebih banyak frame** (`1.262` vs `528`).
- **Audit *provenance* pada `13.110` *bounding box*** (`hitl_store.json` + `hitl_store_v2.json`):
  - **`pseudo` (diterima tanpa ubah):** `7.929` kotak (**60,5%**).
  - **`edited` (digeser, diubah ukuran, atau dikoreksi kelasnya):** `3.946` kotak (**30,1%**).
  - **`deleted` (deteksi palsu dihapus, termasuk pantulan aspal):** `731` kotak (**5,6%**).
  - **`manual` (kotak baru ditambahkan karena terlewat model):** `504` kotak (**3,8%**).
  Ringkasnya, **39,5%** kotak mengalami intervensi perbaikan aktif oleh anotator dan **100%** frame telah melalui peninjauan manusia.
- **Korelasi dengan Log *Teacher v3* (`teacher_v3_nb_log.png`):**
  Saat model pembantu **`Grounding DINO-tiny` (Teacher v3)** dievaluasi pada epoch ke-20 dari 20, log pelatihan mencatat **`train_loss = 8,698`**, **`val_mAP50 = 0,5839`**, dan **`val_F1 = 0,6216`**. Nilai validasi di kisaran `0,58` hingga `0,62` ini konsisten secara empiris dengan tingkat penerimaan proposal langsung di lapangan sebesar **60,5% (`pseudo`)**. Temuan tersebut menegaskan dua hal sekaligus: model *Foundation Model* cukup andal untuk memangkas sekitar 60% pekerjaan menggambar kotak awal, tetapi tetap tidak layak dibiarkan melabeli otomatis tanpa audit manusia karena hampir 40% sisanya masih mengandung kesalahan lokasi, kelas, atau deteksi palsu.

---

## 9. Format Label YOLO `.txt`, *Class Prior Shift*, dan 3 Keterbatasan Metodologis

### 9.1 Rumus Normalisasi dan Struktur Berkas Label YOLO `.txt`

Setiap citra ROI berpasangan satu-ke-satu tanpa berkas yatim (*orphan*) dengan sebuah berkas teks `.txt` bernilai satu baris per *bounding box* dalam format:

```text
<class_id> <x_center> <y_center> <width> <height>
```

dengan `0 = Standar` dan `1 = TidakStandar`. Sebelum diekspor, koordinat sudut $(x_1, y_1, x_2, y_2)$ pada frame CCTV penuh terlebih dahulu ditranslasikan terhadap titik batas kiri atas poligon ROI $(x_{\min}, y_{\min})$ melalui $(x', y') = (x - x_{\min}, y - y_{\min})$, lalu dinormalisasi terhadap lebar $W$ dan tinggi $H$ citra *crop* ROI ke rentang $[0,1]^4$:

$$x_c = \frac{x_1' + x_2'}{2W}, \qquad y_c = \frac{y_1' + y_2'}{2H}, \qquad w = \frac{x_2' - x_1'}{W}, \qquad h = \frac{y_2' - y_1'}{H}$$

Karena seluruh nilai berada pada skala relatif $[0,1]^4$, representasi ini bersifat *scale-invariant*: kelima kamera dengan resolusi asli berbeda (`360p` hingga `576p`) dapat dilatih bersama pada ukuran input detektor yang seragam tanpa merusak posisi relatif kotak.

**Contoh isi nyata pada `atcs_bogor-kab-bappenda1_20261002_185759_frame_000078.txt`** (cuplikan 3 dari 14 *bounding box* pada frame tersebut):

```text
1 0.420417 0.214693 0.051575 0.085205
0 0.364383 0.411852 0.051423 0.076068
0 0.800797 0.612614 0.057040 0.078591
```

Baris pertama menandakan objek kelas `1` (`TidakStandar`) yang berpusat di `(42,04% lebar, 21,47% tinggi)` dengan ukuran kotak `5,16% × 8,52%` dari dimensi *crop* ROI, sedangkan baris kedua dan ketiga adalah objek kelas `0` (`Standar`).

### 9.2 Proporsi Split Akhir dan Temuan *Class Prior Shift*

Karena unit pemisahan adalah aliran kamera utuh (bukan frame acak), proporsi akhir **1.790 frame** mendarat pada **66,5% Train** (`1.191` frame), **19,3% Validasi** (`345` frame), dan **14,2% Test** (`254` frame), sangat dekat dengan target perencanaan `65% / 20% / 15%`. Seluruh **254 frame Test** beserta **2.153 kotak** di dalamnya berasal dari **Wave 0 manual murni tanpa proposal model**, sehingga evaluasi akhir bebas dari bias *Foundation Model*.

Dari total **16.894 *bounding box*** final, terdapat **10.306 kotak `Standar` (`61,0%`)** dan **6.588 kotak `TidakStandar` (`39,0%`)**. Namun, rincian per partisi menyingkap fenomena ***Class Prior Shift***:

| Kelas | *Train* (Bappenda 1 & 3) | *Validasi* (Pemda 2) | *Test* (Bappenda 2 & PDAM 2) | Total |
| :--- | :---: | :---: | :---: | :---: |
| **`Standar` (ID 0)** | `6.056` (**64,0%**) | `3.506` (**66,5%**) | `744` (**34,6%**) | `10.306` (**61,0%**) |
| **`TidakStandar` (ID 1)** | `3.412` (**36,0%**) | `1.767` (**33,5%**) | **`1.409` (65,4%)** | `6.588` (**39,0%**) |
| **Total BBox** | **`9.468`** | **`5.273`** | **`2.153`** | **`16.894`** |

Pada *Train* (`64,0%`) dan *Validasi* (`66,5%`), kelas `Standar` mendominasi hampir dua pertiga populasi kotak. Sebaliknya, pada partisi *Test*, distribusi prior kelas berbalik tajam hingga **`TidakStandar` mendominasi 65,4%** (`1.409` dari `2.153` kotak). Penyebab utamanya adalah faktor geometri dan kondisi lapangan pada kamera uji: Simpang Bappenda 2 dan PDAM 2 memiliki sudut sorot lebih rendah atau lebih berhadapan langsung dengan arah datangnya sorot lampu kendaraan, ditambah perbedaan jarak pandang serta kepadatan lalu lintas saat perekaman, sehingga pendaran silau lebih sering teramati.

Secara metodologis, temuan *Class Prior Shift* ini memberi implikasi penting bagi tahap pelatihan detektor berikutnya: evaluasi tidak boleh hanya mengandalkan akurasi keseluruhan, melainkan perlu menerapkan *class-weighted loss*, kalibrasi *confidence threshold* pada set *Validasi*, serta pelaporan metrik per kelas seperti `AP@50` dan `F1-score`.

### 9.3 Tiga Keterbatasan Metodologis

Sebagai bentuk kejujuran ilmiah, tiga keterbatasan teknis berikut dicatat secara terbuka:

1. **Belum adanya standar konversi fotometri ke piksel RGB:**
   Pelabelan `Standar` dan `TidakStandar` masih mengandalkan skrining persepsi visual operasional pada citra CCTV, karena belum tersedia pemetaan terkalibrasi dari besaran intensitas cahaya fisik (seperti lumen atau lux) ke nilai intensitas piksel RGB pada video kompresi ATCS. Akibatnya, hasil deteksi cocok sebagai alat skrining tren visual, bukan instrumen ukur fotometri bersertifikat untuk penindakan tilang langsung.
2. **Belum matangnya kalibrasi jangkauan optimal *Polygon ROI*:**
   Poligon ROI yang diterapkan saat ini efektif memfokuskan area badan jalan dan membuang reklame tepi, tetapi batas jangkauan kedalaman jaraknya belum dikalibrasi secara matang untuk menentukan jarak pandang optimal di mana lampu standar dan tidak standar masih dapat dibedakan secara konsisten.
3. **Heterogenitas kualitas kamera dan kebutuhan rekayasa perangkat lunak lanjutan:**
   Variasi resolusi bawaan (`360p` hingga `576p`), sudut pemasangan, karakteristik sensor malam antarkamera, serta metadata koordinat Bappenda yang berimpit dan perekaman berurutan masih menuntut penyesuaian arsitektur dan rekayasa perangkat lunak lanjutan sebelum sistem diterapkan secara luas di lebih banyak titik simpang Diskominfo Kabupaten Bogor.
