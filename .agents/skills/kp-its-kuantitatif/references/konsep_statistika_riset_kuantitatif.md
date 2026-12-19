# Basis Pengetahuan: Konsep Statistika dalam Riset Kuantitatif

Dokumen ini merupakan ekstraksi terstruktur dari buku *Konsep Statistika dalam Riset Kuantitatif* (256 halaman) untuk menjadi rujukan pengetahuan riset kuantitatif, pemilihan uji statistik, pemeriksaan asumsi, serta kaidah pelaporan ilmiah. Seluruh fakta, definisi, rumus, nilai ambang, dan nomor halaman `[hlm. X]` mengacu langsung pada isi PDF asli (penomoran halaman cetak sama persis dengan indeks halaman PDF 1–256).

---

## 1. Identitas Buku & Peta Bab Lengkap

### 1.1 Identitas Buku (dari Metadata & Teks PDF)
- **Judul**: *Konsep Statistika dalam Riset Kuantitatif* [hlm. 2–6; metadata PDF]
- **Penulis (Metadata)**: Data Sains [metadata PDF]
- **Subjek / Sasaran**: Buku pengantar statistika riset kuantitatif untuk pembaca non-matematika (mahasiswa penyusun skripsi/tesis, peneliti terapan) [hlm. 7; metadata PDF]
- **Total Halaman**: 256 halaman (sampul vektor di hlm. 1; Daftar Isi hlm. 2–6; isi utama + lampiran + daftar pustaka hlm. 7–256)
- **Pendekatan & Perangkat Lunak**: Fokus pada logika harfiah dan mekanisme perhitungan di balik statistika (bukan tutorial menu SPSS/R/Python); seluruh hitungan pada buku diverifikasi dengan Python (`numpy`, `scipy`, `pandas`, `scipy.stats`) dan gambar vektor dengan `matplotlib` [hlm. 8, 11, 253, 256].
- **Kumpulan Data Utama**: Data simulasi **Toko Sinar** (`data-kasir.csv`, $n = 60$ kasir dari populasi $N = 480$ kasir tetap wilayah kota, dibuat dengan *seed* `1007`), dipakai konsisten dari Bab 1 sampai Bab 24 [hlm. 8–9, 251–253, 256]. Catatan buku: perbedaan antarkelompok sengaja dibuat tegas ($d = 2{,}46$) agar mekanisme hitung terlihat jelas [hlm. 9, 211].
- **Cakupan & Batas Buku**: Membahas riset kuantitatif dengan satu variabel terikat (angka atau kategori sederhana) menggunakan uji beda rata-rata, korelasi, regresi linier sederhana/berganda, dan uji khi-kuadrat [hlm. 7, 17]. **Tidak membahas**: MANOVA, analisis faktor konfirmatori (CFA), pemodelan persamaan struktural (SEM), regresi logistik, analisis deret waktu, statistika Bayes, ANOVA dua jalur/faktorial atau pengukuran berulang $>2$ kali, model multilevel, analisis survival, dan metode pelaksanaan riset kualitatif [hlm. 7, 17, 214, 218].

### 1.2 Peta Bab Lengkap (Bagian I–VI & Lampiran)

| Bagian / Seksi | Judul | Rentang Halaman |
| :--- | :--- | :--- |
| — | Sampul & Daftar Isi | hlm. 1–6 |
| — | Sebelum Mulai: Cara Membaca Buku Ini | hlm. 7–11 |
| **Bagian I. Fondasi Riset** | **Bab 1: Dua Cara Bertanya** | hlm. 12–19 |
| **Bagian I. Fondasi Riset** | **Bab 2: Dari Gagasan ke Angka** | hlm. 20–28 |
| **Bagian I. Fondasi Riset** | **Bab 3: Empat Skala Pengukuran** | hlm. 29–35 |
| **Bagian I. Fondasi Riset** | **Bab 4: Populasi dan Sampel** | hlm. 36–45 |
| **Bagian I. Fondasi Riset** | **Bab 5: Instrumen yang Bisa Dipercaya** | hlm. 46–56 |
| **Bagian II. Meringkas** | **Bab 6: Menata Data Mentah** | hlm. 57–64 |
| **Bagian II. Meringkas** | **Bab 7: Ukuran Pemusatan** | hlm. 65–72 |
| **Bagian II. Meringkas** | **Bab 8: Ukuran Penyebaran** | hlm. 73–83 |
| **Bagian II. Meringkas** | **Bab 9: Kurva Normal** | hlm. 84–92 |
| **Bagian III. Ke Populasi** | **Bab 10: Peluang** | hlm. 93–100 |
| **Bagian III. Ke Populasi** | **Bab 11: Distribusi Sampling** | hlm. 101–107 |
| **Bagian III. Ke Populasi** | **Bab 12: Confidence Interval** | hlm. 108–114 |
| **Bagian III. Ke Populasi** | **Bab 13: Logika Uji Hipotesis** | hlm. 115–125 |
| **Bagian IV. Uji Perbedaan** | **Bab 14: Tiga Bentuk Uji t** | hlm. 126–135 |
| **Bagian IV. Uji Perbedaan** | **Bab 15: ANOVA Satu Jalur** | hlm. 136–145 |
| **Bagian IV. Uji Perbedaan** | **Bab 16: Memeriksa Asumsi** | hlm. 146–154 |
| **Bagian IV. Uji Perbedaan** | **Bab 17: Ketika Asumsi Gagal** | hlm. 155–164 |
| **Bagian V. Uji Hubungan** | **Bab 18: Korelasi** | hlm. 165–174 |
| **Bagian V. Uji Hubungan** | **Bab 19: Regresi Linier Sederhana** | hlm. 175–186 |
| **Bagian V. Uji Hubungan** | **Bab 20: Regresi Linier Berganda** | hlm. 187–197 |
| **Bagian V. Uji Hubungan** | **Bab 21: Data Kategorik dan Uji Khi-Kuadrat** | hlm. 198–207 |
| **Bagian VI. Lapor & Sidang** | **Bab 22: Effect Size, Power, dan Pelaporan** | hlm. 208–220 |
| **Bagian VI. Lapor & Sidang** | **Bab 23: Menulis Laporan Riset Kuantitatif** | hlm. 221–233 |
| **Bagian VI. Lapor & Sidang** | **Bab 24: Bekal Sidang** | hlm. 234–243 |
| **Lampiran A** | Tabel Nilai Kritis (z, t, $\chi^2$, F), Kartu Rumus, & Daftar Lambang | hlm. 244–250 |
| **Lampiran B** | Data dan Perhitungan (`data-kasir.csv` & notebook) | hlm. 251–253 |
| **Daftar Pustaka** | Daftar Pustaka & Catatan tentang data dan perhitungan | hlm. 254–256 |

---

## 2. Ringkasan Konsep Inti per Bab

### Bagian I: Fondasi Riset (Bab 1–5)

#### Bab 1: Dua Cara Bertanya [hlm. 12–19]
- **Riset Kualitatif vs Kuantitatif** [hlm. 13–14]:
  - *Riset kualitatif*: mengumpulkan data berupa kata, teks, gambar, atau catatan pengamatan, menganalisis dengan menafsirkan makna dan menyusun tema untuk memahami gejala secara mendalam dalam konteksnya (pertanyaan "mengapa", "bagaimana", sampel kecil 5–30 orang yang kaya informasi) [hlm. 14].
  - *Riset kuantitatif*: mengumpulkan data berupa angka hasil pengukuran, menganalisis secara statistik untuk mendeskripsikan, menaksir, membandingkan, atau menguji hubungan dan pengaruh (pertanyaan "berapa", "seberapa besar", "apakah berbeda/berhubungan", sampel besar agar mewakili populasi) [hlm. 14].
  - *Riset metode campuran (mixed methods)*: menggabungkan keduanya secara berurutan atau bersamaan [hlm. 15].
- **Aturan Urutan Konfirmatori**: Pada riset kuantitatif konfirmatori, pertanyaan, variabel, dan hipotesis ditetapkan **sebelum** data yang mengujinya dilihat. Membalik urutan (menemukan hipotesis dari data lalu menyajikannya seolah ditetapkan sejak awal) membuat nilai *p* kehilangan artinya [hlm. 14, 18–19]. Riset penjajakan/eksploratori sah merumuskan dugaan dari data selama dinyatakan terbuka sebagai penjajakan atau diuji ulang pada data lain [hlm. 14].
- **Tujuh Langkah Riset Kuantitatif** (untuk penelitian konfirmatori yang mengumpulkan data sendiri) [hlm. 15]:
  1. **Masalah dan tujuan** *(Bab 1)*
  2. **Teori dan hipotesis** *(Bab 1, 2)*
  3. **Variabel dan definisi operasional** *(Bab 2, 3)*
  4. **Populasi, sampel, dan instrumen** *(Bab 4, 5)*
  5. **Kumpulkan data** *(Bab 5)*
  6. **Analisis statistik** *(Bab 6 sampai 21)*
  7. **Simpulan dan keterbatasan** *(Bab 22)* -> temuan melahirkan pertanyaan baru untuk riset berikutnya [hlm. 15].
- **Batas Statistik & Kausalitas**: Statistik hanya bisa menjawab pertanyaan hitungan (rata-rata sampel, batas meleset dari populasi, apakah selisih terlalu besar untuk kebetulan, kekuatan gerak bersama, nilai ramalan), tetapi **tidak bisa menjawab** apakah pengukuran mewakili gagasan, apakah pertanyaan penting, apakah selisih berarti bagi pengambil keputusan, atau **apakah A menyebabkan B** [hlm. 16]. Kesimpulan sebab-akibat lahir dari **rancangan riset** (misalnya pengacakan penempatan kelompok, kelompok pembanding, pengukuran sebelum-sesudah), bukan dari rumus statistik [hlm. 16–17, 19].

#### Bab 2: Dari Gagasan ke Angka [hlm. 20–28]
- **Konstruk vs Variabel**: *Konstruk (construct)* adalah gagasan abstrak yang dibangun untuk menjelaskan gejala dan tidak bisa diamati langsung; *Variabel (variable)* adalah ciri yang nilainya berbeda-beda antarunit pengamatan dan sudah dinyatakan dalam bentuk yang bisa dicatat [hlm. 21].
- **Lima Tingkat dari Gagasan ke Angka** [hlm. 22, 27]:
  1. **Konstruk** (gagasan abstrak, mis. motivasi kerja)
  2. **Dimensi** (pemecahan sisi konstruk berdasarkan teori, mis. dorongan internal & eksternal)
  3. **Indikator** (tanda yang dapat diamati orang lain, mis. ketekunan, inisiatif)
  4. **Butir** (pernyataan nyata dalam instrumen/angket)
  5. **Skor** (angka ringkasan yang masuk ke analisis; tiga tingkat teratas tidak meninggalkan jejak di berkas data) [hlm. 22].
- **Definisi Operasional**: Pernyataan tertulis tentang **prosedur persis** untuk mengubah konstruk menjadi angka, lengkap dengan satuan, alat, waktu, dan syaratnya [hlm. 22–23]. Bukan penjelasan arti kata (definisi kamus), melainkan **resep** yang lulus uji keterulangan: dua peneliti yang membacanya akan menempuh langkah yang sama tanpa bertanya lagi [hlm. 23, 28].
- **Enam Peran Variabel** (ditentukan oleh pertanyaan penelitian, bukan sifat bawaan variabel) [hlm. 23–26, 28]:
  1. **Variabel bebas ($X$)**: diduga penyebab atau sengaja dibedakan/diubah peneliti [hlm. 24].
  2. **Variabel terikat ($Y$)**: diduga akibat, diamati apakah nilainya berubah [hlm. 24].
  3. **Variabel kontrol**: sengaja dibuat sama atau diperhitungkan agar pengaruhnya tidak mencemari hubungan utama [hlm. 24].
  4. **Moderator**: mengubah kekuatan/arah hubungan antara $X$ dan $Y$ ("untuk siapa pengaruhnya lebih besar"; berdiri di samping jalan) [hlm. 25].
  5. **Mediator**: jalur perantara yang dilewati pengaruh ($X \to \text{mediator} \to Y$; "lewat apa pengaruhnya bekerja"; berdiri di tengah jalan; bisa mediasi penuh atau sebagian) [hlm. 25].
  6. **Variabel pengganggu (*confounding variable*)**: variabel di luar model yang memengaruhi $X$ dan $Y$ sekaligus sehingga menciptakan hubungan semu [hlm. 26].
- **Hipotesis & Kesalahan Umum**: Hipotesis adalah pernyataan dugaan tentang populasi, dirumuskan sebelum data diambil, dan **dapat dibantah oleh data** (*falsifiable*) [hlm. 26]. Empat kesalahan fatal pada tahap ini: konstruk tidak diturunkan (melompati dimensi/indikator), definisi operasional tidak dapat diulang, variabel terikat merupakan bagian dari variabel bebas, dan mengabaikan variabel pengganggu yang jelas [hlm. 27].

#### Bab 3: Empat Skala Pengukuran [hlm. 29–35]
Mengacu pada penggolongan Stevens (1946) [hlm. 31, 255]. Perangkat lunak akan menghitung rata-rata kode angka apa pun tanpa memperingatkan pelanggaran skala; pemeriksaan skala adalah tanggung jawab peneliti [hlm. 30, 34].

| Skala | Sifat yang Dimiliki | Contoh pada Buku | Ukuran Pusat Sah | Uji Statistik Lazim [hlm. 34] |
| :--- | :--- | :--- | :--- | :--- |
| **Nominal** | Hanya membedakan (kode = nama, tanpa urutan/jarak) [hlm. 31] | `kelompok`, `shift` [hlm. 34] | Frekuensi, proporsi, modus [hlm. 34] | Uji Khi-Kuadrat (Bab 21) [hlm. 34] |
| **Ordinal** | Membedakan + mengurutkan (jarak antarperingkat belum tentu sama) [hlm. 31] | Jawaban satu butir angket Likert [hlm. 31, 34] | Semua di atas + median, kuartil [hlm. 34] | Mann-Whitney, Wilcoxon, Kruskal-Wallis, Spearman (Bab 17) [hlm. 34] |
| **Interval** | Membedakan + urutan + jarak sama besar; titik nol hanya kesepakatan (bukan ketiadaan mutlak) [hlm. 32] | Suhu Celsius; skor total `motivasi` (dengan asumsi) [hlm. 32, 34] | Semua di atas + rata-rata, simpangan baku [hlm. 34] | Uji $t$, ANOVA, korelasi Pearson, regresi (Bab 14, 15, 18, 19) [hlm. 34] |
| **Rasio** | Semua sifat interval + **nol sejati** (berarti ketiadaan mutlak), sehingga kelipatan/rasio sah [hlm. 32] | `jam` pelatihan, `masa_kerja`, `pre`, `post` [hlm. 32, 34] | Semua di atas + koefisien variasi [hlm. 34] | Sama seperti interval (Bab 14, 15, 18, 19) [hlm. 34] |

- **Cara Menentukan Skala dalam 4 Pertanyaan** (berhenti pada jawaban "tidak" pertama) [hlm. 32]:
  1. Apakah nilai berbeda menandakan hal berbeda? (Ya $\to$ minimal nominal)
  2. Apakah ada urutan yang jelas? (Tidak $\to$ nominal; Ya $\to$ minimal ordinal)
  3. Apakah selisih satu satuan berarti besaran sama di mana pun? (Tidak $\to$ ordinal; Ya $\to$ minimal interval)
  4. Apakah nol berarti benar-benar tidak ada? (Tidak $\to$ interval; Ya $\to$ rasio)
- **Kasus Khusus Skala Likert** [hlm. 32, 34–35]:
  - *Butir Likert (Likert-type item)* tunggal bersifat **ordinal**.
  - *Skala Likert (Likert scale)* hasil penjumlahan beberapa butir yang mengukur konstruk yang sama (mis. 10 butir $\to$ 41 nilai mungkin) lazim diperlakukan sebagai **interval**. Merujuk Norman (2010), banyak uji berbasis rata-rata cukup tahan terhadap ketidaksamaan kecil antarjarak skor, tetapi merujuk Jamieson (2004), perlakuan ini adalah **asumsi yang wajib dinyatakan terbuka di bagian metode**, bukan sifat bawaan data [hlm. 32].
- **Penurunan Skala** [hlm. 33]: Skala boleh diturunkan (mis. rasio `post` diubah menjadi nominal `Tercapai`/`Belum` pada batas 30), **tidak pernah boleh dinaikkan**. Setiap penurunan membuang informasi secara permanen dan menurunkan *power* uji [hlm. 33].

#### Bab 4: Populasi dan Sampel [hlm. 36–45]
- **Empat Istilah & Notasi** [hlm. 37]:
  - **Populasi** (ukuran $N$): seluruh unit sasaran kesimpulan. **Sampel** (ukuran $n$): bagian yang benar-benar diukur [hlm. 37].
  - **Parameter** (huruf Yunani: $\mu, \sigma, \sigma^2, \pi, \rho$): angka pada populasi (umumnya tidak diketahui) [hlm. 37].
  - **Statistik** (huruf Latin: $\bar{x}, s, s^2, p, r$): angka yang dihitung dari sampel [hlm. 37].
- **Galat Sampling vs Galat Nonsampling** [hlm. 38]:
  - *Sampling error*: selisih statistik sampel dengan parameter populasi semata-mata karena yang diukur hanya sebagian; **mengecil bila $n$ diperbesar** [hlm. 38].
  - *Galat nonsampling*: kesalahan akibat cara pemilihan bias atau cara pengukuran keliru (salah input, butir membingungkan, non-respons); **tidak mengecil meski $n$ diperbesar** [hlm. 38].
- **Teknik Pengambilan Sampel Berpeluang (*Probability Sampling*)** [hlm. 39]: Setiap anggota populasi punya peluang terpilih yang diketahui dan $> 0$. Tanpa ini, generalisasi ke populasi tidak lagi berdasar prosedur pemilihan acak dan menuntut asumsi tambahan yang harus dinyatakan sendiri [hlm. 39]:
  1. *Acak sederhana (simple random sampling)*: peluang terpilih sama ($n/N$) [hlm. 39].
  2. *Sistematis*: ambil tiap ke-$k$ ($N/n$) dengan titik awal acak; rawan jika daftar berpola periodik kelipatan $k$ [hlm. 39].
  3. *Berstrata (stratified)*: bagi populasi ke strata seragam, ambil sampel acak tiap strata; menjamin keterwakilan strata dan umumnya lebih teliti jika strata berkaitan dengan variabel yang diukur [hlm. 39].
  4. *Klaster (cluster)*: pilih klaster alami secara acak, ukur seluruh anggotanya; hemat biaya jika daftar lengkap tak ada, namun ketelitian biasanya lebih rendah karena anggota seklaster cenderung mirip [hlm. 39].
  - *Non-probability sampling* (sukarela, mudah dijangkau/*convenience*, *snowball*): sah untuk riset penjajakan, tetapi tidak memberi dasar acak untuk generalisasi populasi [hlm. 39].
- **Menghitung Ukuran Sampel** [hlm. 40–43]:
  1. **Rumus Slovin** (dirujuk lewat Sevilla dkk., 1992): $n = \frac{N}{1 + N e^2}$ [hlm. 40]. *Peringatan penting* (Tejada & Punzalan, 2012): hanya berlaku untuk menaksir **proporsi** pada tingkat kepercayaan 95% dengan keadaan tersulit $\pi = 0{,}5$; tidak memperhitungkan simpangan baku (tidak cocok untuk rata-rata) dan **tidak memperhitungkan *power*** untuk uji beda kelompok [hlm. 40, 43]. Bukan penurunan matematis eksak dari koreksi populasi terbatas [hlm. 43].
  2. **Menaksir proporsi pada populasi besar / tak diketahui**: $n = \frac{z^2 \pi (1 - \pi)}{e^2}$ (pakai $\pi = 0{,}5$ dan $z = 1{,}96$ untuk 95% bila tak ada dugaan awal $\to 385$ responden) [hlm. 40–41].
  3. **Menaksir rata-rata**: $n = \left(\frac{z \sigma}{e}\right)^2$ ($e$ dalam satuan asli variabel, $\sigma$ ditaksir dari studi terdahulu atau uji coba) [hlm. 41].
  4. **Koreksi populasi terbatas (*finite population correction*)**: $\text{fpc} = \sqrt{\frac{N - n}{N - 1}}$ dan $n_{\text{terkoreksi}} = \frac{n_0}{1 + (n_0 - 1)/N}$; aturan praktis survei: layak dipakai bila sampel $> 5\%$ populasi ($n/N > 0{,}05$) [hlm. 42–43].
  5. **Untuk menguji perbedaan antarkelompok**: gunakan **analisis *power*** (Bab 22); contoh: untuk mendeteksi efek sedang ($d = 0{,}5$) dengan *power* 0,80 pada uji $t$ dua arah ($\alpha = 0{,}05$), dibutuhkan **64 orang per kelompok** [hlm. 43, 212–213].

#### Bab 5: Instrumen yang Bisa Dipercaya [hlm. 46–56]
- **Validitas vs Reliabilitas** [hlm. 46–47]:
  - *Validitas*: sejauh mana instrumen benar-benar mengukur konstruk yang dimaksud (tepat sasaran) [hlm. 46].
  - *Reliabilitas*: sejauh mana instrumen memberi hasil yang konsisten (mengumpul) [hlm. 46].
  - *Asimetri*: Instrumen yang reliabel **belum tentu** valid; instrumen yang tidak reliabel **hampir tidak mungkin** valid (reliabilitas rendah membatasi ketelitian dan bukti validitas) [hlm. 46–47].
- **Tiga Jenis Validitas** (pengelompokan pengantar dari Cronbach & Meehl, 1955) [hlm. 47–48]:
  1. *Validitas isi (content validity)*: telaah ahli apakah butir mencakup seluruh dimensi konstruk [hlm. 47].
  2. *Validitas konstruk (construct validity)*: apakah pola hubungan antarbutir sesuai teori (pemeriksaan penuh memakai analisis faktor di luar cakupan buku; pemeriksaan sebagian lewat korelasi butir-total) [hlm. 47–48].
  3. *Validitas kriteria (criterion validity)*: kesesuaian skor dengan ukuran pembanding yang diakui (serentak/*concurrent* jika diukur bersamaan; ramalan/*predictive* jika diukur kemudian) [hlm. 48].
- **Tiga Cara Mengukur Reliabilitas** [hlm. 49–54]:
  1. **Alfa Cronbach** (konsistensi internal, satu kali pengambilan data; Cronbach, 1951):
     $$\alpha = \frac{k}{k - 1}\left(1 - \frac{\sum_{i=1}^k s_i^2}{s_T^2}\right)$$
     dengan $k$ jumlah butir, $s_i^2$ varians butir ke-$i$, $s_T^2$ varians skor total [hlm. 49].
     - Ambang Nunnally & Bernstein (1994): **0,70** (riset tahap awal), **0,80** (riset dasar), **0,90** ke atas (keputusan perseorangan) [hlm. 52].
     - Peringatan: $\alpha$ naik mekanis jika $k$ banyak; $\alpha > 0{,}95$ patut dicurigai sebagai butir saling mengulang yang menyempitkan validitas isi (Streiner, 2003) [hlm. 52].
  2. **Korelasi Butir-Total Terkoreksi (*corrected item-total correlation*)**: korelasi skor satu butir dengan jumlah skor seluruh butir **lainnya** (butir tersebut dikeluarkan dari total agar tidak berkorelasi dengan dirinya sendiri) [hlm. 52]. Ambang praktik lazim: **$\ge 0{,}30$** [hlm. 53]. Butir di bawah 0,30 ditinjau ulang (ambigu, *reverse-coded* lupa dibalik, atau beda dimensi); jangan membuang butir berulang-ulang hanya demi menaikkan $\alpha$ karena merusak validitas isi [hlm. 53].
  3. **Belah dua & Koreksi Spearman-Brown**: membelah instrumen (mis. ganjil vs genap), menghitung korelasi $r$, lalu mengoreksi menjadi panjang penuh: $r_{SB} = \frac{2r}{1 + r}$ [hlm. 53–54].
  4. **Reliabilitas uji ulang (*test-retest*)**: diberikan dua kali pada orang sama (jarak praktik lazim 2–4 minggu tergantung stabilitas konstruk); jika memeriksa kesamaan nilai persis dan bukan hanya urutan, intraclass correlation lebih tepat daripada Pearson [hlm. 54].

---

### Bagian II: Meringkas Data (Bab 6–9)

#### Bab 6: Menata Data Mentah [hlm. 57–64]
- **Data Kategorik**: tabel frekuensi ($f$) dan frekuensi relatif ($f/n \times 100\%$); disajikan dengan diagram batang (batang **terpisah** karena kategori tidak bersambung) [hlm. 58–60].
- **Data Angka**: tabel distribusi frekuensi dalam 5 langkah: cari $\min$ & $\max$, hitung jangkauan $R = x_{\max} - x_{\min}$, tentukan banyaknya kelas dengan aturan **Sturges (1926)** $k = 1 + 3{,}322 \log_{10} n$, hitung lebar kelas $R/k$ (bulatkan ke angka mudah dibaca), dan tetapkan batas kelas dengan aturan keanggotaan tidak tumpang tindih [hlm. 59–60].
- **Grafik Distribusi**: *Histogram* (batang **bersentuhan** karena kelas bersambung), *poligon frekuensi* (memudahkan perbandingan bentuk dua kelompok), *ogif* (frekuensi kumulatif terhadap batas atas kelas) [hlm. 60–62].
- **Tiga Bentuk Distribusi**: *Simetris* (rata-rata $\approx$ median), *miring ke kanan / positively skewed* (ekor panjang ke kanan, rata-rata $>$ median), *miring ke kiri / negatively skewed* (ekor panjang ke kiri, rata-rata $<$ median) [hlm. 62].
- **Empat Kesalahan Penyajian**: lebar kelas tidak sama tanpa densitas frekuensi, sumbu tegak tidak mulai dari nol pada histogram/batang, kelas terlalu sedikit/banyak, dan batas kelas tumpang tindih [hlm. 63].

#### Bab 7: Ukuran Pemusatan [hlm. 65–72]
- **Rata-rata (*mean*)**: $\bar{x} = \frac{1}{n}\sum_{i=1}^n x_i$ (minimal skala interval; peka terhadap *outlier*; sifat matematis penting: $\sum (x_i - \bar{x}) = 0$) [hlm. 65, 70–71].
- **Median**: nilai tengah setelah diurutkan (untuk $n$ ganjil posisi $(n+1)/2$, $n$ genap rata-rata posisi $n/2$ dan $n/2 + 1$; minimal skala ordinal; **tegar terhadap *outlier***) [hlm. 67, 70–71].
- **Modus**: nilai/kategori paling sering muncul (sah mulai skala nominal) [hlm. 68, 71].
- **Aturan Pemilihan**: pilih **median** bila distribusi miring atau ada *outlier*; pilih **rata-rata** bila distribusi cukup simetris tanpa *outlier* [hlm. 68–69, 71].
- **Rata-rata Gabungan**: harus memakai **rata-rata tertimbang** $\bar{x} = \frac{\sum n_g \bar{x}_g}{\sum n_g}$, bukan rata-rata sederhana dari rata-rata kelompok (kecuali semua $n_g$ sama persis) [hlm. 69–70].

#### Bab 8: Ukuran Penyebaran [hlm. 73–83]
- **Mengapa Rata-rata Saja Tidak Cukup**: dua kelompok dapat memiliki rata-rata persis sama tetapi keragamannya sangat berbeda; rata-rata tidak pernah dilaporkan sendirian [hlm. 73, 81].
- **Jangkauan (*range*)**: $R = x_{\max} - x_{\min}$ (hanya memakai 2 nilai paling ekstrem) [hlm. 74].
- **Jumlah Kuadrat (JK), Varians ($s^2$), & Simpangan Baku ($s$)**:
  $$\text{JK} = \sum_{i=1}^n (x_i - \bar{x})^2, \quad s^2 = \frac{\text{JK}}{n - 1}, \quad s = \sqrt{s^2}$$
  - *Mengapa dikuadratkan*: karena $\sum(x_i - \bar{x}) = 0$ selalu nol; pengkuadratan menghilangkan tanda dan sifatnya dipakai hingga regresi [hlm. 74–75].
  - *Mengapa dibagi $n-1$ (derajat bebas)*: rata-rata sampel duduk tepat di tengah sampelnya sendiri sehingga simpangan terhadap $\bar{x}$ lebih rapat daripada terhadap $\mu$ populasi; pembagi $n-1$ mengoreksi taksiran varians agar tidak bias terlalu kecil [hlm. 77].
  - *Mengapa diakarkan*: mengembalikan satuan ke satuan asli data [hlm. 76].
- **Koefisien Variasi (KV)**: $\text{KV} = \frac{s}{\bar{x}} \times 100\%$ — tanpa satuan, membandingkan penyebaran variabel bersatuan berbeda; **hanya sah pada skala rasio dengan rata-rata positif** [hlm. 78].
- **Kuartil, Rentang Interkuartil (IQR), Lima Angka Ringkasan, & Boxplot**:
  - $\text{IQR} = K_3 - K_1$ (mengukur sebaran 50% data di tengah; tegar terhadap *outlier*) [hlm. 78–79].
  - *Lima angka ringkasan*: $\min, K_1, \text{median}, K_3, \max$ (digambar sebagai *boxplot*) [hlm. 79].
- **Aturan Pagar Outlier Tukey (1977)** [hlm. 79–80]:
  - Pagar bawah $= K_1 - 1{,}5 \times \text{IQR}$; Pagar atas $= K_3 + 1{,}5 \times \text{IQR}$.
  - Nilai di luar pagar adalah **calon *outlier*** yang wajib diperiksa (salah ketik, salah ukur, atau nilai sah tak lazim), **bukan untuk langsung dibuang** [hlm. 80]. Bila nilai sah tak lazim dikeluarkan (mis. di luar populasi target), jelaskan terbuka dan laporkan analisis **dengan dan tanpa** nilai tersebut [hlm. 80, 151, 229].
- **Skor z (*z-score*)**: $z_i = \frac{x_i - \bar{x}}{s}$ — mengubah nilai ke satuan simpangan baku ($\bar{z} = 0, s_z = 1$) tanpa mengubah bentuk distribusi [hlm. 80–81].

#### Bab 9: Kurva Normal [hlm. 84–92]
- **Distribusi Normal**: model teoretis berbentuk lonceng simetris yang ditentukan oleh $\mu$ dan $\sigma$. Sumbu tegak adalah **densitas**, bukan peluang; **luas di bawah kurva = peluang/proporsi** (luas total $= 1$) [hlm. 85–86, 92].
- **Aturan 68–95–99,7** (untuk distribusi normal ideal) [hlm. 86]: $\mu \pm 1\sigma$ (68,27%), $\mu \pm 2\sigma$ (95,45%), $\mu \pm 3\sigma$ (99,73%).
- **Skewness ($g_1$) & Kurtosis Berlebih ($g_2$)** [hlm. 88–89]:
  - $g_1 = \frac{n}{(n-1)(n-2)} \sum_{i=1}^n \left(\frac{x_i - \bar{x}}{s}\right)^3$ ($0$ bila simetris sempurna).
  - Kurtosis berlebih $g_2$ bernilai $0$ untuk kurva normal (positif = ekor lebih tebal; negatif = lebih rata/ekor tipis).
  - *Batas praktis lazim*: $|g_1| < 1$ dan $|g_2| < 1$ (kesepakatan praktik, bukan hukum) [hlm. 88–89, 92].
- **Plot Q-Q**: membandingkan kuantil data dengan kuantil teoretis normal; titik mengikuti garis lurus = dekat normal; pola busur = *skewness*; pola huruf S = ekor tebal/tipis [hlm. 89–90, 149].
- **Mengapa Kurva Normal Penting**: (1) sebagian gejala mendekati bentuknya; (2) Teorema Limit Pusat membuat distribusi rata-rata mendekati normal; (3) asumsi kenormalan uji parametrik berlaku pada **residual**, bukan data mentah [hlm. 91].

---

### Bagian III: Dari Sampel ke Populasi (Bab 10–13)

#### Bab 10: Peluang [hlm. 93–100]
- **Konsep Dasar**: Ruang sampel ($S$), kejadian ($A$), peluang $P(A) \in [0, 1]$, jumlah seluruh hasil $= 1$ [hlm. 93–94].
- **Aturan Peluang Utama** (dibaca dari tabel silang frekuensi marginal & gabungan) [hlm. 94–99]:
  - *Penjumlahan*: $P(A \cup B) = P(A) + P(B) - P(A \cap B)$ [hlm. 95, 248].
  - *Peluang bersyarat*: $P(A \mid B) = \frac{P(A \cap B)}{P(B)}$ [hlm. 96, 248]. **Kritis**: $P(A \mid B) \ne P(B \mid A)$; menukar arah peluang bersyarat adalah kesalahan penalaran paling sering dan menjadi akar salah tafsir nilai *p* [hlm. 93, 97, 120–121].
  - *Kejadian saling bebas*: $P(A \mid B) = P(A)$ atau ekuivalen $P(A \cap B) = P(A) P(B)$ (menjadi dasar frekuensi harapan uji khi-kuadrat di Bab 21) [hlm. 98, 199].

#### Bab 11: Distribusi Sampling [hlm. 101–107]
- **Distribusi Sampling Rata-rata**: distribusi seluruh $\bar{x}$ yang mungkin jika pengambilan sampel berukuran $n$ diulang berkali-kali dari populasi yang sama [hlm. 101–102].
- **Tiga Sifat Utama** [hlm. 102–105]:
  1. Pusatnya sama dengan rata-rata populasi ($\mu_{\bar{x}} = \mu$).
  2. Penyebarannya adalah **Standard Error (SE)**: $\text{SE}_{\bar{x}} = \frac{s}{\sqrt{n}}$ (ditaksir dari $s$, membedakan antara $s$ = keragaman antarindividu dan $\text{SE}$ = ketidaktepatan taksiran rata-rata) [hlm. 103, 106–107].
  3. **Teorema Limit Pusat (CLT)**: untuk sampel acak dengan pengamatan saling bebas dan varians berhingga, distribusi $\bar{x}$ mendekati normal hampir berapa pun bentuk distribusi populasi asalnya jika $n$ memadai [hlm. 104–105]. Aturan praktis $n \ge 30$ hanyalah titik awal kesepakatan, bukan batas matematis mutlak [hlm. 105].
- Bila sampel tidak acak, distribusi sampling tidak punya dasar prosedural sampling acak sehingga generalisasi menuntut asumsi model yang harus dinyatakan terbuka [hlm. 106–107].

#### Bab 12: Confidence Interval [hlm. 108–114]
- **Rumus CI untuk Rata-rata** (memakai distribusi $t$ Student karena $\sigma$ populasi tidak diketahui dan ditaksir dengan $s$) [hlm. 109–110]:
  $$\bar{x} \pm t_{\alpha/2,\, df} \times \frac{s}{\sqrt{n}}, \quad df = n - 1$$
  Bentuk umum: $\text{taksiran} \pm \text{nilai kritis} \times \text{standard error}$ (dengan batas galat / *margin of error* $= \text{nilai kritis} \times \text{SE}$) [hlm. 109, 112].
- **Tafsiran Benar vs Salah** [hlm. 111–112]:
  - *Salah*: "Ada peluang 95% bahwa $\mu$ berada di dalam selang $[26{,}34; 28{,}45]$" ($\mu$ dan selang yang sudah dihitung keduanya adalah bilangan tetap) [hlm. 111].
  - *Benar*: "Prosedur ini menghasilkan selang yang memuat $\mu$ pada 95% dari seluruh sampel yang mungkin diambil; selang ini adalah salah satunya" [hlm. 112].
- **Hubungan dengan Uji Hipotesis**: jika CI dan uji hipotesis dibangun dari model/prosedur yang sama, nilai yang berada di luar CI 95% ditolak oleh uji dua arah pada $\alpha = 0{,}05$ [hlm. 112–113].

#### Bab 13: Logika Uji Hipotesis [hlm. 115–125]
- **Hipotesis Berpasangan** (selalu ditulis tentang **parameter populasi**, bukan statistik sampel!) [hlm. 115–116]:
  - **Hipotesis nol ($H_0$)**: pernyataan titik acuan (umumnya tidak ada perbedaan/pengaruh/hubungan, harus menyebut satu nilai batas pasti agar distribusi peluang statistik uji bisa dihitung) [hlm. 115–116].
  - **Hipotesis alternatif ($H_1$ atau $H_a$)**: pernyataan adanya perbedaan/pengaruh/hubungan [hlm. 116].
  - *Uji dua arah* ($H_1: \mu \ne \mu_0$) vs *uji satu arah* ($H_1: \mu > \mu_0$ atau $\mu < \mu_0$). Arah uji **wajib ditetapkan sebelum melihat data**; mengubah dua arah menjadi satu arah sesudah melihat data membuat hasilnya tidak sah [hlm. 116].
- **Tujuh Langkah Baku Uji Hipotesis** (berlaku untuk seluruh uji di Bab 14–21) [hlm. 117–120]:
  1. Tulis $H_0$ dan $H_1$ *(wajib selesai sebelum melihat data)*
  2. Pilih taraf signifikansi $\alpha$ (lazim $\alpha = 0{,}05$, asal saran Fisher 1925) *(wajib selesai sebelum melihat data)*
  3. Pilih uji dan periksa asumsinya
  4. Hitung statistik uji (selisih teramati dibagi standard error)
  5. Cari nilai kritis atau nilai *p*
  6. Bandingkan lalu putuskan (tolak $H_0$ jika $p < \alpha$ atau $|\text{statistik}| > \text{nilai kritis}$; jika $p \ge \alpha$, gunakan **"gagal menolak $H_0$"**, bukan "menerima $H_0$")
  7. Laporkan *effect size* dan *confidence interval* [hlm. 117–120].
- **Arti Sebenarnya Nilai *p*** [hlm. 118, 120–121]:
  $$p = P(\text{data seekstrem ini atau lebih} \mid H_0 \text{ benar})$$
  Merujuk Pernyataan ASA (Wasserstein & Lazar, 2016), empat pernyataan keliru yang wajib dihindari [hlm. 121]:
  1. "$p = 0{,}0104$ berarti peluang $H_0$ benar 1,04%" (menukar arah peluang bersyarat).
  2. "$p = 0{,}0104$ berarti peluang hasil ini kebetulan 1,04%" (idem).
  3. "*p* kecil berarti pengaruhnya besar" ($p$ mengecil mekanis ketika $n$ diperbesar karena penyebut $\text{SE} = s/\sqrt{n}$ mengecil) [hlm. 121–122].
  4. "$p = 0{,}06$ berarti tidak ada pengaruh" (gagal menolak $\ne$ membuktikan tidak ada).
- **Dua Jenis Galat & Statistical Power** [hlm. 122–123]:

| Keputusan Kita \ Keadaan Sebenarnya | $H_0$ Benar | $H_0$ Salah |
| :--- | :--- | :--- |
| **Gagal tolak $H_0$** | Keputusan benar ($1 - \alpha$) | **Kesalahan Tipe II ($\beta$)**: gagal menemukan yang sebenarnya ada |
| **Tolak $H_0$** | **Kesalahan Tipe I ($\alpha$)**: menolak $H_0$ padahal benar | Keputusan benar (**Power** $= 1 - \beta$) |

  - Memperkecil $\alpha$ menggeser batas sehingga memperbesar $\beta$; memperkecil keduanya sekaligus hanya bisa dengan memperbesar $n$ atau memperbesar efek [hlm. 123].
  - *Effect size* (mis. uji $t$ satu sampel: $d = (\bar{x} - \mu_0)/s$) wajib dilaporkan karena tidak mengecil secara mekanis saat $n$ membesar [hlm. 120, 122].

---

### Bagian IV: Uji Perbedaan — Parametrik vs Nonparametrik (Bab 14–17)

#### Bab 14: Tiga Bentuk Uji t [hlm. 126–135]
Pemilihan bentuk uji $t$ ditentukan oleh **susunan data** (bukan jenis variabelnya) [hlm. 127, 133]:

| Bentuk Uji t | Kapan Dipakai | $H_0$ | Statistik Uji | $df$ | Effect Size |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Uji t Satu Sampel** [hlm. 128] | 1 kelompok dibanding angka acuan luar | $\mu = \mu_0$ | $t = \frac{\bar{x} - \mu_0}{s / \sqrt{n}}$ | $n - 1$ | $d = \frac{\bar{x} - \mu_0}{s}$ |
| **Uji t Sampel Bebas** [hlm. 128–130] | 2 kelompok berisi **orang berbeda** | $\mu_1 = \mu_2$ | $t = \frac{\bar{x}_1 - \bar{x}_2}{\sqrt{s_p^2\left(\frac{1}{n_1} + \frac{1}{n_2}\right)}}$, dengan $s_p^2 = \frac{(n_1-1)s_1^2 + (n_2-1)s_2^2}{n_1+n_2-2}$ | $n_1 + n_2 - 2$ | $d = \frac{\bar{x}_1 - \bar{x}_2}{s_p}$ |
| **Uji t Welch** [hlm. 130–131] | 2 kelompok bebas saat varians **tidak setara** (atau sebagai pilihan baku yang aman; Delacre dkk., 2017) | $\mu_1 = \mu_2$ | Tanpa penggabungan varians | $df$ disesuaikan | — |
| **Uji t Berpasangan** [hlm. 131–133] | 1 kelompok diukur **2 kali** (sebelum–sesudah) atau pasangan dijodohkan | $\mu_D = 0$ | $t = \frac{\bar{D}}{s_D / \sqrt{n}}$ ($n$ = jumlah pasangan) | $n - 1$ | $d_z = \frac{\bar{D}}{s_D}$ |

- **Catatan Uji Berpasangan**: Memperlakukan data berpasangan sebagai sampel bebas membuang informasi pasangan (perbedaan antarindividu masuk ke penyebut sebagai gangguan sehingga *power* turun); sebaliknya, memperlakukan data bebas seolah berpasangan menghasilkan SE dan $p$ yang keliru [hlm. 132–133].

#### Bab 15: ANOVA Satu Jalur [hlm. 136–145]
- **Mengapa Tidak Uji $t$ Berulang**: Melakukan 3 uji $t$ pada data yang sama menimbulkan **inflasi kesalahan Tipe I** ($1 - 0{,}95^3 = 0{,}1426$ atau $\sim 14{,}26\%$ jika dianggap independen; untuk 6 kelompok / 15 pasangan mencapai $> 50\%$) [hlm. 137]. ANOVA menguji $H_0: \mu_1 = \mu_2 = \dots = \mu_G$ ($H_1$: sekurang-kurangnya satu $\mu$ berbeda) dengan satu uji agar $\alpha$ tetap 0,05 [hlm. 137–138].
- **Pemecahan Keragaman & Rumus** [hlm. 138–141]:
  - $\text{JKT} = \text{JKA} + \text{JKD}$, dengan:
    - $\text{JKA} = \sum_{g=1}^G n_g(\bar{x}_g - \bar{x})^2$, $df_A = G - 1$, $\text{KTA} = \frac{\text{JKA}}{G - 1}$
    - $\text{JKD} = \sum_{g=1}^G \sum_{i=1}^{n_g} (x_{gi} - \bar{x}_g)^2$, $df_D = N - G$, $\text{KTD} = \frac{\text{JKD}}{N - G}$
    - $F = \frac{\text{KTA}}{\text{KTD}}$ (distribusi $F$ selalu positif dan miring ke kanan $\to$ daerah penolakan hanya di sisi kanan) [hlm. 140–141].
- **Effect Size ANOVA** [hlm. 141–142]:
  - *Eta kuadrat*: $\eta^2 = \frac{\text{JKA}}{\text{JKT}}$ (patokan lazim: $0{,}01$ kecil; $0{,}06$ sedang; $0{,}14$ besar) [hlm. 141].
  - *Omega kuadrat* (taksiran lebih hati-hati untuk populasi): $\omega^2 = \frac{\text{JKA} - (G-1)\text{KTD}}{\text{JKT} + \text{KTD}}$ [hlm. 141–142].
- **Uji Post Hoc** (dijalankan bila ANOVA signifikan untuk mengetahui pasangan mana yang berbeda) [hlm. 142–143]:
  - **Tukey (1949)** (atau *Tukey-Kramer* bila ukuran kelompok tidak sama [hlm. 230]): membandingkan seluruh pasangan dengan pengendalian kesalahan keseluruhan [hlm. 142].
  - **Koreksi Bonferroni**: $\alpha_{\text{terkoreksi}} = \alpha / m$ ($m$ = banyaknya perbandingan); lebih konservatif dan menurunkan *power* bila $m$ banyak [hlm. 142–143].
  - **Games-Howell**: digunakan bila asumsi kesetaraan varians gagal (bersama **ANOVA Welch**) [hlm. 143, 228–229].
- **Hubungan dengan Uji $t$**: Untuk $G = 2$, $F = t^2$ persis [hlm. 143].
- **Asumsi ANOVA**: (1) skala minimal interval, (2) pengamatan saling bebas, (3) **residual** mendekati normal, (4) varians antarkelompok setara [hlm. 143].

#### Bab 16: Memeriksa Asumsi [hlm. 146–154]
Uji $t$, ANOVA, dan regresi disebut **uji parametrik** [hlm. 147]. Jika asumsi dilanggar, perangkat lunak tetap mencetak angka tanpa pesan galat, tetapi kaitan antara statistik uji dan distribusi teoretis (nilai *p*) rusak [hlm. 146].

**Matriks Asumsi & Cara Pemeriksaan** [hlm. 146–152]:

| Asumsi | Uji yang Menuntut | Cara Memeriksa & Aturan Buku |
| :--- | :--- | :--- |
| **1. Skala minimal interval** | Semua uji parametrik | Telaah definisi operasional (Bab 3); tidak diuji statistik [hlm. 146–147] |
| **2. Pengamatan saling bebas** | Semua uji parametrik (uji $t$ berpasangan: antarpasangan) | Telaah rancangan pengumpulan data (bukan dari data). **Pelanggaran paling merusak** karena SE salah/terlalu kecil dan nilai *p* terlalu optimis (mis. pengelompokan klaster/gerai atau pengukuran berulang diperlakukan bebas) [hlm. 146–148, 152] |
| **3. Kenormalan** | Semua uji parametrik | **Yang diperiksa adalah residual** (selisih nilai dari rata-rata kelompoknya / garis regresi), atau **kolom selisih** untuk uji $t$ berpasangan—**bukan** data mentah gabungan! Periksa secara visual (histogram, **plot Q-Q**, $|g_1|<1, |g_2|<1$) + uji formal **Shapiro-Wilk** ($H_0$: data normal $\to$ nilai $p > 0{,}05$ diharapkan). Peringatan: Shapiro-Wilk terlalu peka pada $n$ sangat besar dan terlalu lemah pada $n$ kecil. Kolmogorov-Smirnov (perlu koreksi Lilliefors) cenderung memberi *p* terlalu besar jika parameter ditaksir dari sampel [hlm. 148–150] |
| **4. Kesetaraan varians (homoskedastisitas)** | Uji $t$ sampel bebas, ANOVA, Regresi | **Uji Levene bermedian / Brown-Forsythe** ($H_0$: varians sama $\to p > 0{,}05$ diharapkan) + aturan praktis $s_{\max}^2 / s_{\min}^2 < 4$ (terutama bila $n_g$ sama). Untuk regresi: plot residual vs ramalan (tidak berbentuk corong) & uji **Breusch-Pagan** [hlm. 150–152, 194] |
| *(Tambahan)* **Outlier & Pola Residual** | Semua uji parametrik; Regresi | Pagar Tukey $1{,}5 \times \text{IQR}$ [hlm. 151]. Pada regresi: plot residual vs $\hat{y}$ harus acak di sekitar 0 (bukan lengkung/corong) [hlm. 151–152] |

- **Empat Jalan Ketika Asumsi Gagal** (urut dari yang paling dianjurkan) [hlm. 152]:
  1. **Pakai uji yang tidak menuntut asumsi tersebut**: jika varians tak setara $\to$ **uji $t$ Welch / ANOVA Welch**; jika kenormalan gagal $\to$ **uji nonparametrik** (Bab 17); jika kebebasan gagal $\to$ perbaiki rancangan/model (uji di buku ini tidak memperbaikinya).
  2. **Transformasi variabel** ($\log$ atau $\sqrt{\cdot}$ untuk data miring kanan), dengan konsekuensi tafsiran berubah ke skala baru.
  3. **Andalkan ketahanan uji parametrik** (uji $t$ dan ANOVA cukup tahan terhadap penyimpangan sedang dari kenormalan bila ukuran kelompok sama dan cukup besar), **wajib dinyatakan terbuka di laporan**.
  4. **Perbesar sampel** (Teorema Limit Pusat bekerja pada distribusi rata-rata).
  - *Dilarang*: membuang pengamatan sampai uji normalitas lolos, atau mencoba beberapa uji lalu melaporkan yang *p*-nya paling kecil [hlm. 152].

#### Bab 17: Ketika Asumsi Gagal — Uji Nonparametrik [hlm. 155–164]
Dipakai saat distribusi jelas miring (pada sampel kecil), data berskala **ordinal** (mis. butir Likert tanpa asumsi interval), atau sampel sangat kecil dengan *outlier* [hlm. 155]. Mekanisme utama: mengganti nilai asli dengan **peringkat** (*rank*, nilai kembar/*ties* diberi rata-rata peringkat), sehingga *outlier* kehilangan daya tariknya [hlm. 155–156]. **Peringatan**: nonparametrik bukan bebas asumsi—tetap menuntut **kebebasan pengamatan** (dan kesimetrisan selisih pada Wilcoxon) [hlm. 159, 162].

| Uji Nonparametrik | Padanan Parametrik | Kapan Dipakai & Hipotesis | Rumus / Mekanisme & Keputusan | Effect Size & Pelaporan |
| :--- | :--- | :--- | :--- | :--- |
| **Mann-Whitney U** [hlm. 157–159] | Uji $t$ sampel bebas | 2 kelompok bebas (data ordinal atau tidak normal). $H_0$: kedua populasi punya distribusi sama (menjadi pernyataan tentang **median** hanya jika diasumsikan bentuk kedua distribusi sama). | Gabung $n_1+n_2$ data, beri peringkat, jumlahkan peringkat ($R_1$). $U_1 = R_1 - \frac{n_1(n_1+1)}{2}$ (di antara 0 dan $n_1 n_2$). | *Probability of superiority* / *common language effect size*: $\frac{U}{n_1 n_2}$. Laporkan **median** & IQR tiap kelompok, bukan rata-rata [hlm. 159]. |
| **Wilcoxon Peringkat Bertanda** [hlm. 159–160] | Uji $t$ berpasangan | 2 pengukuran pada unit yang sama saat kolom selisih tidak normal, **syarat tambahan: distribusi selisih cukup simetris di sekitar median** (bila jelas tidak simetris $\to$ gunakan *sign test*). | Hitung selisih, buang selisih 0, beri peringkat pada $|D|$, kembalikan tanda, jumlahkan peringkat $+$ dan $-$; $W$ = jumlah yang lebih kecil. Koreksi *ties* memengaruhi *p* (sebutkan metode/software di laporan). | Laporkan statistik $W$, nilai *p*, dan median/IQR [hlm. 159–160]. |
| **Kruskal-Wallis** [hlm. 160–161] | ANOVA satu jalur | $\ge 3$ kelompok saat distribusi jauh dari normal (bila hanya varians tak setara & masih normal $\to$ pilih **ANOVA Welch**, karena Kruskal-Wallis mengubah pertanyaan ke peringkat). | $H = \frac{12}{N(N+1)} \sum_{g=1}^G \frac{R_g^2}{n_g} - 3(N+1)$ (dikoreksi jika ada *ties*). Dibandingkan ke distribusi $\chi^2$ dengan $df = G - 1$. | Post hoc lazim: **uji Dunn** (tidak dibahas rinci di buku) [hlm. 160–161]. |
| **Korelasi Peringkat Spearman** [hlm. 161–162] | Korelasi Pearson | Mengukur kekuatan hubungan dua variabel saat hubungan **tidak lurus (tetapi monoton)**, ada *outlier*, atau minimal satu variabel **ordinal**. | Ubah kedua variabel jadi peringkat, hitung Pearson pada peringkat $\to \rho$ atau $r_s$. Tidak menangkap hubungan non-monoton (mis. bentuk U). | Bandingkan $r$ vs $\rho$: selisih jauh menandakan hubungan melengkung atau ada *outlier* [hlm. 161–162]. |

- **Tiga Hal yang Dikorbankan pada Uji Nonparametrik** [hlm. 162]: (1) *power* sedikit lebih rendah saat data sebenarnya normal (Mann-Whitney memiliki sekitar 95% daya uji $t$ pada data normal); (2) hipotesis tentang distribusi/peringkat kurang tajam dibanding selisih rata-rata bersatuan asli; (3) *confidence interval* lebih jarang diminta/dilaporkan di lapangan (padahal tetap dapat dihitung). Bila tidak ada tanda pelanggaran asumsi, uji parametrik memberi kesimpulan yang lebih tajam [hlm. 162–163].

---

### Bagian V: Uji Hubungan (Bab 18–21)

#### Bab 18: Korelasi [hlm. 165–174]
- **Kovarians & Korelasi Pearson**:
  $$s_{xy} = \frac{\sum_{i=1}^n (x_i - \bar{x})(y_i - \bar{y})}{n - 1}, \quad r = \frac{s_{xy}}{s_x s_y} \in [-1, +1]$$
  $r$ tidak bersatuan; tanda menunjukkan arah, besarnya menunjukkan kedekatan pada **garis lurus** [hlm. 166–168].
- **Patokan Nilai $|r|$** [hlm. 168]: Patokan Cohen (1988) untuk ilmu perilaku: $0{,}10$ kecil, $0{,}30$ sedang, $0{,}50$ besar. (Perincian 5 tingkat buku ajar: $<0{,}10$ dapat diabaikan; $0{,}10\text{–}0{,}29$ lemah; $0{,}30\text{–}0{,}49$ sedang; $0{,}50\text{–}0{,}69$ kuat; $\ge 0{,}70$ sangat kuat).
- **Koefisien Determinasi ($r^2$)**: bagian keragaman satu variabel yang dapat dijelaskan oleh hubungan lurus dengan variabel lainnya ($r = 0{,}50 \to r^2 = 0{,}25$ atau hanya 25%) [hlm. 169].
- **Uji Signifikansi Korelasi**: $H_0: \rho = 0$; $t = r\sqrt{\frac{n - 2}{1 - r^2}}$ dengan $df = n - 2$ [hlm. 169]. Pada $n$ sangat besar ($n = 1.000$), $r$ sangat lemah ($\sim 0{,}062$) pun menjadi signifikan [hlm. 170].
- **Empat Hal yang Tidak Bisa Disimpulkan dari Korelasi** [hlm. 171–172]:
  1. **Korelasi bukan sebab-akibat** (arah bisa terbalik atau ada faktor ketiga).
  2. **Hanya mengukur hubungan lurus** ($r \approx 0$ bisa tetap memiliki hubungan melengkung yang erat).
  3. **Nilai $r$ sama bisa berasal dari bentuk scatter plot sangat berbeda** (kuartet Anscombe, 1973 $\to$ wajib gambar *scatter plot* dulu) [hlm. 171–172].
  4. **Pembatasan rentang (*restriction of range*)**: menyaring sampel ke sebagian rentang nilai biasanya mengecilkan korelasi secara drastis [hlm. 172].

#### Bab 19: Regresi Linier Sederhana [hlm. 175–186]
- **Persamaan Garis Kuadrat Terkecil (*Ordinary Least Squares*)**: $\hat{y} = b_0 + b_1 x$, dipilih agar $\text{JKS} = \sum (y_i - \hat{y}_i)^2$ minimum [hlm. 175–178]:
  $$b_1 = \frac{s_{xy}}{s_x^2} = r\frac{s_y}{s_x}, \quad b_0 = \bar{y} - b_1 \bar{x}$$
- **Evaluasi Model** [hlm. 181–183]:
  - $R^2 = \frac{\text{JKR}}{\text{JKT}}$ (pada regresi sederhana, $R^2 = r^2$) [hlm. 181].
  - *Standard error of the estimate*: $s_e = \sqrt{\frac{\text{JKS}}{n - 2}}$ (jarak khas titik dari garis ramalan) [hlm. 182].
  - *Dua selang berbeda*: **CI untuk rata-rata** kelompok pada $x_0$ ($\text{SE}_{\text{rata-rata}} = s_e \sqrt{\frac{1}{n} + \frac{(x_0-\bar{x})^2}{\sum(x_i-\bar{x})^2}}$) jauh lebih sempit daripada **selang ramalan (*prediction interval*) untuk satu individu baru** ($\text{SE}_{\text{ramalan}} = s_e \sqrt{1 + \frac{1}{n} + \frac{(x_0-\bar{x})^2}{\sum(x_i-\bar{x})^2}}$); keduanya tidak boleh ditukar [hlm. 182–183].
- **Uji Kemiringan**: $H_0: \beta_1 = 0$; $t = \frac{b_1}{\text{SE}_{b_1}}$ ($df = n - 2$, identik dengan $t$ korelasi; $F = t^2$) [hlm. 183–184].
- **Empat Asumsi Regresi** (diperiksa lewat residual): hubungan linier/lurus, residual mendekati normal (plot Q-Q), varians residual tetap (homoskedastisitas), residual saling bebas [hlm. 184].
- **Tiga Batas Penafsiran**: (1) bukan sebab-akibat (gunakan "dikaitkan dengan perbedaan...", bukan "menaikkan..." bila tidak diacak), (2) larangan ekstrapolasi di luar rentang data, (3) kemungkinan variabel tertinggal [hlm. 184].

#### Bab 20: Regresi Linier Berganda [hlm. 187–197]
- **Model**: $\hat{y} = b_0 + b_1 x_1 + b_2 x_2 + \dots + b_k x_k$ [hlm. 188].
- **Koefisien Parsial**: $b_j$ menyatakan hubungan antara $x_j$ dan $y$ **ketika prediktor lain di dalam model ditahan tetap secara linier** ("di antara unit yang nilai prediktor lainnya sama"). Keterangan ini wajib disertakan saat menafsirkan [hlm. 189, 196].
- **Uji $F$ vs Uji $t$**: Uji $F$ ($df_1 = k, df_2 = n - k - 1$) menguji $H_0: \beta_1 = \dots = \beta_k = 0$ secara **bersama-sama**; uji $t$ per baris ($df = n - k - 1$) menguji sumbangan khas tiap prediktor setelah prediktor lain diperhitungkan [hlm. 190].
- **$R^2$ vs $R^2$ Terkoreksi (*Adjusted $R^2$*)**: $R^2$ tidak pernah turun saat prediktor ditambah (meski prediktor acak); perbandingan model memakai $R^2_{\text{terkoreksi}} = 1 - (1 - R^2)\frac{n - 1}{n - k - 1}$ [hlm. 191].
- **Membandingkan Kekuatan Prediktor**: gunakan **koefisien standar ($\beta_j$)**, $\beta_j = b_j \frac{s_{x_j}}{s_y}$ (dalam satuan SD). Batasnya: $\beta_j$ bergantung pada sebaran, ketelitian ukur, dan korelasi antarprediktor pada sampel tersebut, bukan peringkat kepentingan universal [hlm. 191–192].
- **Multikolinearitas & VIF**: Terjadi bila satu prediktor dapat diramalkan baik dari prediktor lain (gejala khas: uji $F$ signifikan, tapi tidak satu pun uji $t$ signifikan) [hlm. 192]. Diukur dengan:
  $$\text{VIF}_j = \frac{1}{1 - R_j^2}$$
  Ambang praktik lazim: **VIF $> 10$ bermasalah** (sebagian penulis memakai **$> 5$**) [hlm. 193]. Solusi: buang salah satu prediktor tumpang tindih atau gabungkan jadi satu indeks; sekadar menambah $n$ tanpa mengubah pola keterkaitan tidak menurunkan VIF [hlm. 193].
- **Empat Pemeriksaan Asumsi Klasik** [hlm. 193–194]:
  1. *Kelurusan hubungan* (plot residual vs $\hat{y}$ tanpa lengkungan).
  2. *Kenormalan residual* (plot Q-Q & Shapiro-Wilk).
  3. *Homoskedastisitas* (plot residual vs $\hat{y}$ tanpa corong + uji **Breusch-Pagan (1979)** dengan $H_0$: varians residual tetap).
  4. *Kebebasan residual* (telaah rancangan; **Durbin-Watson (1951)** bernilai $0\text{–}4$, sekitar $2$ = tak ada autokorelasi—**peringatan penting**: Durbin-Watson **hanya bermakna bila urutan baris punya arti** seperti deret waktu/ruang; pada data lintas-seksi yang diurutkan per kelompok, nilai $1{,}45$ bukan bukti pelanggaran) [hlm. 194–195, 239].
- **Jumlah Prediktor & *Overfitting***: Aturan praktis kasar **10–20 pengamatan per prediktor** (cara lebih tepat: analisis *power*); prediktor harus berdasar teori; waspadai *overfitting* (selisih besar $R^2 - R^2_{\text{terkoreksi}}$, idealnya dicek dengan validasi silang) [hlm. 195].

#### Bab 21: Data Kategorik dan Uji Khi-Kuadrat (Chi-Square) [hlm. 198–207]
Dipakai saat variabel berupa kategori (skala nominal) dan tidak ada rata-rata yang sah dihitung [hlm. 198].
- **Dua Jenis Uji Khi-Kuadrat**:
  1. **Uji Independensi pada Tabel Silang ($b \times k$)** [hlm. 198–202]: $H_0$: kedua variabel saling bebas; $H_1$: kedua variabel berkaitan [hlm. 202].
     - *Frekuensi harapan*: $H_{ij} = \frac{(\text{jumlah baris } i) \times (\text{jumlah kolom } j)}{N}$ [hlm. 199].
     - *Statistik uji*: $\chi^2 = \sum_{\text{semua sel}} \frac{(O - H)^2}{H}$, dengan $df = (b - 1)(k - 1)$ [hlm. 200–201]. Daerah penolakan hanya di sisi kanan [hlm. 202].
     - *Koreksi Yates (tabel $2 \times 2$)*: $\chi^2_{\text{Yates}} = \sum \frac{[\max(0, |O - H| - 0{,}5)]^2}{H}$ (membuat uji lebih konservatif; periksa pengaturan bawaan perangkat lunak dan sebutkan pilihan ini di laporan) [hlm. 203–204].
  2. **Uji Kecocokan (*Goodness-of-Fit*) Satu Variabel** [hlm. 204]: menguji apakah frekuensi teramati satu variabel kategorik cocok dengan proporsi harapan yang ditetapkan di muka; $df = (\text{banyaknya kategori}) - 1$ (berkurang lagi jika ada parameter yang ditaksir dari data) [hlm. 204].
- **Effect Size Data Kategorik** [hlm. 202–203]:
  - **Cramér's V**: $V = \sqrt{\frac{\chi^2}{N \times \min(b - 1, k - 1)}} \in [0, 1]$. Patokan **hanya bila $\min(b-1, k-1) = 1$**: $0{,}10$ kecil, $0{,}30$ sedang, $0{,}50$ besar (pada tabel lebih besar, ambang mengecil) [hlm. 202–203].
  - **Koefisien Phi ($\phi$)**: kasus khusus tabel $2 \times 2$: $\phi = \sqrt{\frac{\chi^2}{N}}$ [hlm. 203].
- **Empat Syarat Wajib Uji Khi-Kuadrat** [hlm. 204–205]:
  1. Pengamatan **saling bebas** (tidak berulang/berklaster).
  2. Setiap pengamatan hanya masuk **satu sel**.
  3. **Aturan Cochran (1954)**: **$\ge 80\%$ sel harus memiliki frekuensi harapan ($H$) $\ge 5$**, dan **tidak ada satu sel pun dengan $H < 1$**. *(Syarat berlaku pada frekuensi **harapan** $H$, bukan frekuensi teramati $O$; sel $O = 0$ tidak otomatis membatalkan uji selama $H$ memenuhi syarat!)*. Jika syarat gagal: tambah data, gunakan metode tabel kecil seperti **uji eksak Fisher** / simulasi, atau gabungkan kategori secara masuk akal dan idealnya ditetapkan sebelum melihat hasil [hlm. 205].
  4. Data berupa **hitungan (cacah)**, bukan persentase atau rata-rata [hlm. 205].
- **Pelajaran Penurunan Skala**: Membandingkan ANOVA pada data asli vs khi-kuadrat setelah variabel terikat diturunkan menjadi 2 kategori membuktikan ANOVA jauh lebih tegas ($p = 6{,}16\times 10^{-11}$ vs $5{,}69\times 10^{-4}$); jangan turunkan variabel angka menjadi kategori kecuali keputusan praktisnya memang bersifat dikotomis (lulus/tidak) [hlm. 205].

---

### Bagian VI: Effect Size, Power, Pelaporan, & Bekal Sidang (Bab 22–24)

#### Bab 22: Effect Size, Power, Pohon Keputusan, & Pelaporan [hlm. 208–220]
- **Pohon Keputusan Memilih Uji yang Tepat** [hlm. 214]:
  1. **Data Kategorik** (1 atau 2 variabel) $\to$ **Uji Khi-Kuadrat** (1 var: uji kecocokan; 2 var: uji independensi; cek syarat Bab 21) [hlm. 214].
  2. **Data Ordinal** $\to$ pilihan berbasis peringkat (Bab 17) sesuai desain: **Mann-Whitney U**, **Wilcoxon**, **Kruskal-Wallis**, atau **Spearman** [hlm. 214].
  3. **Variabel Terikat Angka (Interval/Rasio)** *(cek asumsi Bab 16; bila gagal, ikuti Bab 16.9 / padanan Bab 17)*:
     - *Pertanyaan Perbedaan*:
       - 1 kelompok vs angka acuan $\to$ **Uji $t$ satu sampel** (Bab 13–14)
       - 2 kelompok orang berbeda $\to$ **Uji $t$ sampel bebas** / Welch (Bab 14) atau **Mann-Whitney U** (Bab 17)
       - 1 kelompok diukur 2 kali (sebelum–sesudah) $\to$ **Uji $t$ berpasangan** (Bab 14) atau **Wilcoxon** (Bab 17)
       - $\ge 3$ kelompok $\to$ **ANOVA satu jalur** / Welch (Bab 15) atau **Kruskal-Wallis** (Bab 17)
     - *Pertanyaan Hubungan Antarvariabel*:
       - Kekuatan hubungan 2 variabel $\to$ **Korelasi Pearson** (Bab 18) atau **Spearman** (Bab 17)
       - Ramalan dari 1 prediktor $\to$ **Regresi linier sederhana** (Bab 19)
       - Ramalan dari $\ge 2$ prediktor $\to$ **Regresi linier berganda** (Bab 20)
- **Ringkasan Effect Size & Patokan Praktik** [hlm. 211, 249]:
  - Cohen's $d$ (uji $t$): $0{,}2$ kecil; $0{,}5$ sedang; $0{,}8$ besar (Cohen, 1988).
  - $\eta^2$ & $\omega^2$ (ANOVA): $0{,}01$ kecil; $0{,}06$ sedang; $0{,}14$ besar.
  - Korelasi ($r$): $0{,}10$ kecil; $0{,}30$ sedang; $0{,}50$ besar (Cohen, 1988).
  - Regresi ($R^2$): $0{,}02$ kecil; $0{,}13$ sedang; $0{,}26$ besar.
  - Cramér's $V$ (khi-kuadrat, hanya jika $\min(b-1, k-1)=1$): $0{,}10$ kecil; $0{,}30$ sedang; $0{,}50$ besar.
  - Mann-Whitney ($U / (n_1 n_2)$): $0{,}5$ berarti tidak ada beda.
  - *Catatan*: patokan ini adalah jalan terakhir jika tidak ada pembanding bidang studi; hindari konversi $r$ ke $d$ ($d = 2r/\sqrt{1-r^2}$) jika variabel prediktornya kontinu (rumus hanya sah untuk *point-biserial* dua kelompok berukuran sama) [hlm. 211–212].
- **Analisis Power ($1 - \beta$)** [hlm. 212–213]:
  - Standar lazim Cohen (1988): **$\ge 0{,}80$**.
  - Berguna **sebelum penelitian** untuk menentukan $n$ (contoh uji $t$ dua kelompok, $\alpha=0{,}05$ dua arah, power $0{,}80$: butuh $n = 64$/kelompok untuk $d = 0{,}5$; $n = 26$/kelompok untuk $d = 0{,}8$) [hlm. 212–213].
  - **Hindari** menghitung *observed power* sesudah penelitian memakai *effect size* teramati dari uji yang sama (Hoenig & Heisey, 2001: tidak memberi informasi baru di luar nilai *p*) [hlm. 213].
- **Empat Praktik yang Merusak Arti Nilai *p*** [hlm. 216]:
  1. Mencoba banyak analisis lalu melaporkan yang paling menyenangkan / *p* terkecil (Simmons dkk., 2011).
  2. **HARKing** (Kerr, 1998): menyajikan hipotesis yang dirumuskan setelah melihat data seolah ditetapkan sejak awal.
  3. Menghentikan pengumpulan data (*optional stopping*) begitu $p < 0{,}05$.
  4. Menjalankan banyak uji tanpa penyesuaian kesalahan Tipe I.

---

## 3. Kaidah Pelaporan Hasil Statistika & Penulisan Naskah (Bab 22–24)

### 3.1 Enam Bagian Wajib Pelaporan Hasil Statistik [hlm. 215]
1. **Statistik deskriptif**: $n$, rata-rata ($M$), simpangan baku ($SD$) tiap kelompok (jika distribusi miring/ordinal: median & IQR) [hlm. 215, 230].
2. **Pemeriksaan asumsi**: sebutkan uji (Shapiro-Wilk, Levene, Breusch-Pagan, VIF, pagar outlier) dan hasilnya apa adanya, **termasuk bila kurang memuaskan atau gagal** [hlm. 215, 227].
3. **Hasil uji utama**: nama uji, nilai statistik uji, **derajat bebas ($df$)**, dan nilai *p* [hlm. 215–216].
4. **Effect size**: $d$, $\eta^2$/$\omega^2$, $r^2$, $R^2$, atau Cramér's $V$ beserta tafsiran besarannya [hlm. 215].
5. **Confidence interval**: terutama untuk besaran bersatuan asli (selisih rata-rata, kemiringan regresi) [hlm. 215].
6. **Keterbatasan**: apa yang tidak bisa disimpulkan dari rancangan (kausalitas, generalisasi, pengukuran, *power*, durasi) [hlm. 215–216, 231].

### 3.2 Kebiasaan Penulisan & Kesalahan yang Sering Ditemukan Penguji [hlm. 216, 231, 241]
- Tulis **`p < 0,001`**, **jangan `p = 0,000`** (peluang tidak pernah nol) [hlm. 130, 216, 231].
- Tulis nilai *p* persis jika $\ge 0{,}001$ (mis. `p = 0,032`, lebih informatif daripada `p < 0,05`) [hlm. 216].
- Selalu sertakan derajat bebas, mis. `t(38) = 7,78; p < 0,001; d = 2,46; CI 95% [5,17; 8,80]` atau `F(2; 57) = 36,53; p < 0,001; η² = 0,56` [hlm. 130, 215–216, 231].
- Gunakan dua angka di belakang koma untuk laporan akhir (buku memakai 4 desimal khusus agar pembaca bisa mencocokkan aritmetika) [hlm. 11, 216].
- Tulis **"gagal menolak $H_0$"** atau **"tidak ditemukan bukti yang cukup..."**, **jangan "$H_0$ diterima"** atau **"terbukti tidak ada perbedaan"** [hlm. 120, 123, 216, 231, 241].
- Sebut **arah perbedaan** ("lebih tinggi/rendah"), bukan hanya "berbeda" [hlm. 216].
- Jangan gunakan kata **"berpengaruh"** pada data non-eksperimen (korelasi/regresi tanpa pengacakan); ganti dengan **"berhubungan"** atau **"berkaitan"** [hlm. 225, 231].
- Laporkan **semua uji yang dijalankan**, termasuk yang tidak signifikan [hlm. 216].
- Untuk **data hilang (*missing data*)**: laporkan jumlah, persentase, pola acak/tidaknya, dan cara penanganannya (dibuang seluruhnya, dibuang per analisis, atau imputasi/pengisian) [hlm. 229].
- Untuk **keberadaan *outlier***: telusuri penyebabnya; jika nilai sah dipertahankan/dikeluarkan, jalankan analisis dua kali (dengan dan tanpa *outlier*) dan laporkan keduanya [hlm. 80, 229].

### 3.3 Kerangka Naskah 5 Bab Skripsi/Tesis Kuantitatif [hlm. 222–232]
- **BAB I Pendahuluan**: Latar belakang 4 lapis berbasis data nyata (bukan hanya kutipan teori), rumusan masalah (tiap pertanyaan harus jelas uji jawabannya), tujuan (sejajar rumusan), manfaat (teoretis & praktis), dan batasan penelitian [hlm. 223–224].
- **BAB II Tinjauan Pustaka & Hipotesis**: Definisi konstruk $\to$ teori hubungan $\to$ tabel penelitian terdahulu $\to$ kerangka konsep $\to$ hipotesis bernomor sejajar rumusan masalah [hlm. 224–225].
- **BAB III Metode Penelitian**: Ukuran keberhasilan = keterulangan oleh orang lain. Wajib memuat: (1) desain & penempatan kelompok, (2) populasi, sampel, teknik sampling, & alasan ukuran sampel (termasuk evaluasi *power*), (3) tabel definisi operasional 4 kolom (nama variabel, definisi operasional, satuan, skala), (4) instrumen & uji validitas/reliabilitas, (5) urutan empat tahap analisis data [hlm. 225–226].
- **BAB IV Hasil dan Pembahasan** *(urutan pembuktian tidak boleh dibalik)*: (1) gambaran responden, (2) statistik deskriptif, (3) tabel uji asumsi (termasuk yang mendekati batas atau gagal beserta penanganannya), (4) pengujian hipotesis + *effect size* + CI (pisahkan uji $F$ keseluruhan dan uji $t$ parsial pada regresi berganda), (5) pembahasan (bandingkan dengan teori/studi terdahulu, jelaskan hasil tak terduga, terjemahkan ke arti praktis, sebutkan hasil non-signifikan) [hlm. 226–228, 232].
- **BAB V Simpulan, Keterbatasan, & Saran**: Simpulan menjawab rumusan masalah satu per satu **tanpa angka statistik**; keterbatasan mencakup minimal 4 aspek (rancangan, sampel, pengukuran, *power*/waktu); saran mengalir dari keterbatasan (dipisah saran praktis & saran riset lanjutan) [hlm. 230–231].

### 3.4 Ringkasan Nilai Ambang Praktik yang Sering Ditanyakan di Sidang [hlm. 240–241]

| Ukuran | Ambang Lazim | Rujukan / Status |
| :--- | :--- | :--- |
| Taraf signifikansi ($\alpha$) | $0{,}05$ | Fisher (1925) — kesepakatan praktik [hlm. 117, 240] |
| Alfa Cronbach | $0{,}70$ (awal); $0{,}80$ (dasar); $0{,}90$ (keputusan individu) | Nunnally & Bernstein (1994) [hlm. 52, 240] |
| Korelasi butir-total terkoreksi | $\ge 0{,}30$ | Kesepakatan praktik [hlm. 53, 240] |
| Cohen's $d$ | $0{,}2$ kecil; $0{,}5$ sedang; $0{,}8$ besar | Cohen (1988) [hlm. 211, 241] |
| Eta kuadrat ($\eta^2$) | $0{,}01$ kecil; $0{,}06$ sedang; $0{,}14$ besar | Turunan/kelaziman terkait Cohen (1988) [hlm. 141, 211, 241] |
| Korelasi ($r$) | $0{,}10$ kecil; $0{,}30$ sedang; $0{,}50$ besar | Cohen (1988) [hlm. 168, 241] |
| *Power* ($1 - \beta$) | $\ge 0{,}80$ | Cohen (1988) [hlm. 212, 241] |
| VIF | Bermasalah $> 10$ (sebagian memakai $> 5$) | Kesepakatan praktik [hlm. 193, 241] |
| Skewness & kurtosis berlebih | Wajar antara $-1$ dan $+1$ | Kesepakatan praktik [hlm. 88–89, 241] |
| Frekuensi harapan khi-kuadrat | $\ge 80\%$ sel $\ge 5$, tidak ada sel $< 1$ | Cochran (1954) [hlm. 205, 241] |
| Rasio varians ($s_{\max}^2 / s_{\min}^2$) | $< 4$ | Kesepakatan praktik [hlm. 151, 241] |
