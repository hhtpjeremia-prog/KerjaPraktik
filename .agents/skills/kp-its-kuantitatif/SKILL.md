---
name: kp-its-kuantitatif
description: Panduan penulisan, revisi, dan audit naskah LaTeX Kerja Praktek Matematika ITS (FormatBaru A5) untuk proyek dataset CCTV ATCS & analisis kuantitatif Diskominfo Kab. Bogor.
---

# Panduan Penulisan dan Audit Naskah KP Matematika ITS (`Revisi-KP`)

Gunakan keterampilan ini saat menyusun, merevisi, menyinkronkan, atau memeriksa naskah LaTeX Kerja Praktek (KP) subbab demi subbab pada repositori `Revisi-KP` dengan mengikuti seluruh ketentuan di bawah.

## 1. Konteks Penelitian

1. **Identitas Penulis & Mitra**: Jeremia Hasiholan Hutapea (NRP `5002231171`), Program Studi Sarjana Departemen Matematika, Fakultas Sains dan Analitika Data (FSAD), Institut Teknologi Sepuluh Nopember (ITS) Surabaya. Pelaksanaan KP bertempat di **Dinas Komunikasi dan Informatika (Diskominfo) Kabupaten Bogor, Bidang Persandian dan Statistik** (fase *on-site* 13 Juli–31 Agustus 2026; akuisisi video ATCS pada 2 Oktober 2026 pukul 18.57–19.44 WIB).
2. **Desain Dual-Pilar Proyek**:
   - **Pilar A — Penyusunan Dataset Teraudit**: transformasi `67.790` *frame* video mentah (`25 fps`, `2.713,6` detik dari 5 kamera ATCS: Simpang Bappenda 1, Simpang Bappenda 3, Simpang Pemda 2, Simpang Bappenda 2, dan Simpang PDAM 2) menjadi **`1.790` *frame* teraudit** (`97,4%` reduksi redundansi) berisi **`16.894` *bounding box*** (`10.306` `Standar` dan `6.588` `TidakStandar`; `PantulanCahaya` diperlakukan sebagai latar belakang negatif tanpa kotak YOLO). Proses ini menerapkan *camera-disjoint split* (`1.191` *Train*, `345` *Validasi*, `254` *Test*), penyaringan `Gap Min` sebelum *Polygon ROI* (`640 px` *aspect-preserving*), deduplikasi berjenjang `dHash 8×9 int16` dan `SSIM 160×120` (kernel Gaussian `11×11`, $\sigma = 1{,}5$), `manual_override`, serta anotasi 3 gelombang **`Wave 0/1/2` HITL** (*Test* `254` *frame* / `2.153` kotak berasal dari Wave 0 manual murni).
   - **Pilar B — Analisis Kuantitatif & Statistika di 5 Titik CCTV**: pemodelan dan perbandingan detektor (*Teacher v3* `Grounding DINO-tiny`, *Student Baseline* `YOLO11n`, dan *Student Distilled* `YOLO11n` distilasi luring), pelacakan multi-objek `BYTETracker` dengan `track_id` unik lintas-garis (*virtual gate* terkalibrasi) di 5 titik CCTV, Uji *Chi-Square* independensi proporsi `Standar` vs `TidakStandar` antar-5 titik, perhitungan *Exposure Density* ($E_i$) disertai Uji *Mann-Whitney U* antara kelompok `TidakStandar` vs `Standar`, estimasi kecepatan relatif berbasis *virtual gate* terkalibrasi, serta validasi kinerja detektor dan pelacakan terhadap himpunan *Test* manual murni.
3. **Batasan Klaim Ketat (Larangan Overclaiming)**:
   - **Dilarang keras mengklaim `"pertumbuhan"`**, tren peningkatan/penurunan jangka panjang, atau frekuensi pelanggaran populasi harian dari data rekaman 1 malam berdurasi `~10` menit per kamera (`313,6` detik pada Simpang Pemda 2).
   - **Dilarang mengklaim hubungan sebab-akibat (*kausalitas*)** antara lampu tidak standar dengan balap liar atau kecelakaan lalu lintas; isu lokal di Kabupaten Bogor hanya dibingkai secara etis sebagai **motivasi kebijakan (*policy motivation*)** dan **skrining peringatan dini (*early-warning screening*)**.
   - **Dilarang mengklaim generalisasi geografis murni** antarkecamatan berjauhan (karena koordinat Bappenda 1, Bappenda 2, dan Bappenda 3 berimpit serta perekaman berlangsung berurutan) ataupun memosisikan detektor visual sebagai alat ukur fotometri bersertifikat untuk penindakan tilang langsung.

## 2. Cara Kerja

1. **Single Source of Truth**: naskah utama dikelola dalam proyek LaTeX `FormatBaru` (`Laporan_KP_Jeremia/FormatLaporan/FormatBaru/` atau berkas LaTeX utama `Kerja_Praktek.tex` beserta pecahan babnya di `Laporan_KP_Jeremia/`). Jangan membuat duplikat naskah yang terpisah dari alur kompilasi utama kecuali diminta secara eksplisit.
2. **Inspeksi Sebelum Sunting**: selalu baca versi terbaru berkas `.tex` target sebelum menyunting. Jangan mengubah bagian yang tidak diminta; apabila ditemukan ketidakkonsistenan di bagian lain, laporkan terlebih dahulu.
3. **Verifikasi Angka dari Keluaran Aktual**: setiap angka, persentase, jumlah *frame*/*bounding box*, metrik model, dan nilai-$p$ statistik di naskah wajib dicocokkan langsung dengan keluaran skrip Python, CSV, JSON, dan manifest di repositori (antara lain `outputs/nb09_bytetrack/comparison_summary.json`, `outputs/ablation/shared_split_hitl_v2_1191_345_254/ablation_summary.json`, `outputs/ablation/ablation_summary.json`, serta `Laporan_KP_Jeremia/datasets/dataset_bundle_manifest.json`). Jika ada angka yang tidak cocok atau belum tersedia, laporkan alih-alih menebak.
4. **Verifikasi Sitasi**: setiap kutipan wajib diverifikasi dari PDF rujukan asli atau entri sah pada `files/daftarPustaka.bib`. Dilarang mengarang sitasi, tahun terbit, atau isi kutipan.
5. **Perlindungan Kode Analisis**: minta persetujuan pengguna terlebih dahulu sebelum mengubah skrip atau *notebook* analisis (`src/`, `scripts/`, `notebooks/`).
6. **Sinkronisasi Terminologi Slide-Deck-v21**: pastikan seluruh uraian dataset menggunakan terminologi **`Wave 0/1/2` HITL** secara konsisten serta menyertakan 3 keterbatasan metodologis dan temuan *Class Prior Shift*.

## 3. Gaya Bahasa

1. Gunakan **bahasa Indonesia baku, akademis, ringkas, dan langsung pada pokok persoalan**; hindari ungkapan bombastis atau bertele-tele.
2. Utamakan **kalimat pasif** untuk tindakan penulis atau sistem (contoh: *"Rekaman diakuisisi..."*, *"Pengujian dilakukan..."*).
3. Kalimat **tidak boleh diawali angka, simbol, atau singkatan**; dahului dengan kata benda pengantar seperti *"Nilai"*, *"Sebanyak"*, *"Persamaan"*, *"Tabel"*, *"Gambar"*, *"Model"*, atau *"Hipotesis"*.
4. Tulis kepanjangan singkatan **hanya satu kali** pada kemunculan pertama di tubuh naskah.
5. Cetak miring istilah asing yang tidak diterjemahkan memakai `\textit{...}` (contoh: `\textit{camera-disjoint split}`, `\textit{Class Prior Shift}`).
6. Hindari kalimat atau paragraf penutup pengisi (*filler*) di akhir subbab maupun kalimat penegasan ulang yang klise.
7. Gunakan rincian bernomor atau berhuruf (`enumerate`), bukan *bullet*, dan jaga kesinambungan logis antarparagraf.

## 4. Format Dokumen & Rujukan

1. **Kelas & Tata Letak (`FormatBaru`)**: gunakan `\documentclass{files/KP-ITS}` (kertas A5 `148 mm × 210 mm`, `11pt`, spasi tunggal `\setstretch{1}`, margin dalam `2,5 cm`, luar `2 cm`, atas/bawah `2,5 cm`, indentasi paragraf `\setlength{\parindent}{1cm}`, `fancyhdr`, dan paket `caption` dengan `labelsep=quad`).
2. **Penomoran & Rujukan Internal**: persamaan, tabel, gambar, dan definisi/teorema bernomor per bab (`(3.1)`, `Tabel 4.1`, `Gambar 3.2`). Letakkan `\caption` **di atas tabel** dan **di bawah gambar**. Pemanggilan rujukan di teks wajib diawali label jenisnya (`Subbab~3.2`, `Persamaan~\eqref{eq:...}`, `Tabel~\ref{tab:...}`, `Gambar~\ref{fig:...}`).
3. **Persamaan & Keterangan Simbol**: tulis persamaan dengan lingkungan matematika LaTeX (`equation` / `align`) dan beri nomor hanya jika dirujuk. Keterangan simbol memakai format `"dengan"` lalu daftar simbol dan artinya tanpa kalimat pengantar berlebihan.
4. **Aturan Sampul**: `\Cover` hanya menampilkan `figs/logoITSBiru.png`, sedangkan `\LembarJudul` dan `\TitlePage` hanya menampilkan `figs/logoITS`. **Dilarang keras** menambahkan logo perusahaan atau instansi mitra pada sampul maupun lembar judul. Laporan KP tidak memerlukan Abstrak/Abstract.
5. **Sitasi `itsbib`**: gunakan `\bibliographystyle{files/itsbib}` dan `\bibliography{files/daftarPustaka}` melalui `\DaftarPustaka`. Pakai `\cite{kunci}` untuk sitasi di dalam kurung/akhir kalimat dan `\citet{kunci}` untuk sitasi naratif di dalam kalimat. Setiap entri yang dikutip harus tercantum pada `files/daftarPustaka.bib`, dan sebaliknya.

## 5. Notasi Seragam

1. **Notasi Pilar A (Dataset & Pengolahan Citra)**:
   - $I$ : citra atau *frame* video CCTV ATCS
   - $\mathrm{ROI}$ : poligon wilayah pengamatan badan jalan dengan ukuran potongan normalisasi $(W, H)$
   - $\Delta$ : selisih indeks *frame* kandidat terhadap *frame* acuan ($\Delta t = 0{,}04$ detik pada `25 fps`)
   - $d_H(h_a, h_b)$ : jarak Hamming antara dua kode *dHash* 64-bit dari citra abu-abu $8 \times 9$ bertipe `int16`
   - $\mathrm{SSIM}(X, Y)$ : indeks kemiripan struktural pada citra $160 \times 120$ dengan kernel Gaussian $11 \times 11$ ($\sigma = 1{,}5$), konstanta stabilisator $C_1 = 6{,}50$ dan $C_2 = 58{,}52$
   - $\sigma$ : simpangan baku kernel Gaussian ($\sigma = 1{,}5$ piksel; aturan $3\sigma$ menghasilkan jari-jari $r = 5$)
   - $\mathcal{C}_{\mathrm{train}}, \mathcal{C}_{\mathrm{val}}, \mathcal{C}_{\mathrm{test}}$ : himpunan aliran kamera pada partisi *Train*, *Validasi*, dan *Test*
   - $(x_c, y_c, w, h) \in [0, 1]^4$ : koordinat pusat dan dimensi *bounding box* YOLO ternormalisasi
2. **Notasi Pilar B (Pelacakan & Statistika)**:
   - $n$ : banyaknya unit pengamatan atau lintasan (`track_id` unik / sampel)
   - $k$ : banyaknya kelompok/titik kamera ($k = 5$) atau kategori kelas
   - $\chi^2$ : statistik uji *Chi-Square* independensi proporsi antar-5 titik CCTV
   - $U$ : statistik uji nonparametrik *Mann-Whitney U* untuk membandingkan distribusi `TidakStandar` vs `Standar`
   - $\alpha$ : taraf signifikansi pengujian hipotesis (baku $\alpha = 0{,}05$)
   - $p\text{-value}$ : peluang teramatinya statistik uji seekstrem atau lebih ekstrem apabila hipotesis nol benar
   - $E_i$ : *Exposure Density* pada unit pengamatan ke-$i$
   - $\Delta t_i$ : selang waktu keberadaan atau durasi lintas *virtual gate* objek ke-$i$

## 6. Basis Pengetahuan (`references/`)

Terapkan *progressive disclosure*: baca berkas rujukan di `references/` sesuai subbab yang sedang dikerjakan atau diaudit:

1. [references/konsep_statistika_riset_kuantitatif.md](references/konsep_statistika_riset_kuantitatif.md) — rujukan teori dan kaidah riset kuantitatif: skala pengukuran, perumusan hipotesis, pemilihan uji (*Chi-Square*, *Mann-Whitney U*), pemeriksaan asumsi, *effect size*, serta pencegahan HARKing dan klaim kausalitas semu.
2. [references/visual_concept_statistics.md](references/visual_concept_statistics.md) — rujukan ringkas konsep statistika visual, rumus deskriptif, probabilitas, distribusi, uji parametrik/nonparametrik, metrik evaluasi, dan cuplikan kode Python (`scipy.stats`, `statsmodels`, `scikit-learn`).
3. [references/format_baru_dan_sinkronisasi_slide.md](references/format_baru_dan_sinkronisasi_slide.md) — rujukan konvensi teknis LaTeX `FormatBaru` (`KP-ITS.cls`, `Kerja_Praktek.tex`, `daftarPustaka.bib`), pemetaan `BAB 1`–`BAB 5`, pembingkaian etis Bab 1, dan seluruh angka/metodologi terverifikasi dari Slide-Deck-v21.
