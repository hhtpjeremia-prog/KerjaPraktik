<a name="readme-top"></a>

<!-- PROJECT SHIELDS -->
[![Streamlit App][streamlit-shield]][live-demo-url]
[![Python][python-shield]][python-url]
[![Pandas][pandas-shield]][pandas-url]
[![Hugging Face Dataset][hf-dataset-shield]][hf-dataset-url]
[![Roboflow Dataset][roboflow-shield]][roboflow-url]
[![License][license-shield]][license-url]

<!-- PROJECT HEADER -->
<br />
<div align="center">
  <h2 align="center">Dashboard Pemantauan Lampu Kendaraan Tidak Standar — CCTV ATCS Kab. Bogor</h2>

  <p align="center">
    Dashboard interaktif berbasis <strong>Streamlit</strong> dengan pemutar video <em>real-time synced playback</em>, galeri <em>crop</em> kendaraan (dengan/tanpa masker SAM 2), benchmark evaluasi model <em>Knowledge Distillation</em>, dan ringkasan statistik kuantitatif 5 simpang CCTV ATCS Kabupaten Bogor.
    <br />
    <a href="https://kerja-praktik-mvp.streamlit.app/"><strong>View Live Demo »</strong></a>
    <br />
    <br />
    <a href="https://huggingface.co/datasets/Olannnn/bogor-headlight-overlays">HuggingFace Dataset</a>
    ·
    <a href="https://universe.roboflow.com/hhtpjeremia/anotasi-lampu-kendaraan/dataset/1">Roboflow Dataset (v1)</a>
    ·
    <a href="https://github.com/hhtpjeremia-prog/KerjaPraktik">Main Repository</a>
    ·
    <a href="https://github.com/hhtpjeremia-prog/KerjaPraktik/issues">Report Bug</a>
  </p>
</div>

<!-- TABLE OF CONTENTS -->
<details>
  <summary>Table of Contents</summary>
  <ol>
    <li>
      <a href="#about-the-project">About The Project</a>
      <ul>
        <li><a href="#dual-mode-pipeline-switcher">Dual-Mode Pipeline Switcher</a></li>
        <li><a href="#built-with">Built With</a></li>
      </ul>
    </li>
    <li>
      <a href="#cloud-architecture-rp0">Cloud Architecture (Rp0)</a>
      <ul>
        <li><a href="#huggingface-dataset-video-inventory">HuggingFace Dataset Video Inventory</a></li>
      </ul>
    </li>
    <li>
      <a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#local-run">Local Run</a></li>
      </ul>
    </li>
    <li><a href="#deploying-deploy-branch--secrets">Deploying (`deploy` Branch &amp; Secrets)</a></li>
    <li><a href="#contact">Contact</a></li>
    <li><a href="#acknowledgments">Acknowledgments</a></li>
  </ol>
</details>

<!-- ABOUT THE PROJECT -->
## About The Project

Dashboard ini menyajikan hasil eksperimen Kerja Praktek (KP) Departemen Matematika FSAD ITS Surabaya bersama **Diskominfo Kabupaten Bogor** dalam satu antarmuka web ringan (~9 MB artefak lokal, tanpa dependensi PyTorch/YOLO/SAM2 di runtime cloud). Pemutar video mendukung *real-time synced playback* di mana penghitung kumulatif kendaraan bertambah otomatis saat kendaraan melintasi garis hitung virtual pada layar.

### Peta Arsitektur Folder (Panduan Pembaca Baru)

```text
deploy_streamlit/
├── app.py                   # Entry point tipis (~180 baris): routing 5 halaman & sidebar
├── config.py                # Pusat konstanta: navigasi, GPS 5 kamera, label/warna model, secrets
├── assets/                  # File web murni (tanpa template HTML/CSS/JS raksasa di Python)
│   ├── theme.css            # Tema global Palantir (Light) & Night Mode
│   ├── landing_map.{html,css,js}  # Peta interaktif Leaflet (st.components.v2)
│   ├── player.html          # Pemutar video overlay sinkron + popup bukti crop
│   └── video_wall.html      # Dinding video paralel 2-up / 4-up
├── services/                # Logika data, streaming lokal, dan helper bersama
│   ├── one_shot_data.py     # Pemuat artefak One-Shot (5 kelas)
│   ├── kd_data.py           # Pemuat artefak Teacher v3 + 4 Student KD & statistik
│   ├── loaders.py           # Wrapper cache Streamlit + LocalVideoServer
│   ├── media_server.py      # Server HTTP Range lokal untuk pemutaran offline
│   ├── video_urls.py        # Resolver URL/path video & serializer event timeline
│   └── formatters.py        # Helper konversi aman, angka Indonesia, p-value, label kamera
├── ui/                      # Komponen UI yang dipakai lintas halaman
│   ├── theme.py             # Render theme.css & tabel HTML kontras tinggi
│   ├── charts.py            # Grafik Vega-Lite aman NaN/Inf + warna adaptif Night Mode
│   ├── map_component.py     # Wrapper st.components.v2 untuk peta /0.1
│   ├── video_player.py      # Builder pemutar video dari assets/player.html
│   └── video_wall.py        # Builder dinding video dari assets/video_wall.html
└── pages_view/              # Satu modul per ruang kerja
    ├── landing_view.py      # /0.1 Peta & Ringkasan + Kronologi 2 Okt 2026
    ├── compare_view.py      # /0.2 Multi-Channel Compare (2–4 channel + video wall)
    ├── playback_view.py     # /0.3 Pemantauan Video & Galeri Crop Event
    ├── dataset_view.py      # /0.4 Dataset & Audit (deck 8 tahap)
    ├── stats_quant_view.py  # /0.5 Statistika Inferensial & Prioritas Survei
    ├── stats_kd_view.py     # /0.5 Performa, Kompresi & Bukti Visual Model KD
    └── stats_oneshot_view.py# /0.5 Validasi Holdout One-Shot
```

Alur baca singkat: mulai dari [`app.py`](app.py) → [`config.py`](config.py) → halaman yang ingin dipelajari di `pages_view/`. Semua CSS/HTML/JS berada di `assets/`.

### Dual-Mode Pipeline Switcher

Aplikasi menyediakan pemilih **Pendekatan pipeline** di sidebar untuk beralih antar dua pendekatan penelitian:

1. **NewStyle (5-Kelas SAM2 + ResNet-18):**
   - Membaca artefak ringan di [`artifacts/nb06/`](artifacts/nb06/overlay_manifest.json), [`artifacts/nb04/`](artifacts/nb04/val_metrics.json), [`artifacts/nb05/`](artifacts/nb05/test_metrics.json), dan [`artifacts/attribute_classifier/`](artifacts/attribute_classifier/metrics.json).
   - Menampilkan galeri *crop* kendaraan dengan/tanpa masker segmentasi SAM 2 (`event_crops/` & `event_crops_with_mask/`) serta *stream* 10 video overlay dari root dataset HuggingFace.
2. **Offline Distillation (2-Kelas Teacher v3 vs Student):**
   - Membandingkan **Teacher v3** (`Grounding DINO-tiny`), **Student Baseline** (`YOLO11n`), dan **Student Distilled** (`YOLO11n`) dari `artifacts/revisi_kp/`.
   - Mencakup **Tab 3 — Analisis Kuantitatif & Survei** dari [`artifacts/revisi_kp/nb10_quantitative_stats/`](artifacts/revisi_kp/nb10_quantitative_stats/summary_stats.json) (5.109 trek valid, uji Chi-Square $\chi^2 = 44.73$, Mann-Whitney U, dan peringkat prioritas survei 5 kamera ATCS).
   - Melakukan *stream* 30 video overlay H.264 dari subfolder `revisi_kp/`.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Built With

* [![Streamlit][streamlit-shield]][streamlit-url]
* [![Python][python-shield]][python-url]
* [![Pandas][pandas-shield]][pandas-url]
* [![Pillow][pillow-shield]][pillow-url]
* [![HuggingFace][hf-dataset-shield]][hf-dataset-url]

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- CLOUD ARCHITECTURE -->
## Cloud Architecture (Rp0)

Seluruh deployment dirancang berjalan dengan biaya **Rp0**:

- **Aplikasi & Artefak Ringan (~8–9 MB):** Dihosting pada **Streamlit Community Cloud** lewat orphan branch `deploy` (hanya berisi [`app.py`](app.py), modul pendukung, [`requirements.txt`](requirements.txt) yang ringan: `streamlit`, `pandas`, `pillow`, serta JSON/CSV/thumbnail di `artifacts/`).
- **Video Overlay H.264:** Dihosting terpisah di **HuggingFace Dataset publik** [`Olannnn/bogor-headlight-overlays`](https://huggingface.co/datasets/Olannnn/bogor-headlight-overlays) yang mendukung HTTPS streaming, CORS, dan `HTTP 206 Partial Content` untuk *byte-range seeking* instan.

### HuggingFace Dataset Video Inventory

Total **40 file MP4 H.264** disimpan pada [`Olannnn/bogor-headlight-overlays`](https://huggingface.co/datasets/Olannnn/bogor-headlight-overlays):

1. **10 Video `nb06` (NewStyle — Root Dataset, ~669 MB):**
   - `atcs_bogor-kab-bappenda1_20261002_185759_overlay.mp4`
   - `atcs_bogor-kab-bappenda2_20261002_190817_overlay.mp4`
   - `atcs_bogor-kab-bappenda3_20261002_191842_overlay.mp4`
   - `atcs_bogor-kab-pdam2_20261002_192854_overlay.mp4`
   - `atcs_bogor-kab-pemda2_20261002_193906_overlay.mp4`
   - `without_mask/atcs_bogor-kab-bappenda1_20261002_185759_overlay_without_mask.mp4`
   - `without_mask/atcs_bogor-kab-bappenda2_20261002_190817_overlay_without_mask.mp4`
   - `without_mask/atcs_bogor-kab-bappenda3_20261002_191842_overlay_without_mask.mp4`
   - `without_mask/atcs_bogor-kab-pdam2_20261002_192854_overlay_without_mask.mp4`
   - `without_mask/atcs_bogor-kab-pemda2_20261002_193906_overlay_without_mask.mp4`

2. **30 Video `revisi_kp/` (Offline Distillation — 15 `*_overlay.mp4` + 15 `*_overlay_with_standar.mp4`):**
   - `revisi_kp/teacher_v3/<camera_id>_overlay.mp4` & `<camera_id>_overlay_with_standar.mp4` (`5` kamera — `10` file)
   - `revisi_kp/student_baseline/<camera_id>_overlay.mp4` & `<camera_id>_overlay_with_standar.mp4` (`5` kamera — `10` file)
   - `revisi_kp/student_distilled/<camera_id>_overlay.mp4` & `<camera_id>_overlay_with_standar.mp4` (`5` kamera — `10` file)
   - Kamera: `bogor-kab-bappenda1`, `bogor-kab-bappenda2`, `bogor-kab-bappenda3`, `bogor-kab-pdam2`, `bogor-kab-pemda2`.

URL dasar video publik:
```text
https://huggingface.co/datasets/Olannnn/bogor-headlight-overlays/resolve/main
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- GETTING STARTED -->
## Getting Started

### Prerequisites

* Python **3.10+** (teruji pada Python **3.12**)
* Dependensi ringan pada [`requirements.txt`](requirements.txt) (`streamlit`, `pandas`, `pillow`)

### Local Run

1. Masuk ke folder `deploy_streamlit/` (atau root branch `deploy`) dan pasang dependensi:
   ```sh
   pip install -r requirements.txt
   ```
2. *(Opsional, bila dijalankan dari monorepo `main`)* Sinkronisasi ulang artefak ringan ke `artifacts/` tanpa menyalin file MP4 besar:
   ```sh
   python sync_artifacts.py
   ```
3. Jalankan aplikasi Streamlit:
   ```sh
   streamlit run app.py
   ```
   - Jika `VIDEO_BASE_URL` **tidak** disetel di `.streamlit/secrets.toml`, [`media_server.py`](media_server.py) otomatis menjalankan `LocalVideoServer` (`HTTP 206`) untuk melayani file video lokal.
   - Jika ingin menguji streaming dari HuggingFace secara lokal, salin [`.streamlit/secrets.toml.example`](.streamlit/secrets.toml.example) ke `.streamlit/secrets.toml` (file ini diabaikan oleh [`.gitignore`](.gitignore)).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- DEPLOYING -->
## Deploying (`deploy` Branch & Secrets)

1. **Sinkronisasi Video ke HuggingFace Dataset (`Olannnn/bogor-headlight-overlays`):**
   - Unggah `10` video `nb06` ke root dataset (gunakan `HF_HUB_DISABLE_XET=1` di Windows jika transfer Xet tersendat):
     ```powershell
     $env:HF_HUB_DISABLE_XET="1"
     $env:HF_HUB_ENABLE_HF_TRANSFER="0"
     hf auth login
     hf upload Olannnn/bogor-headlight-overlays "<path-ke-nb06-overlays_browser>" . --repo-type dataset
     ```
   - Untuk `30` video `revisi_kp/`, jalankan helper `Knowledge-DistillationMethods/scripts/upload_revisi_kp_hf.ps1` dari monorepo `main`.
2. **Orphan Branch `deploy` di `hhtpjeremia-prog/KerjaPraktik`:**
   - Branch `deploy` hanya berisi isi direktori `deploy_streamlit/` (termasuk [`app.py`](app.py), [`requirements.txt`](requirements.txt), [`data.py`](data.py), [`revisi_kp_data.py`](revisi_kp_data.py), [`revisi_kp_view.py`](revisi_kp_view.py), [`media_server.py`](media_server.py), [`.streamlit/config.toml`](.streamlit/config.toml), dan `artifacts/`), bebas dari `requirements.txt` PyTorch/CUDA milik branch `main`.
3. **Konfigurasi Streamlit Community Cloud:**
   - Buka [share.streamlit.io](https://share.streamlit.io) → **Create app** → pilih repo `hhtpjeremia-prog/KerjaPraktik`.
   - **Branch:** `deploy`
   - **Main file path:** `app.py`
   - **Advanced settings → Secrets** (lihat [`.streamlit/secrets.toml.example`](.streamlit/secrets.toml.example)):
     ```toml
     VIDEO_BASE_URL = "https://huggingface.co/datasets/Olannnn/bogor-headlight-overlays/resolve/main"
     ```
   - Klik **Deploy** → live di [`https://kerja-praktik-mvp.streamlit.app/`](https://kerja-praktik-mvp.streamlit.app/).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- CONTACT -->
## Contact

**Jeremia Hasiholan Hutapea** — NRP `5002231171`  
Program Studi Sarjana Departemen Matematika, FSAD — Institut Teknologi Sepuluh Nopember (ITS) Surabaya  
Mitra Kerja Praktek: Dinas Komunikasi dan Informatika (Diskominfo) Kabupaten Bogor (Bidang Persandian dan Statistik)

* Live Dashboard: [https://kerja-praktik-mvp.streamlit.app/](https://kerja-praktik-mvp.streamlit.app/)
* Main Repository: [https://github.com/hhtpjeremia-prog/KerjaPraktik](https://github.com/hhtpjeremia-prog/KerjaPraktik)

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- ACKNOWLEDGMENTS -->
## Acknowledgments

* [Streamlit Community Cloud](https://streamlit.io/cloud) — hosting dashboard gratis
* [Hugging Face Datasets](https://huggingface.co/datasets/Olannnn/bogor-headlight-overlays) — hosting & HTTP 206 video streaming gratis
* [Diskominfo Kabupaten Bogor](https://diskominfo.bogorkab.go.id/) — penyedia akses video ATCS & mitra Kerja Praktek
* [Departemen Matematika FSAD ITS](https://www.its.ac.id/matematika/) — pembimbingan akademik Kerja Praktek
* [Best-README-Template](https://github.com/othneildrew/Best-README-Template) — referensi struktur README
* [Leaflet](https://leafletjs.com/) (`BSD-2-Clause`), [OpenStreetMap](https://www.openstreetmap.org/copyright) (`ODbL`), & Esri World Light Gray Canvas — peta interaktif default tanpa API key (opsional [CARTO Basemaps](https://carto.com/basemaps/apikey) via secret `CARTO_API_KEY`)
* [VoltAgent/awesome-design-md](https://github.com/VoltAgent/awesome-design-md) (`design-md/palantir`, `design-md/mckinsey`) & [miqdadbadjuber/anti-slop](https://github.com/miqdadbadjuber/anti-slop) — referensi sistem desain dan audit UI
* [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO), [ByteTrack](https://github.com/ifzhang/ByteTrack), [SAM 2](https://github.com/facebookresearch/segment-anything-2), dan [PyTorch](https://pytorch.org/) — lihat daftar lengkap di [`CREDITS.md`](CREDITS.md)

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- MARKDOWN LINKS & IMAGES -->
[streamlit-shield]: https://img.shields.io/badge/Streamlit-Live_Demo-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white
[live-demo-url]: https://kerja-praktik-mvp.streamlit.app/
[streamlit-url]: https://streamlit.io/
[python-shield]: https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white
[python-url]: https://www.python.org/
[pandas-shield]: https://img.shields.io/badge/Pandas-2.2+-150458?style=for-the-badge&logo=pandas&logoColor=white
[pandas-url]: https://pandas.pydata.org/
[pillow-shield]: https://img.shields.io/badge/Pillow-10.0+-8CAAE6?style=for-the-badge&logo=python&logoColor=white
[pillow-url]: https://python-pillow.org/
[hf-dataset-shield]: https://img.shields.io/badge/HuggingFace-40_H.264_Videos-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black
[hf-dataset-url]: https://huggingface.co/datasets/Olannnn/bogor-headlight-overlays
[roboflow-shield]: https://img.shields.io/badge/Roboflow-Dataset_v1-6706CE?style=for-the-badge&logo=roboflow&logoColor=white
[roboflow-url]: https://universe.roboflow.com/hhtpjeremia/anotasi-lampu-kendaraan/dataset/1
[license-shield]: https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge
[license-url]: https://github.com/hhtpjeremia-prog/KerjaPraktik/blob/main/LICENSE
