# Credits & Open-Source Attribution

Proyek ini memanfaatkan berbagai pustaka, model, spesifikasi desain, dan layanan peta sumber terbuka. Daftar atribusi berikut dicantumkan sesuai ketentuan lisensi masing-masing proyek.

## 1. Peta & Data Geospasial
- **[Leaflet](https://leafletjs.com/) (`v1.9.4`)** — pustaka peta interaktif JavaScript (lisensi **BSD-2-Clause**).
- **[OpenStreetMap](https://www.openstreetmap.org/copyright) contributors** — data dasar geospasial jalan dan wilayah (lisensi **ODbL**).
- **Esri World Light Gray Canvas** (`World_Light_Gray_Base` & `World_Light_Gray_Reference`) — tile peta default tanpa API key (`Tiles © Esri — Esri, HERE, Garmin, OpenStreetMap contributors`).
- **[CARTO Basemaps](https://carto.com/basemaps/apikey)** — tile peta opsional *Positron* bila `CARTO_API_KEY` diisi di environment/Streamlit Secrets (gratis untuk non-komersial hingga 5 juta request/bulan).

## 2. Sistem Desain & Standar UI
- **[VoltAgent/awesome-design-md](https://github.com/VoltAgent/awesome-design-md)** — referensi analisis sistem desain:
  - `design-md/palantir` (`analyzedBy: getdesign.md`, `license: getdesign.md License — https://getdesign.md/license`) untuk dashboard (`deploy_streamlit/DESIGN.md`). Tidak berafiliasi dengan Palantir Technologies.
  - `design-md/mckinsey` (`analyzedBy: getdesign.md`, `source: https://getdesign.md/design-md/mckinsey`, `license: getdesign.md License — https://getdesign.md/license`) untuk panduan presentasi (`Laporan_KP_Jeremia/presentasi/DESIGN_PPT.md`). Tidak berafiliasi dengan McKinsey & Company.
- **[miqdadbadjuber/anti-slop](https://github.com/miqdadbadjuber/anti-slop)** — panduan audit kualitas UI, aksesibilitas, dan kebersihan komentar kode.

## 3. Model Computer Vision, Tracking & Machine Learning
- **[Ultralytics YOLO11](https://github.com/ultralytics/ultralytics)** — arsitektur Student `YOLO11n` untuk deteksi objek kendaraan/lampu.
- **[Grounding DINO](https://github.com/IDEA-Research/GroundingDINO)** (IDEA-Research) — arsitektur Teacher (`grounding-dino-tiny`) untuk proposal pseudo-label dan *Knowledge Distillation* (lisensi **Apache-2.0**).
- **[ByteTrack](https://github.com/ifzhang/ByteTrack)** — algoritma *multi-object tracking* asosiasi lintasan (lisensi **MIT**).
- **[SAM 2](https://github.com/facebookresearch/segment-anything-2)** (Meta AI) — segmentasi masker pada jalur *One-Shot Pseudo-Labeling* (lisensi **Apache-2.0**).
- **[PyTorch / Torchvision](https://pytorch.org/)** — *framework* pelatihan dan klasifier `ResNet-18` (lisensi **BSD-3-Clause**).
- **[Hugging Face Transformers & Hub](https://huggingface.co/)** — inferensi `Grounding DINO` dan hosting video overlay publik (`Olannnn/bogor-headlight-overlays`).

## 4. Dashboard, Pengolahan Data & Media
- **[Streamlit](https://streamlit.io/)** — *framework* web dashboard interaktif (lisensi **Apache-2.0**).
- **[Vega-Lite](https://vega.github.io/vega-lite/) / Altair** — visualisasi grafik deklaratif (lisensi **BSD-3-Clause**).
- **[Pandas](https://pandas.pydata.org/)**, **[NumPy](https://numpy.org/)**, **[SciPy](https://scipy.org/)**, **[Pillow](https://python-pillow.org/)**, dan **[OpenCV](https://opencv.org/)** — manipulasi data, uji statistika, dan pemrosesan citra.
- **[FFmpeg](https://ffmpeg.org/) & [`imageio-ffmpeg`](https://github.com/imageio/imageio-ffmpeg)** — kompresi dan optimasi H.264 `faststart` untuk streaming web.

## 5. Data Lokal
- Rekaman uji coba CCTV ATCS **Dinas Perhubungan Kabupaten Bogor** yang diperoleh melalui koordinasi Kerja Praktek di **Dinas Komunikasi dan Informatika (Diskominfo) Kabupaten Bogor** untuk keperluan penelitian akademik Departemen Matematika FSAD ITS Surabaya.
