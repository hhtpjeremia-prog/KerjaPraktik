<a name="readme-top"></a>

<!-- PROJECT SHIELDS -->
[![License][license-shield]][license-url]
[![Python][python-shield]][python-url]
[![PyTorch][pytorch-shield]][pytorch-url]
[![Ultralytics][yolo-shield]][yolo-url]
[![Streamlit][streamlit-shield]][streamlit-url]
[![Roboflow Dataset][roboflow-shield]][roboflow-url]

<!-- PROJECT HEADER -->
<br />
<div align="center">
  <h2 align="center">KerjaPraktek — Deteksi Lampu Kendaraan Tidak Standar (CCTV ATCS Kab. Bogor)</h2>

  <p align="center">
    Monorepo terpadu untuk akuisisi dataset CCTV ATCS teraudit, deteksi objek berbasis <em>One-Shot Pseudo-Labeling</em> (<code>NewStyle</code>) &amp; <em>3-Wave HITL + Offline Knowledge Distillation</em> (<code>Revisi-KP</code>), pelacakan multi-objek <code>ByteTrack</code>, analisis statistika kuantitatif 5 simpang, serta dashboard interaktif Streamlit.
    <br />
    <a href="notebooks/NB_EndToEnd_Master.ipynb"><strong>Explore Master Notebook »</strong></a>
    <br />
    <br />
    <a href="deploy_streamlit/README.md">Streamlit Dashboard</a>
    ·
    <a href="docs/ARCHITECTURE.md">Architecture Docs</a>
    ·
    <a href="Laporan_KP_Jeremia/Kerja_Praktek_EndToEnd.pdf">Laporan End-to-End (PDF)</a>
    ·
    <a href="Laporan_KP_Jeremia/Kerja_Praktek_Dataset.pdf">Laporan Dataset (PDF)</a>
    ·
    <a href="https://universe.roboflow.com/hhtpjeremia/anotasi-lampu-kendaraan/dataset/1">Roboflow Dataset (v1)</a>
  </p>
</div>

<!-- TABLE OF CONTENTS -->
<details>
  <summary>Table of Contents</summary>
  <ol>
    <li>
      <a href="#about-the-project">About The Project</a>
      <ul>
        <li><a href="#dual-pipeline-overview">Dual-Pipeline Overview</a></li>
        <li><a href="#verified-benchmark-5-model-split-test-254-frames">Verified Benchmark: 5-Model Split Test</a></li>
        <li><a href="#verified-5-cctv-quantitative-statistics--survey-priority">Verified 5-CCTV Quantitative Statistics</a></li>
        <li><a href="#built-with">Built With</a></li>
      </ul>
    </li>
    <li><a href="#monorepo-structure">Monorepo Structure</a></li>
    <li>
      <a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#installation">Installation</a></li>
      </ul>
    </li>
    <li><a href="#usage">Usage</a></li>
    <li><a href="#roadmap">Roadmap</a></li>
    <li><a href="#contributing">Contributing</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#contact">Contact</a></li>
    <li><a href="#acknowledgments">Acknowledgments</a></li>
  </ol>
</details>

<!-- ABOUT THE PROJECT -->
## About The Project

Repositori **`KerjaPraktek`** menyatukan seluruh artefak penelitian Kerja Praktek (KP) Departemen Matematika, Fakultas Sains dan Analitika Data (FSAD), Institut Teknologi Sepuluh Nopember (ITS) Surabaya bersama mitra **Dinas Komunikasi dan Informatika (Diskominfo) Kabupaten Bogor**.

### Dual-Pipeline Overview

1. **Bagian I — Akuisisi & Pre-Filtering Bersama (`Tahap 0–2`)**:
   - **HLS Scraping** 5 kamera ATCS malam hari (`2 Oktober 2026`, `18.57–19.44 WIB`): **67.790 frame** mentah (`25 fps`, total `2.713,6` detik) dari `Simpang Bappenda 1`, `Simpang Bappenda 3` (`train`), `Simpang Pemda 2` (`val`), serta `Simpang Bappenda 2` dan `Simpang PDAM 2` (`test`).
   - **Polygon ROI & Camera-Disjoint Split**: Pemotongan poligon badan jalan terkalibrasi (`640 px` *aspect-preserving*) dengan pemisahan ketat antarkamera untuk mencegah *data leakage*.
   - **Temporal Gap & Deduplikasi Berjenjang**: Penyaringan `Gap Min = 30` frame, `dHash 8×9 int16` (`Hamming <= 4`), `SSIM 160×120` kernel Gaussian `11×11` ($\sigma = 1{,}5$), `manual_override` / `protected_stems`, serta ekstraksi proksi fotometrik 5-kanal `(R, G, B, Y, S)`.

2. **Pipeline A (`NewStyle` — `pseudo-labelingMethods/`, 13 Notebook, 5 Kelas)**:
   - *One-Shot Pseudo-Labeling* dengan taksonomi 5 kelas (`MobilStandar`, `MobilTidakStandar`, `MotorStandar`, `MotorTidakStandar`, `PantulanCahaya`).
   - Menggunakan **Grounding DINO → Grounded SAM 2 (`facebook/sam2.1-hiera-tiny`, 16.979 masker) → YOLO11n (5 kelas) + ResNet-18 Multi-Modal Fusion (`77` fitur numerik + E-Means, test accuracy `0.6727`, macro F1 `0.6038`) → ByteTrack + SAM 2 Overlay** (`753` *test crossings*).

3. **Pipeline B (`Revisi-KP` — `Knowledge-DistillationMethods/`, 19 Notebook + `scripts/01..15`, 2 Kelas)**:
   - Penyederhanaan taksonomi menjadi **2 kelas aktif** (`Standar`, `TidakStandar`; `PantulanCahaya` diperlakukan sebagai *negative background* dan diaudit lewat *Reflection-FP Rate*).
   - **3-Wave Human-in-the-Loop (`Wave 0/1/2` HITL)** mereduksi `67.790` frame mentah menjadi **1.790 frame teraudit** (`97,4%` reduksi redundansi) dengan **16.894 bounding box** (`10.306` `Standar`, `6.588` `TidakStandar`; *split*: `1.191` Train / `345` Val / `254` Test murni Wave 0).
   - **Offline Teacher → Student Knowledge Distillation**: Caching *logits* & fitur multi-skala `P3/P4/P5` (`fp16`) dari **Teacher v3 (`Grounding DINO-tiny`)** untuk melatih **Student `YOLO11n`** ringan (`5,25 MB`, `~69 FPS`) tanpa beban SAM 2 / ResNet saat inferensi.

### Verified Benchmark: 5-Model Split Test (254 Frames)

Evaluasi terpadu pada himpunan holdout **Split Test** (`254` frame beku, `2.153` bounding box manual murni; sumber: `Knowledge-DistillationMethods/outputs/ablation/shared_split_hitl_v2_feature_only_kd/evaluation_summary.json`):

| Model | mAP@50 | mAP@50–95 | Precision | Recall | Macro F1 | FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Student Baseline** (`YOLO11n`, Cosine 60-ep) | **0.3646** | 0.1992 | 0.5793 | 0.5001 | 0.4553 | 52.81 |
| **Student Distilled Response-Only** (`YOLO11n`) | **0.3662** | 0.2149 | 0.6070 | 0.4879 | 0.4401 | 42.84 |
| **Student Distilled Feature-Only** (`YOLO11n`) | **0.3396** | 0.2038 | 0.4735 | 0.4992 | 0.4040 | 72.67 |
| **Student Distilled Hybrid Feature+Response** (`YOLO11n`) | **0.4232** | **0.2412** | 0.5848 | **0.5403** | **0.4631** | **69.03** |
| **Teacher v3** (`Grounding DINO-tiny`) | **0.4518** | — | 0.6371 | 0.5620 | 0.5532 | 3.86 |

> **Sorotan:** **Hybrid Feature + Response KD** meningkatkan `mAP@50` Student sebesar **+5,86 poin** (`0.3646 → 0.4232`), mempertahankan kecepatan inferensi real-time **`69.03` FPS** (`~17.9×` lebih cepat daripada Teacher v3 pada `3.86` FPS). Pada komparasi **ByteTrack** 5 kamera (`Knowledge-DistillationMethods/outputs/nb09_bytetrack/comparison_summary.json`), *Student Distilled* mencatat **`69.75` FPS** dengan *temporal agreement precision* **`0.8374`** (`412` total *crossings*, `118` pada *split test*).

### Verified 5-CCTV Quantitative Statistics & Survey Priority

Analisis nonparametrik lintas 5 titik CCTV ATCS (`Knowledge-DistillationMethods/scripts/run_quantitative_stats.py` → `Knowledge-DistillationMethods/outputs/nb10_quantitative_stats/summary_stats.json`):

- **Total Lintasan Valid (`track_id` unik)**: **`5,109`** trek (`3,784` `Standar` + `1,325` `TidakStandar` = **`25.93%`** `TidakStandar`, 95% Wilson CI `[24.75%, 27.15%]`) dari `33,895` frame *strided* (`45.23` menit total).
- **Uji Chi-Square Independensi Antar-5 Kamera**: **$\chi^2 = 44.73$** (`44.7276`, `df = 4`, $p = 4.53 \times 10^{-9}$, Cramér's $V = 0.0936$).
- **Uji Mann-Whitney U (`TidakStandar` vs `Standar`)**: *Exposure density* mean $p = 0.0060$ (`median 13.50 vs 12.52`); kecepatan relatif normalisasi $p = 0.0080$ (`median 0.1807 vs 0.1653 norm/s`).
- **Survey Priority Ranking**: **`#1 Pemda 2`** (`bogor-kab-pemda2`, skor komposit `0.9422`, `29.26%` `TidakStandar`, laju `76.91` `TidakStandar`/menit), disusul `#2 Bappenda 3` (`0.4400`), `#3 Bappenda 2` (`0.3978`), `#4 Bappenda 1` (`0.3480`), dan `#5 PDAM 2` (`0.1922`).

> **Batasan Metodologis:** Seluruh angka statistik merepresentasikan **skrining peringatan dini (*early-warning screening*)** dari rekaman satu malam (`~5–10` menit/kamera) dan **bukan** klaim tren pertumbuhan jangka panjang, hubungan kausalitas, ataupun alat ukur fotometri untuk penindakan hukum langsung.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Built With

* [![Python][python-shield]][python-url]
* [![PyTorch][pytorch-shield]][pytorch-url]
* [![Ultralytics][yolo-shield]][yolo-url]
* [![Transformers][hf-shield]][hf-url]
* [![OpenCV][opencv-shield]][opencv-url]
* [![Streamlit][streamlit-shield]][streamlit-url]
* [![Roboflow Dataset][roboflow-shield]][roboflow-url]
* [![LaTeX][latex-shield]][latex-url]

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- MONOREPO STRUCTURE -->
## Monorepo Structure

```text
KerjaPraktek/
├── notebooks/
│   └── NB_EndToEnd_Master.ipynb                # Notebook orkestrator terpadu (Bagian I, II, III — 15 tahap)
├── pseudo-labelingMethods/                     # Pipeline A (NewStyle 5-kelas + SAM 2 + ResNet-18 E-Means)
│   ├── notebooks/                              # 13 notebook Pipeline A (NB01..NB06)
│   ├── builders/                               # Builder notebook, verifier, dan runner Pipeline A
│   ├── output/                                 # Artefak Pipeline A (NewStyle)
│   ├── data/                                   # Junction ke ../data
│   ├── tests/                                  # Unit test Pipeline A
│   ├── pipeline_common.py
│   ├── attribute_classifier.py
│   └── feature_clustering.py
├── Knowledge-DistillationMethods/              # Pipeline B (Revisi-KP 2-kelas HITL + Offline KD)
│   ├── notebooks/                              # 19 notebook Pipeline B (NB00..NB12)
│   ├── scripts/
│   │   ├── 01_prepare_data.py ... 15_train_eval_feature_only_kd.py
│   │   ├── run_quantitative_stats.py           # Chi-Square, Mann-Whitney U & Survey Priority 5 CCTV
│   │   ├── upload_revisi_kp_hf.ps1             # Verifikasi & unggah 30 overlay H.264 ke Hugging Face
│   │   └── run_pipeline.ps1                    # Runner otomatis tahapan 01..06 (+ pytest gate)
│   ├── src/                                    # Paket Python modular (config, data, teacher, student, distill, eval, infer)
│   ├── app/                                    # Utilitas aplikasi internal Pipeline B
│   ├── outputs/                                # Artefak Pipeline B (datasets, checkpoints, ablation, nb09_bytetrack, nb10)
│   ├── data/                                   # Junction ke ../data
│   └── tests/                                  # Unit test pytest (integritas data, SSIM, HITL, distilasi, ByteTrack)
├── deploy_streamlit/                           # Dashboard Streamlit dual-mode (NewStyle & Revisi-KP) + sync_artifacts.py
├── docs/                                       # Dokumentasi arsitektur (ARCHITECTURE.md) & catatan teknis
├── Laporan_KP_Jeremia/                         # Naskah LaTeX KP ITS (FormatBaru A5): Kerja_Praktek.pdf & Kerja_Praktek_Dataset.pdf
├── .agents/skills/kp-its-kuantitatif/          # Skill panduan penulisan, notasi & audit naskah LaTeX KP ITS
└── data/                                       # Video mentah (5 MP4), konfigurasi ROI & group_split.csv, data Gold
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- GETTING STARTED -->
## Getting Started

### Prerequisites

* Python **3.10+** (teruji pada **Python 3.12**)
* GPU NVIDIA CUDA disarankan untuk mode *full retrain* (`Grounding DINO-tiny`, `SAM 2`, `YOLO11n`); mode verifikasi (`verify_and_resume`) & dashboard Streamlit berjalan lancar pada CPU.
* Opsional: distribusi TeX (`pdflatex` / `latexmk` + `bibtex`) untuk kompilasi ulang laporan di `Laporan_KP_Jeremia/`.

### Installation

1. Clone repositori dan masuk ke direktori proyek:
   ```sh
   git clone https://github.com/hhtpjeremia-prog/KerjaPraktik.git
   cd KerjaPraktek
   ```
2. Buat dan aktifkan virtual environment, lalu pasang dependensi:
   ```sh
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   pip install -r Knowledge-DistillationMethods/requirements.txt
   ```
3. Jalankan unit test untuk memastikan modul inti siap:
   ```sh
   python -m pytest Knowledge-DistillationMethods/tests -q
   ```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- USAGE -->
## Usage

### 1. Menjalankan Master Notebook End-to-End

Buka dan jalankan [`notebooks/NB_EndToEnd_Master.ipynb`](notebooks/NB_EndToEnd_Master.ipynb):
- **`RUN_MODE = "verify_and_resume"`** *(default aman)*: memvalidasi 100% artefak, manifest, metrik 5-model Split Test, hasil ByteTrack, dan statistik 5 CCTV tanpa menimpa model terlatih.
- **`RUN_MODE = "full_retrain"`**: mengeksekusi ulang skrip tahap demi tahap lewat helper `run_or_verify_stage(...)`.

Eksekusi headless via CLI:
```sh
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/NB_EndToEnd_Master.ipynb
```

### 2. Menjalankan Skrip Pipeline & Statistika (`Knowledge-DistillationMethods/`)

```sh
cd Knowledge-DistillationMethods

# Runner otomatis tahapan 01..06 (dengan pytest preflight):
powershell -ExecutionPolicy Bypass -File scripts/run_pipeline.ps1

# Tahapan lanjutan (Shared Split Cosine KD, Feature KD, ByteTrack & Statistika):
python scripts/10_retrain_shared_students_cosine.py
python scripts/13_extract_teacher_v3_features.py
python scripts/14_train_eval_hybrid_feature_kd.py
python scripts/15_train_eval_feature_only_kd.py
python scripts/12_run_bytetrack_comparison.py
python scripts/run_quantitative_stats.py
```

### 3. Menjalankan Dashboard Streamlit Dual-Mode

```sh
# Sinkronisasi artefak ringan ke deploy_streamlit/artifacts/ (tanpa file MP4 besar)
python deploy_streamlit/sync_artifacts.py

# Jalankan dashboard lokal (mode NewStyle 5-Kelas & Offline Distillation 2-Kelas)
cd deploy_streamlit
streamlit run app.py
```

Untuk publikasi cloud (Hugging Face Dataset `Olannnn/bogor-headlight-overlays` + Streamlit Community Cloud), gunakan:
```powershell
powershell -ExecutionPolicy Bypass -File Knowledge-DistillationMethods/scripts/upload_revisi_kp_hf.ps1 -DryRun
```

### 4. Laporan LaTeX & Skill Audit Naskah

- Laporan end-to-end (Dataset + KD + ByteTrack + Statistika, versi publik ter-redact): [`Laporan_KP_Jeremia/Kerja_Praktek_EndToEnd.tex`](Laporan_KP_Jeremia/Kerja_Praktek_EndToEnd.tex) ([PDF](Laporan_KP_Jeremia/Kerja_Praktek_EndToEnd.pdf))
- Laporan pendamping dataset (versi publik ter-redact): [`Laporan_KP_Jeremia/Kerja_Praktek_Dataset.tex`](Laporan_KP_Jeremia/Kerja_Praktek_Dataset.tex) ([PDF](Laporan_KP_Jeremia/Kerja_Praktek_Dataset.pdf))
- Arsip laporan awal One-Shot: [`Laporan_KP_Jeremia/Kerja_Praktek.tex`](Laporan_KP_Jeremia/Kerja_Praktek.tex) ([PDF](Laporan_KP_Jeremia/Kerja_Praktek.pdf))
- Panduan notasi, sitasi `itsbib`, & verifikasi angka: [`.agents/skills/kp-its-kuantitatif/SKILL.md`](.agents/skills/kp-its-kuantitatif/SKILL.md)

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- ROADMAP -->
## Roadmap

- [x] Akuisisi 5 rekaman ATCS Kab. Bogor (`67.790` frame) & konfigurasi Polygon ROI + Camera-Disjoint Split
- [x] Pipeline A (`NewStyle`): 5-class Grounding DINO + SAM 2 masks + YOLO11n + ResNet-18 E-Means fusion + ByteTrack
- [x] Pipeline B (`Revisi-KP`): 3-Wave HITL (`1.790` frame / `16.894` bbox) + Teacher v1–v3 + Offline Logits & P3–P5 Feature KD
- [x] Evaluasi 5-Model Split Test (`0.4232` Hybrid KD mAP@50) & Komparasi 3-Model ByteTrack (`69.75` FPS)
- [x] Analisis Statistika Kuantitatif 5 CCTV (`5.109` trek, $\chi^2 = 44.73$, Mann-Whitney U, Survey Priority `#1 Pemda 2`)
- [x] Dashboard Streamlit Dual-Mode + Sinkronisasi Hugging Face + Master Notebook `NB_EndToEnd_Master.ipynb`

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- CONTRIBUTING -->
## Contributing

Kontribusi diterima melalui Pull Request atau Issue pada repositori ini. Baca [`CONTRIBUTING.md`](CONTRIBUTING.md) untuk panduan standar penulisan, pengujian (`pytest -v`), dan gaya kode.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- LICENSE -->
## License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for more information.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- CONTACT -->
## Contact

**Jeremia Hasiholan Hutapea** — NRP `5002231171`  
Program Studi Sarjana Departemen Matematika, FSAD — Institut Teknologi Sepuluh Nopember (ITS) Surabaya  
Mitra Kerja Praktek: Dinas Komunikasi dan Informatika (Diskominfo) Kabupaten Bogor (Bidang Persandian dan Statistik)

Project Link: [https://github.com/hhtpjeremia-prog/KerjaPraktik](https://github.com/hhtpjeremia-prog/KerjaPraktik)

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- ACKNOWLEDGMENTS -->
## Acknowledgments

* [Dinas Komunikasi dan Informatika (Diskominfo) Kabupaten Bogor](https://diskominfo.bogorkab.go.id/) — akses aliran video ATCS & bimbingan lapangan
* [Departemen Matematika FSAD ITS Surabaya](https://www.its.ac.id/matematika/) — pembimbingan akademik Kerja Praktek
* [IDEA-Research Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) & [Meta SAM 2](https://github.com/facebookresearch/sam2)
* [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) & [ByteTrack](https://github.com/ifzhang/ByteTrack)
* [Best-README-Template](https://github.com/othneildrew/Best-README-Template) — struktur templat README

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- MARKDOWN LINKS & IMAGES -->
[license-shield]: https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge
[license-url]: LICENSE
[python-shield]: https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white
[python-url]: https://www.python.org/
[pytorch-shield]: https://img.shields.io/badge/PyTorch-2.5+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white
[pytorch-url]: https://pytorch.org/
[yolo-shield]: https://img.shields.io/badge/Ultralytics-YOLO11n-00FFFF?style=for-the-badge&logo=yolo&logoColor=black
[yolo-url]: https://docs.ultralytics.com/
[hf-shield]: https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black
[hf-url]: https://huggingface.co/
[opencv-shield]: https://img.shields.io/badge/OpenCV-4.10+-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white
[opencv-url]: https://opencv.org/
[streamlit-shield]: https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white
[streamlit-url]: https://streamlit.io/
[latex-shield]: https://img.shields.io/badge/LaTeX-FormatBaru_A5-008080?style=for-the-badge&logo=latex&logoColor=white
[latex-url]: Laporan_KP_Jeremia/Kerja_Praktek.tex
[roboflow-shield]: https://img.shields.io/badge/Roboflow-Dataset_v1-6706CE?style=for-the-badge&logo=roboflow&logoColor=white
[roboflow-url]: https://universe.roboflow.com/hhtpjeremia/anotasi-lampu-kendaraan/dataset/1
