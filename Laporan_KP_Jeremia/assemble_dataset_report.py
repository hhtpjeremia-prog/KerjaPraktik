from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
source = (HERE / "Kerja_Praktek.tex").read_text(encoding="utf-8")
target = HERE / "Kerja_Praktek_Dataset.tex"
if target.exists():
    raise FileExistsError(f"Refusing to overwrite existing report: {target}")

replacements = {
    r"\input{files/KP-data}": r"\input{files/KP-data_Dataset}",
    r"\input{bab1}": r"\input{bab1_dataset}",
    r"\input{bab3}": r"\input{bab3_dataset}",
    r"\input{bab4}": r"\input{bab4_dataset}",
    r"\input{bab5}": r"\input{bab5_dataset}",
    r"\input{lampiran}": r"\input{lampiran_dataset}",
    "Pendeteksi Objek Lampu Kendaraan yang Tidak Standard dengan Metode Distilation Pseudo-Labeling":
        "Penyusunan Dataset Citra Lampu Kendaraan Standar dan Tidak Standar Berbasis Bounding Box dari Rekaman CCTV",
}
for old, new in replacements.items():
    if old not in source:
        raise ValueError(f"Expected template text not found: {old}")
    source = source.replace(old, new)
if source.count(r"\DaftarPustaka") != 1:
    raise ValueError("Expected exactly one bibliography command")
source = source.replace(r"\DaftarPustaka", r"\bibliographystyle{files/itsbib}" + "\n" + r"\bibliography{files/daftarPustaka_Dataset}")

old_period = "Kerja Praktek ini dilaksanakan di Dinas Komunikasi dan Informatika Kabupaten Bogor pada Bidang Persandian dan Statistik mulai tanggal 13 Juli sampai dengan 31 Agustus 2026."
new_period = ("Kerja Praktek dilaksanakan di Dinas Komunikasi dan Informatika Kabupaten Bogor pada Bidang Persandian dan Statistik pada 13 Juli--31 Agustus 2026. "
              "Rekaman CCTV yang menjadi sumber dataset dalam laporan ini diperoleh pada 2 Oktober 2026; tanggal akuisisi tersebut dicantumkan terpisah dari periode administratif Kerja Praktek.")
if old_period not in source:
    raise ValueError("Expected formal KP period text not found")
source = source.replace(old_period, new_period)

symbol_start = source.find(r"\DaftarSimbol")
symbol_end = source.find("%%%%%%%%%%%%%%%%%%%%%%%%  Bagian Inti  %%%%%%%%%%%%%%%%%%%%%%%%%%")
symbol_block = r"""\DaftarSimbol
{
\begin{flushleft}
\footnotesize
\begin{tabular}{@{}L{3.0cm}@{\;:\;}L{7.0cm}@{}}
$\mathbf{I} \in \mathbb{R}^{H\times W\times3}$ & Citra RGB dengan tinggi $H$ dan lebar $W$ piksel\\
$\mathcal{P}_{\mathrm{ROI}}$ & Poligon \textit{Region of Interest}\\
$d_H(h_a,h_b)$ & Jarak Hamming antara dua \textit{difference hash}\\
$\mathrm{SSIM}(X,Y)$ & Kemiripan struktural antara dua citra\\
$(x_c,y_c,w,h)$ & Titik pusat, lebar, dan tinggi \textit{bounding box}\\
$c$ & ID kelas pada anotasi YOLO\\
\end{tabular}
\end{flushleft}
}

%%%%%%%%%%%%%%%%%%%%%%%%  Bagian Inti  %%%%%%%%%%%%%%%%%%%%%%%%%%"""
if symbol_start < 0 or symbol_end < symbol_start:
    raise ValueError("Could not replace obsolete symbol list")
source = source[:symbol_start] + symbol_block + source[symbol_end + len("%%%%%%%%%%%%%%%%%%%%%%%%  Bagian Inti  %%%%%%%%%%%%%%%%%%%%%%%%%%"):]

target.write_text(source, encoding="utf-8", newline="\n")
print(f"Created {target}")
