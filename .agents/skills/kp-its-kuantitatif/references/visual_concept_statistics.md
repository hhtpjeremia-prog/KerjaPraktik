# Visual Concept: Statistics for Data Science — Basis Pengetahuan Terstruktur

> **Sumber**: `Visual Concept : Statistics for Data Science` (`@datasans.book`)  
> **Catatan Ekstraksi**: Seluruh 110 halaman PDF terdiri atas halaman bergambar/infografis (tanpa *table of contents* tertanam dan hanya teks `@datasans.book` pada lapisan teks PDF). Seluruh peta halaman, rumus, contoh kode Python, dan ringkasan konsep di bawah diekstrak langsung dari isi visual 110 halaman tersebut melalui OCR (`Windows.Media.Ocr`) dan verifikasi gambar per halaman. Tidak ada nomor halaman atau topik di luar isi buku yang ditambahkan.

---

## 1. Identitas Buku & Peta Struktur Halaman

### 1.1 Identitas Buku
- **Judul**: *Visual Concept : Statistics for Data Science* [hlm. 1]
- **Penerbit / Akun**: `@datasans.book` [hlm. 1–110]
- **Bahasa**: Bahasa Indonesia (dengan istilah teknis & judul konsep berbahasa Inggris) [hlm. 1–110]
- **Total Halaman**: 110 halaman (1 halaman sampul utama + 10 halaman pembuka bab + 99 halaman konsep esensial statistika & data science) [hlm. 1–110]
- **Metadata PDF**: PDF 1.4 (`macOS Version 26.2 Quartz PDFContext`), `TOC: []` (kosong), tanggal pembuatan `2026-02-21`.
- **Pustaka Python yang dirujuk dalam buku**: `random`, `numpy`, `pandas`, `scipy.stats`, `scipy.optimize`, `statsmodels`, `scikit-learn`, `matplotlib.pyplot`, `umap` [hlm. 3–110].

### 1.2 Peta Struktur Bab (10 Bab, 110 Halaman)

| Bab | Judul Bab | Rentang Halaman | Jumlah Konsep |
| :--- | :--- | :--- | :--- |
| Sampul | *Visual Concept : Statistics for Data Science* | `[hlm. 1]` | — |
| Bab 1 | *The Bedrock (Data & Descriptive)* | `[hlm. 2–13]` | 11 |
| Bab 2 | *Probability Theory (The Engine)* | `[hlm. 14–23]` | 9 |
| Bab 3 | *Common Distributions (The Shapes)* | `[hlm. 24–34]` | 10 |
| Bab 4 | *Sampling & Estimation (The Bridge)* | `[hlm. 35–45]` | 10 |
| Bab 5 | *Hypothesis Testing (Parametric Decision)* | `[hlm. 46–56]` | 10 |
| Bab 6 | *Advanced Testing & ANOVA* | `[hlm. 57–67]` | 10 |
| Bab 7 | *Correlation & Regression* | `[hlm. 68–78]` | 10 |
| Bab 8 | *Diagnostics & Dimensionality* | `[hlm. 79–89]` | 10 |
| Bab 9 | *Information Theory & Bayesian* | `[hlm. 90–100]` | 10 |
| Bab 10 | *Evaluation & Causal Inference* | `[hlm. 101–110]` | 9 |

### 1.3 Indeks Lengkap Halaman (99 Konsep)

- **Chapter 1: The Bedrock (Data & Descriptive)** `[hlm. 2]`
  - `[hlm. 3]` Population vs. Sample
  - `[hlm. 4]` Parameter vs. Statistic
  - `[hlm. 5]` Types of Data (NOIR)
  - `[hlm. 6]` Mean, Median, Mode
  - `[hlm. 7]` Weighted Mean
  - `[hlm. 8]` Range & IQR
  - `[hlm. 9]` Variance
  - `[hlm. 10]` Standard Deviation
  - `[hlm. 11]` Coefficient of Variation (CV)
  - `[hlm. 12]` Skewness
  - `[hlm. 13]` Kurtosis
- **Chapter 2: Probability Theory (The Engine)** `[hlm. 14]`
  - `[hlm. 15]` Sample Space & Events
  - `[hlm. 16]` Union & Intersection
  - `[hlm. 17]` Mutually Exclusive Events
  - `[hlm. 18]` Independent vs. Dependent
  - `[hlm. 19]` Conditional Probability
  - `[hlm. 20]` Total Probability Rule
  - `[hlm. 21]` Bayes' Theorem
  - `[hlm. 22]` Random Variables (Discrete vs Continuous)
  - `[hlm. 23]` Expected Value (E[X])
- **Chapter 3: Common Distributions (The Shapes)** `[hlm. 24]`
  - `[hlm. 25]` Bernoulli Distribution
  - `[hlm. 26]` Binomial Distribution
  - `[hlm. 27]` Uniform Distribution
  - `[hlm. 28]` Normal (Gaussian) Distribution
  - `[hlm. 29]` Standard Normal Distribution (Z-Distribution)
  - `[hlm. 30]` Poisson Distribution
  - `[hlm. 31]` Exponential Distribution
  - `[hlm. 32]` Student's t-Distribution
  - `[hlm. 33]` Chi-Square Distribution
  - `[hlm. 34]` Log-Normal Distribution
- **Chapter 4: Sampling & Estimation (The Bridge)** `[hlm. 35]`
  - `[hlm. 36]` Simple Random Sampling
  - `[hlm. 37]` Stratified Sampling
  - `[hlm. 38]` Cluster Sampling
  - `[hlm. 39]` Sampling Distribution of Sample Means
  - `[hlm. 40]` Central Limit Theorem (CLT)
  - `[hlm. 41]` Law of Large Numbers
  - `[hlm. 42]` Standard Error (SE) vs. Std Dev
  - `[hlm. 43]` Point Estimation vs. Interval Estimation
  - `[hlm. 44]` Confidence Interval (CI)
  - `[hlm. 45]` Margin of Error
- **Chapter 5: Hypothesis Testing (Parametric Decision)** `[hlm. 46]`
  - `[hlm. 47]` Null vs. Alternative Hypothesis
  - `[hlm. 48]` Type I vs. Type II Error
  - `[hlm. 49]` Significance Level ($\alpha$)
  - `[hlm. 50]` P-Value Intuition
  - `[hlm. 51]` Critical Region & Critical Value
  - `[hlm. 52]` One-Tailed vs. Two-Tailed Test
  - `[hlm. 53]` Z-Test
  - `[hlm. 54]` One-Sample t-Test
  - `[hlm. 55]` Independent Two-Sample t-Test
  - `[hlm. 56]` Paired t-Test
- **Chapter 6: Advanced Testing & ANOVA** `[hlm. 57]`
  - `[hlm. 58]` ANOVA Logic (Analysis of Variance)
  - `[hlm. 59]` F-Statistic
  - `[hlm. 60]` Post-Hoc Tests (Tukey/Bonferroni)
  - `[hlm. 61]` Effect Size (Cohen's d)
  - `[hlm. 62]` Statistical Power ($1-\beta$)
  - `[hlm. 63]` Sample Size Determination
  - `[hlm. 64]` Chi-Square Goodness of Fit
  - `[hlm. 65]` Chi-Square Test of Independence
  - `[hlm. 66]` Non Parametric Logic
  - `[hlm. 67]` Mann Whitney U Test
- **Chapter 7: Correlation & Regression** `[hlm. 68]`
  - `[hlm. 69]` Covariance
  - `[hlm. 70]` Pearson Correlation (r)
  - `[hlm. 71]` Spearman Rank Correlation
  - `[hlm. 72]` Simple Linear Regression (SLR)
  - `[hlm. 73]` Ordinary Least Squares (OLS) Method
  - `[hlm. 74]` Residuals
  - `[hlm. 75]` R-Squared ($R^2$)
  - `[hlm. 76]` Adjusted R-Squared
  - `[hlm. 77]` Multiple Linear Regression
  - `[hlm. 78]` Assumptions of Regression (LINE)
- **Chapter 8: Diagnostics & Dimensionality** `[hlm. 79]`
  - `[hlm. 80]` Homoscedasticity vs. Heteroscedasticity
  - `[hlm. 81]` Multicollinearity
  - `[hlm. 82]` VIF (Variance Inflation Factor)
  - `[hlm. 83]` Outliers vs. Leverage Points
  - `[hlm. 84]` Curse of Dimensionality
  - `[hlm. 85]` PCA (Principal Component Analysis)
  - `[hlm. 86]` Eigenvalues & Eigenvectors
  - `[hlm. 87]` Scree Plot
  - `[hlm. 88]` LDA (Linear Discriminant Analysis)
  - `[hlm. 89]` t-SNE / UMAP Intuition
- **Chapter 9: Information Theory & Bayesian** `[hlm. 90]`
  - `[hlm. 91]` Entropy (Shannon)
  - `[hlm. 92]` Information Gain
  - `[hlm. 93]` KL Divergence
  - `[hlm. 94]` Cross-Entropy Loss
  - `[hlm. 95]` Maximum Likelihood Estimation (MLE)
  - `[hlm. 96]` Maximum A Posteriori (MAP)
  - `[hlm. 97]` Naive Bayes Classifier
  - `[hlm. 98]` Beta Distribution (The Probability of Probabilities)
  - `[hlm. 99]` Markov Chains
  - `[hlm. 100]` Monte Carlo Simulation
- **Chapter 10: Evaluation & Causal Inference** `[hlm. 101]`
  - `[hlm. 102]` Confusion Matrix
  - `[hlm. 103]` Accuracy vs Precision vs Recall
  - `[hlm. 104]` F1-Score
  - `[hlm. 105]` ROC Curve & AUC
  - `[hlm. 106]` Bias-Variance Tradeoff
  - `[hlm. 107]` Overfitting vs. Underfitting
  - `[hlm. 108]` Regularization (L1 Lasso vs L2 Ridge)
  - `[hlm. 109]` Confounding Variable
  - `[hlm. 110]` Correlation Does Not Imply Causation

---

## 2. Ringkasan Konsep Statistika & Visualisasi Data per Topik

### 2.1 Fondasi Data, Distribusi, Pemusatan & Penyebaran (*Skewness*, Kuartil/IQR, Pencilan)

#### A. Populasi, Sampel, Parameter, Statistik & Skala Data (NOIR)
- **Population vs. Sample** `[hlm. 3]`: Populasi adalah seluruh kelompok yang ingin diteliti (analisis menyeluruh), sedangkan sampel adalah bagian perwakilan (*subset*) yang dipilih untuk inferensi statistik (`random.sample(populasi, 10)`).
- **Parameter vs. Statistic** `[hlm. 4]`: Parameter ($\mu$) adalah nilai tetap yang mendeskripsikan populasi (sering tidak diketahui), sedangkan statistik ($\bar{x}$) adalah estimasi dari sampel yang nilainya berubah menurut sampel.
- **Types of Data (NOIR)** `[hlm. 5]`: Empat tingkatan data statistik yang menentukan metode analisis yang tepat:
  1. **Nominal**: Kategori tanpa urutan/label, hanya pembeda (contoh: warna, jenis kelamin, kota; `object` di pandas).
  2. **Ordinal**: Kategori berurutan/peringkat, urutan penting (contoh: tingkat kepuasan, peringkat, ukuran baju; `pd.Categorical(..., ordered=True)`).
  3. **Interval**: Urutan dengan jarak antar nilai sama, tanpa nol mutlak (contoh: suhu Celsius/Fahrenheit, tahun).
  4. **Rasio**: Urutan dengan jarak sama dan memiliki nol mutlak (contoh: tinggi badan, berat, pendapatan).

#### B. Ukuran Pemusatan (*Central Tendency*)
- **Mean, Median, Mode** `[hlm. 6]`:
  - **Mean (Rata-rata)**: $\frac{\sum x}{n}$, digambarkan secara visual sebagai titik keseimbangan jungkat-jungkit.
  - **Median (Nilai Tengah)**: Nilai pada posisi ke-$((n+1)/2)$ setelah data diurutkan.
  - **Modus (Nilai Paling Sering)**: Nilai dengan frekuensi kemunculan tertinggi.
- **Weighted Mean** `[hlm. 7]`: Rata-rata tertimbang yang memperhitungkan bobot kepentingan tiap nilai: $\text{Weighted Mean} = \frac{\sum (\text{Data} \times \text{Bobot})}{\sum \text{Bobot}}$ (`np.average(data, weights=weights)`).

#### C. Ukuran Penyebaran, Kuartil/IQR, & Pencilan (*Outliers*)
- **Range & IQR (Interquartile Range)** `[hlm. 8]`:
  - **Range** $= \text{Max} - \text{Min}$ (`np.ptp(data)`): mengukur selisih total dari nilai minimum hingga maksimum (peka terhadap nilai ekstrem).
  - **IQR** $= Q_3 - Q_1$ (`scipy.stats.iqr(data)`): mengukur selisih antara Kuartil 3 (persentil 75%) dan Kuartil 1 (persentil 25%), sehingga menunjukkan sebaran **50% data di bagian tengah dan mengabaikan outlier ekstrem**. (Diagram sampul Bab 1 juga menampilkan *Box Plot* dengan garis *Median* dan *whisker* `[hlm. 2]`).
- **Variance ($\sigma^2$)** `[hlm. 9]`: Rata-rata kuadrat deviasi dari mean, $\frac{\sum (x - \mu)^2}{N}$ (`np.var(data)`), yang mengukur variabilitas keseluruhan data.
- **Standard Deviation ($\sigma$)** `[hlm. 10]`: Akar kuadrat dari varians ($\sqrt{\sigma^2}$, `np.std(data)`), memberikan gambaran sebaran data dari mean dalam **satuan asli data**.
- **Coefficient of Variation (CV)** `[hlm. 11]`: $\text{CV} = \frac{\sigma}{\mu} \times 100\%$ (`(std_dev / mean) * 100`), dipakai untuk membandingkan variabilitas relatif antara dua himpunan data yang memiliki **satuan berbeda** (mis. tinggi badan dalam cm vs berat badan dalam kg).

#### D. Bentuk Distribusi (*Skewness* & *Kurtosis*) dan Distribusi Probabilitas
- **Skewness** `[hlm. 12]`: Menggambarkan ketidaksimetrisan distribusi di sekitar mean (`scipy.stats.skew(data)`):

| Jenis Skewness | Posisi Ekor | Nilai Skewness | Hubungan Mean, Median, Modus |
| :--- | :--- | :--- | :--- |
| Skewness Negatif | Ekor kiri memanjang | $< 0$ | $\text{Mean} < \text{Median} < \text{Modus}$ |
| Simetris (Normal) | Simetris | $\approx 0$ | $\text{Mean} = \text{Median} = \text{Modus}$ |
| Skewness Positif | Ekor kanan memanjang | $> 0$ | $\text{Modus} < \text{Median} < \text{Mean}$ |

- **Kurtosis** `[hlm. 13]`: Menggambarkan tingkat kepuncakan (*peakedness*) dan ketebalan ekor (*tailedness*) relatif terhadap distribusi normal (`scipy.stats.kurtosis(data)`):
  - **Mesokurtic (Normal)**: Puncak normal, ekor sedang, nilai kurtosis referensi $\approx 3$.
  - **Leptokurtic**: Puncak tinggi/tajam, ekor tebal/berat, kurtosis $> 3$.
  - **Platykurtic**: Puncak datar/rendah, ekor tipis/ringan, kurtosis $< 3$.

- **10 Distribusi Probabilitas Umum (Bab 3)** `[hlm. 24–34]`:
  - **Bernoulli** `[hlm. 25]`: Diskret, 1 percobaan acak, 2 hasil (sukses $p$, gagal $1-p$; `bernoulli.rvs`).
  - **Binomial** `[hlm. 26]`: Diskret, jumlah sukses $k$ dari $n$ percobaan Bernoulli independen; $P(X=k) = \binom{n}{k} p^k (1-p)^{n-k}$ (`binom.pmf`).
  - **Uniform** `[hlm. 27]`: Kontinu, peluang sama pada $[a, b]$; PDF $f(x)=\frac{1}{b-a}$, CDF $F(x)=\frac{x-a}{b-a}$ (`np.random.uniform`). Dipakai pada simulasi Monte Carlo dan inisialisasi bobot.
  - **Normal (Gaussian)** `[hlm. 28]`: Kontinu, lonceng simetris di sekitar $\mu$, asimtotik, luas total $= 1$; $f(x) = \frac{1}{\sigma\sqrt{2\pi}} e^{-\frac{(x-\mu)^2}{2\sigma^2}}$. Aturan empiris visual: **68%** data dalam $\mu \pm \sigma$, **95%** dalam $\mu \pm 2\sigma$, **99.7%** dalam $\mu \pm 3\sigma$ (`norm.rvs`).
  - **Standard Normal (Z-Distribution)** `[hlm. 29]`: Distribusi normal dengan $\mu_z = 0$ dan $\sigma_z = 1$; transformasi $Z = \frac{X - \mu}{\sigma}$ (`norm.cdf(z_score)`).
  - **Poisson** `[hlm. 30]`: Diskret, jumlah kejadian langka $k$ dalam interval waktu/ruang tetap dengan laju rata-rata $\lambda$ konstan dan kejadian independen; $P(X=k) = \frac{e^{-\lambda}\lambda^k}{k!}$ (`poisson.pmf`).
  - **Exponential** `[hlm. 31]`: Kontinu, waktu tunggu antar dua kejadian berurutan pada proses Poisson; PDF $f(t) = \lambda e^{-\lambda t}$ untuk $t \ge 0$, rata-rata waktu tunggu $1/\lambda$, bersifat *memoryless* (`expon.rvs(scale=1/lambda)`).
  - **Student's t-Distribution** `[hlm. 32]`: Digunakan saat **ukuran sampel kecil** dan **varians populasi tidak diketahui**. Berbentuk lonceng simetris di nol, lebih datar dan **ekor lebih tebal (*thicker tails*)** daripada distribusi normal; bentuk ditentukan oleh derajat kebebasan ($df = n - 1$); makin kecil $df$, makin tebal ekornya (`t.rvs`).
  - **Chi-Square ($\chi^2$)** `[hlm. 33]`: Dihitung dari jumlah kuadrat variabel normal standar ($\sum Z^2$ dengan $df = k$). Nilai selalu positif ($\chi^2 \ge 0$), miring ke kanan (*skewed right*), mendekati normal saat $df$ membesar; dipakai untuk Uji Independensi & Goodness-of-Fit (`chi2.rvs`).
  - **Log-Normal** `[hlm. 34]`: Kontinu untuk nilai positif ($X > 0$) dan miring ke kanan; jika $Y = \ln(X)$ terdistribusi normal, maka $X$ terdistribusi log-normal. Cocok untuk pendapatan, harga aset, atau pertumbuhan multiplikatif (`lognorm.rvs`).

---

### 2.2 Probabilitas, *Sampling Distribution*, *Confidence Interval*, & Uji Hipotesis Secara Visual

#### A. Dasar Teori Probabilitas & Teorema Bayes (Bab 2)
- **Sample Space & Events** `[hlm. 15]`: Ruang sampel ($S$) adalah himpunan seluruh hasil yang mungkin; kejadian adalah himpunan bagian dari $S$; $P(A) = \frac{|A|}{|S|}$.
- **Union & Intersection** `[hlm. 16]`: *Union* ($A \cup B$, `set_A | set_B`) menggabungkan seluruh elemen; *Intersection* ($A \cap B$, `set_A & set_B`) mengambil irisan kedua himpunan.
- **Mutually Exclusive Events** `[hlm. 17]`: Kejadian saling lepas tidak memiliki irisan ($P(A \cap B) = 0$), sehingga $P(A \cup B) = P(A) + P(B)$.
- **Independent vs. Dependent** `[hlm. 18]`: Independen bila $P(A \cap B) = P(A) \times P(B)$; dependen bila hasil $A$ memengaruhi $P(B)$ sehingga $P(A \cap B) = P(A) \times P(B|A)$ (mis. pengambilan kartu tanpa pengembalian).
- **Conditional Probability** `[hlm. 19]`: Membatasi semesta ke $B$, sehingga $P(A|B) = \frac{P(A \cap B)}{P(B)}$.
- **Total Probability Rule** `[hlm. 20]`: Menghitung $P(B)$ dengan menjumlahkan peluang pada partisi $A_i$ yang saling lepas: $P(B) = \sum P(B|A_i)P(A_i)$.
- **Bayes' Theorem** `[hlm. 21]`: Memperbarui keyakinan awal (*Prior* $P(A)$) menggunakan *Likelihood* $P(B|A)$ dan normalisasi *Evidence* $P(B)$ untuk memperoleh *Posterior*: $P(A|B) = \frac{P(B|A) \cdot P(A)}{P(B)}$.
- **Random Variables & Expected Value** `[hlm. 22–23]`: Variabel acak diskret menggunakan **PMF** (`binom.pmf`), sedangkan kontinu menggunakan **PDF** (`norm.pdf`) `[hlm. 22]`. *Expected Value* $E[X] = \sum x_i P(x_i)$ adalah rata-rata tertimbang jangka panjang `[hlm. 23]`.

#### B. Teknik Sampling, *Sampling Distribution*, CLT & LLN (Bab 4)
- **Metode Pengambilan Sampel** `[hlm. 36–38]`:
  - **Simple Random Sampling** `[hlm. 36]`: Setiap anggota populasi berpeluang sama untuk dipilih (`random.sample`), butuh kerangka sampel lengkap.
  - **Stratified Sampling** `[hlm. 37]`: Populasi dibagi ke subkelompok homogen (*strata*), lalu diambil sampel acak proporsional dari tiap strata (`train_test_split(..., stratify=y)`).
  - **Cluster Sampling** `[hlm. 38]`: Populasi dibagi ke klaster (mis. area geografis), beberapa klaster dipilih acak, lalu **seluruh anggota** di klaster terpilih diambil sebagai sampel; efektif untuk populasi tersebar luas (ideal bila klaster heterogen secara internal namun homogen antar klaster).
- **Sampling Distribution of Sample Means & CLT** `[hlm. 39–40]`:
  - Pengambilan sampel berulang berukuran $n$ menghasilkan distribusi nilai rata-rata sampel ($\bar{x}$) dengan rata-rata $\mu_{\bar{x}} \approx \mu$ dan simpangan baku **Standard Error** ($\text{SE} = \frac{\sigma}{\sqrt{n}}$) `[hlm. 39]`.
  - **Central Limit Theorem (CLT)** `[hlm. 40]`: Distribusi rata-rata sampel akan mendekati **distribusi normal** saat ukuran sampel cukup besar (umumnya $n \ge 30$, acak & independen), **terlepas dari bentuk distribusi populasi aslinya**.
- **Law of Large Numbers (LLN)** `[hlm. 41]`: Semakin banyak percobaan independen ($n \to \infty$), rata-rata sampel ($\bar{x}$) akan stabil dan konvergen menuju nilai harapan populasi ($\mu$); tidak menjamin hasil jangka pendek.
- **Standard Error (SE) vs. Standard Deviation (SD)** `[hlm. 42]`:
  - **Std Dev ($\sigma$ atau $s$)**: Mengukur sebaran **titik data individu** di dalam satu sampel (`np.std(data, ddof=1)`).
  - **Standard Error ($\text{SE} = \sigma/\sqrt{n}$)**: Mengukur sebaran/presisi **rata-rata sampel** terhadap populasi (`scipy.stats.sem(data)`). SE selalu lebih kecil dari SD jika $n > 1$ dan mengecil saat $n$ membesar.

#### C. Estimasi Interval, *Confidence Interval*, & *Margin of Error*
- **Point Estimation vs. Interval Estimation** `[hlm. 43]`: Estimasi titik ($\bar{x}$) memberikan satu angka spesifik (presisi, tapi tidak menginformasikan ketidakpastian), sedangkan estimasi interval memberikan rentang nilai $[LB, UB]$ dengan tingkat kepercayaan tertentu (akurat, mencakup ketidakpastian).
- **Confidence Interval (CI)** `[hlm. 44]`: Jaring pengaman di sekitar estimasi titik (`stats.t.interval(0.95, len(data)-1, loc=np.mean(data), scale=stats.sem(data))`). Terdapat *trade-off*: tingkat kepercayaan lebih tinggi membuat interval lebih lebar.
- **Margin of Error ($E$)** `[hlm. 45]`: Zona aman di sekitar hasil sampel, $E = z \cdot \frac{\sigma}{\sqrt{n}}$ (`stats.norm.ppf((1+confidence)/2) * (sigma/np.sqrt(n))`). Makin tinggi kepercayaan $\to E$ makin lebar; makin besar sampel $n \to E$ makin sempit.

#### D. Uji Hipotesis Secara Visual (Bab 5)
- **Null ($H_0$) vs. Alternative ($H_a$)** `[hlm. 47]`: $H_0$ adalah status quo / tidak ada efek; $H_a$ adalah klaim perubahan/efek yang ingin dibuktikan. Keputusan berdasarkan perbandingan $p\text{-value}$ vs $\alpha$: tolak $H_0$ jika $p < \alpha$, gagal tolak $H_0$ jika $p \ge \alpha$.
- **Type I vs. Type II Error** `[hlm. 48]`:
  - **Kesalahan Tipe I ($\alpha$, False Positive)**: Menolak $H_0$ yang sebenarnya benar.
  - **Kesalahan Tipe II ($\beta$, False Negative)**: Gagal menolak $H_0$ yang sebenarnya salah; **Power** $= 1 - \beta$. Menurunkan $\alpha$ cenderung meningkatkan $\beta$.
- **Significance Level ($\alpha$) & P-Value Intuition** `[hlm. 49–50]`:
  - $\alpha$ (umumnya $0.05$) adalah ambang luas area penolakan pada ekor distribusi di bawah $H_0$ `[hlm. 49]`.
  - **P-Value** adalah probabilitas area ekor untuk mengamati hasil seekstrem atau lebih ekstrem dari data aktual jika $H_0$ benar (**bukan** probabilitas $H_0$ benar) `[hlm. 50]`.
- **Critical Region, Critical Value, & One-Tailed vs. Two-Tailed** `[hlm. 51–52]`:
  - **Critical Value**: Batas nilai pada distribusi yang memisahkan area penerimaan dan area penolakan (*Critical Region*, mis. `stats.norm.ppf(0.95) = 1.645` untuk 1-tailed $\alpha=0.05$) `[hlm. 51]`.
  - **One-Tailed** ($H_1: \mu > \mu_0$ atau $<$, area penolakan $\alpha$ di satu sisi) memiliki *power* lebih tinggi untuk arah spesifik, tetapi berisiko mengabaikan efek berlawanan; **Two-Tailed** ($H_1: \mu \ne \mu_0$, area penolakan $\alpha/2$ di dua sisi) lebih konservatif `[hlm. 52]`.
- **Z-Test vs. One-Sample t-Test** `[hlm. 53–54]`:
  - **Z-Test** `[hlm. 53]`: $Z = \frac{\bar{x} - \mu}{\sigma/\sqrt{n}}$; **hanya digunakan jika $n > 30$ dan $\sigma$ populasi diketahui** (asumsi normal).
  - **One-Sample t-Test** `[hlm. 54]`: $t = \frac{\bar{x} - \mu_0}{s/\sqrt{n}}$ (`scipy.stats.ttest_1samp`); digunakan bila **$\sigma$ populasi tidak diketahui** (terutama $n < 30$, asumsi normal atau $n$ besar).

---

### 2.3 Perbandingan Kelompok (Parametrik vs Nonparametrik), Proporsi/Kontingensi, Korelasi, & Regresi

#### A. Perbandingan Kelompok: Parametrik vs Nonparametrik (Bab 5 & Bab 6)

| Skenario Uji | Metode Parametrik | Metode Nonparametrik (Berbasis Peringkat) | Asumsi & Catatan Kunci dalam Buku |
| :--- | :--- | :--- | :--- |
| 2 kelompok independen | **Independent Two-Sample t-Test** (`ttest_ind`) `[hlm. 55]` | **Mann-Whitney U Test** (`mannwhitneyu`) `[hlm. 66, 67]` | t-test mengasumsikan normalitas & homogenitas varians (gunakan `equal_var=False` jika varians beda). Mann-Whitney untuk data tidak normal, ordinal, atau ada *outlier*; asumsi bentuk distribusi kedua grup sama `[hlm. 55, 67]`. |
| 2 pengukuran berpasangan (sebelum vs sesudah) | **Paired t-Test** (`ttest_rel`) `[hlm. 56]` | **Wilcoxon Signed-Rank Test** `[hlm. 66]` | Paired t-test mengukur subjek sama 2 kali dan mengasumsikan selisih data berdistribusi normal `[hlm. 56]`. |
| $>2$ kelompok independen | **One-Way ANOVA** (`f_oneway`) + **Post-Hoc** (`pairwise_tukeyhsd` / Bonferroni) `[hlm. 58–60]` | **Kruskal-Wallis** `[hlm. 66]` | ANOVA mengasumsikan normalitas & homogenitas varians; Kruskal-Wallis dipakai pada contoh data survei ordinal skala 1–5 yang tidak normal `[hlm. 58, 66]`. |

Detail penting dari Bab 6:
- **ANOVA Logic & F-Statistic** `[hlm. 58–59]`: Menguji perbedaan rata-rata $\ge 3$ kelompok dengan membandingkan variabilitas antar kelompok (*Between Group / Sinyal*, $MS_{\text{between}}$) terhadap variabilitas dalam kelompok (*Within Group / Noise*, $MS_{\text{within}}$): $F = \frac{MS_{\text{between}}}{MS_{\text{within}}}$. Nilai $F$ selalu positif; makin besar $F$, makin kuat bukti menolak $H_0$.
- **Post-Hoc Tests (Tukey HSD vs Bonferroni)** `[hlm. 60]`: Dipakai setelah ANOVA signifikan untuk mengetahui pasangan grup mana yang berbeda:
  - **Tukey HSD**: $\text{HSD} = q \sqrt{\text{MSE}/n}$; mengontrol FWER secara seimbang, baik untuk banyak perbandingan dan ukuran sampel antar grup seimbang.
  - **Bonferroni Adjustment**: $\alpha' = \alpha / m$ ($m$ = jumlah perbandingan); sangat konservatif menekan Type I Error, cocok untuk sedikit perbandingan namun berisiko tinggi menimbulkan Type II Error.
- **Effect Size (Cohen's d)** `[hlm. 61]`: Melengkapi *p-value* dengan mengukur besaran perbedaan praktis antar dua rata-rata terlepas dari ukuran sampel: $d = \frac{\bar{x}_1 - \bar{x}_2}{s_{\text{pooled}}}$. Patokan visual overlap kurva: **$d \approx 0.2$ (Kecil)**, **$d \approx 0.5$ (Sedang)**, **$d \approx 0.8$ (Besar)**.
- **Statistical Power ($1-\beta$) & Sample Size Determination** `[hlm. 62–63]`: Target *power* umum adalah **80% ($0.8$)** `[hlm. 62]`. Ukuran sampel $n \propto \frac{\sigma^2 (Z_\alpha + Z_\beta)^2}{\delta^2}$ dihitung *sebelum* pengumpulan data (`TTestIndPower().solve_power(...)`) agar tidak *underpowered* (gagal mendeteksi efek nyata) maupun *overpowered* (boros biaya) `[hlm. 63]`.
- **Logika Non-Parametrik & Mann-Whitney U** `[hlm. 66–67]`: Mengubah nilai mentah menjadi peringkat (*ranking*) untuk meredam *outlier* dan *skewness* (lebih lemah daripada parametrik *jika* asumsi normal terpenuhi, tetapi lebih kuat jika data non-normal) `[hlm. 66]`. Pada Mann-Whitney U, seluruh data digabung dan diperingkatkan, lalu $U_A = R_A - \frac{n_A(n_A+1)}{2}$, $U_B = R_B - \frac{n_B(n_B+1)}{2}$, dan $U_{\text{stat}} = \min(U_A, U_B)$ `[hlm. 67]`.

#### B. Uji Proporsi / Data Kategorikal & Kontingensi (Bab 6)
- **Chi-Square Goodness of Fit** `[hlm. 64]`: Menguji apakah distribusi frekuensi kategori aktual (*Observed*, $O_i$) cocok dengan distribusi teoritis yang diharapkan (*Expected*, $E_i$): $\chi^2 = \sum \frac{(O_i - E_i)^2}{E_i}$ (`scipy.stats.chisquare`). Syarat: tiap kategori *Expected* minimal **5**.
- **Chi-Square Test of Independence** `[hlm. 65]`: Menguji asosiasi antara dua variabel kategorikal pada tabel kontingensi (mis. A/B testing Varian A vs B terhadap Beli vs Batal; `scipy.stats.chi2_contingency`). Syarat: frekuensi harapan $E$ pada **setiap sel minimal 5**. Uji ini hanya mendeteksi *keberadaan* hubungan, **bukan kekuatan atau arah hubungan**.

#### C. Korelasi & Regresi (Bab 7 & Bab 8)
- **Covariance** `[hlm. 69]`: $\text{Cov}(X,Y) = \frac{\sum [(x_i - \bar{x})(y_i - \bar{y})]}{N - 1}$ (`np.cov`). Menunjukkan arah hubungan linear (positif, negatif, atau nol), namun **tidak terstandarisasi** sehingga tidak bisa dipakai membandingkan kekuatan antar pasangan variabel berskala berbeda.
- **Pearson Correlation ($r$)** `[hlm. 70]`: $r = \frac{\sum [(x_i - \bar{x})(y_i - \bar{y})]}{\sqrt{\sum (x_i - \bar{x})^2 \cdot \sum (y_i - \bar{y})^2}}$ (`scipy.stats.pearsonr`), rentang $[-1, +1]$. Hanya mengukur hubungan **linear** dan **sensitif terhadap outlier**.
- **Spearman Rank Correlation ($\rho$)** `[hlm. 71]`: $\rho = 1 - \frac{6 \sum d_i^2}{n(n^2 - 1)}$ dengan $d_i = R_{X_i} - R_{Y_i}$ (`scipy.stats.spearmanr`). Mengukur hubungan **monotonik** (termasuk non-linear monotonik), cocok untuk data ordinal dan **tahan terhadap outlier**.
- **Simple Linear Regression (SLR) & OLS** `[hlm. 72–73]`: Model $y = \beta_0 + \beta_1 x + \varepsilon$ (`LinearRegression`) yang dicari lewat metode OLS dengan meminimalkan $\sum e_i^2 = \sum (y_i - \hat{y}_i)^2$ melalui bentuk matriks $\hat{\beta} = (X^T X)^{-1} X^T y$ (`sm.OLS`). OLS sensitif terhadap *outlier*.
- **Residuals ($e_i = y_i - \hat{y}_i$)** `[hlm. 74]`: Positif ($e > 0$) berarti *underprediction*, negatif ($e < 0$) berarti *overprediction*. Plot residual terhadap nilai prediksi $\hat{y}$ digunakan memeriksa asumsi: pola acak menandakan homoskedastisitas, sedangkan pola corong menandakan pelanggaran asumsi (heteroskedastisitas).
- **$R^2$ vs. Adjusted $R^2$** `[hlm. 75–76]`:
  - $R^2 = \frac{\text{SSR}}{\text{SST}} = 1 - \frac{\text{SSE}}{\text{SST}}$ (`r2_score`), bernilai $0$–$1$, mengukur persentase varians $Y$ yang dijelaskan model `[hlm. 75]`.
  - $\text{Adj. } R^2 = 1 - (1 - R^2)\frac{n - 1}{n - p - 1}$ (`model.rsquared_adj`) memberi penalti ketika jumlah variabel $p$ bertambah tanpa kontribusi berarti; jika $\text{Adj. } R^2 \ll R^2$, ada indikasi fitur tidak berguna / *overfitting* `[hlm. 76]`.
- **Multiple Linear Regression** `[hlm. 77]`: $y = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_k x_k + \varepsilon$; wajib mengecek multikolinearitas dan menggunakan Adjusted $R^2$.
- **Empat Asumsi Regresi Linear (LINE)** `[hlm. 78]`:
  1. **L — Linearity**: Hubungan $X$ dan $Y$ bersifat linear (bukan kurva non-linear).
  2. **I — Independence**: Residu tidak saling berkorelasi (tidak ada autokorelasi, mis. pada data *time series*).
  3. **N — Normality**: Distribusi residu mengikuti kurva normal / garis lurus pada **Q-Q Plot** (tidak *skewed* atau penuh *outlier*).
  4. **E — Equal Variance (Homoskedastisitas)**: Varians residu konstan di semua nilai prediksi.
- **Diagnostik Lanjutan (Bab 8)**:
  - **Homoskedastisitas vs. Heteroskedastisitas** `[hlm. 80]`: Diperiksa via `plt.scatter(model.fittedvalues, model.resid)`. Bila berbentuk corong (*heteroskedastisitas*), standar error bias dan uji hipotesis tidak valid; solusinya transformasi variabel dependen ($\log(Y)$, $\sqrt{Y}$) atau WLS/GLS.
  - **Multicollinearity & VIF** `[hlm. 81–82]`: Korelasi tinggi antar prediktor membuat estimasi koefisien tidak stabil dan standar error membengkak. Deteksi dengan $\text{VIF}_i = \frac{1}{1 - R_i^2}$ (`variance_inflation_factor`): **$<5$ aman**, **$5$–$10$ waspada**, **$>10$ masalah serius**. Solusi: hapus salah satu fitur berkorelasi tinggi, PCA, atau regularisasi (Ridge/Lasso).
  - **Outliers vs. Leverage Points vs. Influential Points** `[hlm. 83]`: *Outlier* ekstrem di $Y$ (residual besar, belum tentu mengubah *slope*); *Leverage point* ekstrem di $X$ (diukur via Hat Matrix $h_{ii}$, `hat_matrix_diag`); *Influential point* menggabungkan leverage tinggi + residual besar sehingga menarik garis regresi. Jangan langsung menghapus poin ekstrem sebelum investigasi penyebabnya.
  - **Reduksi Dimensi & Curse of Dimensionality** `[hlm. 84–89]`: Pada dimensi tinggi ruang menjadi renggang dan rasio jarak Euclidean $d(A,B)/d(A,C) \to 1$ `[hlm. 84]`. **PCA** (*unsupervised*, wajib standarisasi dulu) memproyeksikan data ke sumbu ortogonal *eigenvectors* sesuai besar *eigenvalues* (`Z = XW`) `[hlm. 85–86]`; jumlah komponen dipilih melalui **Scree Plot** (*elbow point*) yang didukung *Cumulative Explained Variance Plot* `[hlm. 87]`. **LDA** bersifat *supervised* dengan memaksimalkan rasio sebaran antar kelas terhadap dalam kelas ($J(w) = S_B / S_W$) `[hlm. 88]`. **t-SNE** (fokus klaster lokal, lebih lambat, rentan memecah struktur global) dan **UMAP** (lebih cepat, menyeimbangkan struktur lokal & global) memetakan data ke 2D/3D untuk visualisasi scatterplot; hasilnya sangat peka terhadap *hyperparameter* (`perplexity` / `n_neighbors`) `[hlm. 89]`.

---

### 2.4 Teori Informasi, Pemodelan Bayesian, Evaluasi Model & Inferensi Kausal (Bab 9 & Bab 10)

- **Shannon Entropy & Information Gain** `[hlm. 91–92]`: Entropi $H(X) = -\sum p(x)\log_2 p(x)$ mengukur ketidakpastian (`0` bit = pasti, `1` bit = maksimal untuk koin adil) `[hlm. 91]`. *Information Gain* $\text{Gain}(S,X) = H(S) - \left[\frac{|S_1|}{|S|}H(S_1) + \frac{|S_2|}{|S|}H(S_2)\right]$ memilih *split* pada pohon keputusan (cenderung bias ke fitur dengan banyak nilai unik; alternatifnya *Gain Ratio*) `[hlm. 92]`.
- **KL Divergence & Cross-Entropy Loss** `[hlm. 93–94]`: $D_{KL}(P \| Q) = \sum P(x_i)\log\frac{P(x_i)}{Q(x_i)}$ bersifat **asimetris** ($D_{KL}(P\|Q) \ne D_{KL}(Q\|P)$) dan non-negatif (`0` jika $P=Q$) `[hlm. 93]`. *Cross-Entropy Loss* $H(y,\hat{y}) = -\sum y_i \log(\hat{y}_i)$ (`log_loss`) menghukum keras prediksi yang sangat yakin namun salah `[hlm. 94]`.
- **MLE vs. MAP** `[hlm. 95–96]`: MLE mencari parameter $\theta$ yang memaksimalkan likelihood data $L(\theta|X)$ (asumsi i.i.d.; optimasi via minimasi *negative log-likelihood*) `[hlm. 95]`. MAP menggabungkan prior $P(\theta)$ dan likelihood $P(X|\theta)$ ($P(\theta|X) \propto P(X|\theta)P(\theta)$), berfungsi sebagai regularisasi bagi MLE dan sangat dipengaruhi pilihan prior saat sampel kecil `[hlm. 96]`.
- **Naive Bayes & Beta Distribution** `[hlm. 97–98]`: Naive Bayes mengasumsikan independensi antar fitur ($P(X|C) = \prod P(X_i|C)$, varian Gaussian/Multinomial/Bernoulli) `[hlm. 97]`. Distribusi Beta pada $[0,1]$ ($P(\theta|\alpha,\beta) = \frac{\Gamma(\alpha+\beta)}{\Gamma(\alpha)\Gamma(\beta)}\theta^{\alpha-1}(1-\theta)^{\beta-1}$) menjadi *conjugate prior* untuk probabilitas sukses: pembaruan posterior cukup dengan $\alpha_{\text{post}} = \alpha_{\text{prior}} + k$ dan $\beta_{\text{post}} = \beta_{\text{prior}} + (n-k)$ `[hlm. 98]`.
- **Markov Chains & Monte Carlo Simulation** `[hlm. 99–100]`: Markov Chain memodelkan transisi sekuensial tanpa memori (*memoryless*, tiap baris matriks transisi berjumlah 1, dapat dihitung distribusi stasionernya dengan `np.linalg.matrix_power`) `[hlm. 99]`. Simulasi Monte Carlo melakukan sampling acak berulang ribuan kali dari distribusi input ketidakpastian untuk memetakan distribusi hasil (mis. rata-rata profit dan risiko ekor 5%) `[hlm. 100]`.
- **Evaluasi Klasifikasi & Trade-off Model** `[hlm. 102–108]`:
  - **Confusion Matrix** `[hlm. 102]`: TP, FP (Tipe I), FN (Tipe II), TN.
  - **Accuracy vs Precision vs Recall & F1-Score** `[hlm. 103–104]`: $\text{Accuracy}=\frac{TP+TN}{TP+TN+FP+FN}$, $\text{Precision}=\frac{TP}{TP+FP}$ (kritis untuk spam filter), $\text{Recall}=\frac{TP}{TP+FN}$ (kritis untuk skrining penyakit), $\text{Specificity}=\frac{TN}{TN+FP}$, dan $\text{F1} = \frac{2(\text{Precision}\cdot\text{Recall})}{\text{Precision}+\text{Recall}}$ (rata-rata harmonik yang lebih menghukum nilai ekstrem rendah, cocok untuk data tidak seimbang).
  - **ROC Curve & AUC** `[hlm. 105]`: Memplot $\text{TPR}$ vs $\text{FPR} (= 1 - \text{Specificity})$ pada seluruh rentang *threshold* probabilitas (`roc_curve`, `auc`). AUC $= 0.5$ setara tebakan acak, $1.0$ sempurna; tidak terpengaruh perubahan *threshold* dan sangat berguna untuk kelas *imbalanced*.
  - **Bias-Variance Tradeoff, Overfitting/Underfitting & Regularization** `[hlm. 106–108]`: *Underfitting* (High Bias, error latih dan uji sama-sama tinggi) vs *Overfitting* (High Variance, error latih rendah tetapi error uji tinggi) `[hlm. 106–107]`. **L1 Lasso** ($\text{MSE} + \lambda\sum|\beta_i|$) menekan sebagian koefisien tepat ke nol (*feature selection / sparse*), sedangkan **L2 Ridge** ($\text{MSE} + \lambda\sum\beta_i^2$) mengecilkan semua koefisien tanpa nol untuk menangani multikolinearitas; keduanya wajib didahului standarisasi fitur `[hlm. 108]`.
- **Confounding Variable & Correlation $\ne$ Causation** `[hlm. 109–110]`: Variabel perancu (*confounder* $Z$, mis. Suhu/Musim Panas atau Musim Liburan) memengaruhi $X$ dan $Y$ sekaligus sehingga membedakan asosiasi pengamatan $P(Y|X)$ dari efek intervensi kausal murni $P(Y|\text{Do}(X))$. Untuk menghindari ilusi korelasi semu, kendalikan *confounder* lewat regresi multivariat (`smf.ols('Sales ~ Ad_Spend + Holiday_Season')`), A/B testing, stratifikasi, *matching*, atau *instrumental variables* `[hlm. 109–110]`.

---

### 2.5 Prinsip Visualisasi, Diagnostik Plot & Pelaporan Data Science agar Tidak Bias/Menyesatkan (Berdasarkan Materi Buku)

> **Catatan Cakupan (Scope Note)**: Buku ini berfokus pada infografis konsep statistika dan plot diagnostik pemodelan, **bukan** buku panduan pemilihan jenis grafik presentasi bisnis umum (seperti perbandingan *bar chart* vs *pie chart*, *treemap*, atau aturan sumbu Y non-nol pada grafik batang). Prinsip visualisasi dan pelaporan anti-bias yang benar-benar dijelaskan dalam buku dirangkum pada tabel berikut:

| Tujuan Analisis / Pelaporan | Visualisasi / Metrik Tepat dalam Buku | Risiko Bias / Menyesatkan yang Dicegah | Rujukan Halaman |
| :--- | :--- | :--- | :--- |
| Melaporkan ringkasan data berdistribusi miring (*skewed*) atau ber-outlier | Gunakan **Median** & **IQR ($Q_3 - Q_1$)** / Box Plot, bukan hanya Mean & Range | Mean tertarik ke arah ekor (*skewness*), sementara Range ($\text{Max}-\text{Min}$) terdistorsi oleh satu *outlier* ekstrem | `[hlm. 2, 8, 12]` |
| Melaporkan estimasi rata-rata & ketidakpastian ke pemangku kepentingan | Tampilkan **Confidence Interval (CI)** & **Margin of Error** bersama estimasi titik; bedakan **SD** (sebaran data) vs **SE** (presisi rata-rata sampel) | Estimasi titik tunggal terkesan pasti padahal berisiko; mencampur SD dan SE mengacaukan interpretasi sebaran individu vs presisi estimasi | `[hlm. 42–45]` |
| Melaporkan hasil uji hipotesis / A/B test | Lengkapi **P-Value** dengan **Effect Size (Cohen's d)** dan visualisasi *overlap* dua kurva; hitung **Sample Size & Power ($\ge 80\%$)** sebelum uji | Hanya melaporkan $p\text{-value}$ tidak menunjukkan seberapa besar perbedaan praktis (atau $p\text{-value}$ disalahartikan sebagai probabilitas $H_0$ benar) | `[hlm. 50, 61–63]` |
| Memvalidasi model regresi linear sebelum interpretasi koefisien/p-value | Gunakan 4 plot diagnostik **LINE**: Scatterplot $X$-$Y$, Plot Residu berurutan ($t$), **Histogram / Q-Q Plot Residu**, dan **Residual vs Fitted Plot**; ditambah plot **Outlier vs Leverage ($h_{ii}$)** | Pola corong (*heteroskedastisitas*) membuat standar error dan uji signifikansi tidak valid; satu *influential point* dapat menarik garis regresi dan membalik interpretasi *slope* | `[hlm. 74, 78, 80, 83]` |
| Memilih jumlah komponen PCA pada visualisasi/reduksi dimensi | Gunakan **Scree Plot** (*elbow point*) disertai **Cumulative Explained Variance Plot** | Menentukan titik siku (*elbow*) secara visual saja bersifat subjektif | `[hlm. 87]` |
| Memvisualisasikan data berdimensi tinggi ke 2D/3D | Bandingkan **t-SNE** (klaster lokal) vs **UMAP** (keseimbangan lokal & global), serta laporkan/uji sensitivitas *hyperparameter* (`perplexity` / `n_neighbors`) | Plot t-SNE rentan memecah struktur global besar sehingga jarak antar-klaster di plot 2D mudah disalahartikan | `[hlm. 89]` |
| Melaporkan kinerja klasifikasi pada data tidak seimbang (*imbalanced*) | Gunakan **Confusion Matrix**, **Precision/Recall/F1-Score**, dan **Kurva ROC & AUC** lintas *threshold* | Mengandalkan **Akurasi** saja pada dataset *imbalanced* sangat menyesatkan; ROC-AUC mengevaluasi trade-off TPR vs FPR tanpa bias *threshold* tunggal | `[hlm. 102–105]` |
| Menyajikan scatterplot korelasi tinggi antar dua variabel | Selidiki kemungkinan **Confounding Variable** dan nyatakan batas asosiasi vs kausalitas ($P(Y|X) \ne P(Y|\text{Do}(X))$) | Korelasi visual yang kuat ($r \approx 0.9$, mis. penjualan es krim vs serangan hiu) menimbulkan ilusi hubungan sebab-akibat palsu | `[hlm. 109–110]` |
