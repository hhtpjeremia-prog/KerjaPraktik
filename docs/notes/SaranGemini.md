Arsitektur di dokumenmu sudah sangat solid secara *systems engineering*: pemisahan fase `NB06e` (pre-computed cache) dan `NB07` (training YOLO11n) menyelesaikan dua masalah klasik sekaligus—menghindari *VRAM bottleneck* saat memuat backbone Transformer Grounding DINO berdampingan dengan YOLO11n, serta menjaga integritas evaluasi lewat isolasi `TEST` holdout.

Namun, transisi dari teori distilasi klasifikasi standar ($z_T \in \mathbb{R}^K$) ke **Cross-Paradigm Object Detection Distillation** (Grounding DINO v3 $\to$ YOLO11n) memiliki perbedaan struktural mendasar:

1. **Representasi Output Berbeda:** Grounding DINO berbasis DETR-query dan *vision-language cross-attention* yang menghasilkan matriks logit per *query* dan token teks $Z_T \in \mathbb{R}^{N_q \times L_{\text{text}}}$ (umumnya $N_q = 900$) serta koordinat kontinu $B_T \in [0, 1]^{N_q \times 4}$. Sebaliknya, YOLO11n adalah *anchor-free dense detector* yang memprediksi tensor spasial multi-skala ($80\times80$, $40\times40$, $20\times20$) dengan distribusi diskret *Distribution Focal Loss* (DFL) untuk regresi *bounding box*.
2. **Fungsi Aktivasi Berbeda:** Grounding DINO dilatih dengan *Focal Loss* berbasis **Sigmoid** per token (bukan *Softmax* antar-kelas), dan YOLO11n juga menggunakan **BCE/Sigmoid** untuk klasifikasi kelas.

Berikut adalah rancangan matematis dan teknis untuk menutup **4 batas implementasi** pada dokumenmu.

---

### 1. Pemetaan Token/Span ke Class Logits ($\mathbb{R}^{N_q \times L_{\text{text}}} \to \mathbb{R}^{N_q \times 2}$)

Dalam Grounding DINO, satu frasa kelas (misal `"glaring white headlight"` vs `"non-standard colored headlight"`) dipecah menjadi beberapa *sub-word tokens* oleh tokenizer BERT/RoBERTa.

Misalkan $\mathcal{I}_c \subset \{1, \dots, L_{\text{text}}\}$ adalah himpunan indeks token yang membentuk frasa untuk kelas $c \in \{0, 1\}$ (abaikan token spesial `[CLS]`, `[SEP]`, dan tanda titik pemisah prompt `.`). Untuk setiap *query* ke-$q \in \{1, \dots, 900\}$, agregasikan logit token menjadi logit kelas $\tilde{z}_{T, q, c}$ menggunakan **Mean Pooling**:

$$\tilde{z}_{T, q, c} = \frac{1}{\vert{}\mathcal{I}_c\vert{}} \sum_{t \in \mathcal{I}_c} z_{T, q, t}$$

* **Mengapa Mean Pooling, bukan Max atau LogSumExp?** Jika panjang token frasa kelas 0 berbeda dengan kelas 1 (misal 3 token vs 5 token), `LogSumExp` akan membiaskan nilai logit ke kelas yang teksnya lebih panjang, sedangkan `Max` terlalu sensitif terhadap satu kata generik (seperti kata `"headlight"` yang muncul di kedua frasa). Mean pooling menjaga skala magnitudo logit tetap setara antar-kelas.
* **Jangan gunakan Softmax 2-kelas langsung:** Karena Grounding DINO menggunakan *sigmoid* independen per token, memaksa 2 kelas masuk ke *Softmax* akan memaksa *query* background (yang kedua logitnya bernilai negatif besar, misal $[-8.0, -7.8]$) berubah menjadi probabilitas tinggi $[0.45, 0.55]$. Pertahankan formulasi **Sigmoid dengan Temperatur ($T$)** untuk tiap kelas secara independen:

$$p_{T, q, c}(T) = \sigma\left(\frac{\tilde{z}_{T, q, c}}{T}\right) = \frac{1}{1 + \exp(-\tilde{z}_{T, q, c} / T)}$$



---

### 2. Pencocokan Box (`MATCH`) & Resolusi Konflik HITL (`PRIORITY`)

Dari $900$ *query* yang dihasilkan Grounding DINO per frame, sekitar $880+$ *query* adalah prediksi kosong (*background*). Jika seluruhnya didistilasi, gradien Student akan tenggelam oleh noise. Alur pencocokan harus dilakukan dalam **tiga tahap berurutan**:

#### Tahap A: Filtering Query Valid & Aturan Konflik HITL (Dapat dipre-komputasi atau saat loading)

1. **Confidence Floor ($\tau_{\text{conf}}$):** Buang semua *query* $q$ yang skor maksimumnya di bawah ambang batas (misal $\max_{c \in \{0,1\}} \sigma(\tilde{z}_{T,q,c}) < 0.25$).
2. **Resolusi Konflik dengan Label Manusia ($Y_{\text{HITL}}$):**
Untuk setiap *query* $q$ yang lolos filter, hitung $\text{IoU}(b_{T,q}, b_{\text{HITL}, m})$ terhadap semua anotasi manusia pada frame tersebut:
* **Kasus 1 (Koreksi Kelas oleh Manusia):** Jika $\max_m \text{IoU}(b_{T,q}, b_{\text{HITL}, m}) \ge 0.5$, cek kelas prediksi Teacher $\hat{c}_T = \arg\max_c \tilde{z}_{T,q,c}$. Jika $\hat{c}_T \neq y_{\text{HITL}, m^*}$, **tandai *query* $q$ sebagai tidak valid (mask = 0)**. Proposal Teacher yang salah kelas tidak boleh meracuni Student.
* **Kasus 2 (Penghapusan False Positive oleh Manusia):** Pada frame `HITL train` (yang proposal Teachernya sudah ditinjau manusia), jika sebuah *query* Teacher memiliki $\max_m \text{IoU}(b_{T,q}, b_{\text{HITL}, m}) < 0.1$, artinya manusia sengaja menghapus proposal tersebut (misal pantulan aspal atau lampu jalan). **Mask = 0** agar Student tidak dipaksa meniru *false positive* tersebut.
* **Kasus 3 (Konsisten / Unlabeled Pseudo):** Jika *query* $q$ cocok dengan kotak HITL dan kelasnya sepakat, atau berada di frame `pseudo yang diizinkan` dengan kepercayaan tinggi ($\ge 0.45$), **Mask = 1** (valid untuk distilasi).



#### Tahap B: Pemetaan Box Teacher ke Grid Prediksi YOLO11n

YOLO11n menghasilkan $8400$ sel prediksi (untuk input $640 \times 640$). Alih-alih menggunakan *Hungarian Matching* satu-ke-satu yang membuat gradien YOLO terlalu jarang (*sparse*), gunakan pendekatan **Spatial Anchor / IoU Matching**:

* Untuk setiap *query* Teacher valid $q$ (dengan kotak $b_{T,q}$), ambil semua sel grid YOLO11n $i$ yang titik pusatnya berada di dalam $b_{T,q}$ **dan** memiliki $\text{IoU}(\hat{b}_{S,i}, b_{T,q}) \ge 0.5$ (atau ambil *top-$k$* sel dengan nilai *Task-Aligned Metric* tertinggi terhadap kotak Teacher $b_{T,q}$, misal $k = 5$).
* Himpunan pasangan indeks ini membentuk himpunan pasangan valid $\mathcal{M} = \{(q, i)\}$.

---

### 3. Formulasi Distillation Loss ($\mathcal{L}_{\text{KD}}$) dan Bobot $\lambda$

Distilasi deteksi objek wajib mencakup **dua komponen**: distilasi semantik (*classification logits*) dan distilasi spasial (*bounding box*). Khusus untuk kasus lampu kendaraan yang menyilaukan (*glare*), batas *bounding box* bersifat kabur (*blooming*), sehingga *soft box target* dari Teacher sangat membantu Student mempelajari seberapa lebar halo cahaya yang dianggap sebagai objek.

#### A. Classification Distillation Loss ($\mathcal{L}_{\text{KD-cls}}$)

Menggunakan *Temperature-Scaled Binary Cross-Entropy* pada pasangan yang cocok $(q, i) \in \mathcal{M}$:

$$\mathcal{L}_{\text{KD-cls}} = \frac{1}{\vert{}\mathcal{M}\vert{}} \sum_{(q, i) \in \mathcal{M}} \sum_{c=0}^{1} T^2 \cdot \text{BCE}\left( \sigma\left(\frac{\tilde{z}_{T,q,c}}{T}\right), \, \sigma\left(\frac{z_{S,i,c}}{T}\right) \right)$$

* **Rekomendasi Temperatur ($T$):** Gunakan $T \in [2.0, 3.0]$. Jangan gunakan $T$ terlalu tinggi ($T > 5$) pada aktivasi *sigmoid* karena $\sigma(z/T) \to 0.5$ akan menarik semua prediksi ke arah ketidakpastian maksimal.

#### B. Bounding Box Localization Distillation Loss ($\mathcal{L}_{\text{KD-box}}$)

Karena Grounding DINO tidak memiliki distribusi *16-bin DFL* seperti YOLO11n, distilasi regresi dilakukan langsung pada koordinat kotak terdekode $\hat{b}_{S,i}$ menggunakan **CIoU / GIoU Loss** yang diboboti oleh tingkat kepercayaan Teacher $s_{T,q} = \max_c \sigma(\tilde{z}_{T,q,c})$:

$$\mathcal{L}_{\text{KD-box}} = \frac{1}{\vert{}\mathcal{M}\vert{}} \sum_{(q, i) \in \mathcal{M}} s_{T,q} \cdot \left(1 - \text{CIoU}\left(\hat{b}_{S,i}, \, b_{T,q}\right)\right)$$

Pembobotan dengan $s_{T,q}$ memastikan bahwa kotak Teacher yang sangat yakin memberi tarikan spasial lebih kuat daripada kotak yang ragu-ragu.

#### C. Total Loss & Kalibrasi $\lambda$

Pada implementasi default Ultralytics YOLO11, bobot *supervised loss* sudah memiliki pengali internal: $\mathcal{L}_{\text{YOLO-sup}} = 7.5\,\mathcal{L}_{\text{box}} + 0.5\,\mathcal{L}_{\text{cls}} + 1.5\,\mathcal{L}_{\text{dfl}}$. Agar sinyal distilasi selaras dengan skala gradien tersebut:

$$\mathcal{L}_{\text{Total}} = \mathcal{L}_{\text{YOLO-sup}} + \lambda_{\text{cls}} \mathcal{L}_{\text{KD-cls}} + \lambda_{\text{box}} \mathcal{L}_{\text{KD-box}}$$

* **Nilai awal yang aman:** $\lambda_{\text{cls}} = 0.5$ dan $\lambda_{\text{box}} = 1.5$.
* **Strategi *Loss Decay* (Opsional tapi sangat efektif):** Turunkan $\lambda_{\text{cls}}$ dan $\lambda_{\text{box}}$ secara kosinus menuju $0.1 \times \lambda_{\text{awal}}$ pada 20% *epoch* terakhir agar Student melakukan *fine-tuning* akhir murni terhadap label presisi manusia (`Gold` + `HITL`).

---

### 4. Skema Cache (`NB06e`) & Jebakan Transformasi Geometris di `NB07`

Ada satu jebakan teknis paling krusial dalam *offline detection distillation*: **ketidaksinkronan koordinat akibat augmentasi data**.

Jika di `NB07` kamu mengaktifkan augmentasi *Mosaic*, *Random Affine* (rotasi/translasi/skala), atau *Horizontal Flip*, koordinat `pred_boxes` yang dicache di `NB06e` akan menjadi **tidak valid** kecuali ikut ditransformasi.

**Aturan Reproduksi & Preprocessing:**

1. **Matikan Mosaic & MixUp selama fase distilasi** (atau gunakan `close_mosaic` sejak *epoch* 0 pada `NB07`). Hanya gunakan augmentasi fotometrik (HSV, brightness, contrast, blur) dan *Horizontal Flip* deterministik (di mana jika citra di-flip horizontal, koordinat $cx_{\text{cache}} \leftarrow 1.0 - cx_{\text{cache}}$).
2. **Simpan koordinat dalam format normalized `[cx, cy, w, h]**` relatif terhadap dimensi asli gambar (sebelum *letterbox padding* YOLO), lalu terapkan fungsi transformasi *letterbox* yang sama persis dengan label ground truth YOLO saat *dataloader* `NB07` memuat batch.

**Struktur Skema Cache per Frame (`<frame_id>.pt` atau `.parquet`):**

```json
{
  "frame_id": "cctv_simpang_01_00452",
  "source_split": "hitl_train",
  "meta": {
    "teacher_ckpt": "gdino_v3_ft_ep12.pth",
    "prompt": "glaring headlight . colored headlight .",
    "class_token_indices": {"0": [1, 2], "1": [4, 5]},
    "orig_size_wh": [1920, 1080],
    "teacher_input_size_wh": [1333, 800]
  },
  "detections": [
    {
      "query_idx": 42,
      "class_logits": [3.85, -1.20],
      "box_cxcywh_norm": [0.412, 0.635, 0.032, 0.028],
      "hitl_valid_mask": 1
    }
  ]
}

```

*(Menyimpan `class_logits` berdimensi 2 dan `hitl_valid_mask` setelah melewati pre-filter confidence floor $\ge 0.20$ di akhir `NB06e` akan memangkas ukuran file cache dari ratusan megabyte menjadi hanya beberapa megabyte dan mempercepat I/O training di `NB07` secara drastis).*