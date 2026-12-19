================================================================================
TAHAP 1 : PELATIHAN MODEL GURU (Berjalan Mandiri di Awal Waktu)
================================================================================

  [ INPUT LAYER ]        Tensor X, misal citra RGB: (3 x 224 x 224)
         |
         v
  [ HIDDEN LAYER 1..L ]  Konvolusi / Proyeksi Linear Dalam (Kapasitas Besar)
         |               u_T^(l) = W_T^(l) * h_T^(l-1) + b_T^(l)
         v
  [ ACTIVATION FUNC ]    Non-linearitas (ReLU / GELU): h_T^(l) = sigma(u_T^(l))
         |               -> Menghasilkan Feature Map: (2048 x 7 x 7)
         v
  [ POOLING LAYER ]      Global Average Pooling (GAP) -> mereduksi spasial
         |               -> Vektor Fitur Laten f_T berdimensi D_T = 2048
         v
  [ LINEAR HEAD ]        Proyeksi ke K kelas: z_T = W_cls * f_T + b_cls
         |               -> LOGITS MENTAH z_T in R^K (skor tak ternormalisasi)
         v
  [ SOFTMAX (T = 1) ]    p_T(1) = exp(z_T) / sum(exp(z_T))
         |
         v
  [ LOSS CE(y, p_T) ] ---> Backpropagation memperbarui bobot Teacher (theta_T)
         |
         v
  >>> HASIL TAHAP 1: Bobot Teacher dibekukan (theta_T* FROZEN) <<<
  >>> Logits z_T disimpan ke disk (atau dihitung via eval mode) <<<


--------------------------------------------------------------------------------
  JEDA WAKTU: Teacher tidak lagi dilatih (Gradien Teacher = 0)
--------------------------------------------------------------------------------


================================================================================
TAHAP 2 : DISTILASI KE MODEL MURID (Student Dilatih dengan Panduan Teacher)
================================================================================

  [ INPUT LAYER ]  Tensor X yang sama: (3 x 224 x 224)
         |
         +---------------------------------------+
         | (Jika on-the-fly, atau baca z_T disk) |
         v                                       v
  [ TEACHER (FROZEN) ]                    [ STUDENT (ACTIVE TRAINING) ]
  Hidden + Act + Pooling                  [ HIDDEN LAYER 1..M ] (Lebih dangkal)
         |                                       |  u_S^(m) = W_S^(m)*h_S^(m-1) + b
         v                                       v
  [ LINEAR HEAD ]                         [ ACTIVATION FUNC ] h_S^(m) = sigma(u)
         |                                       |  Feature Map: (512 x 7 x 7)
         v                                       v
  LOGITS z_T in R^K                       [ POOLING LAYER ] Global Avg Pooling
         |                                       |  Vektor Fitur f_S (D_S = 512)
         |                                       v
         |                                [ LINEAR HEAD ] z_S = W_cls*f_S + b
         |                                       |
         |                                LOGITS z_S in R^K
         |                                       |
         v                                       +---------------+
  [ SOFTMAX (T > 1) ]                     [ SOFTMAX (T > 1) ]    |
  p_T(T) = softmax(z_T / T)               p_S(T) = softmax(z_S/T)|
         |                                       |               |
         v                                       v               v
  +-----------------------------+         +-------------+  [ SOFTMAX (T = 1) ]
  | SOFT TARGETS p_T(T)         |         | SOFT PRED   |  p_S(1) = softmax(z_S)
  | [0.17, 0.78, 0.05]          |         | p_S(T)      |        |
  |  ^-- DARK KNOWLEDGE         |         +------+------+        v
  +--------------+--------------+                |         +-------------+
                 |                               |         | HARD PRED   |
                 +---------------+---------------+         | p_S(1)      |
                                 |                         +------+------+
                                 v                                |
                      +---------------------+                     |  +---------+
                      | LOSS DISTILASI      |                     |  | Label y |
                      | L_KD = KL(p_T||p_S) |                     |  | [0,1,0] |
                      +----------+----------+                     |  +----+----+
                                 |                                |       |
                                 |                                v       v
                                 |                         +-----------------+
                                 |                         | LOSS MURID      |
                                 |                         | L_CE = CE(y, p) |
                                 |                         +--------+--------+
                                 |                                  |
                                 +----------------+-----------------+
                                                  |
                                                  v
                                    +---------------------------+
                                    | TOTAL LOSS                |
                                    | L = a*T^2*L_KD + (1-a)L_CE|
                                    +-------------+-------------+
                                                  |
                                                  v
                        Backprop HANYA memperbarui bobot Student (theta_S)