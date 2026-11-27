# KONSEP TEKNIS: 9

---

## 0. Ikhtisar Penelitian Skripsi: Objek Riset & Metodologi Inti

### 0.1 Apa yang Diteliti dalam Skripsi Ini? (What We Are Researching)
Penelitian ini berfokus pada **Forensic Voice Comparison (FVC)** atau Evaluasi Pembicara Forensik berbasis kerangka kerja probabilitas standar internasional (ENFSI / ISO/IEC 17025). 

Secara spesifik, penelitian ini meneliti:
1. **Perbandingan Komparatif Antara Dua Paradigma Representasi Suara:**
   - **Pendekatan Akustik-Spektral Klasik (*Handcrafted Cepstral Features*):** Mel-Frequency Cepstral Coefficients (MFCC) dan Linear-Frequency Cepstral Coefficients (LFCC) yang dirangkum dengan *temporal statistical pooling* (mean dan standar deviasi).
   - **Pendekatan Deep Learning Modern (*Deep Speaker Embedding*):** Arsitektur neural network mutakhir *Frozen Pretrained ECAPA-TDNN* (192 dimensi) yang telah dilatih pada corpus masif VoxCeleb.
2. **Uji Ketahanan Sistem terhadap Realitas Forensik (*Acoustic Mismatch Robustness*):**
   - Menguji apakah deep learning (ECAPA-TDNN) yang unggul pada kondisi laboratorium (*clean condition*) tetap unggul atau justru rentan runtuh ketika rekaman barang bukti mengalami degradasi akustik parah:
     - **Durasi sangat pendek** (1.0s, 2.0s, dan 4.0s).
     - **Derau latar belakang (*additive Gaussian noise*)** dengan SNR 20 dB dan 10 dB.
     - **Keterbatasan kanal transmisi telepon** (*telephone bandpass filter* 300–3400 Hz).
3. **Efektivitas Kalibrasi Skor dan Fusi Multi-Sistem:**
   - Meneliti seberapa efektif **Kalibrasi Skor Berbasis Regresi Logistik (*Score-to-LogLR Calibration*)** dalam mengubah skor mentah menjadi bukti probabilistik yang seimbang (*unbiased*).
   - Meneliti apakah **Fusi Terkalibrasi (*Calibrated Score Fusion*)** yang menggabungkan fitur spektral klasik dan deep embedding mampu menghasilkan kinerja yang lebih tangguh dan menekan risiko kesalahan fatal di pengadilan dibanding sistem tunggal.

---

### 0.2 Metode Apa yang Digunakan? (Methods Used)
Metodologi yang digunakan dalam penelitian ini tersusun dalam sebuah *pipeline* evaluasi forensik terkalibrasi:

1. **Metode Representasi & Ekstraksi Fitur:**
   - **MFCC:** Ekstraksi 30 koefisien cepstral berbasis filterbank Mel non-linier (meniru sensitivitas pendengaran manusia) + Delta + Statistical Pooling (120 dimensi).
   - **LFCC:** Ekstraksi 30 koefisien cepstral berbasis filterbank linier seragam (menangkap resolusi frekuensi tinggi) + Delta + Statistical Pooling (120 dimensi).
   - **Frozen ECAPA-TDNN:** Model *Time Delay Neural Network* dengan mekanisme *Channel-and-Context Attention* dan *Squeeze-and-Excitation* untuk mengekstrak vektor embedding 192 dimensi. Model dibekukan (*frozen*) tanpa pelatihan ulang agar representasinya murni independen dari dataset pengujian.

2. **Metode Perhitungan Skor Kemiripan Mentah (*Raw Scoring*):**
   - **Reference Profiling (Centroid):** Rata-rata vektor fitur dari 4 rekaman kontrol tersangka untuk membentuk representasi stabil pembicara referensi ($\mathbf{c}_{\text{ref}}$).
   - **Cosine Similarity:** Digunakan untuk skor representasi deep embedding ECAPA-TDNN (mengukur sudut arah vektor pada *hyper-sphere*).
   - **Negative Standardized Euclidean Distance:** Digunakan untuk skor representasi MFCC dan LFCC (menghitung jarak terbobot dispersi variansi populasi, bernilai negatif agar skor tinggi merepresentasikan kesamaan).

3. **Metode Kalibrasi Skor ke Log-Likelihood Ratio (*Probabilistic Calibration*):**
   - **Balanced Linear Logistic Regression:** Memetakan skor mentah uncalibrated ($s$) menjadi nilai $\log_e(\text{LR})$ dengan estimasi bobot skala ($\alpha$) dan offset ($\beta$) menggunakan pembobotan kelas seimbang (*Equal Prior Weighting*). Proses penyesuaian (*fitting*) dilakukan **hanya** pada subset *Calibration Speakers* independen.

4. **Metode Penggabungan Multi-Sistem (*Calibrated Multi-System Fusion*):**
   - **Multivariate Logistic Regression dengan Regularisasi $L_2$:** Menggabungkan skor mentah terstandarisasi dari ketiga sistem ($s_{\text{MFCC}}, s_{\text{LFCC}}, s_{\text{ECAPA}}$) menjadi satu nilai LogLR gabungan terkalibrasi secara simultan.

5. **Metode Simulasi Gangguan Akustik (*Mismatch Simulation*):**
   - **Temporal Truncation:** Pemotongan durasi sinyal questioned secara presisi pada 1.0s, 2.0s, dan 4.0s.
   - **Additive White Gaussian Noise (AWGN):** Injeksi derau sintetik pada tingkat SNR 20 dB dan 10 dB.
   - **IIR Butterworth Bandpass Filtering:** Filter orde 6 dengan frekuensi batas 300 Hz – 3400 Hz untuk menyimulasikan spektrum transmisi telekomunikasi narrowband.

6. **Metode Evaluasi Kinerja Forensik:**
   - **$C_{llr}$ (Log-Likelihood-Ratio Cost):** Metrik penalti informasi standar ISO/BOSARIS untuk mengukur keandalan nilai LR secara keseluruhan.
   - **$\min C_{llr}$ & Calibration Loss ($C_{loss}$):** Mengisolasi daya pembeda murni (*discrimination*) dan mengukur kerugian akibat kesalahan kalibrasi.
   - **EER (Equal Error Rate):** Titik ekuilibrium antara FAR dan FRR untuk menilai separasi skor dasar.
   - **Evaluasi Misleading & Strong Misleading Evidence:** Menghitung persentase kemunculan nilai LR yang bertentangan dengan kebenaran faktual (terutama $|\text{LR}| \ge 10$).
   - **Speaker-Level Bootstrap Confidence Interval:** Estimasi ketidakpastian metrik dengan resampling 1000 iterasi pada level entitas pembicara (*speaker cluster*).

---

### 0.3 Penjelasan Rinci Alur Kerja Metode (Method Pipeline Explanation)

Alur kerja evaluasi forensik dalam penelitian ini dirancang linier dan terisolasi ketat:

```
[ Audio Masukan: Questioned (Eq) & Reference (Er) ]
                       │
      ┌────────────────┴────────────────┐
      ▼                                 ▼
[ Kondisi Mismatch ]           [ Kondisi Kontrol/Clean ]
(Durasi 1-4s / Noise / Bandpass)  (Rekaman Tersangka Asli)
      │                                 │
      ├─────────────────────────────────┘
      ▼
[ Ekstraksi Fitur Paralel ]
  ├── 1. MFCC + Pooling (120-d)
  ├── 2. LFCC + Pooling (120-d)
  └── 3. ECAPA-TDNN Embedding (192-d)
      │
      ▼
[ Perhitungan Raw Score vs Reference Centroid ]
  ├── s_MFCC  : Neg. Standardized Distance
  ├── s_LFCC  : Neg. Standardized Distance
  └── s_ECAPA : Cosine Similarity
      │
      ├─────────────────────────────────┐
      ▼                                 ▼
[ Single-System Calibration ]   [ Calibrated Fusion ]
(Logistic Regression per model)  (Multivariate L2-regularized)
      │                                 │
      └────────────────┬────────────────┘
                       ▼
           [ Log-Likelihood Ratio (LogLR) ]
                       │
                       ▼
[ Evaluasi Forensik Standar ISO/BOSARIS ]
  ├── Cllr, min Cllr, Closs
  ├── Misleading Evidence Rate (|LR| >= 10)
  ├── Kurva Tippett & DET Plot
  └── Speaker-level Bootstrap 95% CI
```

**Mengapa Alur Ini Dipilih?**
1. **Pemisahan Peran:** Fitur deep learning dan cepstral hanya bertugas mengekstrak karakteristik suara, sedangkan penentuan tingkat keyakinan diserahkan sepenuhnya ke tahap kalibrasi statistik.
2. **Independensi Mutlak:** Parameter kalibrator dan fusi tidak pernah melihat data uji (*independent validation set*), menjamin tidak adanya bias optimasi (*data leakage*).
3. **Penyajian Bukti Standar Hukum:** Seluruh hasil akhir berupa rasio kemungkinan (LR) yang siap diserahkan kepada majelis hakim, bukan keputusan sepihak mesin.

---

## 1. Definisi Tugas dan Kerangka Evaluasi Forensik

### 1.1 Objek Evaluasi
Dalam evaluasi pembicara forensik (*forensic voice comparison*), terdapat dua rekaman audio utama:
- **Questioned Recording ($E_q$):** Rekaman barang bukti dari sumber yang belum dipastikan identitasnya.
- **Reference Recording ($E_r$):** Rekaman kontrol dari seorang pembicara (tersangka) yang identitasnya diketahui.

Tujuan sistem adalah mengevaluasi derajat dukungan bukti akustik ($E = \{E_q, E_r\}$) terhadap salah satu dari dua proposisi yang saling meniadakan (*mutually exclusive*).

### 1.2 Proposisi Forensik (Hypotheses)
- **$H_p$ (Prosecution Hypothesis / Same-Speaker):** Rekaman bukti ($E_q$) dan rekaman tersangka ($E_r$) diproduksi oleh pembicara yang sama.
- **$H_d$ (Defense Hypothesis / Different-Speaker):** Rekaman bukti ($E_q$) dan rekaman tersangka ($E_r$) diproduksi oleh dua pembicara berbeda yang berasal dari populasi acuan relevan (*relevant potential population*).

### 1.3 Likelihood Ratio (LR) dan Teorema Bayes
Berdasarkan standar interpretasi bukti forensik (ENFSI, ISO/IEC 17025), output sistem teknis forensik **bukan** probabilitas posterior bahwa tersangka bersalah ($P(H_p \mid E)$), melainkan **Likelihood Ratio (LR)**:

$$\text{LR} = \frac{P(E \mid H_p, I)}{P(E \mid H_d, I)}$$

Di mana $I$ adalah informasi latar belakang kasus (*case background information*).

Hubungan antara Likelihood Ratio dengan keputusan pengadilan diatur oleh Teorema Bayes dalam bentuk *Odds*:

$$\underbrace{\frac{P(H_p \mid E, I)}{P(H_d \mid E, I)}}_{\text{Posterior Odds}} = \underbrace{\frac{P(H_p \mid I)}{P(H_d \mid I)}}_{\text{Prior Odds}} \times \underbrace{\frac{P(E \mid H_p, I)}{P(E \mid H_d, I)}}_{\text{Likelihood Ratio (LR)}}$$

- **Prior Odds:** Dipertimbangkan oleh Hakim/Juri berdasarkan fakta non-akustik (alibi, saksi mata, motif).
- **Likelihood Ratio (LR):** Dihitung oleh Ahli Forensik secara independen murni dari bukti sinyal suara.
- **Posterior Odds:** Keputusan akhir mengenai kesalahan terdakwa yang ditentukan oleh Pengadilan.

Interpretasi nilai $\log_e(\text{LR})$:
- $\log(\text{LR}) > 0 \implies \text{LR} > 1$: Bukti akustik lebih mendukung $H_p$ dibanding $H_d$.
- $\log(\text{LR}) = 0 \implies \text{LR} = 1$: Bukti tidak informatif (netral).
- $\log(\text{LR}) < 0 \implies \text{LR} < 1$: Bukti akustik lebih mendukung $H_d$ dibanding $H_p$.

---

## 1.4 Permasalahan-Permasalahan Kritis dalam Akustik Forensik Dunia Nyata (Real-World Forensic Challenges)

Dalam praktiknya, analisis suara forensik dihadapkan pada serangkaian permasalahan rumit yang membedakannya secara fundamental dari aplikasi komersial (seperti biometrik pembuka smartphone atau smart speaker):

### A. Permasalahan Mismatch dan Degradasi Sinyal Tak Terkendali
- **Perbedaan Kualitas Perangkat (Channel & Device Mismatch):** Rekaman bukti kejahatan ($E_q$) biasanya berasal dari rekaman tersembunyi, penyadapan telepon, CCTV, atau voice note WhatsApp terkompresi dengan mikrofon berkualitas rendah. Sebaliknya, rekaman tersangka ($E_r$) biasanya direkam di ruang interogasi dengan mikrofon berkualitas tinggi.
- **Sparsitas Durasi Rekaman (Extreme Duration Sparsity):** Percakapan kriminal seringkali sangat singkat (misal ancaman bom, instruksi transaksi ilegal, atau makian yang berdurasi 1–2 detik). Model neural network modern umumnya dioptimasi pada rekaman 3–10 detik, sehingga performanya dapat runtuh secara dramatis pada durasi di bawah 2 detik.
- **Gangguan Akustik Lingkungan (Acoustic Noise):** Suara latar belakang (lalu lintas kendaraan, kerumunan kafe, gema ruangan/reverberasi) mengubah bentuk envelope spektral sinyal, mengaburkan identitas akustik pembicara.

### B. Bahaya Overconfidence & Misleading Evidence di Ruang Sidang
- Model AI/Deep Learning seringkali mengalami **overconfidence**: menghasilkan probabilitas atau skor kemiripan yang sangat ekstrim mendekati 1.0 atau 0.0 meskipun sinyal masukan telah terdistorsi.
- Jika sistem menghasilkan nilai Likelihood Ratio yang sangat tinggi mendukung tersangka bersalah ($\text{LR} \ge 10.000$) pada kasus di mana pelakunya sebenarnya orang lain (*Strong Misleading Evidence against Defense*), ini dapat berujung pada **peradilan sesat (*wrongful conviction / miscarriage of justice*)**.
- Sebaliknya, jika sistem menghasilkan $\text{LR} \le 0.0001$ padahal pelakunya adalah tersangka, pelaku kejahatan dapat bebas dari jerat hukum. Oleh karena itu, evaluasi forensik menuntut sistem yang jujur akan ketidakpastiannya (*well-calibrated*).

### C. Dilema "Black Box" vs Kebutuhan Eksplanasi Fonetik-Akustik (Interpretability)
- **Deep Learning (ECAPA-TDNN):** Memiliki daya pembeda (*discrimination*) yang luar biasa tajam, namun representasi embedding 192 dimensi bersifat *black-box*. Sangat sulit menjelaskan kepada hakim atau pengacara mengapa vektor tertentu memiliki cosine similarity tinggi secara akustik fonetik.
- **Representasi Spektral Klasik (MFCC & LFCC):** Memiliki dimensi representasi yang lebih mudah dihubungkan dengan karakteristik anatomi saluran vokal manusia (*vocal tract acoustics*, formants, spectral tilt). Namun, daya pembedanya lebih rendah pada kondisi unconstrained.
- Skripsi ini meneliti apakah menggabungkan kedua pendekatan ini (*fusion*) dapat menjembatani keandalan statistik dengan stabilitas fitur.

### D. Bahaya Jebakan Ambang Batas Biner (*The Binary Decision Trap*)
- Banyak praktisi keliru memperlakukan sistem pengenalan suara otomatis (ASR/ASV) dengan aturan biner: "Jika skor > threshold, maka SAMA; jika tidak, BEDA".
- Dalam hukum forensik internasional, penggunaan ambang batas biner oleh saksi ahli adalah pelanggaran yurisdiksi, karena **hanya Hakim yang berhak memutuskan bersalah atau tidak**. Tugas ahli hanyalah memberikan skala kekuatan bukti melalui Likelihood Ratio.

### E. Masalah Kebocoran Data dan Bias Pembicara (*Speaker Leakage & Overfitting*)
- Pada penelitian biometrik, jika data suara dari pembicara yang sama muncul di data pelatihan kalibrasi dan data pengujian validasi, hasil evaluasi akan tampak sempurna secara semu (*false sense of security*).
- Pada sistem forensik nyata, tersangka dan pelaku adalah orang baru yang belum pernah dilihat oleh sistem sebelumnya. Oleh karena itu, protokol pembagian data wajib berstatus **Speaker-Disjoint**.

---

## 2. Discrimination vs Calibration

Evaluasi sistem biometrik forensik terbagi menjadi dua dimensi kinerja yang independen:

### 2.1 Discrimination (Daya Pembeda)
- **Definisi:** Kemampuan sistem untuk memisahkan distribusi skor antara pasangan target ($H_p$ benar) dan pasangan non-target ($H_d$ benar).
- **Karakteristik:** Discrimination hanya bergantung pada **urutan relatif (*rank ordering*)** dari skor, bukan pada nilai absolut skor tersebut.
- **Metrik Evaluasi:** 
  - **EER (Equal Error Rate):** Titik potong (*threshold*) di mana False Acceptance Rate (FAR) sama dengan False Rejection Rate (FRR).
  - **$\min C_{llr}$ (Minimum Log-Likelihood-Ratio Cost):** Batas teoritis diskriminasi sistem yang dihitung setelah skor ditransformasikan secara monotonik optimal menggunakan Isotonic Regression (*Pool Adjacent Violators algorithm*).

### 2.2 Calibration (Kalibrasi Skor-ke-LogLR)
- **Definisi:** Ketepatan nilai absolut skor saat diinterpretasikan sebagai nilai log-likelihood ratio probabilistik yang sebenarnya.
- **Karakteristik:** Sistem dapat memiliki diskriminasi sempurna (EER = 0%), tetapi kalibrasi yang sangat buruk jika nilai skor yang dihasilkan bergeser (*offset shift*) atau berskala terlalu lebar/sempit (*scaling error*).
- **Metrik Evaluasi:**
  - **$C_{llr}$ (Log-Likelihood-Ratio Cost):** Metrik penalti informasi standar ISO/BOSARIS. Menghitung penalti logaritmik terhadap keakuratan LR pada seluruh trial validasi:
    $$C_{llr} = \frac{1}{2} \left( \frac{1}{N_t} \sum_{i \in \text{target}} \log_2 (1 + e^{-\text{llr}_i}) + \frac{1}{N_{nt}} \sum_{j \in \text{non-target}} \log_2 (1 + e^{\text{llr}_j}) \right)$$
  - **Calibration Loss ($C_{loss}$):** Selisih langsung antara $C_{llr}$ dan $\min C_{llr}$:
    $$C_{loss} = C_{llr} - \min C_{llr}$$
    Menunjukkan proporsi degradasi performa yang murni diakibatkan oleh kesalahan skala kalibrasi, bukan kegagalan fitur representasi.

### 2.3 Overconfidence
- **Definisi:** Fenomena ketika model menghasilkan nilai $|\log(\text{LR})|$ yang sangat besar secara ekstrem (misal $|\log(\text{LR})| > 10$), padahal tingkat ketidakpastian empiris sinyal tinggi.
- Dalam konteks hukum, *overconfidence* yang mengarah pada kesimpulan yang salah diklasifikasikan sebagai:
  - **Misleading Evidence:** Kondisi di mana $\log(\text{LR}) < 0$ untuk target trial, atau $\log(\text{LR}) > 0$ untuk non-target trial.
  - **Strong Misleading Evidence:** Misleading evidence dengan magnitudo $|\text{LR}| \ge 10$ ($|\log_e(\text{LR})| \ge \ln(10) \approx 2.3026$).

---

## 3. Tiga Representasi Sinyal yang Dibandingkan

### 3.1 MFCC (Mel-Frequency Cepstral Coefficients)
- **Metode Ekstraksi:**
  1. Transformasi Fourier jangka pendek (STFT) dengan frame 25 ms dan hop 10 ms.
  2. Pemetaan spektrum daya ke skala Mel segitiga (resolusi non-linier: padat pada frekuensi rendah $< 1000$ Hz, logaritmik pada frekuensi tinggi).
  3. Logaritma energi filterbank diikuti oleh Discrete Cosine Transform (DCT-II).
  4. Pengambilan 30 koefisien cepstral awal + turunan pertama (Delta MFCC).
- **Representasi Utterance:** Temporal statistical pooling (perhitungan Mean dan Standard Deviation sepanjang waktu) menghasilkan vektor berdimensi tetap $30 \times 4 = 120$.
- **Peran:** Baseline representasi envelope spektral akustik konvensional.

### 3.2 LFCC (Linear-Frequency Cepstral Coefficients)
- **Metode Ekstraksi:**
  1. STFT dengan parameter frame dan hop yang sama dengan MFCC.
  2. Pemetaan spektrum ke filterbank segitiga dengan spasi linier seragam dari 20 Hz hingga 8000 Hz ($F_s/2$).
  3. Logaritma energi filterbank + DCT + Delta + Statistical Pooling (Mean & Std).
- **Peran:** Baseline spektral linier. Menilai apakah resolusi frekuensi tinggi yang setara dengan frekuensi rendah memberikan informasi komplementer terhadap filterbank Mel, terutama saat terjadi distorsi kanal.

### 3.3 Frozen Pretrained ECAPA-TDNN
- **Arsitektur:** *Emphasized Channel Attention, Propagation and Aggregation in Time Delay Neural Network*.
- **Konfigurasi:** Model pretrained resmi dari SpeechBrain (`speechbrain/spkrec-ecapa-voxceleb`) yang telah dilatih pada corpus VoxCeleb.
- **Peran:** Representasi *deep speaker embedding* mutakhir (vektor 192 dimensi).
- **Status "Frozen":** Bobot neural network dibekukan (*no gradient update / no fine-tuning*). Model difungsikan murni sebagai *feature extractor*.

---

## 4. Metode Perhitungan Skor Mentah (Raw Scoring)

Untuk setiap trial antara rekaman bukti (*questioned*) dan profil pembicara tersangka (*reference*):
1. **Reference Centroid:** Vektor rata-rata dari 3–5 rekaman reference pembicara tersangka:
   $$\mathbf{c}_{\text{ref}} = \frac{1}{K} \sum_{k=1}^K \mathbf{v}_{\text{ref}, k}$$
2. **Scoring ECAPA (Cosine Similarity):**
   $$s_{\text{ECAPA}} = \frac{\mathbf{v}_q \cdot \mathbf{c}_{\text{ref}}}{\|\mathbf{v}_q\|_2 \|\mathbf{c}_{\text{ref}}\|_2}$$
3. **Scoring MFCC & LFCC (Negative Standardized Distance):**
   $$s_{\text{cepstral}} = - \frac{1}{D} \sum_{d=1}^D \left( \frac{v_{q, d} - c_{\text{ref}, d}}{\sigma_d} \right)^2$$
   Di mana $\sigma_d$ adalah standar deviasi fitur dimensi ke-$d$ pada populasi development. Tanda minus digunakan agar skor yang lebih tinggi konsisten menunjukkan kemiripan yang lebih besar ($H_p$).

---

## 5. Mekanisme Kalibrasi Regresi Logistik (Score-to-LogLR Calibration)

Skor mentah $s$ dipetakan menjadi $\log_e(\text{LR})$ menggunakan model regresi logistik linier:

$$\log(\text{LR}) = \alpha \cdot \bar{s} + \beta$$

Di mana:
- $\bar{s}$ adalah skor mentah yang telah distandardisasi ($z$-score).
- Parameter $\alpha$ (skala) dan $\beta$ (offset) diestimasi **hanya** menggunakan data dari kelompok **Calibration Speakers**.
- **Koreksi Bobot Kelas (Equal Prior Weighting):**
  Untuk mencegah bias akibat rasio target/non-target yang tidak seimbang pada set kalibrasi, bobot setiap sampel $i$ ditentukan sebagai:
  $$w_i = \begin{cases} \frac{N}{2 \cdot N_t}, & \text{jika } y_i = 1 \text{ (target)} \\ \frac{N}{2 \cdot N_{nt}}, & \text{jika } y_i = 0 \text{ (non-target)} \end{cases}$$
  Hal ini menjamin bahwa titik potong logLR = 0 merepresentasikan prior kelas yang seimbang ($P(H_p) = P(H_d) = 0.5$).

---

## 6. Kondisi Mismatch yang Diuji

Eksperimen mengevaluasi ketahanan sistem terhadap empat kondisi degradasi akustik terkontrol:

1. **Duration Mismatch:**
   - Audio questioned dipotong tepat menjadi: 1.0 detik, 2.0 detik, dan 4.0 detik.
   - Menguji degradasi estimasi parameter statistik dan ketahanan representasi embedding terhadap segmen temporal pendek.
2. **Additive Gaussian Noise Mismatch:**
   - Penambahan derau putih (*white Gaussian noise*) dengan Signal-to-Noise Ratio (SNR) terkontrol: **20 dB** (derau ringan) dan **10 dB** (derau moderat).
3. **Telephone Bandpass Mismatch:**
   - Penyaringan sinyal menggunakan filter IIR Butterworth orde 6 dengan frekuensi cut-off **300 Hz – 3400 Hz**.
   - Merepresentasikan degradasi spektral akibat transmisi PSTN / seluler narrowband.
4. **Calibrated Fusion:**
   - Penggabungan skor multi-sistem menggunakan regresi logistik multivariat:
     $$\log(\text{LR}_{\text{fused}}) = w_{\text{MFCC}} \cdot s_{\text{MFCC}} + w_{\text{LFCC}} \cdot s_{\text{LFCC}} + w_{\text{ECAPA}} \cdot s_{\text{ECAPA}} + b$$
   - Ditujukan untuk menguji apakah fusi linier dengan regularisasi $L_2$ ($C=0.3$) mampu menekan $C_{llr}$ dan mengurangi *strong misleading evidence*.

---

## 7. Protokol Integritas Data (Data Leakage Prevention)

Untuk menjamin keabsahan klaim forensik:
1. **Speaker-Disjoint Splitting:**
   - Seluruh pembicara dibagi menjadi 3 himpunan yang saling lepas: `Development`, `Calibration`, dan `Independent Validation`.
   - Tidak ada satu pun pembicara di set kalibrasi atau pengembangan yang diperbolehkan muncul di set validasi independen.
2. **Pemisahan Reference dan Questioned:**
   - File rekaman audio yang digunakan untuk membentuk model reference tidak boleh digunakan sebagai audio questioned.
3. **Protokol Mismatch:**
   - Transformasi mismatch hanya diterapkan pada audio questioned. Model reference diasumsikan direkam pada kondisi standar kontrol (*clean*).
