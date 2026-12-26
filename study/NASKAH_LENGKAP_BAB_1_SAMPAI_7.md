# NASKAH LENGKAP SKRIPSI (BAB I – BAB VII)
**Judul Penelitian:** Evaluasi Komparatif Representasi Akustik Spektral-Cepstral dan *Frozen* ECAPA-TDNN Embedding dengan Kalibrasi *Log-Likelihood Ratio* pada *Forensic Voice Comparison* (VCTK Corpus v0.92)

> **Petunjuk Penggunaan File Ini:**  
> File ini menyatukan seluruh draft **Bab I hingga Bab VII** dalam satu dokumen yang sudah disinkronkan **100% dengan hasil eksperimen VCTK Corpus v0.92 final** (`results/real_experiment_v2/`). Penanda `[SISIPKAN GAMBAR ...]` menunjukkan posisi tepat untuk memasukkan gambar saat menyalin ke dokumen Word/LaTeX.

---

# BAB I: PENDAHULUAN

### 1.1 Latar Belakang
1. **Konteks Global:** Penggunaan rekaman suara sebagai barang bukti digital di persidangan pidana maupun perdata (seperti kasus pemerasan, terorisme, ancaman, dan penipuan telepon) terus meningkat seiring pesatnya komunikasi digital.
2. **Fenomena Spesifik:** Pendekatan evaluasi bukti suara forensik (*Forensic Voice Comparison* / FVC) telah bergeser dari metode auditori subjektif menuju pendekatan objektif komputasional berbasis rasio kemungkinan (*Likelihood Ratio* / LR) sesuai pedoman internasional ENFSI (*European Network of Forensic Science Institutes*).
3. **Dampak Masalah:** Dalam ranah hukum, sistem verifikasi suara tidak hanya dituntut memiliki pemisahan skor yang baik, tetapi juga probabilitas bukti yang terkalibrasi. Kegagalan kalibrasi dapat memicu *misleading evidence* (bukti menyesatkan) dan *overconfidence*, yang berisiko menyebabkan vonis keliru terhadap individu yang tidak bersalah.
4. **Literatur Terkait:** Representasi akustik konvensional berbasis *filterbank* seperti *Mel-Frequency Cepstral Coefficients* (MFCC) dan *Linear Frequency Cepstral Coefficients* (LFCC) masih sering dijadikan rujukan awal, sementara model *deep speaker embedding* modern seperti **ECAPA-TDNN** menawarkan representasi pembicara berdimensi tetap yang jauh lebih diskriminatif.
5. **Research Gap:** Belum banyak kajian komprehensif yang membandingkan secara adil dan terkalibrasi antara representasi *spectral-cepstral* ter-pooling (MFCC/LFCC) dan *frozen pretrained* ECAPA-TDNN pada kondisi bersih (*clean*) maupun ketika barang bukti mengalami degradasi nyata (*mismatch* durasi pendek, derau lingkungan, kanal telepon, dan kuantisasi *codec*), serta menguji apakah fusi multi-skor benar-benar meningkatkan kekuatan bukti tanpa memicu *overconfidence*.
6. **Solusi / Pendekatan:** Penelitian ini membangun pipeline FVC yang *reproducible* dan *speaker-disjoint* pada VCTK Corpus v0.92, mengonversi skor mentah (*cosine similarity*) menjadi *calibrated log-likelihood ratio* ($\text{logLR}$) melalui regresi logistik, dan mengevaluasinya menggunakan metrik baku forensik (EER, $\min C_{llr}$, $C_{llr}$, *calibration loss*, dan *misleading evidence rate*).
7. **Urgensi & Kontribusi:** Hasil penelitian memberikan bukti empiris serta batasan operasional yang jelas bagi praktisi dan saksi ahli forensik digital dalam memilih representasi bukti suara dan mencegah risiko *overconfidence* pada fusi multi-sistem.

### 1.2 Rumusan Masalah
1. Apakah *raw score* dari *frozen* ECAPA-TDNN embedding memiliki diskriminasi ($\text{EER}$, $\min C_{llr}$) yang lebih baik dibandingkan *pooled* MFCC dan LFCC pada kondisi *clean*?
2. Apakah sistem dengan EER terbaik dapat menghasilkan $C_{llr}$ dan *calibration loss* terbaik setelah melalui proses *score-to-LR calibration*?
3. Seberapa besar pengaruh *mismatch* berupa durasi pendek, *noise*, kanal telepon, dan *codec* terhadap performa masing-masing representasi?
4. Apakah *calibrated fusion* antara *evidence spectral-cepstral* dan *speaker-embedding* dapat memperbaiki kekuatan *evidence* dibandingkan sistem tunggal terbaik, tanpa menimbulkan *overconfidence* pada kondisi *mismatch*?

### 1.3 Tujuan Penelitian
1. Membangun pipeline *reproducible* untuk ekstraksi fitur MFCC, LFCC, dan *embedding* ECAPA-TDNN pada VCTK Corpus v0.92 dengan protokol *speaker-disjoint*.
2. Mengukur dan membandingkan diskriminasi ($\text{EER}$, $\min C_{llr}$) serta kalibrasi ($C_{llr}$, *calibration loss*) dari ketiga representasi *evidence* pada kondisi *clean* dan *mismatched*.
3. Menganalisis ketahanan (*robustness*) masing-masing representasi terhadap durasi pendek, *noise*, kanal telepon, dan *codec*.
4. Membangun serta mengevaluasi *calibrated score-level fusion* antara *evidence spectral-cepstral* dan *speaker-embedding* menggunakan *Logistic Regression*.

### 1.4 Batasan Masalah
- Dataset menggunakan subset terkontrol dari **VCTK Corpus v0.92** sebanyak **48 penutur** (24 laki-laki, 24 perempuan) dengan pembagian *speaker-disjoint* (`24 development / 12 calibration / 12 validation`), total 384 rekaman (`Mic 1`, di-*downsample* ke `16.000 Hz mono`), menggunakan `RANDOM_SEED = 2026`.
- Representasi MFCC dan LFCC masing-masing menggunakan vektor ter-pooling berdimensi **123** (20 statis + 20 $\Delta$ + 20 $\Delta\Delta$ dengan *mean* & *std pooling*, ditambah 3 fitur spektral).
- Model **ECAPA-TDNN** digunakan dalam mode *frozen pretrained* (`spkrec-ecapa-voxceleb`, 192 dimensi) tanpa *fine-tuning* atau pelatihan ulang.
- Skenario *mismatch* dibatasi pada 4 jenis degradasi sinyal aktual: durasi pendek (`2,0 s` dan `1,0 s`), *noise* AWGN (`SNR 20 dB` dan `10 dB`), kanal telepon (*bandpass* `300–3400 Hz`), dan kuantisasi *codec* `8-bit`.

### 1.5 Manfaat Penelitian
- **Teoritis:** Memperkaya kajian empiris mengenai kalibrasi probabilistik ($\text{logLR}$ dan $C_{llr}$) serta fenomena *overconfidence* pada fusi bukti suara forensik.
- **Praktis:** Menjadi acuan teknis dan metodologis bagi penyidik maupun saksi ahli forensik audio dalam menentukan kelayakan rekaman barang bukti berdasarkan durasi dan kondisi kanal.

### 1.6 Sistematika Pembahasan
Naskah disusun dalam tujuh bab: **Bab I** Pendahuluan, **Bab II** Landasan Kepustakaan, **Bab III** Metodologi Penelitian, **Bab IV** Rekayasa Persyaratan, **Bab V** Perancangan dan Implementasi, **Bab VI** Pengujian dan Analisis, serta **Bab VII** Penutup.

---

# BAB II: LANDASAN KEPUSTAKAAN

### 2.1 Penelitian Terdahulu
> **[SISIPKAN TABEL 2.1 — Ringkasan Studi Literatur Terdahulu]**  
> Kelompokkan studi literatur ke dalam 3 kategori:
> 1. Representasi *Spectral-Cepstral* (MFCC/LFCC) pada pengenalan penutur.
> 2. *Deep Speaker Embedding* (x-vector, ECAPA-TDNN — Desplanques et al., 2020).
> 3. Kalibrasi *Likelihood Ratio* Forensik & Metrik $C_{llr}$ (Brümmer & du Preez, 2006; Morrison, 2013).

### 2.2 Paradigma Forensik Suara & Likelihood Ratio
Dalam pembuktian hukum, kekuatan bukti suara dinyatakan dengan membandingkan dua hipotesis yang saling eksklusif:
- $H_p$ (*Prosecution Hypothesis*): Rekaman barang bukti (*questioned*) berasal dari penutur yang sama dengan rekaman pembanding (*known*).
- $H_d$ (*Defense Hypothesis*): Rekaman barang bukti berasal dari penutur yang berbeda.

Rasio kemungkinan (*Likelihood Ratio*) dirumuskan sebagai:
$$LR = \frac{P(E \mid H_p)}{P(E \mid H_d)}$$
atau dalam bentuk logaritma natural/basis-10 ($\text{logLR}$). Nilai $\text{logLR} > 0$ mendukung $H_p$, sedangkan $\text{logLR} < 0$ mendukung $H_d$, yang selanjutnya diterjemahkan ke dalam skala verbal standar ENFSI.

### 2.3 Representasi Sinyal Audio
1. **MFCC (123-dimensi):** Menggunakan skala frekuensi *Mel* yang meniru persepsi pendengaran manusia (lebih rapat di frekuensi rendah), ditambah turunan $\Delta$ dan $\Delta\Delta$, diringkas dengan *temporal pooling* (*mean* + *std*) serta fitur *spectral centroid, bandwidth, rolloff*.
2. **LFCC (123-dimensi):** Menggunakan *filterbank* linier yang mempertahankan resolusi seragam hingga frekuensi tinggi, dengan skema pooling identik.
3. **ECAPA-TDNN (192-dimensi):** Arsitektur *Emphasized Channel Attention, Propagation and Aggregation* berbasis TDNN dengan modul *Res2Net*, *Squeeze-and-Excitation*, dan *Attentive Statistics Pooling* untuk menghasilkan *embedding* penutur berdimensi tetap yang dinormalisasi $L_2$.

### 2.4 Scoring, Kalibrasi, dan Fusi
- **Cosine Similarity:** $s(\mathbf{x}, \mathbf{y}) = \frac{\mathbf{x} \cdot \mathbf{y}}{\|\mathbf{x}\| \|\mathbf{y}\|}$.
- **Kalibrasi Regresi Logistik:** Memetakan skor mentah $s$ menjadi $\text{logLR} = w \cdot s + b$ dengan bobot kelas seimbang (*equal prior*).
- **Score-Level Fusion:** Menggabungkan skor beberapa sistem menjadi $\text{logLR}_{\text{fusion}} = w_1 s_{\text{MFCC}} + w_2 s_{\text{LFCC}} + w_3 s_{\text{ECAPA}} + b$.

### 2.5 Metrik Evaluasi Forensik
- **EER (*Equal Error Rate*):** Titik saat *False Acceptance Rate* sama dengan *False Rejection Rate* (mengukur diskriminasi mentah).
- **$C_{llr}$ (*Log-Likelihood Ratio Cost*):** Mengukur kualitas kalibrasi dan diskriminasi secara menyeluruh:
  $$C_{llr} = \min C_{llr} + C_{llr}^{loss}$$
  dengan $\min C_{llr}$ menunjukkan batas diskriminasi optimal (via algoritma PAV) dan $C_{llr}^{loss} = C_{llr} - \min C_{llr}$ menunjukkan penalti akibat kesalahan kalibrasi. Nilai $C_{llr} \ge 1,0$ menandakan sistem tidak informatif/merusak bukti.
- **Misleading Evidence Rate:** Persentase kasus di mana $\text{logLR}$ mendukung hipotesis yang salah.

### 2.6 Kerangka Pemikiran
> **[SISIPKAN GAMBAR 2.1 — Diagram Kerangka Pemikiran]**  
> Alur: Kebutuhan Bukti Suara Forensik $\rightarrow$ Tantangan *Mismatch* & *Overconfidence* $\rightarrow$ Ekstraksi MFCC, LFCC, Frozen ECAPA-TDNN $\rightarrow$ Kalibrasi LogLR & Fusi Logistik $\rightarrow$ Evaluasi EER, $\min C_{llr}$, $C_{llr}$, dan Rekomendasi Forensik.

---

# BAB III: METODOLOGI PENELITIAN

### 3.1 Tipe dan Alur Penelitian
Penelitian ini bersifat **eksperimental komparatif kuantitatif** berbasis simulasi sinyal digital terkontrol pada VCTK Corpus v0.92.

> **[SISIPKAN GAMBAR 3.1 — Diagram Alir Penelitian]**  
> Tahapan: Audit Dataset VCTK v0.92 $\rightarrow$ *Speaker-Disjoint Split* $\rightarrow$ Prapemrosesan (16 kHz mono) & Transformasi 4 *Mismatch* $\rightarrow$ Ekstraksi Fitur (MFCC, LFCC, ECAPA) $\rightarrow$ *Cosine Scoring* $\rightarrow$ Kalibrasi & Fusi Regresi Logistik $\rightarrow$ Evaluasi & Analisis 4 Rumusan Masalah.

### 3.2 Protokol Data & Pencegahan Speaker Leakage
Seluruh eksperimen menggunakan VCTK Corpus v0.92 (109 penutur, 87.532 berkas, 48 kHz mono) yang telah lolos verifikasi integritas SHA-256 (`f96258be9fdc2cbff6559541aae7ea4f59df3fcaf5cf963aae5ca647357e359c`). Untuk mencegah kebocoran identitas penutur (*speaker leakage*), dipilih 48 penutur (24 L / 24 P) dengan 8 rekaman per penutur yang dibagi secara **speaker-disjoint** (`RANDOM_SEED = 2026`) ke dalam *development*, *calibration*, dan *validation*.

### 3.3 Rancangan Skenario Pengujian
1. **Kondisi Clean:** Audio 16 kHz mono tanpa degradasi pada *validation split* (666 pasangan uji).
2. **Durasi Pendek (*Short Duration*):** Pemotongan sinyal bagian tengah menjadi `2,0 detik` dan `1,0 detik`.
3. **Derau (*Noise Mismatch*):** Penambahan *Additive White Gaussian Noise* (AWGN) pada tingkat `SNR 20 dB` dan `SNR 10 dB` (`seed = 2026`).
4. **Kanal Telepon (*Telephone Channel*):** Penyaringan *bandpass* Butterworth orde-6 pada rentang frekuensi `300–3400 Hz` (standar PSTN G.711).
5. **Kompresi Codec (*Codec Mismatch*):** Kuantisasi amplitudo sinyal `8-bit` (256 level diskret).

---

# BAB IV: REKAYASA PERSYARATAN

### 4.1 Pendahuluan
Bab ini merinci spesifikasi kebutuhan fungsional dan non-fungsional agar sistem *Forensic Voice Comparison* dapat dieksekusi secara modular, terukur, dan *reproducible*.

### 4.2 Kebutuhan Fungsional
**Tabel 4.1 — Spesifikasi Kebutuhan Fungsional**

| Kode | Kebutuhan | Deskripsi Teknis |
| :---: | :--- | :--- |
| **F-1** | Akuisisi & Audit Dataset | Mengunduh VCTK v0.92, memverifikasi SHA-256, dan mengaudit integritas audio. |
| **F-2** | Pembagian *Speaker-Disjoint* | Membentuk manifest `speaker_split_v2.csv`, `utterances_v2.csv`, dan `trial_pairs_*.csv` tanpa irisan penutur. |
| **F-3** | Prapemrosesan & Filter *Mismatch* | Melakukan *downsampling* 16 kHz mono serta 4 transformasi audio aktual (durasi, AWGN, *bandpass* telepon, kuantisasi 8-bit). |
| **F-4** | Ekstraksi Fitur 3 Representasi | Mengekstrak MFCC (123-d), LFCC (123-d), dan *frozen* ECAPA-TDNN (192-d) dengan *L2-normalization*. |
| **F-5** | *Cosine Scoring* | Menghitung skor kesamaan kosinus untuk seluruh pasangan uji target ($H_p$) dan non-target ($H_d$). |
| **F-6** | Kalibrasi & Fusi Logistik | Melatih `LogLRCalibrator` dan `LogisticRegressionFusion` pada *calibration split* untuk menghasilkan $\text{logLR}$. |
| **F-7** | Evaluasi & Pelaporan | Menghitung EER, $\min C_{llr}$, $C_{llr}$, *calibration loss*, *misleading rate*, serta mengekspor tabel CSV dan grafik PNG. |
| **F-8** | Demo Verifikasi 1-on-1 | Menyediakan antarmuka CLI (`verify_voice.py`) untuk perbandingan langsung dua audio dengan opsi filter *mismatch* dan skala verbal ENFSI. |

### 4.3 Kebutuhan Non-Fungsional
**Tabel 4.2 — Spesifikasi Kebutuhan Non-Fungsional**

| Kode | Kebutuhan | Kriteria |
| :---: | :--- | :--- |
| **NF-1** | *Reproducibility* | Mengunci `RANDOM_SEED = 2026` di seluruh proses sampling dan simulasi derau. |
| **NF-2** | Integritas Ilmiah | 100% menggunakan sinyal audio nyata tanpa skor simulasi maupun *mock embedding*. |
| **NF-3** | Isolasi Data Uji | Data *validation* tidak pernah digunakan untuk melatih kalibrator maupun model fusi. |
| **NF-4** | Efisiensi Komputasi | Menyimpan fitur *clean* terkompresi (`features/v2/clean_features.npz`) untuk mempercepat evaluasi ulang. |

---

# BAB V: PERANCANGAN DAN IMPLEMENTASI

### 5.1 Arsitektur Pipeline Sistem
Sistem diimplementasikan menggunakan Python 3.13 dalam arsitektur modular yang memisahkan skrip orkestrasi (`scripts/`), modul komputasi inti (`src/`), manifest data (`manifests/v2/`), bobot model (`models/v2/`), dan hasil evaluasi (`results/real_experiment_v2/`).

> **[SISIPKAN GAMBAR 5.1 — Diagram Pipeline Eksperimen]**  
> File: `results/real_experiment_v2/figures/gambar_5_1_diagram_pipeline.png`  
> *(Diagram alur aktual dari audit VCTK v0.92, speaker-disjoint split, preprocessing 16 kHz, 4 transformasi mismatch, ekstraksi paralel MFCC/LFCC/ECAPA, cosine scoring, kalibrasi, fusi, hingga evaluasi validation split).*

### 5.2 Perancangan Dataset dan Prapemrosesan
Pengelolaan dataset menggunakan manifest CSV yang mencatat identitas berkas, identitas penutur, dan pembagian *split*. Manifest utama tersimpan pada `manifests/v2/utterances_v2.csv`, sedangkan pasangan uji evaluasi tersimpan pada `manifests/v2/trial_pairs_validation.csv`.

Pembagian dataset dilakukan menggunakan *speaker-disjoint split* (`RANDOM_SEED = 2026`) terhadap **48 penutur** (24 laki-laki, 24 perempuan), masing-masing **8 rekaman `Mic 1`** sehingga berjumlah **384 berkas audio**. Hasil verifikasi langsung pada manifest memastikan **0 penutur tumpang tindih (*overlap = 0*)** antar *split*.

**Tabel 5.2 — Ringkasan Pembagian Dataset (*Speaker-Disjoint Split*, Seed = 2026)**

| Split Dataset | Jumlah Penutur (L / P) | Jumlah Utterance (8/Penutur) | Total Trial Pairs | Target Trials ($H_p$) | Non-Target Trials ($H_d$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Development** | 24 (12 L / 12 P) | 192 | 1.224 | 672 | 552 |
| **Calibration** | 12 (6 L / 6 P) | 96 | 666 | 336 | 330 |
| **Validation** | 12 (6 L / 6 P) | 96 | 666 | 336 | 330 |
| **Total** | **48 (24 L / 24 P)** | **384** | **2.556** | **1.344** | **1.212** |

Pada tahap prapemrosesan, setiap berkas `.flac` (48 kHz) di-*load* dan di-*resample* menjadi **mono 16.000 Hz** menggunakan `librosa.load`. Khusus pada rekaman uji *validation*, diterapkan 4 transformasi *mismatch* secara langsung pada domain sinyal (rekaman asli tidak diubah):
1. **Durasi Pendek:** Pemotongan bagian tengah sinyal menjadi `2,0 detik` (32.000 sampel) dan `1,0 detik` (16.000 sampel).
2. **Noise (AWGN):** Penambahan derau Gaussian dengan target `SNR 20 dB` dan `SNR 10 dB` (`seed = 2026`).
3. **Kanal Telepon:** Filter *bandpass* Butterworth orde-6 (`300–3400 Hz`) menggunakan `scipy.signal.butter` dan `sosfilt`.
4. **Kuantisasi Codec:** Kuantisasi amplitudo ke 256 level diskret (`8-bit`).

> *(Opsional gambar ilustrasi sinyal/fitur dari `study/figures/` dapat disisipkan di sini jika diperlukan: `fig5_2_speech_inspection.png`, `fig5_3_mfcc_lfcc_inspection.png`, `fig5_4_channel_spectrogram.png`, `fig5_5_codec_waveform.png`.)*

### 5.3 Implementasi Ekstraksi Fitur, Kalibrasi, dan Fusi
- **MFCC & LFCC (`src/spectral_features.py`, `src/lfcc_features.py`):** Mengekstrak 20 koefisien statis + 20 $\Delta$ + 20 $\Delta\Delta$, dilakukan *temporal pooling* (*mean* + *std* = 120 dimensi) ditambah 3 fitur spektral (*centroid, bandwidth, rolloff*) menjadi **123 dimensi**.
- **ECAPA-TDNN (`src/ecapa_features.py`):** Memuat model *pretrained* SpeechBrain lokal (`models/spkrec-ecapa-voxceleb`) dengan `use_mock=False` menghasilkan *embedding* **192 dimensi** ternormalisasi $L_2$.
- **Kalibrasi & Fusi (`src/calibration.py`, `src/fusion.py`):** `LogLRCalibrator` (`C = 1.0`) dan `LogisticRegressionFusion` (`C = 0.3`) dilatih secara eksklusif pada *calibration split* (666 *trials*), menghasilkan model tersimpan di `models/v2/`.
- **Demo Verifikasi 1-on-1 (`verify_voice.py`):** Mendukung uji pasangan audio nyata dan simulasi *live mismatch* dengan keluaran skala verbal ENFSI.

---

# BAB VI: PENGUJIAN DAN ANALISIS

Seluruh pengujian dievaluasi pada **Validation Set (666 pasangan uji dari 12 penutur *unseen*: 336 $H_p$, 330 $H_d$)** menggunakan sinyal audio VCTK v0.92 aktual (`results/real_experiment_v2/`).

### 6.1 Evaluasi Kondisi Clean (Menjawab RM-1 & RM-2)

**Tabel 6.1 — Evaluasi Komparatif Kondisi Bersih (*Clean Baseline*)**

| No | Sistem Representasi | Dimensi | EER (%) | $\min C_{llr}$ | $C_{llr}$ Aktual | $C_{llr}^{loss}$ | Misleading Rate (%) | Strong Misleading (%) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **MFCC (Pooled)** | 123-dim | 42,94% | 0,8993 | 0,9653 | 0,0660 | 42,49% | 0,00% |
| 2 | **LFCC (Pooled)** | 123-dim | 48,50% | 0,9510 | 0,9884 | 0,0374 | 48,35% | 0,00% |
| 3 | **ECAPA-TDNN** | 192-dim | **0,30%** | **0,0079** | **0,0471** | **0,0392** | **0,60%** | **0,00%** |
| 4 | **Calibrated Fusion** | 3 skor | 0,60% | 0,0083 | 0,0772 | 0,0689 | 0,60% | 0,00% |

> **[SISIPKAN GAMBAR 6.1 — Evaluasi Kondisi Clean: EER vs Cllr]**  
> File: `results/real_experiment_v2/figures/fig1_clean_comparison.png`

**Analisis RM-1 & RM-2:**
- **RM-1:** *Frozen* ECAPA-TDNN embedding unggul mutlak dibandingkan *pooled* MFCC dan LFCC pada kondisi *clean* (**EER 0,30%** dan $\min C_{llr} = \mathbf{0,0079}$ vs MFCC 42,94% dan LFCC 48,50%). Fitur *pooled* spektral-cepstral gagal menangkap identitas penutur lintas kalimat (*text-independent*) pada VCTK karena terpengaruh variasi konten fonetik.
- **RM-2:** Sistem dengan EER terbaik (ECAPA-TDNN) secara konsisten menghasilkan $C_{llr}$ terbaik (**0,0471**) dengan *calibration loss* rendah (**0,0392**) dan *misleading evidence rate* hanya **0,60%** (0,00% *strong misleading*).

### 6.2 Pengujian Ketahanan 4 Kondisi Mismatch (Menjawab RM-3)

**Tabel 6.2 — Hasil Evaluasi Ketahanan Terhadap 4 Kondisi Mismatch pada Validation Set**

| Kondisi Akustik / Kanal | Sistem | EER (%) | $\Delta$ EER | $\min C_{llr}$ | $C_{llr}$ | $\Delta C_{llr}$ | $C_{llr}^{loss}$ | Misleading (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clean Baseline** | MFCC / LFCC / **ECAPA** | 42,94 / 48,50 / **0,30** | — | 0,8993 / 0,9510 / **0,0079** | 0,9653 / 0,9884 / **0,0471** | — | 0,0660 / 0,0374 / **0,0392** | 42,49 / 48,35 / **0,60** |
| **1. Durasi 2,0 Detik** | MFCC / LFCC / **ECAPA** | 44,59 / 46,85 / **0,90** | +1,65 / -1,65 / +0,60 | 0,9655 / 0,9772 / **0,0381** | 1,0114 / 0,9992 / **0,1263** | +0,0461 / +0,0108 / +0,0792 | 0,0459 / 0,0220 / **0,0882** | 44,29 / 46,85 / **2,85** |
| **2. Durasi 1,0 Detik** | MFCC / LFCC / **ECAPA** | 43,24 / 45,80 / **3,45** | +0,30 / -2,70 / **+3,15** | 0,9664 / 0,9759 / **0,1048** | 1,0433 / 1,0043 / **0,3465** | +0,0780 / +0,0159 / **+0,2994** | 0,0769 / 0,0284 / **0,2417** | 44,59 / 46,55 / **10,66** |
| **3. AWGN SNR 20 dB** | MFCC / LFCC / **ECAPA** | 43,24 / 43,24 / **1,65** | +0,30 / -5,26 / +1,35 | 0,9814 / 0,9624 / **0,0270** | 1,6293 / 1,0266 / **0,1108** | +0,6640 / +0,0382 / +0,0637 | 0,6479 / 0,0642 / **0,0838** | 44,59 / 43,24 / **3,00** |
| **4. AWGN SNR 10 dB** | MFCC / LFCC / **ECAPA** | 45,95 / 44,29 / **1,35** | +3,01 / -4,21 / +1,05 | 0,9882 / 0,9745 / **0,0415** | **2,5673** / 1,2998 / **0,2042** | **+1,6020** / +0,3114 / +0,1571 | **1,5791** / 0,3253 / **0,1627** | 47,45 / 45,80 / **6,46** |
| **5. Kanal Telepon** | MFCC / LFCC / **ECAPA** | 48,20 / 48,20 / **1,80** | +5,26 / -0,30 / +1,50 | 0,9973 / 0,9884 / **0,0644** | **1,6871** / 1,4588 / **0,2445** | **+0,7218** / +0,4704 / +0,1974 | **0,6898** / 0,4625 / **0,1801** | 50,00 / 48,35 / **8,71** |
| **6. Codec 8-bit** | MFCC / LFCC / **ECAPA** | 49,25 / 52,10 / **0,90** | +6,31 / +3,60 / +0,60 | 0,9823 / 0,9892 / **0,0124** | 1,1159 / 1,0160 / **0,0650** | +0,1506 / +0,0276 / +0,0179 | 0,1336 / 0,0268 / **0,0526** | 49,55 / 52,10 / **0,90** |

> **[SISIPKAN GAMBAR 6.2 — Dampak Mismatch terhadap Cllr]**  
> File: `results/real_experiment_v2/figures/fig2_mismatch_cllr.png`

**Analisis RM-3:**
- **Durasi 1,0 detik** menjadi kondisi paling merusak bagi ECAPA-TDNN ($\Delta\text{EER} = +3,15\%$, $C_{llr}$ naik ke `0,3465`, $C_{llr}^{loss} = 0,2417$, *misleading rate* `10,66%`).
- **AWGN 10 dB dan Kanal Telepon** menghancurkan kalibrasi MFCC ($C_{llr} = 2,5673$ dan $1,6871$) serta LFCC ($C_{llr} > 1,29$).
- **Codec 8-bit** menunjukkan ketahanan tertinggi pada ECAPA ($C_{llr} = 0,0650$, EER `0,90%`).

### 6.3 Evaluasi Calibrated Score-Level Fusion & Overconfidence (Menjawab RM-4)
Model fusi terlatih menghasilkan persamaan:
$$\text{log}_{e}(LR)_{fusion} = 0,1767 + 4,1481 \cdot s_{\text{ECAPA}} + 0,2372 \cdot s_{\text{MFCC}} - 0,0627 \cdot s_{\text{LFCC}}$$

**Tabel 6.3 — Komparasi Best Single (ECAPA) vs Calibrated Fusion**

| Kondisi Uji | Sistem | EER (%) | $\min C_{llr}$ | $C_{llr}$ | $C_{llr}^{loss}$ | Misleading Rate (%) | Diagnosis |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Clean** | **ECAPA (Single)** / Fusion | **0,30%** / 0,60% | **0,0079** / 0,0083 | **0,0471** / 0,0772 | **0,0392** / 0,0689 | **0,60%** / 0,60% | ECAPA lebih unggul |
| **Duration 2.0s** | **ECAPA (Single)** / Fusion | **0,90%** / 1,20% | **0,0381** / 0,0462 | **0,1263** / 0,1778 | **0,0882** / 0,1316 | **2,85%** / 4,65% | ECAPA lebih unggul |
| **Duration 1.0s** | **ECAPA (Single)** / Fusion | **3,45%** / 3,60% | **0,1048** / 0,1104 | **0,3465** / 0,4050 | **0,2417** / 0,2946 | **10,66%** / 13,51% | ECAPA lebih unggul |
| **AWGN 20 dB** | **ECAPA (Single)** / Fusion | **1,65%** / 1,95% | **0,0270** / 0,0488 | **0,1108** / 0,2659 | **0,0838** / 0,2171 | **3,00%** / 8,26% | Awal *overconfidence* |
| **AWGN 10 dB** | **ECAPA (Single)** / Fusion | **1,35%** / 3,15% | **0,0415** / 0,0976 | **0,2042** / **0,6193** | **0,1627** / **0,5217** | **6,46%** / **18,47%** | ***Overconfidence* berat** |
| **Telephone** | **ECAPA (Single)** / Fusion | **1,80%** / 3,75% | **0,0644** / 0,1066 | **0,2445** / 0,4122 | **0,1801** / 0,3056 | **8,71%** / 12,16% | ECAPA lebih aman |
| **Codec 8-bit** | ECAPA (Single) / **Fusion** | 0,90% / **0,60%** | **0,0124** / 0,0189 | **0,0650** / 0,1163 | **0,0526** / 0,0974 | **0,90%** / 2,25% | $C_{llr}$ ECAPA lebih baik |

**Analisis RM-4:** *Calibrated fusion* **tidak memperbaiki** kekuatan bukti dibanding sistem tunggal terbaik (ECAPA-TDNN) dan justru memicu **overconfidence** pada kondisi *mismatch*, paling ekstrem pada **AWGN 10 dB** di mana $C_{llr}^{loss}$ melonjak ke **0,5217** dan *misleading rate* naik hampir 3 kali lipat (**18,47%** vs **6,46%**). Hal ini terjadi karena komponen MFCC/LFCC yang rusak berat pada kondisi *noise* ikut dikalikan bobot tetap fusi yang dilatih pada kondisi *clean*.

---

# BAB VII: PENUTUP

### 7.1 Kesimpulan
1. **Menjawab RM-1 (Diskriminasi Clean):** *Frozen* ECAPA-TDNN embedding terbukti unggul mutlak atas *pooled* MFCC dan LFCC pada kondisi *clean*, dengan **EER = 0,30%** dan $\min C_{llr} = \mathbf{0,0079}$, jauh melampaui MFCC ($\text{EER} = 42,94\%$, $\min C_{llr} = 0,8993$) dan LFCC ($\text{EER} = 48,50\%$, $\min C_{llr} = 0,9510$).
2. **Menjawab RM-2 (Kalibrasi Score-to-LR):** Sistem dengan EER terbaik (ECAPA-TDNN) secara konsisten menghasilkan kalibrasi terbaik dengan **$C_{llr} = 0,0471$**, $C_{llr}^{loss} = \mathbf{0,0392}$, dan *misleading rate* **0,60%** (0,00% *strong misleading*), sementara MFCC dan LFCC tetap memiliki $C_{llr} > 0,96$.
3. **Menjawab RM-3 (Pengaruh 4 Kondisi Mismatch):**
   - **Durasi 1,0 detik** menjadi *mismatch* paling merusak bagi ECAPA-TDNN ($C_{llr}$ naik ke **0,3465**, *misleading rate* **10,66%**).
   - **AWGN SNR 10 dB** dan **kanal telepon (300–3400 Hz)** menghancurkan keandalan MFCC dan LFCC ($C_{llr} > 1,29$, puncak MFCC $C_{llr} = 2,5673$).
   - **Kuantisasi codec 8-bit** merupakan kondisi yang paling dapat ditoleransi oleh ECAPA-TDNN ($C_{llr} = 0,0650$, $\text{EER} = 0,90\%$).
4. **Menjawab RM-4 (Calibrated Score-Level Fusion & Overconfidence):** *Calibrated fusion* berbasis *Logistic Regression* **tidak lebih unggul** daripada sistem tunggal ECAPA-TDNN pada kondisi *clean* ($C_{llr} = 0,0772$ vs `0,0471`) maupun *mismatch*, dan terbukti menimbulkan **overconfidence** pada kondisi ekstrem **AWGN 10 dB** ($C_{llr}^{loss}$ melonjak ke **0,5217** dengan *misleading rate* **18,47%** vs **6,46%** pada ECAPA tunggal).

### 7.2 Saran
1. **Quality-Aware Dynamic Fusion:** Penelitian lanjutan disarankan menggunakan pembobotan dinamis berbasis kualitas sinyal (*Quality-Measure Functions*) agar bobot MFCC/LFCC ditekan otomatis saat terdeteksi *noise* tinggi atau pita frekuensi sempit.
2. **Ambang Batas Durasi Barang Bukti:** Untuk penggunaan operasional forensik, disarankan menetapkan batas minimal durasi ujaran efektif $\ge 2,0$ detik guna menjaga $C_{llr}$ ECAPA tetap rendah ($\le 0,13$).
3. **Validasi Korpus Bahasa Indonesia & Skenario Tambahan:** Perlu pengujian lanjutan pada rekaman percakapan spontan berbahasa Indonesia serta variasi *mismatch* tambahan seperti kompresi MP3 dan *replay attack*.
4. **Pengembangan Antarmuka Grafis:** Antarmuka CLI (`verify_voice.py`) dapat dikembangkan menjadi aplikasi desktop/web lokal bagi penyidik untuk mempermudah pembacaan skor $\text{logLR}$ dan skala verbal ENFSI.


---

# LAMPIRAN: STRUKTUR PROYEK AKTUAL & PANDUAN KONSEP FORENSIK

### A.1 Struktur Direktori Repositori (Versi Final Bersih)
```text
spectral_embedding_lr/ (skripsi/)
├── data/raw/          # corpus asli VCTK v0.92, read-only
├── data/processed/    # audio resampling (16 kHz) atau mismatch
├── manifests/         # speaker, utterance, split (24/12/12), dan trial list (v2/)
├── configs/           # konfigurasi YAML setiap eksperimen (default.yaml)
├── src/               # source code utama (MFCC, LFCC, ECAPA, calibration, fusion, metrics)
├── scripts/           # skrip orkestrasi pipeline (acquire, build_manifest, run_fvc_full_pipeline)
├── features/          # fitur per utterance (v2/clean_features.npz)
├── scores/            # raw score dan logLR per trial
├── models/            # pretrained ECAPA (spkrec-ecapa-voxceleb/), calibrator & fusion model (v2/)
├── results/           # tabel, gambar, dan laporan (real_experiment_v2/)
├── notebooks/         # eksplorasi saja, bukan pipeline final
└── verify_voice.py    # demo live verifikasi 1-on-1 untuk seminar hasil
```

### A.2 Ringkasan Konsep Kunci untuk Ujian Seminar Hasil
1. **Mengapa $C_{llr}$ lebih penting daripada EER di pengadilan?**  
   EER hanya mengukur pemisahan skor pada satu ambang (*hard decision*), sedangkan hakim membutuhkan **kekuatan bukti probabilistik ($\text{logLR}$)** yang terkalibrasi. $C_{llr} = \min C_{llr} + C_{llr}^{loss}$ menilai ketajaman diskriminasi sekaligus penalti kalibrasi. Jika $C_{llr} \ge 1,0$, sistem justru merugikan proses peradilan.
2. **Mengapa MFCC & LFCC kalah telak dari ECAPA-TDNN pada VCTK?**  
   MFCC dan LFCC menggunakan *temporal pooling* (*mean* + *std*) pada spektrum pendek tanpa memahami konteks fonetik lintas waktu, sehingga sangat sensitif terhadap perbedaan teks kalimat (*text-independent*) pada VCTK. Sebaliknya, ECAPA-TDNN menggunakan arsitektur *TDNN + Squeeze-and-Excitation + Attentive Statistics Pooling* yang mengekstrak identitas pembicara secara invarian terhadap kalimat.
3. **Mengapa *Calibrated Fusion* mengalami *Overconfidence* pada AWGN 10 dB?**  
   Model fusi logistik dilatih pada kondisi *clean* dengan bobot tetap ($\text{ECAPA} = 4,1481$, $\text{MFCC} = 0,2372$, $\text{LFCC} = -0,0627$). Saat diuji pada *noise* berat 10 dB, skor MFCC terdistorsi secara acak dan ikut dikalikan bobot tetap fusi sehingga menaikkan *calibration loss* dari `0,1627` (ECAPA tunggal) menjadi `0,5217` (Fusi) dan *misleading rate* menjadi `18,47%`.
4. **Perintah Demo Live saat Sidang (`verify_voice.py`):**
   - Penutur sama (*Clean*): `python verify_voice.py`
   - Penutur beda (*Clean*): `python verify_voice.py --test data/raw/vctk/wav48_silence_trimmed/p251/p251_001_mic1.flac`
   - Simulasi *Mismatch*: `python verify_voice.py --mismatch telephone` (atau `noise_10db`, `duration_1s`, `codec_8bit`)
