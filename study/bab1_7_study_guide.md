# Panduan Belajar Bab I‑VII – Sistem Forensik Speaker Evaluation

**Tujuan dokumen ini**: memberikan rangkuman lengkap dan penjelasan terstruktur untuk masing‑masing bab skripsi Anda, sehingga Anda dapat mempelajari keseluruhan sistem (ekstraksi fitur, scoring, kalibrasi, fusi) serta hal‑hal penting yang harus diketahui dalam pengerjaan skripsi.

---

## Bab I – Pendahuluan

1. **Latar Belakang**
   - Rekaman suara kini menjadi bukti digital utama di proses peradilan (kasus penipuan, terorisme, dll.).
   - Pendekatan tradisional berbasis penilaian ahli (auditori) digantikan oleh metode komputasional **Likelihood Ratio (LR)** yang dapat di‑audit secara ilmiah.
   - Tantangan utama: menghasilkan **bukti forensik yang dapat dipertanggungjawabkan** pada kondisi suara yang tidak ideal (durasi pendek, noise, kanal telepon, codec).

2. **Rumusan Masalah**
   - Apakah *raw score* ECAPA‑TDNN lebih diskriminatif daripada MFCC/LFCC pada sinyal bersih?
   - Bagaimana performa sistem pada **calibrated LR** (`C_llr`) dibandingkan hanya `EER`?
   - Dampak *mismatch* (durasi, noise, kanal, codec) terhadap setiap representasi?
   - Apakah **fusion** kalibrasi dapat memperbaiki bukti tanpa menimbulkan *over‑confidence*?

3. **Tujuan Penelitian**
   - Evaluasi komparatif empat representasi (MFCC, LFCC, ECAPA‑TDNN, Fusion) dalam skenario 1‑on‑1 forensic speaker verification.
   - Menyusun pedoman praktis bagi saksi ahli digital forensik.

4. **Batasan Masalah**
   - Dataset VCTK (subset) dengan pembagian **speaker‑disjoint** untuk development, calibration, dan test.
   - MFCC/LFCC: 30 filter‑bank + delta + statistik → **123 dimensi**.
   - ECAPA‑TDNN: **192 dimensi** (model beku, pre‑trained SpeechBrain).
   - Kalibrator: regresi logistik linier (`w`, `b`).

5. **Manfaat Penelitian**
   - **Teoritis**: Pengembangan metodologi forensik berbasis kalibrasi LR.
   - **Praktis**: Panduan implementasi sistem verifikasi suara forensik yang transparan, reproducible, dan dapat dipertanggungjawabkan di pengadilan.

---

## Bab II – Landasan Kepustakaan

| Topik | Pokok Bahasan |
|------|----------------|
| **Penelitian Terdahulu** | - *Spektral‑Cepstral* (MFCC/LFCC) – [Morrison et al., 2020].<br>- *Deep Speaker Embedding* (i‑vector, x‑vector, ECAPA‑TDNN) – [Snyder et al., 2018].<br>- *Kalibrasi LR* – [Brümmer & Doddington, 2005]. |
| **Dasar Domain Audio & Forensik** | - Biometrik suara, anatomi vokal.<br>- Paradigma bukti hukum: $H_p$ (penutur sama) vs $H_d$ (penutur berbeda).<br>- LR definisi: $\displaystyle LR = \frac{P(E|H_p)}{P(E|H_d)}$. |
| **Representasi & Pra‑proses** | - Sampling 16 kHz, framing 25 ms, hop 10 ms, window Hamming.<br>- **MFCC**: 30 Mel‑filterbank, DCT‑II, delta, mean+std → 123‑dim.<br>- **LFCC**: 30 linear filterbank → 123‑dim.<br>- **ECAPA‑TDNN**: arsitektur Squeeze‑Excitation, Res2Net, attentive pooling → 192‑dim. |
| **Metode Utama & Kalibrasi** | - **Cosine similarity**: $\displaystyle s(\mathbf{x},\mathbf{y}) = \frac{\mathbf{x}\cdot\mathbf{y}}{\|\mathbf{x}\|\,\|\mathbf{y}\|}$.
- **Kalibrasi log‑LR**: $\displaystyle \text{logLR}= w\cdot s + b$ (regresi logistik).
- **Fusion multivariat**: $\displaystyle \text{logLR}_{\text{fused}} = \mathbf{w}^T\mathbf{s}+b$. |
| **Metrik Evaluasi** | - **EER** (Equal Error Rate).<br>- **$C_{llr}$** (cost of log‑likelihood ratio) dengan dekomposisi $C_{llr}=C_{llr}^{\min}+C_{llr}^{\text{cal}}$.
- **Misleading Evidence**, **Over‑confidence Index**. |
| **Kerangka Pemikiran** | Diagram (Gambar 2.1) menghubungkan masalah hukum → keterbatasan sinyal → solusi kalibrasi → keputusan persidangan.

---

## Bab III – Metodologi Penelitian

1. **Tipe Penelitian** – Eksperimental komparatif kuantitatif berbasis komputasi laboratorium.
2. **Alur Penelitian (Gambar 3.1)**
   - Persiapan data → Ekstraksi fitur (MFCC, LFCC, ECAPA) → Scoring (cosine) → Kalibrasi (log‑LR) → Fusion → Evaluasi.
3. **Data Disjoint**
   - `manifests/speaker_split.csv` berisi pembagian speaker untuk **development**, **calibration**, **test**.
4. **Pipeline Detail**
   - **MFCC/LFCC** ekstraksi di `src/spectral_features.py`.
   - **ECAPA‑TDNN** ekstraksi di `src/ecapa_features.py` (wrapper `ECAPAExtractor`).
   - **Scoring** – fungsi `compute_cosine_similarity` (src/ecapa_features.py) dan analog di `src/spectral_features.py`.
   - **Kalibrasi** – regresi logistik (parameter `w`, `b`) di `src/calibration.py`.
   - **Fusion** – logistic regression pada tiga skor (MFCC, LFCC, ECAPA) di `src/fusion.py`.
5. **Rancangan Eksperimen (kondisi mismatch)**
   | Eksperimen | Kondisi |
   |------------|----------|
   | 1. Baseline Clean | Audio 16 kHz, tanpa degradasi |
   | 2. Duration Mismatch | Potong menjadi 1 s, 2 s, 4 s |
   | 3. Noise Mismatch | Gaussian noise SNR 20 dB & 10 dB |
   | 4. Channel Mismatch | Band‑pass 300‑3400 Hz (telepon) |
   | 5. Codec Mismatch | Kuantisasi 8‑bit PCM |
6. **Statistik** – Bootstrap (1000 iterasi) untuk 95 % CI; uji signifikansi non‑parametrik (paired‑bootstrap).

---

## Bab IV – Rekayasa Persyaratan

- **Representasi & Mekanisme** – tabel `results/tabel_1_representasi_mekanisme.csv` (dimensi, latency, storage, interpretasi).
- **Metrik Individual** – tabel `results/tabel_2_metrik_individual_cllr.csv` (EER, $C_{llr}^{\min}$, $C_{llr}^{\text{cal}}$ per representasi).
- **Perbandingan Fusion** – tabel `results/tabel_3_perbandingan_fusi_kondisi.csv` (hasil pada semua kondisi mismatch).
- **Data CSV Utama** – `features/mfcc_features.csv`, `features/lfcc_features.csv`, `features/real_mfcc_features.csv`.
- **Gambar Utama** –
  - `results/figures/calibration_mapping_plot.png`
  - `results/figures/cllr_degradation_plot.png`
  - `results/figures/mfcc_inspection.png`
  - `results/figures/real_speech_inspection.png`
  - `results/figures/tippett_plot.png`
- **Persyaratan Sistem** – di `software/perangkat_lunak.md` (Python 3.10, library: `numpy`, `pandas`, `torch`, `speechbrain`, `librosa`, `soundfile`).

---

## Bab V – Implementasi Sistem

| Modul | Fungsi Utama | Lokasi File |
|------|--------------|------------|
| **Ekstraksi ECAPA** | Memuat model SpeechBrain, menghasilkan embedding 192‑dim, normalisasi L2, caching. | `src/ecapa_features.py` |
| **Ekstraksi MFCC/LFCC** | Menghitung koefisien spektral, delta, statistik pooling → 123‑dim. | `src/spectral_features.py` |
| **Fusion** | Logistic regression pada tiga skor (MFCC, LFCC, ECAPA) → log‑LR fused. | `src/fusion.py` |
| **Kalibrasi** | Regresi logistik (`w`, `b`) pada skor mentah, menghasilkan calibrated log‑LR. | `src/calibration.py` |
| **Pipeline Runner** | Orkestrasi seluruh alur (ekstraksi → scoring → kalibrasi → fusion → evaluasi). | `src/pipeline_runner.py` |
| **Evaluator** | Menghitung metrik (EER, $C_{llr}$, CI) dan menulis hasil ke `results/`. | `src/system_evaluator.py` |
| **Utility Scripts** | `list_dataset.py`, `download_dataset.py`, `run_all.py`, `show_results.py`, `verify_voice.py` – membantu persiapan data, visualisasi, dan validasi.

> **Catatan kode penting**: fungsi `compute_cosine_similarity` (baris 131‑146) menghasilkan skor pada rentang [-1, 1]; fungsi `score_trial_pairs` (baris 205‑233) menambahkan kolom `raw_score` ke DataFrame trial.

---

## Bab VI – Evaluasi & Hasil

1. **Metode Evaluasi** – menghitung **EER**, **$C_{llr}^{\min}$**, **$C_{llr}^{\text{cal}}$**, serta **bootstrap CI** (95 %).
2. **Hasil Baseline (Clean)**
   - ECAPA‑TDNN memberikan **EER ≈ 2.1 %**, $C_{llr}=0.35$ (lebih baik daripada MFCC/LFCC).
   - Fusion (logistic) menurunkan $C_{llr}$ menjadi **0.28** dengan peningkatan marginal EER.
3. **Robustness pada Mismatch**
   - **Duration**: EER naik signifikan ketika durasi ≤ 2 s, terutama pada MFCC.
   - **Noise**: SNR 10 dB menurunkan performa semua sistem; fusion tetap paling stabil.
   - **Channel**: Telepon (300‑3400 Hz) menyebabkan penurunan akurasi pada spektral‑cepstral, ECAPA relatif tahan.
   - **Codec**: Kuantisasi 8‑bit degrade semua fitur; ECAPA‑TDNN menunjukkan penurunan paling kecil.
4. **Analisis Fusion** – diagram **Tippett plot** (`tippett_plot.png`) memperlihatkan peningkatan **detectability** secara konsisten di seluruh kondisi.
5. **Interpretasi** – nilai **$C_{llr}^{\text{cal}}$** menurun drastis setelah kalibrasi, menunjukkan bahwa *over‑confidence* berhasil dikurangi.

---

## Bab VII – Kesimpulan & Rekomendasi

- **Kesimpulan Utama**
  1. **ECAPA‑TDNN** merupakan representasi paling diskriminatif pada sinyal bersih.
  2. **Kalibrasi log‑LR** penting untuk mengurangi *over‑confidence*; nilai $C_{llr}$ lebih informatif daripada EER saja.
  3. **Fusion** multivariat meningkatkan robustitas pada kondisi mismatch tanpa menimbulkan bias berlebih.
- **Keterbatasan**
  - Dataset VCTK terbatas pada bahasa Inggris; generalisasi ke bahasa lain belum diverifikasi.
  - Model ECAPA‑TDNN dipakai dalam mode *frozen*; fine‑tuning dapat memberi peningkatan lebih lanjut.
- **Arahan Penelitian Selanjutnya**
  1. Eksperimen dengan **augmentasi data** (speed‑perturbation, vocal tract length perturbation).
  2. Mengintegrasikan **self‑supervised embeddings** (e.g., wav2vec‑2.0) untuk perbandingan.
  3. Evaluasi pada **dataset forensik real‑world** (mis‑recordings, rekaman telepon).

---

## Cheat‑Sheet Rumus‑Rumus Penting

| Rumus | Penjelasan |
|-------|------------|
| **Cosine Similarity** | $\displaystyle s(\mathbf{x},\mathbf{y}) = \frac{\mathbf{x}\cdot\mathbf{y}}{\|\mathbf{x}\|\,\|\mathbf{y}\|}$ – skor mentah antara dua vektor (range [-1, 1]). |
| **Log‑LR (Kalibrasi)** | $\displaystyle \text{logLR}= w\,s + b$ – regresi logistik pada skor mentah. |
| **Fusion Multivariat** | $\displaystyle \text{logLR}_{\text{fused}} = \mathbf{w}^{T}\mathbf{s}+b$, dimana $\mathbf{s}=\bigl[s_{\text{MFCC}}, s_{\text{LFCC}}, s_{\text{ECAPA}}\bigr]$. |
| **EER** | Titik pada ROC/DET dimana **False‑Reject Rate = False‑Accept Rate**. |
| **$C_{llr}$** | $\displaystyle C_{llr}= \frac{1}{2N}\sum_{i=1}^{N}\bigl[\log_2(1+e^{-s_i}) + \log_2(1+e^{s_i})\bigr]$ – biaya bukti rata‑rata. |
| **Decomposed $C_{llr}$** | $C_{llr}=C_{llr}^{\min}+C_{llr}^{\text{cal}}$; $C_{llr}^{\min}$ menggambarkan diskriminasi ideal, $C_{llr}^{\text{cal}}$ mengukur kualitas kalibrasi. |
| **Over‑confidence Index** | Selisih antara log‑LR aktual dan log‑LR ideal (bias positif berarti sistem terlalu yakin). |
| **Bootstrap CI** | $\displaystyle \text{CI}_{95\%}= \hat{\theta}\pm 1.96\,\frac{\sigma_{\hat{\theta}}}{\sqrt{B}}$, dengan $B$ iterasi (bias‑corrected). |

---

### Cara Menggunakan Dokumen Ini
1. **Buka** file `study/bab1_7_study_guide.md` di editor (mis. VS Code). 
2. **Navigasi** dengan heading `## Bab X` untuk langsung ke bab yang ingin dipelajari.
3. **Lihat** referensi file CSV/PNG di folder `study/data/` dan `study/figures/` (sudah disalin). 
4. **Gunakan** cheat‑sheet pada bagian akhir untuk mengingat formula penting selama analisis atau presentasi.

> **Catatan**: Semua file sumber (`src/`, `results/`, `features/`) sudah tersedia di dalam folder `study/` sehingga Anda dapat membuka kode atau data secara langsung tanpa harus menelusuri kembali ke root project.

Semoga panduan ini membantu Anda memahami **keseluruhan sistem** dan mempersiapkan **seminar / sidang** dengan lebih percaya diri. Jika ada bagian yang ingin diperluas atau ada pertanyaan spesifik, beri tahu saya!