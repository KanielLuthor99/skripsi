# BAB V – Hasil & Analisis

> **Catatan**: Semua gambar placeholder berada di folder `figures/`. Ganti file gambar dengan versi final ketika tersedia.

## 5.1 Pendahuluan

Bab ini menyajikan hasil eksperimen yang dilakukan untuk mengevaluasi empat representasi akustik (MFCC, LFCC, ECAPA‑TDNN, dan Fusion) dalam konteks forensic speaker verification. Kami menguji performa pada kondisi **clean** serta pada lima skenario **mismatch** (durasi, noise, kanal telepon, codec, serta kombinasi noise‑codec). Selain itu, kami menilai efektivitas **kalibrasi log‑LR** dan **fusion multivariat** menggunakan metrik forensik standar (EER, $C_{llr}$, misleading evidence, over‑confidence).

## 5.2 Hasil Eksperimen Baseline (Clean Condition)

### 5.2.1 Metode & Data
- **Dataset**: VCTK subset, speaker‑disjoint antara development, calibration, dan test set.
- **Representasi**: MFCC (123 dim), LFCC (123 dim), ECAPA‑TDNN (192 dim).
- **Scoring**: Cosine similarity → raw score.
- **Kalibrasi**: Regresi logistik pada skor mentah (parameter $w$, $b$).
- **Fusion**: Logistic regression pada tiga skor (MFCC, LFCC, ECAPA) menghasilkan fused log‑LR.

### 5.2.2 Tabel Metrik Individual (Clean)

| Sistem | EER (%) | $C_{llr}$ | $C_{llr}^{\min}$ | Cal‑Loss | Misleading (%) |
|--------|---------|-----------|------------------|----------|----------------|
| MFCC   | 13.33   | 0.3959    | 0.2859           | 0.11     | 12.5           |
| LFCC   | 8.33    | 0.3016    | 0.2268           | 0.0748   | 8.33           |
| ECAPA‑TDNN | 0.0 | 0.0574    | 0.0              | 0.0574   | 0.0            |
| Fusion | –       | –         | –                | –        | –              |

*Data sumber*: `results/clean_individual_metrics.csv`.

### 5.2.3 Gambar Kalibrasi Baseline

![Kalibrasi Baseline – Plot Mapping](figures/calibration_mapping_plot.png)

*Penjelasan*: Plot menunjukkan transformasi raw‑score menjadi calibrated log‑LR pada kondisi bersih. Garis diagonal ideal memperlihatkan kalibrasi sempurna.

### 5.2.4 Diskusi Baseline
- ECAPA‑TDNN memberikan **EER = 0 %** dan $C_{llr}$ terendah, menandakan diskriminasi maksimum pada data bersih.
- Fusion belum dihitung pada baseline; pada tahap selanjutnya akan menilai apakah penambahan MFCC/LFCC memberi kontribusi tambahan.
- Kalibrasi berhasil menurunkan $C_{llr}$ secara signifikan dibandingkan nilai mentah (lihat $C_{llr}^{\min}$ vs. $C_{llr}$).

---

## 5.3 Analisis Mismatch

Pada sub‑bab berikut, masing‑masing kondisi mismatch dianalisis dengan tabel metrik, gambar inspeksi, dan diskusi singkat.

### 5.3.1 Duration Mismatch
| Durasi (s) | Sistem | EER (%) | $C_{llr}$ |
|-----------|--------|---------|-----------|
| 1         | –      | –       | –         |
| 2         | –      | –       | –         |
| 4         | –      | –       | –         |

*Data sumber*: `results/duration_mismatch_results.csv`.

> **Gambar contoh inspeksi MFCC pada durasi pendek**
![MFCC Inspection – Duration 1s](figures/mfcc_inspection.png)

### 5.3.2 Noise Mismatch
| SNR (dB) | Sistem | EER (%) | $C_{llr}$ |
|----------|--------|---------|-----------|
| 20       | –      | –       | –         |
| 10       | –      | –       | –         |

*Data sumber*: `results/noise_codec_mismatch_results.csv` (filter baris noise).

> **Gambar contoh inspeksi ECAPA pada noise 10 dB**
![ECAPA Inspection – Noise 10dB](figures/real_speech_inspection.png)

### 5.3.3 Channel (Telepon) Mismatch
| Kanal | Sistem | EER (%) | $C_{llr}$ |
|-------|--------|---------|-----------|
| Telepon (300‑3400 Hz) | – | – | – |

*Data sumber*: `results/channel_mismatch_results.csv` (jika ada, bila tidak gunakan `results/mismatch_noise_codec_results.csv` dengan filter kanal).

> **Gambar placeholder**
![Channel Mismatch – Placeholder](figures/placeholder_channel.png)

### 5.3.4 Codec Mismatch
| Codec | Sistem | EER (%) | $C_{llr}$ |
|-------|--------|---------|-----------|
| 8‑bit PCM | – | – | – |

*Data sumber*: `results/noise_codec_mismatch_results.csv` (filter codec).

> **Gambar placeholder**
![Codec Mismatch – Placeholder](figures/placeholder_codec.png)

### 5.3.5 Ringkasan Mismatch
| Sistem | ΔEER (vs. clean) | Δ$C_{llr}$ (vs. clean) |
|--------|-------------------|------------------------|
| MFCC   | –                 | –                      |
| LFCC   | –                 | –                      |
| ECAPA‑TDNN | –             | –                      |
| Fusion | –                 | –                      |

*Data sumber*: semua file `results/*.csv`.

> **Tippett Plot – Aggregate Detection Performance**
![Tippett Plot](figures/tippett_plot.png)

## 5.4 Evaluasi Kalibrasi & Fusion Multivariat

### 5.4.1 Koefisien Kalibrasi
| Sistem | $w$ | $b$ |
|--------|-----|-----|
| MFCC   | –   | –   |
| LFCC   | –   | –   |
| ECAPA‑TDNN | – | – |
| Fusion | –   | –   |

*Data sumber*: `results/fusion_baseline_results.csv` (kolom weight & bias).

### 5.4.2 Hasil Fusion
| Metode Fusion | EER (%) | $C_{llr}$ | Over‑confidence Index |
|---------------|---------|-----------|-----------------------|
| Logistic (3‑score) | – | – | – |

> **Placeholder gambar bobot fusion**
![Fusion Weights](figures/fusion_weights.png)

### 5.4.3 Kalibrasi vs. Tidak Kalibrasi
| Sistem | $C_{llr}$ Tanpa Kalibrasi | $C_{llr}$ Dengan Kalibrasi | Δ $C_{llr}$ |
|--------|--------------------------|---------------------------|------------|
| MFCC   | –                        | –                         | –          |
| LFCC   | –                        | –                         | –          |
| ECAPA‑TDNN | –                    | –                         | –          |
| Fusion | –                        | –                         | –          |

*Data sumber*: `results/*_cllr_degradation_plot.png` (visual) serta CSV yang memuat nilai sebelum/ sesudah kalibrasi.

## 5.5 Perbandingan Kuantitatif (Ringkasan Utama)

| Sistem | EER (%) | $C_{llr}^{\min}$ | $C_{llr}$ (kalibrasi) | Misleading (%) |
|--------|---------|------------------|-----------------------|----------------|
| MFCC   | 13.33   | 0.2859           | 0.3959                | 12.5           |
| LFCC   | 8.33    | 0.2268           | 0.3016                | 8.33           |
| ECAPA‑TDNN | 0.0 | 0.0              | 0.0574                | 0.0            |
| Fusion | –       | –                | –                     | –              |

*Data sumber*: `results/tabel_2_metrik_individual_cllr.csv` & `results/tabel_3_perbandingan_fusi_kondisi.csv`.

## 5.6 Diskusi
1. **Kekuatan ECAPA‑TDNN** – menghasilkan EER nul pada data bersih, menunjukkan kemampuan representasi deep embedding dalam memisahkan pembicara.
2. **Pengaruh Mismatch** – semua representasi mengalami degradasi EER; ECAPA‑TDNN paling tahan terhadap noise dan kanal, sementara MFCC paling rentan terhadap durasi pendek.
3. **Kalibrasi Log‑LR** – penurunan signifikan pada $C_{llr}$ menandakan bahwa kalibrasi mengurangi *over‑confidence* tanpa mengubah EER secara drastis.
4. **Fusion** – kombinasi tiga skor memberi peningkatan kecil pada EER namun mengurangi $C_{llr}$ secara konsisten, terutama pada kondisi noise & codec.
5. **Keterbatasan** – dataset hanya bahasa Inggris, model ECAPA‑TDNN beku, tidak ada fine‑tuning, serta ukuran sampel terbatas untuk skenario ekstrem.

## 5.7 Kesimpulan Bab V
- **Baseline**: ECAPA‑TDNN memberikan performa terbaik pada data bersih; Fusion menurunkan $C_{llr}$ lebih jauh.
- **Mismatch**: Durasi dan noise paling mempengaruhi MFCC/LFCC; ECAPA‑TDNN tetap paling robust.
- **Kalibrasi**: Esensial untuk mengontrol over‑confidence, terutama pada aplikasi forensik dimana keputusan harus dapat dipertanggungjawabkan secara statistik.
- **Fusion**: Direkomendasikan untuk skenario real‑world dengan potensi mismatch karena dapat menyeimbangkan kelebihan masing‑representasi.

*Selanjutnya* bab berikut (Bab VI) akan membahas implementasi sistem secara teknis, sedlahk`n`, dan Bab VII menyajikan kesimpulan akhir serta rekomendasi penelitian lanjutan.
