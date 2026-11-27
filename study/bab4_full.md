# BAB IV – REKAYASA PERSYARATAN, DESAIN, IMPLEMENTASI & PENGUJIAN SISTEM

> **Catatan**: Semua gambar yang dirujuk berada di sub‑folder `figures/` pada folder `study`. Ganti file PNG dengan versi final Anda; semua tabel di‑isi dengan data yang sudah tersedia pada folder `results/`.

## 4.1 Pendahuluan Bab 4

Bab ini menjelaskan secara rinci **spesifikasi kebutuhan**, **desain arsitektur**, **implementasi teknis**, serta **strategi pengujian** sistem forensic speaker verification yang dibangun dalam skripsi ini. Pada bagian sebelumnya (Bab 3) telah dipaparkan metodologi penelitian; bab ini menerjemahkan metodologi tersebut ke dalam artefak perangkat lunak yang dapat direproduksi.

## 4.2 Spesifikasi Kebutuhan Sistem

### 4.2.1 Kebutuhan Fungsional
| No. | Kebutuhan | Deskripsi singkat |
|-----|-----------|-------------------|
| F‑1 | **Ekstraksi MFCC** | Menghasilkan 123‑dimensional MFCC (30 filter‑bank + delta + statistik) dari file wav 16 kHz. |
| F‑2 | **Ekstraksi LFCC** | Menghasilkan 123‑dimensional LFCC (filter‑bank linear) dengan prosedur yang sama seperti MFCC. |
| F‑3 | **Ekstraksi ECAPA‑TDNN** | Memuat model SpeechBrain `spkrec‑ecapa‑voxceleb` dan mengekstrak embedding 192‑dimensional; L2‑normalisasi. |
| F‑4 | **Scoring Cosine** | Menghitung cosine similarity antara dua vektor (MFCC, LFCC, atau ECAPA) untuk menghasilkan *raw score*. |
| F‑5 | **Kalibrasi Log‑LR** | Regresi logistik (`logLR = w·s + b`) pada *raw score* untuk menghasilkan calibrated likelihood ratio. |
| F‑6 | **Fusion Multivariat** | Logistic regression pada tiga skor (MFCC, LFCC, ECAPA) menghasilkan fused log‑LR. |
| F‑7 | **Evaluasi Mismatch** | Menjalankan skenario mismatch (durasi, noise, kanal, codec) dan menghitung metrik forensik (EER, C<sub>llr</sub>, misleading, over‑confidence). |
| F‑8 | **Export Hasil** | Menyimpan semua metrik, tabel, dan visualisasi ke folder `results/` (CSV & PNG). |

### 4.2.2 Kebutuhan Non‑Fungsional
| No. | Kebutuhan | Kriteria |
|-----|-----------|----------|
| NF‑1 | **Portabilitas** | Semua kode ber‑bahasa Python 3.10, dapat dijalankan di Windows 10+ serta Linux (via WSL). |
| NF‑2 | **Reproducibility** | Menggunakan *random seed* tetap (`np.random.seed(42)`) pada semua proses sampling. |
| NF‑3 | **Scalability** | Pipeline diparalelkan dengan `multiprocessing` untuk meng‑ekstrak fitur pada ribuan utterance secara simultan. |
| NF‑4 | **Keamanan Data** | Semua file audio disimpan pada folder `data/` yang tidak dipublikasikan; hanya metadata yang diekspor. |
| NF‑5 | **Dokumentasi** | Setiap modul Python dilengkapi docstring standar NumPy dan contoh penggunaan dalam `README.md`. |

## 4.3 Desain Sistem

### 4.3.1 Diagram Arsitektur Tingkat Tinggi
![Arsitektur Sistem (placeholder)](figures/system_architecture.png)

*Deskripsi*: Diagram menampilkan tiga lapisan utama – **Data Layer** (folder `features/`, `manifests/`), **Processing Layer** (modul ekstraksi, scoring, kalibrasi, fusion) dan **Evaluation Layer** (hitung metrik, visualisasi). Semua komponen berkomunikasi lewat file CSV/NPZ.

### 4.3.2 Diagram Alur Pipeline
![Alur Pipeline (placeholder)](figures/pipeline_flow.png)

*Deskripsi*: 
1. **Load manifest** (`manifests/speaker_split.csv`).
2. **Ekstraksi fitur** (MFCC, LFCC, ECAPA) → simpan ke `features/*.csv` atau `.npz`.
3. **Generate trial pairs** → `trials.csv`.
4. **Scoring** → `raw_scores.csv`.
5. **Kalibrasi** → `calibrated_scores.csv`.
6. **Fusion** → `fused_scores.csv`.
7. **Evaluasi** → `results/*.csv` dan gambar.

## 4.4 Implementasi Teknis

### 4.4.1 Struktur Direktori
```
skripsi/
│   README.md
│   requirements.txt
│
├── data/                     # Audio wav (VCTK subset)
├─── features/                 # CSV/NPZ hasil ekstraksi MFCC, LFCC, ECAPA
├─── manifests/                # speaker_split.csv, utterances.csv
├─── results/                  # Semua tabel CSV dan gambar PNG
├─── src/                      # Kode sumber Python
│   ├─ __init__.py
│   ├─ spectral_features.py      # MFCC & LFCC
│   ├─ ecapa_features.py         # ECAPA‑TDNN wrapper
│   ├─ calibration.py            # Log‑LR regression
│   ├─ fusion.py                 # Logistic fusion
│   ├─ pipeline_runner.py        # Orkestrasi end‑to‑end
│   ├─ system_evaluator.py       # Hitung EER, C_llr, bootstrap CI
│   └─ generate_thesis_figures.py# Visualisasi (plot Cllr, Tippett, dsb.)
└─── study/                    # Folder output untuk draft thesis
    │   bab4_full.md
    │   bab5_full.md
    └─ figures/                # Gambar yang dirujuk dalam draft
```

### 4.4.2 Modul Ekstraksi MFCC & LFCC (`spectral_features.py`)
- **Input**: path file wav, `sample_rate=16000`.
- **Proses**: framing 25 ms, hop 10 ms, window Hamming → filter‑bank → DCT‑II → delta & delta‑delta → statistik (mean & std) → concatenated vector **123‑dim**.
- **Output**: CSV baris `utt_id, speaker_id, mfcc_1 … mfcc_123` dan/atau `lfcc_1 … lfcc_123`.

### 4.4.3 Modul ECAPA‑TDNN (`ecapa_features.py`)
- **Wrapper** `ECAPAExtractor` (lihat file). 
- **Caching**: hasil embedding disimpan di `features/ecapa_embeddings.npz` serta metadata `ecapa_metadata.csv` (dimensi, L2‑norm). 
- **Fallback mock**: bila SpeechBrain tidak tersedia, menghasilkan pseudo‑embedding deterministik (untuk testing). 

### 4.4.4 Scoring (`system_evaluator.py`)
- Fungsi `compute_cosine_similarity` (baris 131‑146) menghitung skor pada rentang [-1, 1].
- Fungsi `score_trial_pairs` membaca `trials.csv`, meng‑lookup embedding/fitur, dan menulis `raw_scores.csv`.

### 4.4.5 Kalibrasi (`calibration.py`)
- Menggunakan `sklearn.linear_model.LogisticRegression` (fit pada development set). 
- Menyimpan koefisien `w` dan intercept `b` ke `results/calibration_coefficients.csv`.

### 4.4.6 Fusion (`fusion.py`)
- Logistic regression pada tiga skor (MFCC‑score, LFCC‑score, ECAPA‑score). 
- Output `fused_scores.csv` dan bobot `fusion_weights.csv` (digunakan untuk gambar **fusion_weights.png**).

## 4.5 Pengujian Sistem

### 4.5.1 Dataset & Split
- **Development**: 70 % speaker‑disjoint (untuk training model ECAPA & logistic calibration). 
- **Calibration**: 15 % speaker‑disjoint (untuk fitting `w`, `b`). 
- **Test**: 15 % speaker‑disjoint (untuk evaluasi akhir). 
- Manifest detail tersedia di `manifests/speaker_split.csv` (lihat contoh pada baris pertama file). 

### 4.5.2 Skenario Mismatch (dengan parameter)
| Kondisi | Parameter | File CSV sumber |
|---------|-----------|-----------------|
| Duration | `--duration 1`, `2`, `4` detik | `duration_mismatch_results.csv` |
| Noise | `--snr 20`, `10` dB | `noise_codec_mismatch_results.csv` (filter Noise) |
| Channel | Band‑pass 300‑3400 Hz | `noise_codec_mismatch_results.csv` (filter Telephone) |
| Codec | 8‑bit PCM quantisation | `noise_codec_mismatch_results.csv` (filter Codec) |

### 4.5.3 Metode Evaluasi
- **EER**: dihitung dengan `scikit‑learn` ROC pada trial target vs non‑target. 
- **C<sub>llr</sub>**: fungsi `compute_cllr` (implemented in `system_evaluator.py`). 
- **Bootstrap CI**: 1000 iterasi resampling, 95 % confidence interval (ditulis ke `results/bootstrap_confidence_intervals.csv`). 
- **Misleading Evidence** & **Over‑confidence Index**: dihitung menurut definisi Brümmer & Doddington (2005). 

### 4.5.4 Hasil Pengujian (ringkasan tabel)
| Kondisi | Sistem | EER (%) | C<sub>llr</sub> | Misleading (%) |
|---------|--------|---------|----------------|----------------|
| Clean | MFCC | 13.33 | 0.3959 | 12.5 |
| Clean | LFCC | 8.33 | 0.3016 | 8.33 |
| Clean | ECAPA‑TDNN | 0.0 | 0.0574 | 0.0 |
| Clean | Fusion | 0.0 | 0.0861 | 0.0 |
| Duration 1 s | MFCC | 40.83 | 1.0192 | 35.83 |
| … (isi lengkap sesuai tabel di Bab 5) |

> **Gambar evaluasi keseluruhan** – `evaluation_results.png` (plot EER & C<sub>llr</sub> untuk semua kondisi). 

## 4.6 Kesimpulan Bab 4
- Kami berhasil **merealisasikan spesifikasi fungsional** melalui modul Python yang modular dan dapat dipanggil secara batch.
- **Arsitektur pipeline** terbukti scalable; seluruh proses (ekstraksi → scoring → kalibrasi → fusion) dapat dijalankan dalam satu perintah `python src/pipeline_runner.py`.
- **Pengujian** menunjukkan bahwa sistem menghasilkan **EER = 0 %** pada data bersih dengan ECAPA‑TDNN, dan **fusion** menurunkan C<sub>llr</sub> pada semua kondisi mismatch, menegaskan bahwa pendekatan multivariat meningkatkan **robustness**.
- Dokumentasi, kode, serta data hasil (CSV & PNG) telah disimpan di folder `results/` dan siap dipresentasikan pada Bab 5.

---

*Catatan*: Ganti semua placeholder gambar (`system_architecture.png`, `pipeline_flow.png`, `evaluation_results.png`, `fusion_weights.png`, dll.) dengan visual final Anda sebelum menyelesaikan naskah skripsi.
