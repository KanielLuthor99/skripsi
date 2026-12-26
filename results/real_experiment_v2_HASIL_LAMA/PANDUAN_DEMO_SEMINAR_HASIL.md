# Panduan Demo Live & Penjelasan Kode — Ujian Seminar Hasil (FVC VCTK v0.92)

Dokumen ini merupakan panduan praktis untuk mendemokan sistem **Forensic Voice Comparison (FVC)** di depan penguji saat ujian seminar hasil.

---

## 1. Struktur Source Code Aktif (Sudah Dibersihkan)

Seluruh file duplikat, skrip eksperimen sementara, dan kode simulasi/mock telah dihapus. Berikut daftar file inti yang aktif:

- **Demo Live (Root):**
  - `verify_voice.py` — Skrip demo verifikasi 1-on-1 untuk seminar hasil (mendukung *live mismatch filtering*).
  - `check_environment.py` — Pengecekan versi library & environment.
- **Notebook Demo & Eksplorasi (`notebooks/`):**
  - `notebooks/demo_sistem_fvc_sidang.ipynb` — Notebook demo visual interaktif (waveform 4 filter mismatch, Demo A/B/C, bar chart `logLR`, cheat sheet).
  - `notebooks/eksplorasi_hasil_vctk_v2.ipynb` — Notebook eksplorasi manifest *speaker-disjoint*, tabel hasil CSV, dan histogram skor.
- **Raw Score & Feature Cache (`features/` & `scores/`):**
  - `features/v2/clean_features.npz` — Cache vektor MFCC (123-d), LFCC (123-d), dan embedding ECAPA-TDNN (192-d) untuk 384 audio *clean*.
  - `scores/raw_scores_embedding_ecapa.csv` — *Raw cosine score* per-trial ECAPA-TDNN (2.556 baris, semua split).
  - `scores/raw_scores_all_systems_clean.csv` — *Raw cosine score* per-trial MFCC + LFCC + ECAPA (7.668 baris, semua split).
  - `scores/val_bootstrap_scores.npz` — Skor `logLR` per-trial *validation* untuk 7 sistem/kondisi bootstrap.
- **Pipeline Eksperimen (`scripts/`):**
  - `scripts/acquire_and_analyze_vctk.py` — Unduh, verifikasi SHA-256, dan audit integritas VCTK v0.92.
  - `scripts/build_vctk_manifest_v2.py` — Pembagian *speaker-disjoint* (24 dev / 12 cal / 12 val) & generasi *trial pairs*.
  - `scripts/run_fvc_full_pipeline.py` — Pipeline penuh eksperimen (Clean, 4 Mismatch, Kalibrasi, Fusi, Tabel, Grafik).
- **Modul Inti (`src/`):**
  - `src/spectral_features.py` — Ekstraksi MFCC 123-dimensi.
  - `src/lfcc_features.py` — Ekstraksi LFCC 123-dimensi.
  - `src/ecapa_features.py` — Ekstraksi embedding *frozen* ECAPA-TDNN 192-dimensi & *cosine similarity*.
  - `src/calibration.py` — `LogLRCalibrator` (Regresi Logistik *equal-prior*).
  - `src/fusion.py` — `LogisticRegressionFusion` (Fusi multi-skor).
  - `src/lr_metrics.py` — Metrik forensik: EER, $C_{llr}$, $\min C_{llr}$, *calibration loss*, dan *misleading rate*.

---

## 2. File yang Perlu Dibuka Saat Presentasi / Demo

1. `verify_voice.py` — Untuk demo langsung (*live demo*) di terminal.
2. `scripts/run_fvc_full_pipeline.py` — Untuk menunjukkan alur eksperimen penuh & fungsi 4 filter *mismatch* (baris 56–98).
3. `src/spectral_features.py` & `src/ecapa_features.py` — Jika penguji menanyakan detail ekstraksi fitur MFCC vs *frozen* ECAPA-TDNN.
4. `results/real_experiment_v2/LAPORAN_LENGKAP_PENGUJIAN_SKRIPSI.md` & grafik di `results/real_experiment_v2/figures/` — Untuk menunjukkan seluruh rekap angka eksperimen VCTK (48 speaker, 384 audio, 666 *validation trials*).

---

## 3. Skenario Demo Live di Depan Penguji

Buka terminal PowerShell di direktori `c:\Users\IDHAM\Downloads\skripsi` dan jalankan perintah berikut secara berurutan:

### Demo A — Kondisi *Clean*, Penutur Sama ($H_p$: `p230` vs `p230`)
```powershell
python verify_voice.py
```
**Poin Penjelasan:**
- Sistem membandingkan dua rekaman berbeda dari penutur yang sama (`p230_001` vs `p230_002` dari *validation split*).
- `ECAPA-TDNN` menghasilkan *cosine score* `+0.5018` dengan $\text{logLR} = +1.4880$ ($\text{LR} = 4.43$), sehingga skala verbal ENFSI menyatakan *"Bukti sedang (moderate) mendukung hipotesis Penutur Sama ($H_p$)"*, lebih tegas dibanding `MFCC` ($\text{logLR} = +0.3196$) dan `LFCC` ($\text{logLR} = +0.1876$).

### Demo B — Kondisi *Clean*, Penutur Berbeda ($H_d$: `p230` vs `p251`)
```powershell
python verify_voice.py --test data/raw/vctk/wav48_silence_trimmed/p251/p251_001_mic1.flac
```
**Poin Penjelasan:**
- Audio uji diganti dengan penutur lain (`p251`). Nilai $\text{logLR}$ turun menjadi negatif (mendukung hipotesis Penutur Berbeda / $H_d$).

### Demo C — Simulasi *Mismatch* Langsung pada Penutur Sama (`--mismatch`)
```powershell
# 1. Simulasi Kanal Telepon (Bandpass 300-3400 Hz)
python verify_voice.py --mismatch telephone

# 2. Simulasi Derau Berat (AWGN SNR 10 dB)
python verify_voice.py --mismatch noise_10db

# 3. Simulasi Durasi Pendek (1 detik)
python verify_voice.py --mismatch duration_1s

# 4. Simulasi Codec 8-bit
python verify_voice.py --mismatch codec_8bit
```
**Poin Penjelasan:**
- Pada `--mismatch telephone`, filter *bandpass* 300–3400 Hz memotong informasi spektral tinggi sehingga $\text{logLR}$ MFCC jatuh ke `-2.7065` dan LFCC ke `-2.3455` (salah menduga penutur berbeda).
- Pada **Logistic Fusion**, bobot MFCC/LFCC ikut menarik skor fusi turun (`-2.0128`) lebih rendah daripada ECAPA tunggal (`-1.4903`), membuktikan secara langsung temuan **RM-4** bahwa fusi rentan *miscalibration/overconfidence* saat kondisi *mismatch*.

---

## 4. Intisari Kodingan Pemfilteran & Pemrosesan Suara

1. **Standardisasi Audio (Preprocessing):**
   Semua audio VCTK (48 kHz `.flac`) di-*load* dan di-*downsample* secara konsisten ke `16.000 Hz mono` menggunakan `librosa.load(..., sr=16000, mono=True)`.
2. **4 Filter *Mismatch* Aktual (bukan manipulasi skor):**
   - **Durasi Pendek (`duration_1s`, `duration_2s`):** Memotong bagian tengah sinyal sepanjang $1 \times 16.000 = 16.000$ sampel (atau $32.000$ sampel untuk 2 detik); jika audio lebih pendek, di-*pad* dengan `np.pad(..., mode="wrap")`.
   - **Derau AWGN (`noise_20db`, `noise_10db`):** Menghitung daya sinyal rata-rata $P_s = \text{mean}(x^2)$, lalu menghitung daya *noise* $P_n = P_s / 10^{\text{SNR}/10}$ dan menambahkan derau Gaussian berdistribusi $\mathcal{N}(0, \sqrt{P_n})$ dengan *random seed* tetap (`2026`).
   - **Kanal Telepon (`telephone`):** Menggunakan filter **Butterworth IIR Bandpass orde-6** (`scipy.signal.butter(..., [300/nyq, 3400/nyq], btype="bandpass", output="sos")`) dan diterapkan dengan `sosfilt`, mengikuti batas pita suara telepon PSTN G.711 (300–3400 Hz).
   - **Kompresi Codec (`codec_8bit`):** Melakukan kuantisasi amplitudo sinyal dari *floating-point* menjadi $2^8 = 256$ level diskret (`np.round`) untuk menyimulasikan distorsi kuantisasi *codec* 8-bit.
3. **Ekstraksi Fitur & Pooling:**
   - **MFCC & LFCC (123 dimensi):** 30 koefisien statis + 30 delta (= 60 koefisien per *frame*), diringkas sepanjang waktu (*temporal pooling*) dengan **mean dan standar deviasi** ($60 \times 2 = 120$) ditambah 3 fitur spektral (*centroid, rolloff, flatness*) = **123 dimensi**.
   - **LFCC** dibangun manual dengan 60 *linear triangular filterbank* (20–8000 Hz) + log + DCT (`src/lfcc_features.py`).
   - **ECAPA-TDNN (192 dimensi):** Model *pretrained* SpeechBrain (`models/spkrec-ecapa-voxceleb`) dalam mode *frozen* (`use_mock=False`) menghasilkan vektor *embedding* 192-dimensi ternormalisasi $L_2$.
4. **Scoring, Kalibrasi, dan Fusi:**
   - **Raw Score:** Menggunakan **Cosine Similarity** langsung antara vektor audio referensi dan audio uji untuk **ketiga sistem** (tanpa standardisasi fitur MFCC/LFCC dan tanpa *reference centroid*).
   - **Score-to-LR Calibration:** Menggunakan **Regresi Logistik** (`LogLRCalibrator(C=1.0)` pada `calibration split`) dengan bobot seimbang (*equal prior*).
   - **Calibrated Score-Level Fusion:** Menggabungkan 3 skor mentah `[MFCC, LFCC, ECAPA]` ke dalam satu `LogisticRegressionFusion(C=0.3)` pada `calibration split` (**bobot aktual: `ECAPA = +4.1481`, `MFCC = +0.2372`, `LFCC = -0.0627`, `intercept = +0.1767`**) untuk menghasilkan $\text{logLR}$ gabungan dan diterjemahkan ke skala verbal ENFSI.

---

## 5. Rekap Lengkap Data & Hasil Eksperimen Aktual (Validation Split — 666 Trials)

### Protokol Dataset (*Speaker-Disjoint*, `seed = 2026`)
- **Korpus:** VCTK Corpus v0.92 — **48 penutur** (24 laki-laki, 24 perempuan), 8 ujaran/penutur = **384 rekaman**.
- **Development:** 24 penutur (1.224 *trials*: 672 $H_p$, 552 $H_d$)
- **Calibration:** 12 penutur (666 *trials*: 336 $H_p$, 330 $H_d$) — *training* kalibrator & model fusion
- **Validation:** 12 penutur (666 *trials*: 336 $H_p$, 330 $H_d$) — evaluasi akhir (**0 overlap penutur**)

### A. Clean Baseline (RM-1 & RM-2) — `clean_calibration_comparison.csv`
| Sistem | EER (%) | minCllr | Cllr | Calibration Loss | Misleading Rate (%) | Strong Misleading (%) |
|---|---:|---:|---:|---:|---:|---:|
| MFCC | 42,94 | 0,8993 | 0,9653 | 0,0660 | 42,49 | 0,00 |
| LFCC | 48,50 | 0,9510 | 0,9884 | 0,0374 | 48,35 | 0,00 |
| **ECAPA-TDNN** | **0,30** | **0,0079** | **0,0471** | **0,0392** | **0,60** | **0,00** |

### B. Evaluasi Kondisi Mismatch (RM-3) — `mismatch_evaluation_comparison.csv`
| Kondisi | Sistem | EER (%) | minCllr | Cllr | Cal. Loss | Misleading (%) |
|---|---|---:|---:|---:|---:|---:|
| Duration 2.0s | MFCC / LFCC / **ECAPA** | 44,59 / 46,85 / **0,90** | 0,9655 / 0,9773 / **0,0381** | 1,0114 / 0,9992 / **0,1263** | 0,0459 / 0,0220 / **0,0882** | 44,74 / 46,10 / **2,85** |
| Duration 1.0s | MFCC / LFCC / **ECAPA** | 43,24 / 45,80 / **3,45** | 0,9664 / 0,9759 / **0,1047** | 1,0433 / 1,0043 / **0,3465** | 0,0769 / 0,0284 / **0,2417** | 44,14 / 46,55 / **10,66** |
| AWGN 20 dB | MFCC / LFCC / **ECAPA** | 43,24 / 43,24 / **1,65** | 0,9814 / 0,9624 / **0,0270** | 1,6293 / 1,0266 / **0,1108** | 0,6479 / 0,0642 / **0,0838** | 50,90 / 44,44 / **3,00** |
| AWGN 10 dB | MFCC / LFCC / **ECAPA** | 45,95 / 44,29 / **1,35** | 0,9883 / 0,9745 / **0,0415** | 2,5673 / 1,2998 / **0,2042** | 1,5791 / 0,3253 / **0,1627** | 50,45 / 50,45 / **6,46** |
| Telephone (300–3400 Hz) | MFCC / LFCC / **ECAPA** | 48,20 / 48,20 / **1,80** | 0,9974 / 0,9962 / **0,0644** | 1,6871 / 1,4588 / **0,2445** | 0,6898 / 0,4625 / **0,1801** | 50,75 / 51,05 / **8,71** |
| Kuantisasi 8-bit | MFCC / LFCC / **ECAPA** | 49,25 / 52,10 / **0,90** | 0,9823 / 0,9892 / **0,0124** | 1,1159 / 1,0160 / **0,0650** | 0,1336 / 0,0268 / **0,0526** | 47,60 / 49,70 / **0,90** |

### C. Calibrated Fusion vs Best Single ECAPA (RM-4) — `fusion_vs_single_comparison.csv`
| Kondisi | ECAPA Cllr | Fusion Cllr | ECAPA Cal. Loss | Fusion Cal. Loss | ECAPA Misleading (%) | Fusion Misleading (%) |
|---|---:|---:|---:|---:|---:|---:|
| Clean | **0,0471** | 0,0772 | **0,0392** | 0,0689 | 0,60 | 0,60 |
| Duration 2.0s | **0,1263** | 0,1778 | **0,0882** | 0,1316 | **2,85** | 4,65 |
| Duration 1.0s | **0,3465** | 0,4050 | **0,2417** | 0,2946 | **10,66** | 13,51 |
| AWGN 20 dB | **0,1108** | 0,2659 | **0,0838** | 0,2171 | **3,00** | 8,26 |
| **AWGN 10 dB** | **0,2042** | **0,6193** | **0,1627** | **0,5217** | **6,46** | **18,47** |
| Telephone | **0,2445** | 0,4122 | **0,1801** | 0,3056 | **8,71** | 12,16 |
| Kuantisasi 8-bit | **0,0650** | 0,1163 | **0,0526** | 0,0974 | **0,90** | 2,25 |

### D. Speaker-Level Bootstrap CI 95% (1.000 iterasi, 12 penutur validation, `seed = 2026`) — `speaker_bootstrap_ci.csv`
| Sistem / Kondisi | EER (%) | 95% CI EER (%) | Cllr | 95% CI Cllr | minCllr |
|---|---:|:---:|---:|:---:|---:|
| Clean MFCC | 42,94 | [34,45; 49,73] | 0,9653 | [0,9183; 1,0065] | 0,8993 |
| Clean LFCC | 48,50 | [42,26; 53,40] | 0,9884 | [0,9546; 1,0135] | 0,9510 |
| **Clean ECAPA** | **0,30** | **[0,00; 1,71]** | **0,0471** | **[0,0250; 0,0848]** | **0,0079** |
| Clean Fusion | 0,60 | [0,00; 1,89] | 0,0772 | [0,0519; 0,1191] | 0,0083 |
| ECAPA Durasi 1 s | 3,45 | [0,66; 6,08] | 0,3465 | [0,2178; 0,5269] | 0,1047 |
| ECAPA AWGN 10 dB | 1,35 | [0,00; 3,34] | 0,2042 | [0,1282; 0,3071] | 0,0415 |
| Fusion AWGN 10 dB | 3,15 | [0,91; 6,44] | 0,6193 | [0,4739; 0,7911] | 0,0976 |

### E. Grafik Hasil di `results/real_experiment_v2/figures/`
- `fig1_clean_comparison.png` — Bar chart perbandingan EER & $C_{llr}$ kondisi *clean*.
- `fig2_mismatch_cllr.png` — Bar chart perbandingan $C_{llr}$ pada seluruh kondisi *mismatch*.
- `fig3_score_distribution.png` — Histogram distribusi *raw cosine score* $H_p$ vs $H_d$ (validation).
- `fig4_cllr_heatmap.png` — Heatmap degradasi $C_{llr}$ (seluruh kondisi × 3 sistem).
- `gambar_5_1_diagram_pipeline.png` — Diagram alur pipeline sistem.
