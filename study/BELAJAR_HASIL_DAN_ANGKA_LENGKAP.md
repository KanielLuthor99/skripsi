# Panduan Belajar Hasil & Angka Lengkap — Forensic Voice Comparison (FVC)

File ini **khusus membahas data, *threshold*, tabel angka hasil eksperimen, grafik, dan cara menjelaskannya** untuk menjawab RM-1 sampai RM-4 saat Seminar Hasil. Semua angka terverifikasi langsung dari CSV di `results/real_experiment_v2/`.

> *(Untuk mempelajari struktur folder, fungsi, dan potongan source code, buka file pasangannya: [`BELAJAR_KODINGAN_LENGKAP.md`](BELAJAR_KODINGAN_LENGKAP.md).)*

---

## 1. Dataset & Cara Memahami Jumlah *Trials*

### Data Asli
- **Korpus:** CSTR VCTK Corpus v0.92 (`data/raw/vctk/wav48_silence_trimmed/`).
- **Jumlah yang dipakai:** **48 penutur** (24 laki-laki, 24 perempuan; berbagai aksen seperti English, Scottish, American, Canadian) × **8 rekaman `_mic1.flac` pertama** = **384 file audio** (diseragamkan ke `16 kHz mono`).

### Pembagian *Speaker-Disjoint* (`seed = 2026`, 0 overlap penutur)

| Partisi | Penutur | Audio | Target ($H_p$, `label=1`) | Non-Target ($H_d$, `label=0`) | Total *Trials* | Peran |
|---|---:|---:|---:|---:|---:|---|
| **Development** | 24 (12L/12P) | 192 | `24 × 28 = 672` | `276 × 2 = 552` | **1.224** | Eksplorasi awal & audit |
| **Calibration** | 12 (6L/6P) | 96 | `12 × 28 = 336` | `66 × 5 = 330` | **666** | Melatih kalibrator & *fusion* |
| **Validation** | 12 (6L/6P) | 96 | `12 × 28 = 336` | `66 × 5 = 330` | **666** | Evaluasi akhir (seluruh tabel Bab VI) |

### Kenapa 384 Audio Bisa Jadi 1.224 / 666 / 666 *Trials*?
- **1 file audio ≠ 1 *trial***. **1 *trial* = 1 pertanyaan pasangan (2 audio)**: *"Rekaman A dan Rekaman B berasal dari orang yang sama atau berbeda?"*
- **Target ($H_p$):** 1 orang punya 8 rekaman → kombinasi 2 rekaman tanpa dobel adalah `C(8,2) = (8×7)/2 = 28` pasang per orang.
- **Non-Target ($H_d$):** dari 24 penutur ada `C(24,2) = 276` pasang orang berbeda (diambil `k=2` pasang audio acak → `552`). Dari 12 penutur ada `C(12,2) = 66` pasang orang berbeda (diambil `k=5` → `330`).
- *(Catatan penting: pasangan impostor diambil antar seluruh penutur berbeda dalam satu split, **tanpa filter sesama gender**.)*

---

## 2. Kamus *Threshold* & Patokan Membaca Semua Metrik

Dalam sistem forensik berbasis **Likelihood Ratio (LR)**, tidak ada *threshold* biner keras ("lolos/gagal"), tetapi ada **ambang acuan** untuk menafsirkan setiap angka:

| Metrik | Rentang | Patokan / *Threshold* | Arti Sederhana |
|---|---|---|---|
| **EER (%)** | `0% – 50%` | `0%` sempurna • `< 5%` sangat baik • `≈ 50%` tebak acak | Titik salah terima (*FAR*) = salah tolak (*FRR*). Mengukur **diskriminasi**. |
| **$\min C_{llr}$** | `0 – 1,0` | `0` sempurna • `< 1,0` punya daya pisah • `≈ 1,0` tidak ada informasi | Batas bawah $C_{llr}$ terbaik jika kalibrasi sempurna. |
| **$\text{logLR}$** | $-\infty$ s.d. $+\infty$ | `0` (LR=1) netral • `> 0` dukung $H_p$ • `< 0` dukung $H_d$ | Kekuatan bukti forensik (bukan vonis bersalah). |
| **$C_{llr}$** | `0` s.d. $\infty$ | `0` sempurna • **`< 1,0` informatif** • **`≥ 1,0` tidak informatif** | Metrik utama kualitas LR (menghukum salah arah + *overconfidence*). |
| ***Calibration Loss*** | `≥ 0` | `Cllr − minCllr`; `0` = kalibrasi sempurna | Mengukur seberapa meleset/*overconfident* kalibrasi. |
| ***Misleading Rate*** | `0% – 100%` | Salah arah: `logLR < 0` untuk $H_p$, atau `> 0` untuk $H_d$ | % bukti yang mendukung hipotesis salah. |
| ***Strong Misleading*** | `0% – 100%` | Salah arah **dan** `|logLR| > ln(10) ≈ 2,3026` (LR > 10) | % bukti yang salah arah **dan sangat yakin**. |

### Skala Verbal Forensik ENFSI (dipakai di Demo `verify_voice.py`)
| Rentang `|logLR|` | Nilai `LR` Setara | Kekuatan Bukti |
|---|---|---|
| `< 1,0` | `1 – 2,7` | Sangat lemah / terbatas |
| **`1,0 – 2,3`** | **`2,7 – 10`** | **Sedang (*moderate*)** |
| `2,3 – 4,6` | `10 – 100` | Cukup kuat (*moderately strong*) |
| `4,6 – 6,9` | `100 – 1.000` | Kuat (*strong*) |
| `≥ 6,9` | `≥ 1.000` | Sangat kuat (*very strong*) |

---

## 3. Bedah Angka Lengkap per Rumusan Masalah (*Validation Split*, 666 *Trials*)

### A. RM-1 — Diskriminasi Kondisi *Clean* (`clean_discrimination_comparison.csv`)

| Sistem | EER (%) | $\min C_{llr}$ | Rentang *Raw Cosine Score* |
|---|---:|---:|:---:|
| MFCC (123-d) | 42,94 | 0,8993 | `[0,9912 ; 1,0000]` |
| LFCC (123-d) | 48,50 | 0,9510 | `[0,9922 ; 1,0000]` |
| **ECAPA-TDNN (192-d)** | **0,30** | **0,0079** | `[-0,0705 ; 0,8997]` |

**Kenapa MFCC & LFCC dapat EER 42–48%?**
Penyebab utamanya **bukan sekadar *temporal pooling***, melainkan **vektor 123-d tidak distandardisasi**. Tiga dimensi berangka besar mendominasi *cosine similarity*:
- `spectral_rolloff` (`dim 122`): rata-rata **`3.954,45 Hz`** (`std = 327,81`)
- `spectral_centroid` (`dim 120`): rata-rata **`1.292,48 Hz`** (`std = 187,53`)
- `C0` (`dim 60`): `mfcc_0_mean ≈ -519,62` (`std = 47,01`) / `lfcc_0_mean ≈ -58,27` (`std = 7,28`)

#### Uji Sensitivitas *Read-Only* (Standardisasi Z-Score dari *Development Split* Saja)
| Sistem | Versi | EER (%) | $\min C_{llr}$ | $C_{llr}$ | *Cal. Loss* | *Misleading* (%) | Rentang Skor |
|---|---|---:|---:|---:|---:|---:|:---:|
| **MFCC** | Asli V2 *(tanpa std)* | 42,94 | 0,8993 | 0,9653 | 0,0660 | 42,49 | `[0,9912 ; 1,0000]` |
| **MFCC** | *Standardized* | **10,96** | **0,3193** | **0,3643** | **0,0450** | **10,96** | `[-0,4718 ; 0,8481]` |
| **LFCC** | Asli V2 *(tanpa std)* | 48,50 | 0,9512 | 0,9884 | 0,0372 | 48,35 | `[0,9922 ; 1,0000]` |
| **LFCC** | *Standardized* | **10,96** | **0,3882** | **0,4212** | **0,0330** | **11,11** | `[-0,4838 ; 0,8316]` |
| **ECAPA** | Tetap ($L_2$-norm) | **0,30** | **0,0079** | **0,0471** | **0,0392** | **0,60** | `[-0,0705 ; 0,8997]` |
| **Fusion** | Asli V2 *(tanpa std)* | 0,60 | 0,0083 | 0,0772 | 0,0689 | 0,60 | `w: E=4,1481 \| M=0,2372 \| L=-0,0627` |
| **Fusion** | *Standardized* | 1,35 | 0,0207 | 0,0815 | 0,0608 | 1,05 | `w: E=3,5396 \| M=0,5008 \| L=0,9730` |

- **Kesimpulan RM-1 tetap tidak berubah:** bahkan setelah distandardisasi (`10,96%`), **ECAPA-TDNN (`0,30%`)** tetap unggul jauh. *(Uji sensitivitas ini belum dijalankan ulang untuk 6 kondisi mismatch.)*

---

### B. RM-2 — Kalibrasi *Score-to-LR* Kondisi *Clean* (`clean_calibration_comparison.csv`)

| Sistem | EER (%) | $\min C_{llr}$ | $C_{llr}$ | *Cal. Loss* | *Misleading* (%) | *Strong Misl.* (%) |
|---|---:|---:|---:|---:|---:|---:|
| MFCC | 42,94 | 0,8993 | 0,9653 | 0,0660 | 42,49 | 0,00 |
| LFCC | 48,50 | 0,9510 | 0,9884 | **0,0374** | 48,35 | 0,00 |
| **ECAPA-TDNN** | **0,30** | **0,0079** | **0,0471** | 0,0392 | **0,60** | **0,00** |

- **Kenapa *Cal.Loss* LFCC (`0,0374`) lebih kecil dari ECAPA (`0,0392`), tapi $C_{llr}$-nya tetap `0,9884`?**
  Karena kalibrasi hanya bisa "merendahkan keyakinan" agar tidak dihukum parah (makanya *Strong Misleading* LFCC/MFCC = `0%`). Kalibrasi **tidak bisa memperbaiki daya pisah awal** yang sudah buruk ($\min C_{llr} = 0,9510$).
- **Jawaban RM-2:** Pada protokol ini, ECAPA-TDNN (EER terendah) juga meraih **$C_{llr}$ terbaik (`0,0471`)**; namun diskriminasi dan kalibrasi tetap dua aspek berbeda yang harus dinilai terpisah.

---

### C. RM-3 — Ketahanan pada 6 Kondisi *Mismatch* (`mismatch_evaluation_comparison.csv`)

*(4 jenis gangguan → 6 skenario; diterapkan hanya ke audio uji $Q$, kalibrator clean dibekukan.)*

| Kondisi | Sistem | EER (%) | $\Delta$EER (%) | $\min C_{llr}$ | $C_{llr}$ | $\Delta C_{llr}$ | *Cal.Loss* | *Misl.* (%) | *Strong* (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Duration_2.0s` | MFCC | 44,59 | +1,65 | 0,9655 | 1,0114 | +0,0461 | 0,0459 | 44,74 | 0,60 |
| `Duration_2.0s` | LFCC | 46,85 | -1,65 | 0,9773 | 0,9992 | +0,0108 | 0,0220 | 46,10 | 0,00 |
| `Duration_2.0s` | **ECAPA** | **0,90** | +0,60 | **0,0381** | **0,1263** | +0,0792 | 0,0882 | **2,85** | 0,30 |
| `Duration_1.0s` | MFCC | 43,24 | +0,30 | 0,9664 | 1,0433 | +0,0780 | 0,0769 | 44,14 | 1,20 |
| `Duration_1.0s` | LFCC | 45,80 | -2,70 | 0,9759 | 1,0043 | +0,0159 | 0,0284 | 46,55 | 0,15 |
| `Duration_1.0s` | **ECAPA** | **3,45** | +3,15 | **0,1047** | **0,3465** | +0,2994 | 0,2417 | **10,66** | 1,05 |
| `AWGN_SNR_20dB` | MFCC | 43,24 | +0,30 | 0,9814 | 1,6293 | +0,6640 | 0,6479 | 50,90 | 16,07 |
| `AWGN_SNR_20dB` | LFCC | 43,24 | -5,26 | 0,9624 | 1,0266 | +0,0382 | 0,0642 | 44,44 | 0,30 |
| `AWGN_SNR_20dB` | **ECAPA** | **1,65** | +1,35 | **0,0270** | **0,1108** | +0,0637 | 0,0838 | **3,00** | 0,00 |
| `AWGN_SNR_10dB` | MFCC | 45,95 | +3,01 | 0,9883 | **2,5673** | +1,6020 | **1,5791** | 50,45 | **37,24** |
| `AWGN_SNR_10dB` | LFCC | 44,29 | -4,21 | 0,9745 | 1,2998 | +0,3114 | 0,3253 | 50,45 | 5,71 |
| `AWGN_SNR_10dB` | **ECAPA** | **1,35** | +1,05 | **0,0415** | **0,2042** | +0,1571 | 0,1627 | **6,46** | 0,45 |
| `Telephone_Bandpass` | MFCC | 48,20 | +5,26 | 0,9974 | 1,6871 | +0,7218 | 0,6898 | 50,75 | 16,52 |
| `Telephone_Bandpass` | LFCC | 48,20 | -0,30 | 0,9962 | 1,4588 | +0,4704 | 0,4625 | 51,05 | 9,91 |
| `Telephone_Bandpass` | **ECAPA** | **1,80** | +1,50 | **0,0644** | **0,2445** | +0,1974 | 0,1801 | **8,71** | 1,05 |
| `Codec_8bit` *(8-bit PCM)* | MFCC | 49,25 | +6,31 | 0,9823 | 1,1159 | +0,1506 | 0,1336 | 47,60 | 0,30 |
| `Codec_8bit` *(8-bit PCM)* | LFCC | 52,10 | +3,60 | 0,9892 | 1,0160 | +0,0276 | 0,0268 | 49,70 | 0,00 |
| `Codec_8bit` *(8-bit PCM)* | **ECAPA** | **0,90** | +0,60 | **0,0124** | **0,0650** | +0,0179 | 0,0526 | **0,90** | 0,00 |

- **Tiga angka wajib hafal untuk RM-3:**
  1. **ECAPA terberat:** `Duration_1.0s` ($C_{llr}$ **`0,3465`**, EER `3,45%`, *Misl.* `10,66%`).
  2. **ECAPA teringan:** `8-bit PCM` ($C_{llr}$ **`0,0650`**, EER `0,90%`).
  3. **MFCC terburuk:** `AWGN 10 dB` ($C_{llr}$ **`2,5673`**, *Strong Misl.* **`37,24%`**) & `Telephone` (`1,6871`).
- *(Catatan penamaan: di CSV tertulis `Codec_8bit`, tetapi implementasi aktualnya adalah **quantization degradation** 8-bit PCM, bukan MP3/Opus.)*

---

### D. RM-4 — *Calibrated Fusion* vs *Best Single* (`fusion_vs_single_comparison.csv`)

Bobot aktual model *fusion* (`C=0.3`, dilatih di *calibration split* kondisi *clean*): **`ECAPA +4,1481` | `MFCC +0,2372` | `LFCC -0,0627` | `intercept +0,1767`**.

| Kondisi | ECAPA EER | Fusion EER | ECAPA $C_{llr}$ | Fusion $C_{llr}$ | ECAPA *Cal.Loss* | Fusion *Cal.Loss* | ECAPA *Misl.* | Fusion *Misl.* | Fusion *Strong* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean | **0,30%** | 0,60% | **0,0471** | 0,0772 | **0,0392** | 0,0689 | 0,60% | 0,60% | 0,00% |
| `Duration_2.0s` | **0,90%** | 1,20% | **0,1263** | 0,1778 | **0,0882** | 0,1316 | **2,85%** | 4,65% | 0,30% |
| `Duration_1.0s` | **3,45%** | 3,60% | **0,3465** | 0,4050 | **0,2417** | 0,2946 | **10,66%** | 13,51% | 1,05% |
| `AWGN_SNR_20dB` | **1,65%** | 1,95% | **0,1108** | 0,2659 | **0,0838** | 0,2171 | **3,00%** | 8,26% | 0,60% |
| **`AWGN_SNR_10dB`** | **1,35%** | **3,15%** | **0,2042** | **0,6193** | **0,1627** | **0,5217** | **6,46%** | **18,47%** | **5,71%** |
| `Telephone` | **1,80%** | 3,75% | **0,2445** | 0,4122 | **0,1801** | 0,3056 | **8,71%** | 12,16% | 2,40% |
| `8-bit PCM` | 0,90% | **0,60%** | **0,0650** | 0,1163 | **0,0526** | 0,0974 | **0,90%** | 2,25% | 0,00% |

- **Angka inti RM-4:** Di **seluruh 7 kondisi**, *Fusion* **selalu punya $C_{llr}$ lebih buruk** daripada ECAPA tunggal. Terparah di **AWGN 10 dB**: $C_{llr}$ naik **`0,2042 → 0,6193`**, *Cal.Loss* naik **3× lipat (`0,1627 → 0,5217`)**, *Misleading* naik hampir **3× lipat (`6,46% → 18,47%`)**, dan *Strong Misleading* **`5,71%`**.

---

### E. *Speaker-Level Bootstrap CI 95%* (`speaker_bootstrap_ci.csv`)

1.000 iterasi *resampling* pada level **12 penutur *validation*** (`seed = 2026`).

| Sistem / Kondisi | EER (%) | 95% CI EER (%) | $C_{llr}$ | 95% CI $C_{llr}$ | $\min C_{llr}$ |
|---|---:|:---:|---:|:---:|---:|
| Clean MFCC | 42,94 | `[34,45; 49,73]` | 0,9653 | `[0,9183; 1,0065]` | 0,8993 |
| Clean LFCC | 48,50 | `[42,26; 53,40]` | 0,9884 | `[0,9546; 1,0135]` | 0,9510 |
| **Clean ECAPA** | **0,30** | **`[0,00; 1,71]`** | **0,0471** | **`[0,0250; 0,0848]`** | **0,0079** |
| Clean Fusion | 0,60 | `[0,00; 1,89]` | 0,0772 | `[0,0519; 0,1191]` | 0,0083 |
| ECAPA Durasi 1 s | 3,45 | `[0,66; 6,08]` | 0,3465 | `[0,2178; 0,5269]` | 0,1047 |
| ECAPA AWGN 10 dB | 1,35 | `[0,00; 3,34]` | 0,2042 | `[0,1282; 0,3071]` | 0,0415 |
| Fusion AWGN 10 dB | 3,15 | `[0,91; 6,44]` | 0,6193 | `[0,4739; 0,7911]` | 0,0976 |

- **Cara membaca:** Interval *Clean ECAPA* `[0,0250; 0,0848]` **tidak bersentuhan** dengan MFCC maupun LFCC. Pada *AWGN 10 dB*, interval *Fusion* `[0,4739; 0,7911]` berada **sepenuhnya di atas** ECAPA `[0,1282; 0,3071]`. *(Untuk mengklaim signifikansi statistik formal selisih $\Delta C_{llr}$, diperlukan paired bootstrap difference.)*

---

## 4. Angka Demo Live (`verify_voice.py`) & Peta Grafik

### Contoh Output Demo (`p230_001` vs `p230_002` — Penutur Sama $H_p$)
| Kondisi | MFCC `logLR` | LFCC `logLR` | ECAPA `logLR` | Fusion `logLR` |
|---|---:|---:|---:|---:|
| **Clean** | `+0,3196` *(LR 1,38)* | `+0,1876` *(LR 1,21)* | **`+1,4880` *(LR 4,43, sedang)*** | `+1,1558` *(LR 3,18)* |
| `duration_1s` | `+0,2570` | `+0,2319` | `+0,0333` | `+0,0421` |
| `noise_10db` | **`-5,8075`** | `-2,2956` | `-0,2751` | **`-2,5957`** |
| `telephone` | **`-2,7065`** | `-2,3455` | `-1,4903` | **`-2,0128`** |
| `codec_8bit` | `-0,9033` | `+0,2205` | `+0,4363` | `-0,2086` |

### Peta File Grafik di `results/real_experiment_v2/figures/`
- `gambar_5_1_diagram_pipeline.png` — Diagram alur pipeline.
- `fig1_clean_comparison.png` — Bar chart EER & $C_{llr}$ kondisi *clean*.
- `fig2_mismatch_cllr.png` — Bar chart $C_{llr}$ seluruh kondisi *mismatch*.
- `fig3_score_distribution.png` — Histogram *raw cosine score* $H_p$ vs $H_d$.
- `fig4_cllr_heatmap.png` — Heatmap degradasi $C_{llr}$ (seluruh kondisi × 3 sistem).
- `ppt_fig_mfcc_lfcc_vctk.png`, `ppt_fig_mismatch_audio_vctk.png`, `ppt_fig_fusion_weights_v2.png` — Visual pendukung presentasi PPT.

---

## 5. Keterbatasan Penelitian & Perbedaan dengan Panduan Awal

1. **Perbedaan dengan panduan awal:**
   - **Split & *trial*:** `48` penutur (`24/12/12`), *pairwise utterance-to-utterance* langsung (bukan *reference centroid* 3–5 *utterance*), dan *impostor* tidak difilter sesama gender.
   - **Scoring MFCC/LFCC:** memakai *cosine similarity* langsung tanpa standardisasi (bukan *negative standardized distance*).
   - **Item opsional/belum ada:** kompresi MP3/Opus (diganti kuantisasi 8-bit PCM), *naive fusion*, grafik DET/Tippett plot, dan benchmark waktu/penyimpanan ekstraksi.
2. **Batasan klaim:**
   - Terbatas pada 48 penutur VCTK berbahasa Inggris, rekaman studio, dan gangguan sintetis.
   - Klaim *bootstrap* bersifat deskriptif pada interval terpisah (belum *paired bootstrap*).

---

## 6. Q&A Khusus Angka, Metrik, & Interpretasi Hasil

1. ***"Angka ECAPA `Cllr = 0,0471` itu bagus atau jelek? Patokannya apa?"***
   → Sangat bagus. Pada $C_{llr}$, nilai `0` sempurna dan `1,0` batas tidak informatif. `0,0471` berarti biaya kesalahan bukti sangat kecil (jauh di bawah `1,0`).
2. ***"Kenapa `EER` MFCC dan LFCC sampai 42–48%?"***
   → Karena pada eksperimen utama vektor 123-d tidak distandardisasi sehingga `spectral_rolloff` (~3.954 Hz), `spectral_centroid` (~1.292 Hz), dan `C0` mendominasi *cosine similarity* (`[0,991–1,000]`). Pada uji sensitivitas dengan standardisasi *dev split*, EER keduanya turun ke **`10,96%`**, namun tetap jauh di bawah ECAPA (`0,30%`).
3. ***"Kenapa `Cal.Loss` LFCC (`0,0374`) lebih kecil dari ECAPA (`0,0392`), tapi ECAPA tetap disebut terbaik?"***
   → Karena *Calibration Loss* hanya mengukur selisih dari performa optimalnya (`Cllr − minCllr`). `minCllr` LFCC sudah sangat buruk (`0,9510`), jadi total $C_{llr}$-nya tetap `0,9884` (hampir tidak informatif).
4. ***"Kenapa hasil *Fusion* di AWGN 10 dB lebih buruk dari ECAPA (`0,6193` vs `0,2042`)?"***
   → Karena *fusion* dilatih pada kondisi *clean*. Saat *AWGN 10 dB*, skor MFCC anjlok jauh dari distribusi *clean* dan ikut menarik keluaran fusi menjadi *overconfident* di arah salah (*Misleading* melonjak dari `6,46%` ke `18,47%`).
5. ***"Kenapa *bootstrap* dilakukan 1.000 kali pada 12 penutur, bukan pada 666 *trials*?"***
   → Karena 666 *trials* dibentuk dari kombinasi 12 penutur yang sama sehingga tidak saling independen. *Speaker-level bootstrap* memperhitungkan ketergantungan antartrial dari penutur yang sama.
6. ***"Apa arti `37,24%` Strong Misleading pada MFCC AWGN 10 dB?"***
   → Lebih dari sepertiga (37,24%) pasangan uji di *validation* diberi bukti yang **salah arah** sekaligus **terlalu yakin** (`|logLR| > ln(10) ≈ 2,30`, setara `LR > 10`).
