# Bahan Lengkap PPT, Data, & Materi Belajar Semhas — FVC (MFCC vs LFCC vs Frozen ECAPA-TDNN)

File ini dirancang untuk **di-paste ke AI generator PPT** (Gamma, Canva AI, Copilot, ChatGPT, dll.) sekaligus **bahan belajar pribadi** sebelum Semhas. Semua angka diambil dari hasil eksperimen aktual (VCTK v0.92, 666 validation trials).

---

# BAGIAN A — PROMPT SIAP PASTE KE AI GENERATOR PPT

```text
Buatkan presentasi PowerPoint 19 slide untuk Seminar Hasil Skripsi (durasi 15 menit) dengan gaya akademik FILKOM Universitas Brawijaya: latar putih bersih, palet warna Dark Navy (#233852), Slate Blue (#5B70A2), Soft Gray (#CBD2DC), aksen Orange (#F97316). Judul slide uppercase, isi berupa kartu rounded dengan poin singkat (maksimal 4 poin per kartu), tabel bergaya navy header, dan nomor slide di pojok kanan bawah. Gunakan HANYA data pada dokumen ini, jangan mengarang angka. Sertakan speaker notes singkat tiap slide.

Judul Skripsi: "Perbandingan Representasi Fitur Akustik MFCC, LFCC, dan Frozen ECAPA-TDNN dalam Kerangka Calibrated Likelihood Ratio pada Forensic Voice Comparison"
Penulis: Farrel Firmanditto Azka — NIM 235150307111040

Struktur slide: (1) Cover, (2) Latar Belakang, (3) Rumusan Masalah & Tujuan, (4) Batasan Masalah, (5) Tinjauan Pustaka 1, (6) Tinjauan Pustaka 2, (7) Rencana Penelitian, (8) Dasar Teori, (9) Metodologi & Pipeline, (10) Perancangan Representasi Suara, (11) Perancangan Skenario Mismatch, (12) Hasil Clean RM-1 & RM-2, (13) Hasil Mismatch RM-3, (14) Hasil Fusion RM-4, (15) Bootstrap CI 95%, (16) Demo Sistem, (17) Kesimpulan, (18) Saran Pengembangan, (19) Terima Kasih.

DATA LENGKAP ada di bawah ini.
```

---

# BAGIAN B — ISI PPT RINGKAS PER SLIDE (INTI SAJA)

| Slide | Judul | Isi Inti (Poin Singkat) |
|---:|---|---|
| **1** | Cover | Judul skripsi, Farrel Firmanditto Azka (235150307111040), dosen pembimbing & penguji. |
| **2** | Latar Belakang | • FVC menilai kekuatan bukti suara (Hp vs Hd) berbasis **Likelihood Ratio**, bukan vonis biner (Morrison, 2009).<br>• EER rendah ≠ LR terkalibrasi baik (Brümmer & du Preez, 2006).<br>• ECAPA-TDNN sangat diskriminatif (Desplanques et al., 2020), perlu validasi LR (Wang et al., 2026).<br>• Kondisi mismatch (durasi pendek, noise, telepon, kuantisasi) memicu overconfidence. |
| **3** | Rumusan Masalah & Tujuan | 4 RM ↔ 4 Tujuan (1-ke-1), lihat Bagian D. |
| **4** | Batasan Masalah | • 48 penutur VCTK v0.92 (384 audio 16 kHz mono).<br>• Split speaker-disjoint 24/12/12, seed = 2026.<br>• ECAPA-TDNN frozen (tanpa fine-tuning).<br>• Mismatch sintetis 6 skenario; tanpa MP3/Opus, tanpa korpus eksternal. |
| **5–6** | Tinjauan Pustaka | Morrison (2009) → paradigma LR; Brümmer & du Preez (2006) → Cllr/minCllr; Desplanques et al. (2020) → ECAPA-TDNN; Wang et al. (2026) → validasi ECAPA + PLDA + kalibrasi. Celah: belum ada perbandingan langsung MFCC/LFCC/ECAPA + fusion pada trial mismatch identik. |
| **7** | Rencana Penelitian | Dataset VCTK speaker-disjoint → 3 representasi → cosine seragam → kalibrasi & fusion → evaluasi (EER, Cllr, minCllr, bootstrap). |
| **8** | Dasar Teori | Cosine similarity, kalibrasi logLR, Cllr/minCllr/Calibration Loss, calibrated fusion. |
| **9** | Metodologi | Diagram pipeline (`gambar_5_1_diagram_pipeline.png`) + 4 tahap. |
| **10** | Representasi Suara | MFCC 123-d, LFCC 123-d, ECAPA 192-d (gambar `ppt_fig_mfcc_lfcc_vctk.png`). |
| **11** | Skenario Mismatch | Durasi 2s/1s, AWGN 20/10 dB, telepon 300–3400 Hz, kuantisasi 8-bit (gambar `ppt_fig_mismatch_audio_vctk.png`). |
| **12** | Hasil RM-1 & RM-2 | Tabel clean + `fig1_clean_comparison.png` + `fig3_score_distribution.png`. |
| **13** | Hasil RM-3 | `fig2_mismatch_cllr.png` + `fig4_cllr_heatmap.png`. |
| **14** | Hasil RM-4 | Tabel Fusion vs ECAPA + `ppt_fig_fusion_weights_v2.png`. |
| **15** | Bootstrap CI 95% | Tabel 7 baris sistem/kondisi. |
| **16** | Demo | `verify_voice.py` & notebook demo. |
| **17–19** | Kesimpulan, Saran, Terima Kasih | Lihat Bagian F & G. |

---

# BAGIAN C — DATA YANG DIKELOLA (DATASET & FILE)

### C.1 Dataset
- **Korpus:** CSTR VCTK Corpus v0.92 (University of Edinburgh), audio `.flac` 48 kHz → diseragamkan ke **16 kHz mono**.
- **Subset eksperimen:** **48 penutur** (24 laki-laki, 24 perempuan; aksen English, Scottish, American, Canadian, dll.) × **8 rekaman** (`_mic1.flac`) = **384 audio**.
- **Pembagian Speaker-Disjoint (`RANDOM_SEED = 2026`, 0 overlap penutur):**

| Partisi | Penutur | Total Trials | Hp (Same) | Hd (Diff) | Fungsi |
|---|---:|---:|---:|---:|---|
| Development | 24 | 1.224 | 672 | 552 | Pengembangan awal & audit |
| Calibration | 12 | 666 | 336 | 330 | **Khusus** melatih kalibrator & fusion |
| Validation | 12 | 666 | 336 | 330 | **Khusus** evaluasi akhir (clean, mismatch, bootstrap) |

### C.2 File Data & Fungsinya
| Kelompok | File | Isi | Dipakai Untuk |
|---|---|---|---|
| Manifest | `manifests/v2/speaker_split_v2.csv` | 48 penutur + gender, aksen, split | Pembagian speaker-disjoint |
| Manifest | `manifests/v2/utterances_v2.csv` | 384 audio + path | Peta file audio |
| Manifest | `manifests/v2/trial_pairs_{development,calibration,validation}.csv` | Pasangan enroll/test + label | Daftar trial 1.224 / 666 / 666 |
| Fitur | `features/v2/clean_features.npz` | Vektor MFCC (123-d), LFCC (123-d), ECAPA (192-d) per audio | Cache ekstraksi clean |
| Skor | `scores/raw_scores_embedding_ecapa.csv` | Raw cosine score ECAPA per-trial (2.556 baris) | Analisis skor mentah |
| Skor | `scores/raw_scores_all_systems_clean.csv` | Raw cosine score MFCC+LFCC+ECAPA (7.668 baris) | Analisis skor 3 sistem |
| Skor | `scores/val_bootstrap_scores.npz` | logLR 666 trial untuk 7 sistem/kondisi | Bootstrap CI |
| Model | `models/v2/calibrator_{mfcc,lfcc,ecapa}.joblib`, `fusion_model.joblib` | Kalibrator & fusion terlatih | Demo & evaluasi |
| Hasil | `results/real_experiment_v2/clean_calibration_comparison.csv` | EER, minCllr, Cllr, CalLoss, Misleading (3 sistem) | Tabel 6.2 (RM-1, RM-2) |
| Hasil | `results/real_experiment_v2/mismatch_evaluation_comparison.csv` | 6 kondisi × 3 sistem | Tabel 6.3–6.6 (RM-3) |
| Hasil | `results/real_experiment_v2/fusion_vs_single_comparison.csv` | ECAPA vs Fusion (7 kondisi) | Tabel 6.7 (RM-4) |
| Hasil | `results/real_experiment_v2/speaker_bootstrap_ci.csv` | 7 sistem/kondisi + CI 95% | Tabel 6.8 |
| Grafik | `results/real_experiment_v2/figures/*.png` | fig1–fig4, pipeline, & 3 gambar PPT | Slide & laporan |

### C.3 Perangkat & Lingkungan
- Laptop Windows 11, **AMD Ryzen 3 3250U** (4 logical cores), RAM **13,88 GB** usable, **CPU-only** (`torch 2.9.1+cpu`).
- Python 3.13.3, SpeechBrain 1.1.1, Librosa 1.0.0, Scikit-Learn 1.7.2, SciPy 1.16.2, NumPy 2.2.6, Pandas 2.3.2.

---

# BAGIAN D — RUMUSAN MASALAH ↔ TUJUAN ↔ JAWABAN (1-KE-1)

| RM | Rumusan Masalah | Tujuan | Jawaban Singkat (Hasil) |
|---:|---|---|---|
| **1** | Apakah raw score frozen ECAPA-TDNN memiliki diskriminasi lebih baik dibanding pooled MFCC & LFCC pada kondisi clean? | Membangun pipeline reproducible speaker-disjoint untuk mengukur & membandingkan diskriminasi (EER, minCllr) pada kondisi clean. | **Ya.** ECAPA EER **0,30%** & minCllr **0,0079** vs MFCC **42,94%** / **0,8993** dan LFCC **48,50%** / **0,9510**. |
| **2** | Apakah sistem dengan EER terbaik otomatis menghasilkan Cllr & calibration loss terbaik pasca-kalibrasi? | Mengevaluasi score-to-LR calibration untuk membuktikan konsistensi EER terbaik dengan Cllr & Cal.Loss terbaik. | **Ya, pada protokol ini.** ECAPA Cllr **0,0471** (Cal.Loss 0,0392) vs MFCC 0,9653 & LFCC 0,9884 (≈ tidak informatif). Diskriminasi & kalibrasi tetap aspek berbeda (dinilai terpisah). |
| **3** | Seberapa besar pengaruh mismatch (durasi pendek, noise, telepon, quantization degradation)? | Menganalisis robustness tiap representasi terhadap 6 kondisi mismatch. | ECAPA paling tangguh (Cllr ≤ 0,35); terberat durasi 1s (**0,3465**), teringan 8-bit (**0,0650**). MFCC hancur di AWGN 10 dB (**2,5673**) & telepon (**1,6871**). |
| **4** | Apakah calibrated fusion memperbaiki evidence vs sistem tunggal terbaik tanpa overconfidence saat mismatch? | Membangun & mengevaluasi calibrated fusion (logistic regression) vs best single serta memantau overconfidence. | **Tidak.** Fusion tidak mengungguli ECAPA; AWGN 10 dB Cllr **0,6193** vs **0,2042**, Misleading **18,47%** vs **6,46%**. |

---

# BAGIAN E — DATA HASIL LENGKAP (VALIDATION SPLIT, 666 TRIALS)

### E.1 Clean Baseline (RM-1 & RM-2)
| Sistem | EER (%) | minCllr | Cllr | Cal. Loss | Misleading (%) | Strong Misl. (%) |
|---|---:|---:|---:|---:|---:|---:|
| MFCC (123-d) | 42,94 | 0,8993 | 0,9653 | 0,0660 | 42,49 | 0,00 |
| LFCC (123-d) | 48,50 | 0,9510 | 0,9884 | 0,0374 | 48,35 | 0,00 |
| **ECAPA-TDNN (192-d)** | **0,30** | **0,0079** | **0,0471** | **0,0392** | **0,60** | **0,00** |

### E.2 Mismatch (RM-3) — Cllr per Kondisi
| Kondisi | MFCC | LFCC | ECAPA | ECAPA EER (%) | ECAPA Misl. (%) |
|---|---:|---:|---:|---:|---:|
| Clean | 0,9653 | 0,9884 | **0,0471** | 0,30 | 0,60 |
| Durasi 2.0s | 1,0114 | 0,9992 | **0,1263** | 0,90 | 2,85 |
| Durasi 1.0s | 1,0433 | 1,0043 | **0,3465** | 3,45 | 10,66 |
| AWGN 20 dB | 1,6293 | 1,0266 | **0,1108** | 1,65 | 3,00 |
| AWGN 10 dB | **2,5673** | 1,2998 | **0,2042** | 1,35 | 6,46 |
| Telephone (300–3400 Hz) | 1,6871 | 1,4588 | **0,2445** | 1,80 | 8,71 |
| Kuantisasi 8-bit | 1,1159 | 1,0160 | **0,0650** | 0,90 | 0,90 |

Detail tambahan (Strong Misleading): MFCC AWGN 10 dB **37,24%**, MFCC Telepon **16,52%**, LFCC Telepon **9,91%**.

### E.3 Fusion vs Best Single (RM-4)
Bobot fusion (`C=0,3`, equal-prior, calibration split): **ECAPA +4,1481 | MFCC +0,2372 | LFCC −0,0627 | Intercept +0,1767**.

| Kondisi | ECAPA Cllr | Fusion Cllr | ECAPA Cal.Loss | Fusion Cal.Loss | ECAPA Misl. | Fusion Misl. |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 0,0471 | 0,0772 | 0,0392 | 0,0689 | 0,60% | 0,60% |
| Durasi 2.0s | 0,1263 | 0,1778 | 0,0882 | 0,1316 | 2,85% | 4,65% |
| Durasi 1.0s | 0,3465 | 0,4050 | 0,2417 | 0,2946 | 10,66% | 13,51% |
| AWGN 20 dB | 0,1108 | 0,2659 | 0,0838 | 0,2171 | 3,00% | 8,26% |
| **AWGN 10 dB** | **0,2042** | **0,6193** | **0,1627** | **0,5217** | **6,46%** | **18,47%** |
| Telephone | 0,2445 | 0,4122 | 0,1801 | 0,3056 | 8,71% | 12,16% |
| Kuantisasi 8-bit | 0,0650 | 0,1163 | 0,0526 | 0,0974 | 0,90% | 2,25% |

### E.4 Speaker-Level Bootstrap CI 95% (1.000 iterasi, 12 penutur, seed 2026)
| Sistem / Kondisi | EER (%) | 95% CI EER | Cllr | 95% CI Cllr | minCllr |
|---|---:|:---:|---:|:---:|---:|
| Clean MFCC | 42,94 | [34,45; 49,73] | 0,9653 | [0,9183; 1,0065] | 0,8993 |
| Clean LFCC | 48,50 | [42,26; 53,40] | 0,9884 | [0,9546; 1,0135] | 0,9510 |
| Clean ECAPA | 0,30 | [0,00; 1,71] | 0,0471 | [0,0250; 0,0848] | 0,0079 |
| Clean Fusion | 0,60 | [0,00; 1,89] | 0,0772 | [0,0519; 0,1191] | 0,0083 |
| ECAPA Durasi 1 s | 3,45 | [0,66; 6,08] | 0,3465 | [0,2178; 0,5269] | 0,1047 |
| ECAPA AWGN 10 dB | 1,35 | [0,00; 3,34] | 0,2042 | [0,1282; 0,3071] | 0,0415 |
| Fusion AWGN 10 dB | 3,15 | [0,91; 6,44] | 0,6193 | [0,4739; 0,7911] | 0,0976 |

### E.5 Contoh Output Demo Live (`verify_voice.py`, p230)
- **Clean Hp (p230 vs p230):** MFCC logLR +0,3196 | LFCC +0,1876 | **ECAPA +1,4880 (LR 4,43, bukti sedang)** | Fusion +1,1558.
- **Telephone:** MFCC −2,7065 | LFCC −2,3455 | ECAPA −1,4903 | Fusion −2,0128.
- **AWGN 10 dB:** MFCC −5,8075 | LFCC −2,2956 | ECAPA −0,2751 | Fusion −2,5957.

---

# BAGIAN F — KESIMPULAN, BATASAN, SARAN

**Kesimpulan:**
1. **RM-1:** Frozen ECAPA-TDNN paling diskriminatif (EER 0,30%).
2. **RM-2:** ECAPA juga menghasilkan kualitas LR terbaik (Cllr 0,0471).
3. **RM-3:** ECAPA paling tahan di seluruh mismatch; terberat durasi 1s, teringan 8-bit; MFCC/LFCC tidak informatif (Cllr ≥ 1,0).
4. **RM-4:** Calibrated fusion statis gagal mengungguli ECAPA & rentan overconfidence (AWGN 10 dB).
5. Bootstrap CI 95% mengonfirmasi konsistensi pada 12 penutur validation.

**Batasan:** 48 penutur VCTK (studio, Inggris, gangguan sintetis); kuantisasi 8-bit PCM saja (bukan MP3/Opus); belum ada Tippett plot; bootstrap belum paired-difference.

**Saran:** korpus lintas bahasa/perangkat nyata; quality-aware fusion / kalibrasi adaptif kondisi; Tippett plot & paired bootstrap.

---

# BAGIAN G — BAHAN BELAJAR (KONSEP INTI & ALASAN)

### G.1 Konsep Kunci
| Konsep | Penjelasan Sederhana |
|---|---|
| **FVC & LR** | Mengukur kekuatan bukti dua rekaman: Hp (orang sama) vs Hd (orang berbeda). logLR > 0 → Hp; < 0 → Hd. |
| **Speaker-disjoint** | Satu penutur hanya di satu partisi → validation tidak pernah dilihat saat training (bebas data leakage). |
| **MFCC (123-d)** | 30 MFCC + 30 Delta (25 ms/10 ms, skala Mel) → mean & std pooling (120) + centroid, rolloff, flatness (3). |
| **LFCC (123-d)** | Sama, tetapi 60 filterbank **linear** (20–8000 Hz) dibangun manual → resolusi frekuensi tinggi terjaga. |
| **Frozen ECAPA-TDNN (192-d)** | Model pretrained VoxCeleb (SpeechBrain), tidak dilatih ulang, embedding dinormalisasi L2. |
| **Cosine similarity** | Skor kemiripan arah dua vektor [−1, +1]; dipakai seragam untuk 3 sistem (tanpa centroid, tanpa standardisasi). |
| **Kalibrasi** | Logistic Regression (C=1,0, equal-prior) mengubah skor → logLR; dilatih hanya di calibration split. |
| **EER** | Titik FAR = FRR; mengukur diskriminasi. |
| **Cllr / minCllr** | Cllr = kualitas LR (0 sempurna; ≥1,0 tidak informatif); minCllr = Cllr jika kalibrasi optimal (PAV). |
| **Calibration Loss** | Cllr − minCllr → ukuran miscalibration/overconfidence. |
| **Misleading Rate** | % trial dengan bukti mendukung hipotesis salah. |
| **Bootstrap speaker-level** | Resampling 12 penutur (1.000×) karena trial dari penutur sama saling bergantung. |

### G.2 Alasan Hasil (Penjelasan "Kenapa")
- **Kenapa MFCC/LFCC lemah?** Pooling mean/std menghilangkan pola temporal penutur; histogram Hp & Hd bertumpuk.
- **Kenapa ECAPA paling terganggu di 1 detik?** Embedding butuh konteks bicara cukup panjang; 1 detik mengurangi informasi identitas.
- **Kenapa MFCC hancur di AWGN 10 dB?** Derau putih merusak seluruh spektrum → vektor bergeser jauh dari distribusi clean → kalibrator clean salah dan sangat yakin.
- **Kenapa fusion lebih buruk?** Bobot fusion dilatih di kondisi clean; saat MFCC/LFCC rusak, skor mereka menarik logLR gabungan ke arah salah → Cal.Loss naik (0,5217).

### G.3 Latihan Tanya-Jawab Penguji
1. **Apakah sistem memvonis bersalah?** Tidak; hanya menghasilkan kekuatan bukti logLR.
2. **Kenapa validation tidak dipakai melatih kalibrator?** Menghindari data leakage; menjaga evaluasi tidak bias.
3. **Kenapa tidak fine-tune ECAPA di VCTK?** Menguji generalisasi pretrained secara off-the-shelf; hanya 48 penutur → rawan overfitting; adil dengan MFCC/LFCC tanpa training.
4. **Kenapa cosine seragam untuk 3 sistem?** Perbandingan adil; menghindari perbedaan metode scoring sebagai variabel pengganggu.
5. **Kenapa `Codec_8bit` di CSV tapi disebut quantization degradation?** Nama kondisi lama di kode; implementasi aktual = kuantisasi amplitudo 8-bit PCM (256 level), bukan MP3/Opus.
6. **Kenapa bootstrap level penutur?** 666 trial berasal dari 12 penutur yang sama (tidak independen).
7. **Kenapa fusion gagal?** Lihat G.2; saran: quality-aware fusion / kalibrasi adaptif.
8. **Apa arti Cllr ≥ 1,0?** Tidak lebih informatif dari sistem tanpa informasi (LR = 1).
9. **Apa keterbatasan utama?** 48 penutur studio berbahasa Inggris, gangguan sintetis, bukan rekaman forensik nyata.
10. **Jika durasi 1s dijadikan fokus perbaikan?** Gunakan kalibrasi per-durasi atau model embedding dengan agregasi temporal lebih robust.

### G.4 Perintah Demo
```powershell
python verify_voice.py                                   # Clean Hp (p230 vs p230)
python verify_voice.py --test data/raw/vctk/wav48_silence_trimmed/p251/p251_001_mic1.flac   # Hd
python verify_voice.py --mismatch telephone              # mismatch telepon
python verify_voice.py --mismatch noise_10db             # AWGN 10 dB
```
