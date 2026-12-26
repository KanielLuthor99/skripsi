# Materi Belajar Lengkap Seminar Hasil (Semhas) — FVC

Ini adalah **satu-satunya file belajar** yang perlu kamu pakai untuk persiapan Semhas (file panduan/prompt lama sudah dihapus agar tidak membingungkan). Semua isi di sini sudah disesuaikan 100% dengan kode aktual, laporan revisi terbaru, dan hasil eksperimen **VCTK Corpus v0.92**.

---

## 1. Inti Skripsi dalam 1 Menit (Wajib Hafal)

- **Judul Inti:** Membandingkan 3 cara merepresentasikan suara pada *Forensic Voice Comparison* (FVC): **MFCC**, **LFCC**, dan ***frozen* ECAPA-TDNN** dalam kerangka ***Calibrated Likelihood Ratio*** (LR).
- **Tugas Sistem:** Mengukur **seberapa kuat bukti** dua rekaman suara (uji $Q$ vs referensi $K$) berasal dari **orang yang sama ($H_p$)** dibanding **orang yang berbeda ($H_d$)**. Sistem **tidak** memvonis bersalah/tidak, melainkan menghasilkan **`logLR`** (`> 0` dukung $H_p$, `< 0` dukung $H_d$).
- **Kesimpulan Utama:**
  1. **RM-1 (Clean):** *Frozen* ECAPA-TDNN paling unggul (**EER 0,30%**) dibanding MFCC (**42,94%**) dan LFCC (**48,50%**).
  2. **RM-2 (Kalibrasi):** ECAPA-TDNN menghasilkan kualitas bukti LR terbaik (**$C_{llr}$ = 0,0471**; *Calibration Loss* **0,0392**).
  3. **RM-3 (Mismatch):** ECAPA-TDNN paling tahan di semua 6 kondisi gangguan; paling berat pada **durasi 1 detik** ($C_{llr}$ **0,3465**) dan paling ringan pada **kuantisasi 8-bit PCM** (**0,0650**). MFCC hancur di **AWGN 10 dB** (**2,5673**) dan **telepon** (**1,6871**).
  4. **RM-4 (Fusion):** *Calibrated score-level fusion* **gagal** mengungguli ECAPA tunggal dan memicu *overconfidence* saat *mismatch* (di AWGN 10 dB, $C_{llr}$ naik ke **0,6193** dan *Misleading Rate* melonjak dari **6,46%** ke **18,47%**).
  5. **Bootstrap CI 95%:** Mengonfirmasi keunggulan Clean ECAPA `[0,0250; 0,0848]` tidak tumpang tindih dengan MFCC/LFCC, dan degradasi Fusion di AWGN 10 dB `[0,4739; 0,7911]` berada sepenuhnya di atas ECAPA `[0,1282; 0,3071]`.

---

## 2. Alur Kerja Program & Peta File

```text
Audio VCTK (.flac 48 kHz) ─▶ Resample 16 kHz mono (librosa.load)
  │
  ├─▶ [Clean atau Mismatch pada audio Q: 1s/2s, AWGN 20/10dB, Telepon, 8-bit]
  │
  ├─▶ Ekstraksi 3 Representasi Paralel:
  │     ├── MFCC  (123-d) -> src/spectral_features.py
  │     ├── LFCC  (123-d) -> src/lfcc_features.py
  │     └── ECAPA (192-d) -> src/ecapa_features.py
  │
  ├─▶ Scoring Seragam: Cosine Similarity langsung (Q vs K)
  │
  ├─▶ Kalibrasi & Fusion (dilatih HANYA di Calibration Split, dibekukan):
  │     ├── LogLRCalibrator (C=1.0, equal-prior) -> src/calibration.py
  │     └── LogisticRegressionFusion (C=0.3)     -> src/fusion.py
  │
  └─▶ Evaluasi Akhir di Validation Split (666 trials) -> src/lr_metrics.py
        └── Hasil CSV & Grafik PNG -> results/real_experiment_v2/
```

### Peta Lokasi File Penting
- **Pembuat split data bebas bocor:** `scripts/build_vctk_manifest_v2.py` → menghasilkan `manifests/v2/`
- **Pipeline utama eksperimen:** `scripts/run_fvc_full_pipeline.py`
- **Demo 1-on-1 terminal:** `verify_voice.py`
- **Notebook demo visual:** `notebooks/demo_sistem_fvc_sidang.ipynb`
- **Notebook eksplorasi data:** `notebooks/eksplorasi_hasil_vctk_v2.ipynb`
- **Cache fitur & raw score CSV:** `features/v2/clean_features.npz`, `scores/raw_scores_embedding_ecapa.csv`, `scores/raw_scores_all_systems_clean.csv`
- **Model kalibrator & fusion terlatih:** `models/v2/*.joblib`
- **Perangkat eksperimen aktual:** Laptop Windows 11, AMD Ryzen 3 3250U (4 *logical cores*), RAM 13,88 GB *usable*, CPU-*only* (`torch 2.9.1+cpu`).

---

## 3. Konsep Penting yang Wajib Dipahami

### A. Protokol *Speaker-Disjoint* (Bebas *Data Leakage*)
- **Total data:** **48 penutur** VCTK v0.92 (24 laki-laki, 24 perempuan), 8 ujaran/penutur = **384 rekaman**.
- **Pembagian (`RANDOM_SEED = 2026`, 0 overlap penutur):**
  - **Development (24 penutur | 1.224 *trials*):** pengembangan awal.
  - **Calibration (12 penutur | 666 *trials*):** **khusus** melatih kalibrator & model fusion.
  - **Validation (12 penutur | 666 *trials*):** **khusus** evaluasi akhir (tidak pernah dilihat saat *training*).

### B. Perbedaan 3 Representasi Suara
1. **MFCC (123 dimensi):** Pakai skala **Mel** (rapat di frekuensi rendah, mirip pendengaran manusia). Diambil 30 MFCC + 30 Delta → *mean & std pooling* (120) + 3 statistik spektral (*centroid, rolloff, flatness*) = **123-d**.
2. **LFCC (123 dimensi):** Pakai **60 filterbank linear** (20–8000 Hz) yang dibangun manual di kode agar resolusi frekuensi tinggi tetap rapat. Sama-sama diringkas menjadi **123-d**.
3. ***Frozen* ECAPA-TDNN (192 dimensi):** Model *deep learning* *pretrained* (`spkrec-ecapa-voxceleb`) dalam mode **frozen** (tidak dilatih ulang di VCTK), menghasilkan vektor embedding 192-d ternormalisasi $L_2$.

### C. Arti Metrik Forensik
- **EER (%):** Titik saat salah terima (*FAR*) = salah tolak (*FRR*). Makin kecil makin baik (mengukur **diskriminasi**).
- **$\min C_{llr}$:** Batas terbaik $C_{llr}$ yang mungkin dicapai jika kalibrasinya sempurna (mengukur **potensi diskriminasi**).
- **$C_{llr}$:** Metrik utama kualitas LR forensik. `0` = sempurna; `< 1,0` = informatif; `>= 1,0` = tidak informatif.
- **Calibration Loss ($C_{llr} - \min C_{llr}$):** Mengukur seberapa meleset/terlalu yakin (*overconfident*) kalibrasi sistem.
- **Misleading Rate (%):** Persentase *trial* yang salah arah ($H_p$ diberi $\text{logLR} < 0$, atau $H_d$ diberi $\text{logLR} > 0$).

---

## 4. Poin PPT (12 Slide = 15 Menit) + Penjelasan Singkatnya

| Slide | Poin Utama di Slide | Penjelasan Singkat untuk Kamu Ucapkan |
|---:|---|---|
| **1** | Judul, Dataset VCTK v0.92, Nama & NIM | Perkenalan singkat dan tujuan umum penelitian. |
| **2** | Latar Belakang: LR vs Vonis Biner; Diskriminasi vs Kalibrasi; Tantangan Mismatch | Jelaskan bahwa sistem EER rendah belum tentu memberi LR jujur saat kondisi audio terganggu. |
| **3** | 4 Rumusan Masalah (RM-1 s.d. RM-4) | Ceritakan alur 4 pertanyaan: Clean → Kalibrasi → Mismatch → Fusion. |
| **4** | Dataset & Split *Speaker-Disjoint* (24/12/12, `seed=2026`, 0 overlap) + Spek CPU | Tekankan bahwa 12 penutur *validation* tidak pernah disentuh saat melatih kalibrator/fusion (*no data leakage*). |
| **5** | Diagram Pipeline (`gambar_5_1`) + 3 Representasi + *Cosine Similarity* Seragam | Jelaskan bahwa ketiga sistem pakai *cosine similarity* langsung (Q vs K) tanpa *centroid* agar perbandingannya adil. |
| **6** | Hasil RM-1 & RM-2 (*Clean*): Tabel + `fig1` + `fig3` (Histogram) | Tunjukkan ECAPA unggul mutlak (EER 0,30%, $C_{llr}$ 0,0471), sedangkan histogram MFCC/LFCC bertumpuk. |
| **7** | 6 Skenario *Mismatch* Aktual (Durasi 1s/2s, AWGN 20/10dB, Telepon, 8-bit PCM) | Tegaskan gangguan diterapkan **langsung ke sinyal suara uji**, kalibrator tetap dibekukan. |
| **8** | Hasil RM-3 (*Mismatch*): `fig2` + `fig4` (Heatmap $C_{llr}$) | Soroti ECAPA tetap $\leq 0,35$ (terberat di 1s = `0,3465`), sedangkan MFCC hancur di AWGN 10 dB (`2,5673`). |
| **9** | Hasil RM-4 (*Fusion* vs *Best Single*): Tabel Fusion + Bobot (`ECAPA +4,1481`) | Jelaskan hasil negatif: saat MFCC/LFCC rusak karena *noise*, mereka menarik Fusion jadi *overconfident* (AWGN 10 dB Misleading `18,47%`). |
| **10** | *Speaker-Level Bootstrap CI 95%* (`1.000` iterasi, Tabel 6.8) | Jelaskan interval Clean ECAPA `[0,0250; 0,0848]` tidak tumpang tindih dengan MFCC/LFCC, begitu pula Fusion vs ECAPA di AWGN 10 dB. |
| **11** | Demo Live (`verify_voice.py` & `demo_sistem_fvc_sidang.ipynb`) | Tunjukkan contoh nyata `p230` (*clean* vs *telephone* / AWGN 10 dB) dan kesiapan demo di sesi tanya jawab. |
| **12** | Kesimpulan, Batasan, & Saran | Rangkum jawaban RM-1 s.d. RM-4 dan akui batasan (48 penutur studio, gangguan sintetis, bukan MP3/Opus). |

---

## 5. Panduan Demo Live Saat Semhas

Buka terminal PowerShell di `C:\Users\IDHAM\Downloads\skripsi`, lalu jalankan:
```powershell
# 1. Penutur Sama Clean (Hp: p230 vs p230) -> ECAPA logLR = +1.4880 (LR = 4.43)
python verify_voice.py

# 2. Penutur Berbeda Clean (Hd: p230 vs p251) -> ECAPA logLR negatif
python verify_voice.py --test data/raw/vctk/wav48_silence_trimmed/p251/p251_001_mic1.flac

# 3. Simulasi Mismatch Telepon pada p230 -> bukti nyata RM-3 & RM-4
python verify_voice.py --mismatch telephone
```
Atau buka [`notebooks/demo_sistem_fvc_sidang.ipynb`](file:///c:/Users/IDHAM/Downloads/skripsi/notebooks/demo_sistem_fvc_sidang.ipynb) dan jalankan sel 1–6 untuk demo visual (waveform gangguan + tabel hasil + grafik batang `logLR`).

---

## 6. Tanya-Jawab Penguji yang Paling Sering Muncul

1. **Kenapa MFCC & LFCC hasilnya hampir seperti tebak acak (EER > 42%)?**
   → Karena keduanya hanya diringkas memakai *mean & std pooling* di seluruh durasi rekaman tanpa pemodelan *deep embedding* atau *i-vector/x-vector*, sehingga variasi kata/fonem masih mendominasi dibanding identitas penutur.
2. **Kenapa ECAPA-TDNN tidak dilatih ulang (*fine-tune*) di VCTK?**
   → Untuk menguji generalisasi model *pretrained* secara *off-the-shelf* (*frozen*), menjaga perbandingan yang adil dengan MFCC/LFCC tanpa *training* ulang, serta menghindari *overfitting* pada dataset VCTK yang hanya 48 penutur.
3. **Kenapa Fusion malah memperburuk hasil dibanding ECAPA tunggal?**
   → Karena bobot regresi logistik fusi (`ECAPA +4,1481`, `MFCC +0,2372`, `LFCC -0,0627`) dipelajari pada kondisi *clean*. Saat terjadi *mismatch* berat, skor MFCC/LFCC terdistorsi jauh dari distribusi *clean* dan ikut menarik keluaran gabungan menjadi *overconfident* di arah yang salah.
4. **Kenapa bootstrap dilakukan di level penutur (*speaker-level*), bukan per *trial*?**
   → Karena 666 *trial* di *validation* berasal dari kombinasi 12 penutur yang sama sehingga tidak saling independen. *Speaker-level bootstrap* memperhitungkan korelasi antartrial dari penutur yang sama.
5. **Apa arti `Codec_8bit` di kode jika RM-3 menyebut *quantization degradation*?**
   → Di kode awal nama kondisinya adalah `Codec_8bit`, tetapi implementasi aktualnya melakukan kuantisasi amplitudo 8-bit PCM (256 level diskret), bukan kompresi MP3 atau Opus.
6. **Kenapa file MFCC dinamai `spectral_features.py`?**
   → Karena modul tersebut menggabungkan 30 MFCC + 30 Delta dengan 3 fitur statistik spektral (*centroid, rolloff, flatness*) menjadi vektor 123 dimensi.
