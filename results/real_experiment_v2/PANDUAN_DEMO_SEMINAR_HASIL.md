# Panduan Demo Live & Penjelasan Kode — Ujian Seminar Hasil (FVC VCTK v0.92)

Dokumen ini merupakan panduan praktis untuk mendemokan sistem **Forensic Voice Comparison (FVC)** di depan penguji saat ujian seminar hasil.

---

## 1. Struktur Source Code Aktif (Sudah Dibersihkan)

Seluruh file duplikat, skrip eksperimen sementara, dan kode simulasi/mock telah dihapus. Berikut daftar file inti yang aktif:

- **Demo Live (Root):**
  - `verify_voice.py` — Skrip demo verifikasi 1-on-1 untuk seminar hasil (mendukung *live mismatch filtering*).
  - `check_environment.py` — Pengecekan versi library & environment.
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
   - **MFCC & LFCC (123 dimensi):** 20 koefisien statis + 20 delta + 20 delta-delta (= 60 koefisien per *frame*), diringkas sepanjang waktu (*temporal pooling*) dengan **mean dan standar deviasi** ($60 \times 2 = 120$) ditambah 3 fitur spektral (*centroid, bandwidth, rolloff*) = **123 dimensi**.
   - **ECAPA-TDNN (192 dimensi):** Model *pretrained* SpeechBrain (`models/spkrec-ecapa-voxceleb`) dalam mode *frozen* (`use_mock=False`) menghasilkan vektor *embedding* 192-dimensi ternormalisasi $L_2$.
4. **Scoring, Kalibrasi, dan Fusi:**
   - **Raw Score:** Menggunakan **Cosine Similarity** antara vektor audio referensi dan audio uji.
   - **Score-to-LR Calibration:** Menggunakan **Regresi Logistik** (`LogLRCalibrator` pada `calibration split`) dengan `class_weight="balanced"` (*equal prior*).
   - **Calibrated Score-Level Fusion:** Menggabungkan 3 skor mentah `[MFCC, LFCC, ECAPA]` ke dalam satu `LogisticRegressionFusion` untuk menghasilkan $\text{logLR}$ gabungan dan diterjemahkan ke skala verbal ENFSI.
