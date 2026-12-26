# Panduan Belajar Kodingan Lengkap — Forensic Voice Comparison (FVC)

File ini **khusus membahas *source code***: struktur folder, alur eksekusi program, bedah tiap file penting (fungsi, variabel, potongan kode kunci, library, dan dampak jika diubah), parameter utama, serta tanya-jawab teknis kodingan untuk Semhas.

> *(Untuk mempelajari tabel angka, metrik, grafik, dan interpretasi hasil RM-1 s.d. RM-4, buka file pasangannya: [`BELAJAR_HASIL_DAN_ANGKA_LENGKAP.md`](BELAJAR_HASIL_DAN_ANGKA_LENGKAP.md).)*

---

## 1. Peta Struktur Folder Aktif & Hubungan Antarfile

Seluruh proyek sudah dibersihkan. Hanya folder berikut yang aktif digunakan oleh skripsi:

```text
skripsi/
├── configs/default.yaml                # Parameter konfigurasi terpusat
├── data/raw/vctk/wav48_silence_trimmed/# Dataset asli VCTK v0.92 (read-only, .flac 48 kHz)
├── manifests/v2/                       # Pembagian speaker-disjoint & daftar trial pairs
├── features/v2/clean_features.npz      # Cache fitur MFCC/LFCC/ECAPA (384 audio clean)
├── scores/                             # Raw score CSV clean & logLR bootstrap (.npz)
├── models/
│   ├── spkrec-ecapa-voxceleb/          # Bobot pretrained SpeechBrain ECAPA-TDNN (frozen)
│   └── v2/                             # Kalibrator & model fusion terlatih (.joblib)
├── results/real_experiment_v2/         # Tabel CSV, grafik PNG, & laporan pengujian
├── scripts/                            # Entry point persiapan data & eksperimen penuh
├── src/                                # Modul inti algoritma (dipanggil oleh scripts/ & demo)
├── notebooks/                          # Notebook eksplorasi hasil & demo visual sidang
├── software/                           # Catatan versi library Python
├── study/                              # Naskah Word/PDF, PPT, & panduan belajar Semhas
├── verify_voice.py                     # Entry point demo live 1-on-1 (terminal)
└── check_environment.py                # Pengecekan versi library
```

### Peta Siapa Memanggil Siapa

```text
[1] Persiapan Data (dijalankan sekali di awal)
    scripts/acquire_and_analyze_vctk.py ──▶ unduh & audit dataset VCTK
    scripts/build_vctk_manifest_v2.py   ──▶ menghasilkan manifests/v2/*.csv (24/12/12, seed=2026)

[2] Entry Point Eksperimen Utama: scripts/run_fvc_full_pipeline.py
    ├── Membaca: manifests/v2/*.csv & data/raw/vctk/wav48_silence_trimmed/
    ├── Mismatch DSP (langsung di file ini):
    │     slice_audio(), add_awgn_noise(), apply_telephone_bandpass(), apply_codec_quantization()
    ├── Ekstraksi Fitur (memanggil src/):
    │     ├── src/spectral_features.py ──▶ extract_spectral()   [MFCC 123-d]
    │     ├── src/lfcc_features.py     ──▶ extract_lfcc()       [LFCC 123-d]
    │     └── src/ecapa_features.py    ──▶ ECAPAExtractor       [ECAPA-TDNN 192-d]
    ├── Scoring (dipakai seragam oleh ketiga sistem):
    │     └── src/ecapa_features.py    ──▶ compute_cosine_similarity()
    ├── Kalibrasi & Fusion (dilatih HANYA di calibration split):
    │     ├── src/calibration.py       ──▶ LogLRCalibrator
    │     └── src/fusion.py            ──▶ LogisticRegressionFusion
    ├── Evaluasi Metrik Forensik:
    │     └── src/lr_metrics.py        ──▶ eer(), empirical_min_cllr(), cllr(), misleading_rates()
    └── Menyimpan hasil CSV & PNG ke results/real_experiment_v2/

[3] Entry Point Demo Sidang: verify_voice.py (dan notebooks/demo_sistem_fvc_sidang.ipynb)
    └── Memanggil extract_spectral(), extract_lfcc(), ECAPAExtractor,
        compute_cosine_similarity(), serta memuat models/v2/*.joblib
        untuk menguji 2 audio & menerjemahkan logLR ke Skala Verbal ENFSI.
```

---

## 2. Alur Eksekusi Program (*End-to-End*)

1. **Baca Manifest & Audio:** Program membaca daftar 384 file audio (`utterances_v2.csv`) dan pasangan uji (`trial_pairs_*.csv`), lalu memuat setiap file `.flac` 48 kHz dan menyeragamkannya ke **16 kHz mono** dengan `librosa.load(path, sr=16000, mono=True)`.
2. **Ekstraksi Fitur *Clean*:** Untuk 384 rekaman bersih, diekstrak vektor **MFCC (123-d)**, **LFCC (123-d)**, dan **ECAPA-TDNN (192-d, $L_2$-norm)**, lalu di-*cache* ke `features/v2/clean_features.npz`.
3. ***Scoring* Kondisi *Clean*:** Setiap pasangan `(enroll_utt, test_utt)` di *calibration* (666) dan *validation* (666) dihitung kemiripannya menggunakan `compute_cosine_similarity()`.
4. **Kalibrasi *Score-to-LR* (RM-2):** Tiga objek `LogLRCalibrator(C=1.0)` dilatih **hanya pada *calibration split***, lalu dibekukan dan diterapkan ke *validation split*.
5. **Pengujian *Mismatch* (RM-3):** Hanya audio uji (`test_utt`) pada *validation split* yang dimodifikasi oleh 6 skenario DSP (`slice_audio`, `add_awgn_noise`, `apply_telephone_bandpass`, `apply_codec_quantization`), lalu diekstrak ulang, diskor terhadap `clean_mfcc`/`clean_lfcc`/`clean_ecapa` *enrollment*, dan ditransformasi oleh **kalibrator *clean* yang sama** (tidak dilatih ulang).
6. ***Calibrated Fusion* (RM-4):** `LogisticRegressionFusion(c_param=0.3)` dilatih pada matriks skor `[MFCC, LFCC, ECAPA]` di *calibration split* (clean), lalu diuji di *clean* dan seluruh 6 kondisi *mismatch*.
7. **Evaluasi & Output:** `src/lr_metrics.py` menghitung `EER`, `minCllr`, `Cllr`, `calibration_loss`, `misleading_rate`, dan `strong_misleading_rate`, lalu menyimpan tabel CSV dan grafik PNG ke `results/real_experiment_v2/`.

---

## 3. Bedah Setiap File Penting

### File 1 — `scripts/build_vctk_manifest_v2.py`
- **Fungsi utama:** Membagi 48 penutur VCTK (24L/24P) menjadi 3 *split* tanpa tumpang tindih dan membuat daftar pasangan *trial*.
- **Library:** `pandas`, `random`, `pathlib`.
- **Potongan kode kunci (baris 94–162):**
```python
available_files = sorted(list(spk_dir.glob("*_mic1.flac")))[:8]

# Genuine / target (label=1): C(8,2) = 28 pasang per penutur
for i in range(len(u_list)):
    for j in range(i + 1, len(u_list)):
        genuine_trials.append({'enroll_utt': u_list[i], 'test_utt': u_list[j], 'label': 1, ...})

# Impostor / non-target (label=0): k=5 untuk 12 speaker (66*5=330), k=2 untuk 24 speaker (276*2=552)
k_pairs = 5 if len(spk_list) == 12 else 2
```
- **Catatan penting:**
  - `RANDOM_SEED = 2026` dipakai saat pengacakan sehingga urutan split & pemilihan impostor deterministik.
  - Penutur berbeda dipasangkan dalam split yang sama **tanpa filter sesama gender**.
  - Sistem menggunakan skema *pairwise utterance-to-utterance* (tidak membentuk *reference model/centroid*).
- **Dampak jika diubah:** Jika `[:8]` diubah atau `RANDOM_SEED` diganti, seluruh jumlah/komposisi *trial* dan semua angka evaluasi akan berubah.

---

### File 2 — `src/spectral_features.py` (Ekstraksi MFCC)
- **Fungsi utama:** Mengekstrak **123 fitur** berbasis MFCC + statistik spektral dari satu audio.
- **Library:** `librosa`, `numpy`, `yaml`.
- **Kenapa bernama `spectral_features.py` bukan `mfcc_features.py`?** Karena selain menghitung MFCC dan Delta MFCC, file ini juga menggabungkan 3 statistik spektral (`spectral_centroid`, `spectral_rolloff`, `spectral_flatness`).
- **Potongan kode kunci (`extract_spectral()`, baris 137–158):**
```python
mfcc = librosa.feature.mfcc(
    y=y, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, win_length=win_length, hop_length=hop_length
)
delta = librosa.feature.delta(mfcc)
out = pool(mfcc, "mfcc_")
out.update(pool(delta, "dmfcc_"))

S = np.abs(librosa.stft(y, n_fft=n_fft, win_length=win_length, hop_length=hop_length))
out["spectral_centroid"] = float(np.mean(librosa.feature.spectral_centroid(S=S, sr=sr)))
out["spectral_rolloff"] = float(np.mean(librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=roll_percent)))
out["spectral_flatness"] = float(np.mean(librosa.feature.spectral_flatness(S=S)))
```
- **Parameter bawaan:** `sr=16000`, `n_mfcc=30`, `n_fft=512`, `win_length=400` (25 ms), `hop_length=160` (10 ms), `roll_percent=0.95`.
- **Rincian dimensi:** `(30 MFCC + 30 Delta) × 2 (mean, std) = 120` + `3 spektral` = **123 dimensi**.
- **Catatan kode penting:** `mfcc_0` (`C0`) merepresentasikan energi keseluruhan, sedangkan `spectral_centroid` (`~1.292 Hz`) dan `spectral_rolloff` (`~3.954 Hz`) bersatuan Hz — jauh lebih besar dari koefisien lain.
- **Dampak jika diubah:** Jika `n_mfcc` diubah, dimensi berubah dan semua fitur yang di-*cache* serta model `joblib` harus dibuat ulang.

---

### File 3 — `src/lfcc_features.py` (Ekstraksi LFCC)
- **Fungsi utama:** Mengekstrak **123 fitur** berbasis *Linear-Frequency Cepstral Coefficients* (resolusi frekuensi tinggi tetap rapat karena memakai filterbank linear, bukan Mel).
- **Library:** `librosa`, `scipy.fftpack.dct`, `numpy`, `matplotlib`, `yaml`.
- **Kenapa panjang (732 baris)?** Logika inti LFCC hanya ~220 baris (`build_linear_filterbank` + `extract_lfcc`). Sisanya berisi fungsi pendukung dalam 1 file: `load_lfcc_config`, `validate_lfcc_dataframe`, `extract_lfcc_dataset`, `plot_diagnostic_lfcc`, dan `main` (`argparse`).
- **Potongan kode kunci (`extract_lfcc()`, baris 274–309):**
```python
S = np.abs(librosa.stft(y, n_fft=n_fft, win_length=win_length, hop_length=hop_length))
power_spectrum = S ** 2
fb = build_linear_filterbank(n_filter=n_filter, n_fft=n_fft, sr=sr, f_min=f_min, f_max=f_max)
filter_energies = fb @ power_spectrum
log_filter_energies = np.log(np.maximum(filter_energies, 1e-10))
lfcc = dct(log_filter_energies, type=2, axis=0, norm="ortho")[:n_lfcc, :]
delta = librosa.feature.delta(lfcc)
out = pool(lfcc, "lfcc_")
out.update(pool(delta, "dlfcc_"))
# + spectral_centroid, spectral_rolloff, spectral_flatness (sama seperti MFCC)
```
- **Parameter bawaan:** `n_filter=60`, `f_min=20.0`, `f_max=8000.0`, `n_lfcc=30`, `n_fft=512`, `win_length=400`, `hop_length=160`.
- **Dampak jika dihapus/diubah:** `librosa` tidak punya LFCC bawaan; menghapus `build_linear_filterbank()` membuat ekstraksi LFCC gagal total. Mengubah `n_filter` memengaruhi lebar pita tiap filter linear.

---

### File 4 — `src/ecapa_features.py` (Embedding ECAPA-TDNN & *Cosine Scoring*)
- **Fungsi utama:** Memuat model *pretrained* SpeechBrain `spkrec-ecapa-voxceleb` dalam mode *frozen*, mengekstrak embedding 192-d ternormalisasi $L_2$, dan menyediakan fungsi *cosine similarity* untuk seluruh sistem.
- **Library:** `torch`, `speechbrain.inference.speaker.EncoderClassifier`, `numpy`, `pandas`.
- **Potongan kode kunci (`extract_embedding_from_array()`, baris 107–116 & `compute_cosine_similarity()`):**
```python
wav_tensor = torch.from_numpy(audio_signal).unsqueeze(0).to(self.device)
with torch.no_grad():  # mode frozen: gradien tidak dihitung / tidak ada training ulang
    embeddings = self.classifier.encode_batch(wav_tensor)
    emb = embeddings.squeeze().cpu().numpy().astype(np.float32)

norm = np.linalg.norm(emb)
if norm > 1e-12:
    emb = emb / norm  # L2-normalization
```
- **Kenapa `use_mock=False` di pipeline & demo?** Agar memastikan program memakai model SpeechBrain asli (`models/spkrec-ecapa-voxceleb/`), bukan *fallback* pseudo-embedding acak.
- **Dampak jika diubah:** Menghapus `L2-normalization` mengubah panjang vektor (walau *cosine similarity* tetap membagi dengan norma masing-masing). Menghapus `torch.no_grad()` membuat inferensi jauh lebih lambat dan memakan RAM lebih besar.

---

### File 5 — `src/calibration.py` (`LogLRCalibrator`)
- **Fungsi utama:** Mengubah *raw cosine score* 1D menjadi *natural log-likelihood ratio* ($\ln \text{LR}$).
- **Library:** `sklearn.preprocessing.StandardScaler`, `sklearn.linear_model.LogisticRegression`, `joblib`, `numpy`.
- **Potongan kode kunci (baris 10–52):**
```python
self.scaler = StandardScaler()
self.model = LogisticRegression(C=self.C, solver="lbfgs", max_iter=2000, random_state=2026)

# fit(scores, y): hanya pada calibration split
X_scaled = self.scaler.fit_transform(X)
sample_weights = np.where(y == 1, len(y) / (2.0 * nt), len(y) / (2.0 * nn))  # equal-prior 50:50
self.model.fit(X_scaled, y, sample_weight=sample_weights)

# transform(scores):
X_scaled = self.scaler.transform(X)
return self.model.decision_function(X_scaled)  # log-odds = ln(LR) di bawah equal-prior
```
- **Kenapa `decision_function()`, bukan `predict()`?** Karena forensik tidak butuh label biner `0/1`, melainkan nilai kontinu kekuatan bukti (`logLR`).
- **Dampak jika `fit()` dijalankan di *validation split*:** Akan menyebabkan ***data leakage*** dan membuat `Cllr` terlihat lebih bagus secara tidak jujur.

---

### File 6 — `src/fusion.py` (`LogisticRegressionFusion`)
- **Fungsi utama:** Menggabungkan 3 skor mentah `[MFCC, LFCC, ECAPA]` menjadi satu `logLR` terfusi.
- **Library:** `sklearn.preprocessing.StandardScaler`, `sklearn.linear_model.LogisticRegression`, `numpy`, `yaml`.
- **Potongan kode kunci (baris 43–82):**
```python
self.scaler = StandardScaler()
self.model = LogisticRegression(C=0.3, solver="lbfgs", max_iter=2000, random_state=2026)
# fit(): equal-prior sample_weights pada X_cal berukuran (666, 3)
# transform(): self.model.decision_function(self.scaler.transform(X_scores))
```
- **Bobot aktual hasil pelatihan di `calibration split`:** `ECAPA = +4,1481`, `MFCC = +0,2372`, `LFCC = -0,0627`, `intercept = +0,1767`.
- **Dampak jika `c_param` diubah:** Makin kecil `C`, makin kuat regularisasi $L_2$ (bobot ditekan mendekati 0); makin besar `C`, makin bebas bobot mengikuti data *calibration* (risiko *overfitting* naik).

---

### File 7 — `src/lr_metrics.py` (Metrik Evaluasi Forensik)
- **Fungsi utama:** Menghitung seluruh metrik forensik yang masuk tabel Bab VI.
- **Library:** `numpy`, `sklearn.isotonic.IsotonicRegression`, `sklearn.metrics.roc_curve`.
- **4 fungsi inti:**
  1. `cllr(llr, y)` (baris 15–31): memakai `np.logaddexp(0.0, -tar)` dan `np.logaddexp(0.0, non)` dibagi `np.log(2.0)` agar stabil secara numerik.
  2. `empirical_min_cllr(raw_score, y)` (baris 33–54): memakai `IsotonicRegression(y_min=1e-6, y_max=1-1e-6, increasing=True)` dengan bobot *equal-prior* (`0.5/nt` dan `0.5/nn`), lalu menghitung `cllr()` dari $\ln(p) - \ln(1-p)$.
  3. `eer(raw_score, y)` (baris 56–63): mengambil `fpr, tpr` dari `roc_curve()`, lalu `(fpr[idx] + fnr[idx]) / 2` pada `idx = argmin(|fpr - fnr|)`.
  4. `misleading_rates(llr, y, strong_lr=10.0)` (baris 65–80): `wrong` jika salah tanda terhadap `0`, `strong` jika salah tanda **dan** `|llr| > ln(10)` ($\approx 2,3026$).

---

### File 8 — `scripts/run_fvc_full_pipeline.py` (Orkestrator Utama & DSP *Mismatch*)
- **Fungsi utama:** Menjalankan seluruh eksperimen secara *end-to-end* (clean + 6 mismatch + kalibrasi + fusion + ekspor tabel CSV & grafik PNG).
- **4 fungsi DSP *mismatch* (baris 56–98):**
```python
# 1. slice_audio(): potong tengah (center crop) + wrap padding jika kurang
start_idx = (n_samples - target_samples) // 2
return audio[start_idx : start_idx + target_samples].copy()

# 2. add_awgn_noise(): derau Gaussian sesuai target SNR (dB), seed=2026
noise_power = np.mean(audio ** 2) / (10.0 ** (snr_db / 10.0))
noisy = audio + rng.normal(0.0, np.sqrt(noise_power), size=len(audio))

# 3. apply_telephone_bandpass(): Butterworth IIR orde-6 (300-3400 Hz) via SOS
sos = butter(6, [300.0 / nyquist, 3400.0 / nyquist], btype="bandpass", output="sos")
filtered = sosfilt(sos, audio)

# 4. apply_codec_quantization(): kuantisasi seragam 8-bit PCM (256 level)
quantized = np.round((np.clip(audio, -1.0, 1.0) + 1.0) / 2.0 * 255.0) / 255.0 * 2.0 - 1.0
```
- **Baris kritis yang menyebabkan skor MFCC/LFCC menumpuk di `~0,999` (baris 105–111):**
```python
mfcc_vec = np.array([mfcc_dict[k] for k in sorted(mfcc_dict.keys())], dtype=np.float32)
lfcc_vec = np.array([lfcc_dict[k] for k in sorted(lfcc_dict.keys())], dtype=np.float32)
```
  Tidak ada proses standardisasi (*z-score*) pada `mfcc_vec`/`lfcc_vec` sebelum `compute_cosine_similarity()`, sehingga dimensi berangka besar (`spectral_rolloff`, `spectral_centroid`, dan `C0`) mendominasi hasil *cosine*.
- **Baris kritis pembekuan kalibrator (baris 299–310):** *enrollment* memakai `clean_mfcc`/`clean_lfcc`/`clean_ecapa`, *test* memakai `*_feat_test` hasil degradasi, dan kalibrator tetap `calibrators[sys_name]` (yang dilatih di *clean*).

---

### File 9 — `verify_voice.py` & `notebooks/demo_sistem_fvc_sidang.ipynb` (Demo Live)
- **Fungsi utama:** Membandingkan 2 file audio secara 1-on-1 dengan simulasi *mismatch* langsung dan menerjemahkan `logLR` ke **Skala Verbal Forensik ENFSI** (`get_verbal_scale_interpretation()`).
- **Sifat:** **100% deterministik** (memakai model `models/v2/*.joblib` dan `seed=2026`).
- **Perintah demo terminal:**
```powershell
python verify_voice.py                                                                    # Clean Hp (p230 vs p230)
python verify_voice.py --test data/raw/vctk/wav48_silence_trimmed/p251/p251_001_mic1.flac # Clean Hd (p230 vs p251)
python verify_voice.py --mismatch telephone                                               # Mismatch telepon
python verify_voice.py --mismatch noise_10db                                              # Mismatch AWGN 10 dB
```
- **Disarankan saat sidang:** buka `notebooks/demo_sistem_fvc_sidang.ipynb` dan jalankan Sel 1 (load model ECAPA) sebelum masuk ruangan, sehingga Sel 2–6 berjalan instan (1–2 detik) dan menampilkan grafik waveform + *bar chart* `logLR`.

---

## 4. Ringkasan Parameter Aktif & Dampaknya Jika Diubah

| Parameter | Nilai Aktual | Lokasi | Dampak Jika Diubah |
|---|---|---|---|
| `sample_rate` | `16000 Hz` mono | `run_fvc_full_pipeline.py`, `spectral/lfcc_features.py` | Harus sama dengan input ECAPA pretrained; mengubah `sr` mengubah batas Nyquist (`sr/2`). |
| `n_fft` / `win_length` / `hop_length` | `512` / `400` (25 ms) / `160` (10 ms) | `spectral_features.py`, `lfcc_features.py` | Mengubah trade-off resolusi waktu vs frekuensi pada STFT. |
| `n_mfcc` / `n_lfcc` | `30` (+ `30` delta → `123-d`) | `spectral_features.py`, `lfcc_features.py` | Mengubah jumlah koefisien & dimensi vektor; harus *re-extract* & *re-fit* model. |
| `n_filter` (LFCC) | `60` (`20–8000 Hz`) | `lfcc_features.py` | Mengubah kerapatan pita segitiga linear. |
| Standardisasi MFCC/LFCC | **Tidak aktif** di V2 | `run_fvc_full_pipeline.py` (L107, L111) | Tanpa std, `rolloff`/`centroid`/`C0` mendominasi *cosine*. Jika diaktifkan (*dev stats*), EER MFCC/LFCC turun dari 42–48% → `10,96%`. |
| `ECAPA mode` | *frozen*, `192-d`, $L_2$-norm | `ecapa_features.py` (`use_mock=False`) | Jika di-*fine-tune* di VCTK (48 speaker), rawan *overfitting*. |
| `C` (kalibrator / fusion) | `1.0` / `0.3` | `calibration.py` / `fusion.py` | Mengatur kekuatan regularisasi $L_2$ pada Regresi Logistik. |
| `strong_lr` | `10.0` (`|logLR| > ln(10) ≈ 2,3026`) | `lr_metrics.py` (L65) | Mengubah ambang pelaporan *Strong Misleading Rate*. |
| `RANDOM_SEED` | `2026` | `build_vctk_manifest_v2.py`, `run_fvc_full_pipeline.py`, `calibration.py`, `fusion.py` | Mengubah seed mengacak ulang split, impostor, & derau AWGN. |

*(Catatan: `pre-emphasis` dan jarak Euclidean **tidak aktif / tidak digunakan** pada pipeline final V2.)*

---

## 5. Q&A Khusus Teknis & Kodingan

1. ***"Kenapa nama filenya `spectral_features.py`, bukan `mfcc_features.py`?"***
   → Karena file tersebut menggabungkan ekstraksi 30 MFCC + 30 Delta dengan 3 fitur spektral (`centroid`, `rolloff`, `flatness`) menjadi 123 dimensi.
2. ***"Kenapa file `lfcc_features.py` sampai 732 baris?"***
   → Karena `librosa` tidak punya fungsi LFCC bawaan sehingga *linear filterbank* dibangun manual (`build_linear_filterbank()`), dan satu file juga memuat fungsi validasi batch, plotting diagnostik, serta CLI (`argparse`).
3. ***"Di kode `run_fvc_full_pipeline.py`, kenapa memakai `sosfilt` untuk filter telepon?"***
   → Karena filter IIR Butterworth orde-6 direpresentasikan sebagai *second-order sections* (`output="sos"`) agar stabil secara numerik dibanding bentuk polinomial `(b, a)`.
4. ***"Bagaimana kode memastikan tidak ada data leakage?"***
   → Split dibuat pada level penutur di `build_vctk_manifest_v2.py` (0 overlap), sedangkan `LogLRCalibrator.fit()` dan `LogisticRegressionFusion.fit()` hanya menerima `scores_cal` / `X_cal` dari *calibration split*, lalu hanya memanggil `.transform()` pada *validation split*.
5. ***"Di baris mana bug/keterbatasan yang bikin MFCC & LFCC dapat skor cosine ~0,999?"***
   → Di `run_fvc_full_pipeline.py` baris 107 dan 111: `mfcc_vec` dan `lfcc_vec` langsung dikirim ke `compute_cosine_similarity()` tanpa standardisasi, sehingga `spectral_rolloff` (~3.954 Hz), `spectral_centroid` (~1.292 Hz), dan `C0` mendominasi 120 fitur lainnya.
6. ***"Apakah `verify_voice.py` akan memberi hasil yang berbeda tiap dijalankan?"***
   → Tidak. Karena bobot ECAPA *frozen*, kalibrator/fusi dimuat dari `.joblib`, dan derau AWGN memakai `seed=2026`, hasilnya 100% deterministik.
