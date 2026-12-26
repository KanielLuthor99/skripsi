# Panduan Belajar Teknis RM-1 sampai RM-4 (Kode → Mekanisme → Penyebab Hasil)

Dokumen ini membedah **RM-1 sampai RM-4** dengan menghubungkan langsung **baris kodingan aktual** ke **angka hasil yang keluar di Bab VI**: *perintah apa yang dijalankan, apa yang terjadi pada data/sinyal, dan mengapa hasilnya keluar sebesar itu*.

---

## 0. Persiapan Dataset & Pembentukan *Trial Pairs*

### Perintah Kodingan (`scripts/build_vctk_manifest_v2.py` baris 90–162 & `scripts/run_fvc_full_pipeline.py` baris 168)
```python
# 1. Ambil 8 file _mic1.flac pertama dari 48 penutur (24L/24P) -> 384 audio
available_files = sorted(list(spk_dir.glob("*_mic1.flac")))[:8]

# 2. Target trials (Hp, label=1): semua kombinasi C(8,2) = 28 pasang per penutur
for i in range(len(u_list)):
    for j in range(i + 1, len(u_list)):
        genuine_trials.append({'enroll_utt': u_list[i], 'test_utt': u_list[j], 'label': 1})

# 3. Non-target trials (Hd, label=0): k=2 (dev: 276*2=552) atau k=5 (cal/val: 66*5=330)
k_pairs = 5 if len(spk_list) == 12 else 2

# 4. Saat pipeline jalan, semua audio 48 kHz disamakan ke 16 kHz mono:
audio, sr = librosa.load(str(audio_path), sr=16000, mono=True)
```

### Perintah Ini Menyebabkan Apa?
- `available_files[:8]` → dari 110 penutur VCTK, kita hanya memakai **48 penutur × 8 rekaman = 384 file** (`manifests/v2/utterances_v2.csv`).
- Kombinasi `C(8,2) = 28` + `k_pairs` → mengubah 384 file audio menjadi **1.224 *trials* development**, **666 *trials* calibration**, dan **666 *trials* validation** dengan **0 overlap penutur** (`RANDOM_SEED = 2026`).
- `sr=16000, mono=True` → seluruh metode bekerja pada format suara seragam (frekuensi Nyquist `8.000 Hz`, sesuai input bawaan model *pretrained* ECAPA-TDNN).

---

## 1. RM-1 — Diskriminasi pada Kondisi *Clean*

> **RM-1:** Apakah *raw score* *frozen* ECAPA-TDNN lebih baik membedakan penutur sama ($H_p$) dan berbeda ($H_d$) dibanding *pooled* MFCC dan LFCC pada kondisi *clean*?

### A. Perintah Kodingan Kunci

**1. Ekstraksi MFCC (`src/spectral_features.py` baris 137–156):**
```python
mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=30, n_fft=512, win_length=400, hop_length=160)
delta = librosa.feature.delta(mfcc)
out = pool(mfcc, "mfcc_")
out.update(pool(delta, "dmfcc_"))

S = np.abs(librosa.stft(y, n_fft=512, win_length=400, hop_length=160))
out["spectral_centroid"] = float(np.mean(librosa.feature.spectral_centroid(S=S, sr=sr)))
out["spectral_rolloff"] = float(np.mean(librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=0.95)))
out["spectral_flatness"] = float(np.mean(librosa.feature.spectral_flatness(S=S)))
```

**2. Ekstraksi LFCC (`src/lfcc_features.py` baris 274–309):**
```python
fb = build_linear_filterbank(n_filter=60, n_fft=512, sr=sr, f_min=20.0, f_max=8000.0)
filter_energies = fb @ power_spectrum
lfcc = dct(np.log(np.maximum(filter_energies, 1e-10)), type=2, axis=0, norm="ortho")[:30, :]
delta = librosa.feature.delta(lfcc)
out = pool(lfcc, "lfcc_"); out.update(pool(delta, "dlfcc_"))
# + spectral_centroid, spectral_rolloff, spectral_flatness (sama seperti MFCC)
```

**3. Ekstraksi *Frozen* ECAPA-TDNN (`src/ecapa_features.py` baris 107–116):**
```python
wav_tensor = torch.from_numpy(audio_signal).unsqueeze(0).to(self.device)
with torch.no_grad():
    embeddings = self.classifier.encode_batch(wav_tensor)
    emb = embeddings.squeeze().cpu().numpy().astype(np.float32)
emb = emb / np.linalg.norm(emb)  # L2-normalization -> vektor satuan 192-d
```

**4. Penggabungan ke Vektor & *Scoring* (`scripts/run_fvc_full_pipeline.py` baris 105–133):**
```python
# Perhatikan: TIDAK ada standardisasi pada mfcc_vec dan lfcc_vec!
mfcc_vec = np.array([mfcc_dict[k] for k in sorted(mfcc_dict.keys())], dtype=np.float32)
lfcc_vec = np.array([lfcc_dict[k] for k in sorted(lfcc_dict.keys())], dtype=np.float32)

# Semua 3 sistem memakai fungsi scoring yang sama:
s = compute_cosine_similarity(v1, v2)  # np.dot(v1, v2) / (norm(v1) * norm(v2))
```

### B. Perintah Apa → Menyebabkan Hasil Apa?
| Hasil di Tabel 6.2 (`clean_discrimination_comparison.csv`) | Penyebab Langsung di Kodingan |
|---|---|
| **MFCC EER `42,94%`**, $\min C_{llr}$ `0,8993`, skor menumpuk di `[0,9912; 1,0000]` | Karena `spectral_rolloff` (`~3.954 Hz`), `spectral_centroid` (`~1.292 Hz`), dan `C0` (`mfcc_0_mean ≈ -519`) langsung dimasukkan ke `mfcc_vec` **tanpa standardisasi** sebelum `compute_cosine_similarity()`. Tiga angka raksasa itu menenggelamkan 120 koefisien cepstral & delta lainnya sehingga hampir semua pasangan menghasilkan *cosine* `~0,999`. |
| **LFCC EER `48,50%`**, $\min C_{llr}$ `0,9510`, skor menumpuk di `[0,9922; 1,0000]` | Penyebab yang sama: `spectral_rolloff` & `spectral_centroid` ribuan Hz mendominasi 120 koefisien LFCC yang skalanya lebih kecil (`lfcc_0_mean ≈ -58`). |
| **ECAPA EER `0,30%`**, $\min C_{llr}$ `0,0079`, skor menyebar `[-0,0705; 0,8997]` | `encode_batch()` menggunakan bobot *pretrained* VoxCeleb dengan *Attentive Statistics Pooling* + normalisasi $L_2$. Semua 192 dimensi berada pada skala seimbang dan memang dilatih khusus untuk memisahkan identitas penutur. |

> **Temuan Uji Sensitivitas (Penting Diketahui Saat Sidang):**
> Jika `mfcc_vec` dan `lfcc_vec` distandardisasi (*z-score* memakai `mean/std` dari *development split* saja) sebelum `compute_cosine_similarity()`, skornya langsung menyebar normal (`[-0,48; +0,85]`) dan **EER MFCC maupun LFCC turun drastis dari 42–48% menjadi `10,96%`** ($C_{llr}$ `0,3643` dan `0,4212`). Namun **ECAPA-TDNN (`0,30%`) tetap unggul jauh**, sehingga kesimpulan RM-1 tidak berubah.

---

## 2. RM-2 — Kalibrasi *Score-to-LR*

> **RM-2:** Apakah sistem dengan EER terendah juga menghasilkan kualitas *Likelihood Ratio* ($C_{llr}$) terbaik setelah dikalibrasi?

### A. Perintah Kodingan Kunci (`src/calibration.py` baris 28–52 & `scripts/run_fvc_full_pipeline.py` baris 233–240)
```python
# Di run_fvc_full_pipeline.py: dilatih HANYA di calibration split (666 trials clean)
calibrator = LogLRCalibrator(C=1.0)
calibrator.fit(scores_cal[sys_name], y_cal)
llr_val = calibrator.transform(scores_val_clean[sys_name])  # diterapkan ke validation

# Di dalam LogLRCalibrator.fit():
X_scaled = self.scaler.fit_transform(X)  # StandardScaler pada raw score
sample_weights = np.where(y == 1, len(y) / (2.0 * nt), len(y) / (2.0 * nn))  # equal-prior 50:50
self.model.fit(X_scaled, y, sample_weight=sample_weights)  # LogisticRegression(C=1.0)

# Di dalam LogLRCalibrator.transform():
return self.model.decision_function(X_scaled)  # langsung mengeluarkan natural logLR (ln LR)
```

**Perhitungan Metrik (`src/lr_metrics.py` baris 29–80):**
```python
# Cllr: penalti eksponensial jika salah arah & terlalu yakin
a = np.mean(np.logaddexp(0.0, -tar)) / np.log(2.0)
b = np.mean(np.logaddexp(0.0, non)) / np.log(2.0)
cllr_val = 0.5 * (a + b)

# Calibration Loss = Cllr - minCllr (minCllr dihitung via IsotonicRegression)
# Strong Misleading: salah arah DAN |logLR| > ln(10) ≈ 2.3026
wrong = np.where(y == 1, llr < 0, llr > 0)
strong = np.where(y == 1, llr < -np.log(10.0), llr > np.log(10.0))
```

### B. Perintah Apa → Menyebabkan Hasil Apa?
| Hasil di Tabel 6.2 (`clean_calibration_comparison.csv`) | Penyebab Langsung di Kodingan |
|---|---|
| **ECAPA $C_{llr} = 0,0471$**, *Cal.Loss* `0,0392`, *Misleading* `0,60%` | Karena `scores_cal['ECAPA']` sudah terpisah tegas antara $H_p$ dan $H_d$, `LogisticRegression` belajar kemiringan curam dan `decision_function()` menghasilkan `logLR` tinggi di arah benar. |
| **MFCC $C_{llr} = 0,9653$** & **LFCC $C_{llr} = 0,9884$**, *Strong Misleading* `0,00%` | Karena `scores_cal['MFCC']` & `['LFCC']` saling tumpang tindih, `LogisticRegression` otomatis memilih bobot kecil sehingga `decision_function()` hanya mengeluarkan `logLR` sangat tipis di sekitar `0` (tidak berani yakin → *Strong Misleading* `0%`, *Cal.Loss* kecil `0,0374`), tetapi $C_{llr}$ tetap `~1,0` karena pemisahan awalnya lemah. |

---

## 3. RM-3 — Ketahanan pada Kondisi *Mismatch*

> **RM-3:** Seberapa besar pengaruh durasi pendek, AWGN, kanal telepon, dan *quantization degradation* (8-bit PCM) terhadap performa masing-masing representasi?

### A. Perintah Kodingan Kunci (`scripts/run_fvc_full_pipeline.py` baris 56–98 & 277–311)
```python
# 1. Pemotongan Durasi (1.0s & 2.0s) — potong tengah + wrap pad jika kurang
start_idx = (n_samples - target_samples) // 2
sliced = audio[start_idx : start_idx + target_samples]

# 2. AWGN (20 dB & 10 dB) — tambah noise Gaussian sesuai SNR
noise_power = np.mean(audio ** 2) / (10.0 ** (snr_db / 10.0))
noisy = audio + rng.normal(0.0, np.sqrt(noise_power), size=len(audio))

# 3. Kanal Telepon (300–3400 Hz) — Butterworth IIR orde-6
sos = butter(6, [300.0 / 8000.0, 3400.0 / 8000.0], btype="bandpass", output="sos")
filtered = sosfilt(sos, audio)

# 4. Quantization Degradation (8-bit PCM) — kuantisasi ke 256 level diskret
quantized = np.round((np.clip(audio, -1.0, 1.0) + 1.0) / 2.0 * 255.0) / 255.0 * 2.0 - 1.0

# KUNCI PROTOKOL MISMATCH (baris 299–310):
# Enroll = clean_mfcc/lfcc/ecapa, Test = degraded_audio, Kalibrator = calibrators[sys_name] (CLEAN!)
cond_scores['MFCC'] = score_trials(val_trials, clean_mfcc, m_feat_test)
llr_val = calibrators[sys_name].transform(s_raw)  # TIDAK dikalibrasi ulang!
```

### B. Perintah Apa → Menyebabkan Hasil Apa?
| Hasil di Tabel 6.3–6.6 (`mismatch_evaluation_comparison.csv`) | Penyebab Langsung di Kodingan |
|---|---|
| **MFCC AWGN 10 dB hancur:** $C_{llr} = \mathbf{2,5673}$, *Cal.Loss* `1,5791`, *Strong Misl.* **`37,24%`** | `add_awgn_noise(..., 10.0)` menambah energi acak di seluruh frekuensi sehingga `spectral_centroid` & `spectral_rolloff` pada `m_feat_test` bergeser jauh dari `clean_mfcc`. Skor *cosine* anjlok jauh di bawah rata-rata `calibrator.scaler` (yang dilatih di *clean*), sehingga `calibrator.transform()` mengeluarkan `logLR < -2,30` secara masif! |
| **MFCC (`1,6871`) & LFCC (`1,4588`) rusak di Telepon** | `butter(6, [300/8000, 3400/8000])` memangkas energi > 3400 Hz hingga nol → `spectral_rolloff` turun drastis dari ~3.954 Hz ke < 3.400 Hz, menggeser distribusi skor jauh dari kondisi *clean*. |
| **ECAPA paling berat di Durasi 1.0s:** $C_{llr} = \mathbf{0,3465}$, EER `3,45%`, *Misl.* `10,66%` | `slice_audio(..., 1.0)` menyisakan hanya 16.000 sampel (1 detik). Jumlah *frame* berkurang drastis sehingga *Attentive Statistics Pooling* di dalam ECAPA menghasilkan embedding yang kurang stabil (variansi antar rekaman orang sama naik). |
| **ECAPA paling tahan di 8-bit PCM:** $C_{llr} = \mathbf{0,0650}$, EER `0,90%` | `apply_codec_quantization(..., bits=8)` tidak memotong pita frekuensi maupun durasi; hanya menambah distorsi amplitudo sangat kecil (1/256) yang tidak merusak pola formant/identitas penutur. |

---

## 4. RM-4 — *Calibrated Fusion* vs *Best Single* & *Overconfidence*

> **RM-4:** Apakah *calibrated score-level fusion* mengungguli sistem tunggal terbaik tanpa menimbulkan *overconfidence* pada kondisi *mismatch*?

### A. Perintah Kodingan Kunci (`scripts/run_fvc_full_pipeline.py` baris 344–389 & `src/fusion.py` baris 43–82)
```python
# 1. Gabungkan 3 raw cosine score pada calibration split (kondisi CLEAN)
X_cal = np.column_stack([scores_cal['MFCC'], scores_cal['LFCC'], scores_cal['ECAPA']])
fuser = LogisticRegressionFusion(c_param=0.3, random_state=2026)
fuser.fit(X_cal, y_cal, feature_names=['MFCC', 'LFCC', 'ECAPA'])
# Bobot yang dipelajari pada skor terstandardisasi:
# ECAPA = +4.1481 | MFCC = +0.2372 | LFCC = -0.0627 | intercept = +0.1767

# 2. Saat evaluasi mismatch, fuser YANG SAMA (dari clean) langsung diterapkan:
X_val_mismatch = np.column_stack([s_dict['MFCC'], s_dict['LFCC'], s_dict['ECAPA']])
llr_fusion_mis = fuser.transform(X_val_mismatch)
```

### B. Perintah Apa → Menyebabkan Hasil Apa?
| Hasil di Tabel 6.7 (`fusion_vs_single_comparison.csv`) | Penyebab Langsung di Kodingan |
|---|---|
| **Clean:** Fusion $C_{llr} = 0,0772$ vs ECAPA `0,0471` | Bobot `MFCC (+0,2372)` dan `LFCC (-0,0627)` memasukkan *noise* skor cepstral (yang tidak distandardisasi) ke dalam keputusan ECAPA, ditambah regularisasi `C=0.3` yang lebih kuat dibanding kalibrator tunggal `C=1.0`. |
| **AWGN 10 dB:** Fusion $C_{llr} = \mathbf{0,6193}$ (*Cal.Loss* `0,5217`, *Misl.* **`18,47%`**, *Strong* `5,71%`) vs ECAPA `0,2042` (*Misl.* `6,46%`) | Di dalam `fuser.transform()`, `self.scaler.transform(X_val_mismatch)` membagi penurunan skor MFCC yang anjlok ekstrem dengan `std_clean` MFCC yang sangat sempit (`[0,991–1,000]`). Akibatnya nilai $z_{\text{MFCC}}$ meledak menjadi angka negatif raksasa! Meski bobot MFCC cuma `+0,2372`, perkalian `0,2372 * z_MFCC` menarik `llr_fusion_mis` jatuh jauh ke wilayah negatif (*overconfident* di arah salah). |
| **Speaker-Level Bootstrap CI 95%** (`speaker_bootstrap_ci.csv`) | 1.000 iterasi *resampling* pada 12 penutur *validation* mengonfirmasi interval Fusion AWGN 10 dB `[0,4739; 0,7911]` berada sepenuhnya di atas ECAPA `[0,1282; 0,3071]`. |
