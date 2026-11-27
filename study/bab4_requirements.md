# BAB IV: REKAYASA PERSYARATAN

**Tujuan:** Merumuskan secara terstruktur semua kebutuhan fungsional dan non‑fungsional sistem verifikasi suara forensik yang akan dibangun, sehingga desain selanjutnya dapat diverifikasi terhadap spesifikasi yang jelas.

---

## 4.1 Analisis Permasalahan
Sistem forensik suara harus:
1. **Transparan** – setiap langkah (ekstraksi, scoring, kalibrasi, fusi) dapat diaudit dan direproduksi.
2. **Kalibrasi yang dapat diandalkan** – menghasilkan $C_{llr}<1$ pada kondisi bersih dan tetap stabil pada kondisi *mismatch*.
3. **Rendah latency** – proses verifikasi satu pasang audio (≈3 s) tidak boleh melebihi durasi audio (RTF < 1).
4. **Robust terhadap mismatch** – performa tidak turun drastis pada durasi pendek, noise, kanal telepon, atau codec.
5. **Mencegah data leakage** – pembagian *speaker‑disjoint* antara development, calibration, dan test set.
6. **Mendukung fusi multimodal** – mampu menggabungkan bukti MFCC, LFCC, dan ECAPA‑TDNN secara terkalibrasi.

---

## 4.2 Analisis Kebutuhan Data
| Aspek | Spesifikasi | Rujukan |
|------|-------------|----------|
| Format audio | WAV, PCM, 16‑bit, mono, 16 kHz | `data/raw/real_samples/…/*.wav` |
| Struktur metadata | `utterances.csv`, `speaker_split.csv`, `trials.csv` – harus konsisten dan bebas duplikasi | `manifests/speaker_split.csv` |
| Pembagian set | **Development** (56 penutur), **Calibration** (20 penutur), **Test** (32 penutur) – *speaker‑disjoint* | `manifests/speaker_split.csv` |
| Augmentasi mismatch | Durasi 1/2/4 s, Gaussian noise SNR 20 dB & 10 dB, band‑pass 300‑3400 Hz, codec 8‑bit PCM | `src/mismatch_*.py` |

---

## 4.3 Spesifikasi Kebutuhan Fungsional (KF)
| Kode | Deskripsi | Kriteria keberhasilan |
|------|-----------|-----------------------|
| **KF‑01** | Ekstraksi MFCC (123‑dim) | Vektor 123 float, nilai NaN = 0, runtime ≤ 50 ms per 3 s audio |
| **KF‑02** | Ekstraksi LFCC (123‑dim) | Sama seperti KF‑01, menggunakan filterbank linier |
| **KF‑03** | Ekstraksi ECAPA‑TDNN (192‑dim) | Embedding L2‑norm = 1, runtime ≤ 150 ms per 3 s audio |
| **KF‑04** | Perhitungan cosine similarity | Output $s \in [-1, 1]$, batas toleransi numerik $|s_{calc}-s_{ref}|<1e-5$ |
| **KF‑05** | Kalibrasi skor‑to‑LR (logistic regression) | $C_{llr}<1.0$ pada data calibration set, $|w|,|b|$ stabil (variansi < 0.01) |
| **KF‑06** | Fusion multivariat (logistic) | $C_{llr}$ fusi ≤ $C_{llr}$ best‑single pada clean, dan tidak meningkatkan *misleading evidence* > 5 % pada mismatch |
| **KF‑07** | Output verbal scale statement (ENFSI) | String sesuai tabel standar (e.g., “Evidence moderate” dll.) |

---

## 4.4 Kebutuhan Non‑Fungsional (KNF)
| Kode | Deskripsi | Target |
|------|-----------|--------|
| **KNF‑01** | **Kinerja komputasi** – Latency total (ekstraksi + scoring + kalibrasi + fusion) ≤ 2 s untuk audio 3 s (RTF ≤ 0.67) | Diukur dengan `time.perf_counter()` pada mesin Windows 11, CPU i7‑10750H |
| **KNF‑02** | **Keandalan kalibrasi** – $C_{llr}<1.0$ pada semua kondisi baseline dan pada set *mismatch* (durasi ≥ 2 s, SNR ≥ 20 dB) | Evaluasi pada `results/clean_individual_metrics.csv` & `results/duration_mismatch_results.csv` |
| **KNF‑03** | **Reproduksibilitas** – Semua random seed = 42, model weights frozen, lingkungan Python 3.10+ terisolasi (conda env `forensic_voice`) | Dokumentasi `environment.yml` & `software_environment.csv` |
| **KNF‑04** | **Portabilitas** – Skrip dapat dijalankan pada Windows dan Linux tanpa perubahan jalur (pakai `os.path.join`) | Tes pada Windows (Anda) dan Linux (CI) |
| **KNF‑05** | **Keamanan data** – Tidak menulis audio mentah ke folder publik, hanya menulis vektor fitur (*.npy) pada `results/` | Audit file‑system setelah run_all

---

## 4.5 Matriks Verifikasi Kebutuhan (Tabel 4.1)
| Kode | Kategori | Spesifikasi | Metode Verifikasi |
|------|----------|-------------|-------------------|
| **KF‑01** | Fungsional | MFCC 123‑dim | Bandingkan dimensi & nilai NaN pada `results/tabel_1_representasi_mekanisme.csv` |
| **KF‑02** | Fungsional | LFCC 123‑dim | Sama seperti KF‑01 |
| **KF‑03** | Fungsional | ECAPA‑TDNN 192‑dim | L2‑norm = 1, lihat `src/ecapa_features.py` |
| **KF‑04** | Fungsional | Cosine similarity | Unit‑test `test_cosine.py` (nilai contoh pada Tabel 6.1) |
| **KF‑05** | Fungsional | Logistic calibration | Plot kalibrasi (`results/figures/calibration_mapping_plot.png`) – koefisien $w,b$ stabil |
| **KF‑06** | Fungsional | Fusion logistic | Bandingkan $C_{llr}$ fusi vs best‑single pada Tabel 6.6 |
| **KNF‑01** | Non‑fungsional | Latency ≤ 2 s | Profil latensi (`results/computational_profile.csv`) |
| **KNF‑02** | Non‑fungsional | $C_{llr}<1.0$ | Hitung $C_{llr}$ pada `results/clean_individual_metrics.csv` |
| **KNF‑03** | Non‑fungsional | Reproduksibilitas | Check seed di `src/reproducibility.py` |

---

## 4.6 Ringkasan Kebutuhan
Bab IV menyajikan spesifikasi yang dapat langsung dipetakan ke desain pada Bab V. Semua nilai numerik, tabel, dan gambar yang dirujuk tersedia dalam folder `results/` dan `src/`. Pada fase implementasi, pastikan setiap *requirement* diuji secara otomatis (mis‑test) dan tercatat dalam laporan pengujian.

---

**Catatan untuk Claude:**
- Gunakan teks di atas sebagai *kerangka* Bab IV.
- Isi setiap sub‑bagian dengan narasi yang mengacu pada tabel, gambar, dan file sumber yang disebutkan (misalnya `results/tabel_1_representasi_mekanisme.csv`, `results/computational_profile.csv`).
- Sertakan referensi ke kode sumber (`src/mfcc_features.py`, `src/ecapa_features.py`, `src/calibration.py`, `src/fusion.py`).
- Tambahkan kutipan standar IEEE untuk literatur pada 2.1 (mis. [1] Morrison et al., 2020; [2] Snyder et al., 2018; [3] Brümmer & Doddington, 2005).
- Pastikan semua tabel memiliki caption yang sesuai (mis. “Tabel 4.1 – Matriks Verifikasi Kebutuhan”).

---

**Sumber data yang dipakai:**
- **CSV**: `results/tabel_1_representasi_mekanisme.csv`, `results/clean_individual_metrics.csv`, `results/duration_mismatch_results.csv`, `results/computational_profile.csv`.
- **Gambar**: `results/figures/calibration_mapping_plot.png`, `results/figures/cllr_degradation_plot.png`.
- **Kode**: `src/mfcc_features.py`, `src/lfcc_features.py`, `src/ecapa_features.py`, `src/calibration.py`, `src/fusion.py`, `src/mismatch_*.py`.
- **Manifests**: `manifests/speaker_split.csv`.

Dengan konten ini Anda dapat langsung menyalin ke dokumen utama atau mengirim ke Claude untuk memperluas setiap bagian menjadi narasi lengkap.
