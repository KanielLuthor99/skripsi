# ROADMAP LENGKAP 12 MINGGU SKRIPSI
## Perbandingan Spectral-Cepstral dan Speaker-Embedding Evidence dalam Calibrated Likelihood-Based Forensic Speaker Evaluation

> **Cara Menggunakan Roadmap Ini:**
> 1. Baca dokumen [00_KONSEP_DASAR_FORENSIK.md](file:///c:/Users/IDHAM/Downloads/skripsi/roadmap/00_KONSEP_DASAR_FORENSIK.md) terlebih dahulu agar paham "mengapa" kita melakukan setiap tahapan.
> 2. Ikuti target mingguan satu per satu. Jangan melompati minggu jika deliverable belum selesai.
> 3. Setiap minggunya terdapat dokumen detail pada folder `roadmap/` ini.

---

## 📅 Ringkasan Matriks 12 Minggu

```
+-----------------------------------------------------------------------------------+
| FASE 1 (M1 - M2): Fondasi Lingkungan, Data VCTK, Split Speaker, dan Trial List    |
+-----------------------------------------------------------------------------------+
| FASE 2 (M3 - M4): Ekstraksi Fitur (MFCC, LFCC, ECAPA) dan Raw Scoring             |
+-----------------------------------------------------------------------------------+
| FASE 3 (M5 - M6): Kalibrasi Skor-ke-LogLR, Metrik Forensik (Cllr), dan Fusion    |
+-----------------------------------------------------------------------------------+
| FASE 4 (M7 - M9): Simulasi Mismatch (Durasi 1s/2s, Noise 10/20dB, Telephone Band) |
+-----------------------------------------------------------------------------------+
| FASE 5 (M10- M12): Bootstrap Ketidakpastian, Visualisasi, & Penulisan Bab 3-4     |
+-----------------------------------------------------------------------------------+
```

---

## 🎯 Detail Target Mingguan

### 🟢 FASE 1: Fondasi & Pembagian Data (Minggu 1 – 2)
Dokumen detail: [minggu_01_02_fondasi_data.md](file:///c:/Users/IDHAM/Downloads/skripsi/roadmap/minggu_01_02_fondasi_data.md)

* **Minggu 1: Environment & Dataset VCTK**
  * **Belajar Konsep:** Apa itu dataset VCTK? Mengapa pemisahan speaker harus *speaker-disjoint* (pembicara di data latih tidak boleh ada di data uji sama sekali)?
  * **Praktek/Coding:** Setup Python venv, install library (`speechbrain`, `librosa`, `scikit-learn`, `torchaudio`), unduh/siapkan dataset VCTK v0.92 subset audio.
  * **Deliverable:** Environment berjalan, file `manifests/utterances.csv` dan `manifests/speaker_split.csv` terbentuk.

* **Minggu 2: Protokol Trial (Reference vs Questioned)**
  * **Belajar Konsep:** Bagaimana menyusun pengujian forensik? Apa itu *centroid reference* (rata-rata rekaman tersangka) dan *questioned recording*?
  * **Praktek/Coding:** Membuat skrip pembentuk trial (`manifests/trials.csv`), memisahkan target (same-speaker) dan non-target (different-speaker).
  * **Deliverable:** `manifests/trials.csv` berisi daftar trial bersih yang tidak bocor antar-split.

---

### 🟡 FASE 2: Ekstraksi Fitur & Raw Scoring (Minggu 3 – 4)
Dokumen detail: [minggu_03_04_ekstraksi_fitur_scoring.md](file:///c:/Users/IDHAM/Downloads/skripsi/roadmap/minggu_03_04_ekstraksi_fitur_scoring.md)

* **Minggu 3: Ekstraksi Akustik Spektral (MFCC & LFCC)**
  * **Belajar Konsep:** Mengapa filterbank Mel vs Linear? Bagaimana teknik *statistical pooling* (mean & std dev) merangkum rekaman suara menjadi 1 vektor?
  * **Praktek/Coding:** Ekstraksi 30 MFCC + delta + pooling; ekstraksi 30 LFCC + delta + pooling; simpan ke CSV.
  * **Deliverable:** `features/mfcc_features.csv` dan `features/lfcc_features.csv`.

* **Minggu 4: Ekstraksi Frozen ECAPA-TDNN & Perhitungan Skor Mentah**
  * **Belajar Konsep:** Mengapa model deep learning di-*freeze* (tidak dilatih ulang dari nol)? Apa itu Cosine Similarity dan Negative Standardized Distance?
  * **Praktek/Coding:** Ekstraksi 192-dim embedding ECAPA-TDNN menggunakan SpeechBrain, hitung skor kemiripan untuk semua pasangan di trial list.
  * **Deliverable:** `scores/mfcc_scores.csv`, `scores/lfcc_scores.csv`, `scores/ecapa_scores.csv`.

---

### 🟠 FASE 3: Kalibrasi Skor-ke-LogLR & Fusion (Minggu 5 – 6)
Dokumen detail: [minggu_05_06_kalibrasi_fusion.md](file:///c:/Users/IDHAM/Downloads/skripsi/roadmap/minggu_05_06_kalibrasi_fusion.md)

* **Minggu 5: Kalibrasi Regresi Logistik & Evaluasi $C_{llr}$ / EER**
  * **Belajar Konsep:** Mengapa skor mentah (misal cosine 0.72) BUKAN bukti forensik? Bagaimana mengubah skor mentah menjadi Log-Likelihood Ratio ($\log \text{LR}$) yang seimbang?
  * **Praktek/Coding:** Implementasi `LogLRCalibrator` (hanya di-fit pada set kalibrasi), hitung $C_{llr}$, $\min C_{llr}$, *Calibration Loss*, EER, dan persentase *misleading evidence*.
  * **Deliverable:** `models/calibrator_*.joblib`, `scores/*_loglr.csv`, dan tabel evaluasi kondisi *clean*.

* **Minggu 6: Calibrated Fusion (Penggabungan MFCC + LFCC + ECAPA)**
  * **Belajar Konsep:** Apakah menggabungkan fitur akustik tradisional dengan AI modern menghasilkan bukti yang lebih andal daripada single model?
  * **Praktek/Coding:** Melatih model fusi berbasis *Logistic Regression* berbobot seimbang dengan penalti regularisasi ($L_2$).
  * **Deliverable:** `models/fusion.joblib`, `scores/fused_loglr.csv`, laporan koefisien fusi.

---

### 🔴 FASE 4: Eksperimen Mismatch & Analisis Ketahanan (Minggu 7 – 9)
Dokumen detail: [minggu_07_09_mismatch_robustness.md](file:///c:/Users/IDHAM/Downloads/skripsi/roadmap/minggu_07_09_mismatch_robustness.md)

* **Minggu 7: Mismatch Durasi Pendek (1 detik, 2 detik, 4 detik)**
  * **Belajar Konsep:** Mengapa durasi pendek mematikan bagi sistem ekstraksi suara? Apakah ECAPA lebih tahan banting dibanding MFCC?
  * **Praktek/Coding:** Pemotongan audio questioned ke durasi terkontrol, ekstraksi ulang, evaluasi lonjakan $C_{llr}$.

* **Minggu 8: Mismatch Lingkungan Kanal (Noise SNR 20/10 dB & Bandwidth Telepon)**
  * **Belajar Konsep:** Bagaimana simulasi sinyal telepon (300–3400 Hz) dan background noise?
  * **Praktek/Coding:** Simulasi filter *Butterworth bandpass* dan penambahan derau Gaussian SNR 20 dB & 10 dB. Evaluasi penurunan performa.

* **Minggu 9: Analisis Overconfidence & Perilaku Lintas Kondisi**
  * **Belajar Konsep:** Kapan sistem memberikan bukti palsu yang sangat kuat (*strong misleading evidence*)? Mengapa ini berbahaya di persidangan?
  * **Praktek/Coding:** Evaluasi model kalibrasi clean saat diuji pada kondisi rusak; bandingkan raw score vs calibrated score.

---

### 🟣 FASE 5: Analisis Akhir, Visualisasi, & Penulisan (Minggu 10 – 12)
Dokumen detail: [minggu_10_12_analisis_bab4_replikasi.md](file:///c:/Users/IDHAM/Downloads/skripsi/roadmap/minggu_10_12_analisis_bab4_replikasi.md)

* **Minggu 10: Bootstrap Confidence Interval & Profil Komputasi**
  * **Belajar Konsep:** Mengapa bootstrap dilakukan pada tingkat *speaker* (bukan per *trial*)? Mengukur efisiensi komputasi (RAM, waktu inferensi, ukuran model).
  * **Praktek/Coding:** 1000 iterasi speaker bootstrap, plot kurva Tippett dan DET.
  * **Deliverable:** Gambar siap publikasi di folder `results/figures/`.

* **Minggu 11: Penyusunan Bab III (Metodologi) & Bab IV (Hasil dan Pembahasan)**
  * **Fokus:** Mengisi draf laporan dengan tabel-tabel metrik dan gambar yang sudah dihasilkan pipeline secara otomatis.

* **Minggu 12: Verifikasi Replikasi Penuh (*Dry-Run* Sidang)**
  * **Fokus:** Menjalankan satu perintah bash/python dari nol untuk memastikan seluruh eksperimen dapat diulang secara deterministik (*reproducible*). Latihan tanya-jawab sidang.
