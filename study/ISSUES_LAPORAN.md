# Daftar Masalah & Hal yang Perlu Diperbaiki — Laporan Skripsi Forensic Voice Comparison

> File ini berisi daftar **kesalahan dan inkonsistensi** yang ditemukan pada draft Bab V, VI, dan VII.
> Tolong perbaiki setiap poin di bawah ini pada naskah yang dilampirkan.

---

## BAB V — PERANCANGAN DAN IMPLEMENTASI

### ❌ 1. Dimensi MFCC — Rumus tidak konsisten
**Letak:** Subbab 5.3.1 / Tabel 5.1  
**Masalah:** Rumus dimensi MFCC pernah ditulis `(20 + 20 + 20) × 2 = 123` yang salah secara matematis.  
**Koreksi:** Rumus yang benar adalah:
```
Total Dimensi = (30 MFCC_mean + 30 MFCC_std) + (30 Delta_mean + 30 Delta_std) + 3 Diagnostik
              = (60 + 60) + 3 = 123 dimensi
```
Pastikan angka 30 koefisien statis dan 30 koefisien delta konsisten di seluruh teks.

---

### ❌ 2. Penamaan Modul LFCC — Tidak konsisten
**Letak:** Subbab 5.1, 5.3.2, struktur direktori, referensi kode  
**Masalah:** Beberapa bagian menyebut `src/spectral_features.py` untuk LFCC, padahal modul LFCC yang benar adalah `src/lfcc_features.py`. Di tempat lain disebut `spectral_features.py` (kelas LFCC).  
**Koreksi:**
- MFCC → `src/spectral_features.py`
- LFCC → `src/lfcc_features.py`
Samakan penamaan ini di **seluruh** dokumen Bab V tanpa terkecuali.

---

### ❌ 3. Gambar 5.3 — Judul dan nama file tidak cocok
**Letak:** Subbab 5.3.2 / caption Gambar 5.3  
**Masalah:** Nama file gambar adalah `fig5_3_ecapa_noise10dB.png` namun judulnya tertulis "Fitur MFCC dan LFCC". Keduanya tidak cocok.  
**Koreksi:** Gambar 5.3 seharusnya menampilkan inspeksi fitur spektro-cepstral MFCC dan LFCC. Gunakan:
- Nama file: `fig5_3_mfcc_lfcc_inspection.png`
- Judul: "Inspeksi Fitur Spektro-Cepstral MFCC dan LFCC pada Segmen Audio Contoh"

---

### ❌ 4. Latensi MFCC vs LFCC — Anomali tidak dijelaskan cukup
**Letak:** Subbab 5.3.4 / Tabel 5.1  
**Masalah:** MFCC tercatat latensi 1.189 ms sedangkan LFCC hanya 8,25 ms (atau di tabel lain: MFCC 45,2 ms vs LFCC 57,1 ms). Ada dua sumber angka yang berbeda dan belum dijelaskan mana yang dipakai dan mengapa.  
**Koreksi:** Tentukan satu sumber data latensi yang dipakai (pilih `tabel_1_representasi_mekanisme.csv` untuk latensi bersih). Tambahkan penjelasan bahwa:
- Nilai latensi di Tabel 5.1 adalah **latensi bersih (warm mode)** tanpa overhead inisialisasi.
- Nilai 1.189 ms untuk MFCC di `computational_profile.csv` mencakup overhead inisialisasi librosa pada pemanggilan pertama (cold start), bukan representatif untuk sistem produksi.
- Penjelasan "FFT per frame lebih banyak" tidak cukup karena LFCC juga menggunakan FFT — penjelasan harus fokus pada overhead Python wrapper librosa vs implementasi NumPy langsung.

---

### ❌ 5. Rumus kalibrasi — Prior tidak dijelaskan
**Letak:** Subbab 5.3.6  
**Masalah:** Rumus `log10(LR) = (w × s + b) / ln(10)` hanya valid jika prior dataset seimbang atau telah dikoreksi. Tanpa penjelasan ini, penguji dapat mempertanyakan validitas nilai LR yang dihasilkan.  
**Koreksi:** Tambahkan satu kalimat yang menyatakan bahwa implementasi menggunakan `class_weight='balanced'` pada LogisticRegression untuk mengoreksi imbalance prior, sehingga nilai log10(LR) mencerminkan weight of evidence yang independen dari prior kasus. Referensi: Brummer & du Preez (2006), Morrison (2013).

---

### ❌ 6. Tabel dataset tidak ada / tidak lengkap
**Letak:** Subbab 5.2.1  
**Masalah:** Tidak ada tabel eksplisit yang menampilkan jumlah file, speaker, durasi, label, dan kondisi split.  
**Koreksi:** Tambahkan tabel dengan kolom: Split | Jumlah Penutur | Jumlah Utterance | Durasi/Utterance | Nama Penutur. Data aktual dari `manifests/speaker_split.csv`:
```
Development : 7 penutur, 35 utterance, 5 detik/utterance
Calibration : 2 penutur, 7 utterance
Validation  : 5 penutur, 22 utterance
Total       : 14 penutur, 64 utterance
```

---

### ❌ 7. Hyperparameter, checkpoint, dan seed tidak disebutkan
**Letak:** Subbab 5.4.1  
**Masalah:** Tidak ada mention eksplisit tentang random seed, versi library spesifik, path checkpoint model, dan hyperparameter kalibrator.  
**Koreksi:** Tambahkan:
- Random seed: 42 (seluruh modul)
- Checkpoint ECAPA: `models/pretrained_ecapa/` (SpeechBrain .ckpt)
- Versi SpeechBrain: 1.1.1
- Kalibrator: `LogisticRegression(C=1.0, class_weight='balanced', max_iter=1000)`
- Bootstrap: 1.000 iterasi dengan seed 42

---

## BAB VI — PENGUJIAN DAN ANALISIS HASIL

### ❌ 8. Tabel uji fungsional — Tidak ada nilai nyata
**Letak:** Subbab 6.1 / Tabel 6.1  
**Masalah:** Tabel uji fungsional hanya menampilkan `> 0 (Hp)` dan `> 0 (Hp kuat)` tanpa nilai numerik aktual. Ini tidak membuktikan pipeline bekerja benar.  
**Koreksi:** Ganti dengan nilai numerik aktual dari output `verify_voice.py`. Contoh format yang benar:
```
Trial 1 (Target — id10005_snt1 vs id10005_snt2):
  Cosine MFCC = 0.6745  → log10(LR) = +0.374  (Mendukung Hp, lemah)
  Cosine LFCC = 0.5793  → log10(LR) = +0.197  (Mendukung Hp, lemah)
  Cosine ECAPA = 0.9018 → log10(LR) = +1.179  (Mendukung Hp, moderat)
  Fusion log10(LR)      = +0.831  → Mendukung Hp ✓

Trial 2 (Non-Target — id10005_snt1 vs id10006_snt1):
  Cosine MFCC = 0.0285  → log10(LR) = -0.608  (Mendukung Hd)
  Cosine LFCC = -0.2351 → log10(LR) = -0.935  (Mendukung Hd)
  Cosine ECAPA = -0.5234→ log10(LR) = -3.773  (Mendukung Hd, kuat)
  Fusion log10(LR)      = -2.107  → Mendukung Hd ✓
```

---

### ❌ 9. Validasi format label belum ada checklist
**Letak:** Subbab 6.1  
**Masalah:** Tidak ada pemeriksaan eksplisit terhadap: validasi format label dari CSV, cek skor dalam rentang valid, cek kalibrasi tidak menghasilkan NaN/Inf.  
**Koreksi:** Tambahkan tabel checklist komponen pipeline (PASS/FAIL) mencakup: format label, speaker-disjoint, cosine dalam [-1,1], kalibrasi finit, interpretasi ENFSI benar, formula Cllr/EER/Misleading sesuai literatur.

---

### ❌ 10. Pembahasan per rumusan masalah — Tidak menyebut rujukan tabel dan batas generalisasi
**Letak:** Subbab 6.5 (semua subbab)  
**Masalah:** Setiap jawaban rumusan masalah tidak secara eksplisit menyebut tabel/gambar yang mendukung dan tidak menyatakan batas generalisasi klaim.  
**Koreksi:** Tiap subbab 6.5.x harus memiliki:
1. Kalimat "Berdasarkan Tabel X.X dan Gambar X.X..."
2. Kalimat "Kontribusi individual: ..."
3. Kalimat "Batas generalisasi: ..." (misalnya: hanya berlaku untuk dataset VoxCeleb1 bahasa Inggris)

---

### ❌ 11. Analisis robustness — Tidak ada studi keterbatasan domain
**Letak:** Subbab 6.3  
**Masalah:** Hanya mendaftar hasil per skenario tetapi tidak menyebut skenario mismatch yang BELUM diuji (keterbatasan).  
**Koreksi:** Tambahkan paragraf keterbatasan domain yang menyebutkan:
- Noise berwarna (babble, music, traffic) belum diuji
- Skenario replay (rekaman ulang lewat speaker) belum diuji
- Dataset berbahasa Inggris — generalisasi ke bahasa Indonesia belum divalidasi

---

### ❌ 12. Anomali LFCC lebih baik dari MFCC pada Codec 8-bit — Tidak dibahas
**Letak:** Subbab 6.3.2  
**Masalah:** Tabel 6.5 menunjukkan LFCC (EER 10,00%) lebih baik dari MFCC (EER 18,33%) pada Codec 8-bit, padahal LFCC lebih buruk dari MFCC pada clean. Anomali ini tidak dijelaskan.  
**Koreksi:** Tambahkan penjelasan: Kuantisasi 8-bit menyebabkan noise kuantisasi merata di seluruh band frekuensi. Filterbank linear LFCC mendistribusikan representasi lebih merata sehingga relatif lebih tahan terhadap noise kuantisasi merata dibandingkan filterbank Mel yang bias ke frekuensi rendah.

---

## BAB VII — PENUTUP

### ❌ 13. Kesimpulan tidak menyebut angka dari Bab VI
**Letak:** Subbab 7.1, Kesimpulan 1–4  
**Masalah:** Beberapa kesimpulan menggunakan frasa umum tanpa angka spesifik dari tabel Bab VI.  
**Koreksi:** Pastikan setiap kesimpulan menyertakan angka metrik yang mendukung. Contoh yang sudah benar: "ECAPA-TDNN mencapai EER = 0,00% dan Cllr_min = 0,0000". Pastikan angka ini konsisten dengan Tabel 6.2.

---

### ❌ 14. Saran tidak menyebut keterbatasan spesifik yang ditemukan
**Letak:** Subbab 7.2  
**Masalah:** Saran bersifat umum tanpa merujuk pada keterbatasan konkret yang ditemukan di Bab VI.  
**Koreksi:** Tiap saran harus dirujuk ke temuan spesifik. Contoh: "Saran pengembangan Quality-Aware Fusion (Saran 1) dilatarbelakangi oleh temuan Tabel 6.6b bahwa Logistic Fusion menghasilkan Cllr = 0,0861 yang lebih tinggi dari ECAPA murni 0,0574 pada kondisi bersih."

---

## Catatan Umum untuk Seluruh Bab

| No | Masalah Umum | Lokasi |
|----|---|---|
| A | Angka yang diklaim harus konsisten dengan CSV di `results/` | Semua bab |
| B | Jangan ada angka yang berbeda antara teks narasi dan tabel | Bab V & VI |
| C | Setiap gambar harus punya caption yang cocok dengan isi gambar yang sebenarnya | Bab V & VI |
| D | Klaim "sistem melakukan X" harus didukung referensi kode (nama file/fungsi) | Bab V |
| E | Tidak boleh ada klaim novelty tanpa bukti perbandingan baseline | Bab VI & VII |

---

*Dibuat otomatis dari audit laporan skripsi Forensic Voice Comparison.*  
*File laporan yang perlu diperbaiki:*
- `study/bab5_perancangan_implementasi.txt`
- `study/bab6_pengujian_analisis.txt`
- `study/bab7_penutup.txt`
