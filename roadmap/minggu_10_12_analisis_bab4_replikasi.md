# MINGGU 10 – 12: STATISTIK UNCERTAINTY, PENULISAN BAB IV, & REPLIKASI FINAL

---

## 💡 Apa yang Harus Dipahami (Teori & Konsep Dasar)

### 1. Mengapa Perlu Speaker-Level Bootstrap?
- Jika Anda mengumumkan hasil penelitian: *"Model ECAPA menghasilkan $C_{llr} = 0.125$ dan MFCC menghasilkan $C_{llr} = 0.450$"*, dosen penguji atau reviewer jurnal akan bertanya:
  *"Apakah perbedaan angka itu signifikan secara statistik, atau cuma kebetulan karena speaker tertentu yang ada di dataset?"*
- Untuk membuktikannya, kita menghitung **Confidence Interval (Rentang Kepercayaan 95%)** dengan teknik **Bootstrap**:
  - Mengambil sampel ulang pembicara (*speaker-level resampling*) sebanyak $B = 1000$ kali dengan pengembalian (*with replacement*).
  - Mengapa level speaker, bukan level trial? Karena ratusan trial saling berhubungan (berbagi rekaman questioned atau reference yang sama dari pembicara yang sama). Resampling acak per trial akan melanggar asumsi independensi statistik.

### 2. Profil Komputasi (Computational Profile)
Di dunia forensik praktis, akurasi bukan satu-satunya pertimbangan:
- **Waktu Inferensi / Ekstraksi:** Berapa detik yang dibutuhkan per rekaman?
- **Ukuran Fitur / Storage:** Berapa MB penyimpanan untuk 1000 rekaman?
- **Kebutuhan Hardware:** Apakah butuh GPU mahal (VRAM besar) atau cukup CPU laptop standar?
Tabel profil komputasi ini memberikan nilai tambah yang sangat tinggi pada Bab IV skripsi Anda.

### 3. Struktur Pembahasan Bab IV (Template Standar Skripsi)
- **Sub-bab 4.1: Analisis Karakteristik Fitur & Efisiensi Komputasi** (Tabel dimensi fitur, waktu proses, memori).
- **Sub-bab 4.2: Evaluasi Performa pada Kondisi Bersih (Clean Baseline)** (Tabel $C_{llr}$, $\min C_{llr}$, *Calibration Loss*, EER, dan grafik Tippett).
- **Sub-bab 4.3: Pengaruh Mismatch Durasi Singkat (1s, 2s, 4s)** (Degradasi performa dan stabilitas embedding).
- **Sub-bab 4.4: Pengaruh Mismatch Kanal dan Derau (Noise & Telephone Bandpass)** (Kelemahan frekuensi tinggi LFCC vs ketahanan ECAPA).
- **Sub-bab 4.5: Analisis Overconfidence dan Misleading Evidence** (Seberapa sering sistem memberikan bukti salah yang ekstrem).
- **Sub-bab 4.6: Evaluasi Calibrated Fusion** (Apakah penggabungan MFCC + LFCC + ECAPA memberikan nilai tambah).

---

## 🛠️ Apa yang Harus Dikerjakan (Hands-on Step-by-Step)

### Langkah 1: Modul Bootstrap Ketidakpastian (`src/plots_and_uncertainty.py`)
- Implementasikan fungsi `speaker_bootstrap(df, metric_fn, B=1000, seed=2026)`.
- Hitung persentil 2.5%, 50% (median), dan 97.5% untuk $C_{llr}$ dan EER di setiap sistem.
- Simpan hasil interval ke `results/bootstrap_confidence_intervals.csv`.

### Langkah 2: Generator Visualisasi Bab IV
Jalankan script untuk menghasilkan gambar beresolusi tinggi (300 DPI):
1. `results/figures/fig1_tippett_clean_comparison.png`: Kurva Tippett untuk MFCC, LFCC, ECAPA, dan Fused.
2. `results/figures/fig2_cllr_vs_duration.png`: Grafik garis $C_{llr}$ terhadap variasi durasi 1s, 2s, 4s, clean.
3. `results/figures/fig3_cllr_vs_noise.png`: Grafik garis $C_{llr}$ terhadap penurunan SNR.
4. `results/figures/fig4_raw_vs_calibrated_scores.png`: Scatter plot memperlihatkan konvergensi skor ke $\log \text{LR}$.

### Langkah 3: Pengisian Draf Bab III dan Bab IV
- Pindahkan tabel dari file CSV di folder `results/` langsung ke dokumen naskah skripsi Anda (Microsoft Word atau LaTeX).
- Jelaskan fenomena fisik di balik setiap grafik (gunakan catatan penjelasan di panduan konsep).

### Langkah 4: Uji Replikasi Penuh (One-Click Rerun)
- Bersihkan folder temporary.
- Jalankan skrip orchestrator utama:
  ```powershell
  python run_pipeline.py --config configs/default.yaml
  ```
- Pastikan seluruh proses berjalan dari awal hingga menghasilkan tabel dan grafik akhir tanpa error.

---

## 📋 Checklist Luaran (Deliverables) Minggu 10, 11, & 12
- [ ] Tabel interval kepercayaan 95% untuk semua metrik utama.
- [ ] Folder `results/figures/` berisi seluruh gambar visualisasi standar publikasi ilmiah.
- [ ] Naskah Bab III (Metodologi Penelitian) lengkap dengan diagram alir sistem.
- [ ] Naskah Bab IV (Hasil dan Pembahasan) lengkap dengan tabel, grafik, dan analisis diskursif.
- [ ] Repositori kode bersih, modular, terdokumentasi, dan siap dilampirkan pada CD/link repositori skripsi.

---

## 💬 Pertanyaan Dosen Penguji Saat Sidang Skripsi (Wajib Dikuasai!)
1. **Penguji:** *"Kesimpulan utama apa yang kamu peroleh dari penelitian ini?"*
   * **Jawaban:** *"Penelitian ini membuktikan bahwa frozen ECAPA-TDNN memang memiliki daya diskriminasi tertinggi pada kondisi ideal. Namun, raw score-nya tidak dapat langsung digunakan sebagai bukti forensik dan cenderung overconfident saat dihadapkan pada durasi singkat atau derau. Melalui score-to-logLR calibration yang tepat, risiko misleading evidence dapat ditekan secara signifikan. Selain itu, calibrated fusion antara representasi spektral akustik (MFCC/LFCC) dan deep speaker embedding memberikan estimasi kekuatan bukti yang lebih seimbang dan tangguh terhadap degradasi kanal."*
2. **Penguji:** *"Apa keterbatasan dari penelitian skripsi kamu?"*
   * **Jawaban:** *"Populasi acuan relevan dalam penelitian ini dibatasi pada penutur bahasa Inggris dari VCTK Corpus. Oleh karena itu, kesimpulan kekuatan bukti (LR) ini tidak dapat langsung digeneralisasi ke penutur bahasa Indonesia tanpa melakukan pengumpulan data acuan baru dan proses kalibrasi ulang pada populasi yang sesuai."*
