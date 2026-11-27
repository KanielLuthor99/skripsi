# MINGGU 7 – 9: SIMULASI KONDISI MISMATCH & ANALISIS KETAHANAN (ROBUSTNESS)

---

## 💡 Apa yang Harus Dipahami (Teori & Konsep Dasar)

### 1. Apa itu "Mismatch" dan Mengapa Ini Sangat Krusial?
- **Matched Condition (Ideal):** Suara tersangka dan rekaman bukti direkam di ruangan hening yang sama, dengan mikrofon studio yang sama, dan durasi panjang (> 5 detik).
- **Mismatched Condition (Realistis):** 
  - Rekaman tersangka direkam di kantor polisi (kualitas baik).
  - Rekaman bukti kejahatan berasal dari sadapan telepon berderau, rekaman CCTV di pinggir jalan, atau pesan suara pendek di WhatsApp.
- Jika model yang dikalibrasi pada kondisi bersih langsung diuji pada kondisi rusak tanpa penyesuaian, model akan mengalami **Domain Shift** yang menyebabkan kesalahan bukti yang parah.

### 2. Tiga Kategori Mismatch yang Kita Uji

| No | Jenis Mismatch | Simulasi Digital | Fenomena Fisik yang Ditiru |
|---|---|---|---|
| 1 | **Durasi Pendek (*Duration Mismatch*)** | Potong questioned audio menjadi tepat **1 detik, 2 detik, dan 4 detik**. | Pelaku hanya berbicara singkat ("Buka pintunya!", "Transfer sekarang"). Fitur akustik kehilangan stabilitas statistik jangka panjang. |
| 2 | **Derau Latar (*Additive Gaussian Noise*)** | Tambahkan derau putih dengan rasio sinyal terhadap derau (**SNR 20 dB dan 10 dB**). | Suara lingkungan sekitar (kendaraan jalan raya, kebisingan ruangan publik). |
| 3 | **Penyaringan Kanal Telepon (*Telephone Bandpass*)** | Filter *Butterworth bandpass* orde 6 dengan rentang frekuensi **300 Hz – 3400 Hz**. | Standar transmisi suara jaringan telepon lama (PSTN / 2G-3G narrowband). Seluruh energi nada rendah (< 300 Hz) dan frekuensi tinggi (> 3.4 kHz) terpotong habis. |

### 3. Bahaya Fatal: *Overconfidence* & *Strong Misleading Evidence*
- **Misleading Evidence:** Sistem salah menyimpulkan bukti (misal tersangka asli tapi diberi skor $\log \text{LR} < 0$).
- **Strong Misleading Evidence:** Sistem **sangat yakin bahwa ia benar padahal salah besar** ($|\log \text{LR}| > \log(10) \approx 2.3$, atau bahkan $\text{LR} > 100$ padahal orangnya berbeda).
- Dalam sidang pengadilan pidana, satu bukti *strong misleading evidence* dari sistem AI dapat menyebabkan orang yang tidak bersalah dipenjara.

---

## 🛠️ Apa yang Harus Dikerjakan (Hands-on Step-by-Step)

### Langkah 1: Modul Transformasi Audio (`src/mismatch.py`)
Implementasikan fungsi:
1. `truncate_audio(x, sr, target_duration_s)`: Memotong audio ke 1s, 2s, 4s.
2. `add_noise_at_snr(x, snr_db, rng)`: Menghitung energi sinyal dan menyuntikkan derau pada tingkat SNR yang presisi.
3. `telephone_filter(x, sr=16000)`: Menerapkan filter *bandpass* 300–3400 Hz menggunakan `scipy.signal.butter(..., output='sos')`.

### Langkah 2: Generate Audio Mismatched Terkontrol
- Simpan audio turunan ke folder `data/processed/<condition>/`.
- **Aturan Integritas Forensik:**
  - Setiap file hasil transformasi harus mempertahankan `source_file_id`, `speaker_id`, dan `split` aslinya.
  - Jangan mengubah audio *reference*, hanya audio *questioned* yang ditransformasikan (karena rekaman bukti yang biasanya bermasalah di lapangan).

### Langkah 3: Ekstraksi Ulang Fitur & Scoring Lintas Kondisi
Jalankan ekstraksi MFCC, LFCC, dan ECAPA untuk setiap variasi kondisi:
- `clean` (baseline)
- `duration_1s`, `duration_2s`, `duration_4s`
- `noise_snr20`, `noise_snr10`
- `telephone`

### Langkah 4: Evaluasi Tanpa Kalibrasi Ulang (Uncalibrated Domain Shift)
- Uji skor kondisi rusak menggunakan **model kalibrator clean** yang dibekukan dari Minggu 5.
- Amati dan catat:
  1. Apakah nilai $C_{llr}$ melonjak tajam melewati angka 1.0?
  2. Berapa persentase *strong misleading evidence* yang timbul pada model ECAPA dibandingkan MFCC?
  3. Apakah model fusi lebih stabil daripada model tunggal?

---

## 📋 Checklist Luaran (Deliverables) Minggu 7, 8, & 9
- [ ] Folder `data/processed/` terisi audio turunan yang rapi dan terverifikasi.
- [ ] Tabel master hasil evaluasi komprehensif: `results/metrics_all_conditions.csv`.
- [ ] Grafik perbandingan degradasi performa:
  - Grafik garis: Sumbu X = Durasi (1s, 2s, 4s, clean), Sumbu Y = $C_{llr}$.
  - Grafik garis: Sumbu X = Tingkat Derau (Clean, SNR 20, SNR 10), Sumbu Y = $C_{llr}$.
- [ ] Analisis komparatif: MFCC vs LFCC vs ECAPA pada pita sempit (*telephone*).

---

## 💬 Pertanyaan Dosen yang Harus Bisa Kamu Jawab
1. **Dosen:** *"Mengapa pada kondisi telephone bandpass, model kalibrator tidak dilatih ulang (re-calibrated) dengan data telephone?"*
   * **Jawaban:** *"Tujuan utama eksperimen ini adalah menguji ketahanan sistem saat terjadi pergeseran domain yang tidak diantisipasi (unseen mismatch). Di dunia nyata, ahli forensik sering kali tidak mengetahui secara persis parameter transmisi rekaman bukti. Mengetes kalibrator clean pada data mismatched memperlihatkan seberapa rentan sistem terhadap risiko overconfidence di kondisi luar domain."*
2. **Dosen:** *"Bagaimana performa LFCC dibandingkan MFCC saat diuji pada kondisi telepon (300-3400 Hz)?"*
   * **Jawaban:** *"LFCC menempatkan filterbank secara merata di seluruh spektrum 0–8000 Hz. Ketika sinyal di atas 3400 Hz dipotong oleh kanal telepon, hampir separuh kanal filter LFCC kehilangan energi informasi. Analisis ini membuktikan secara fisik bagaimana batas frekuensi kanal berdampak berbeda pada representasi Mel versus Linier."*
