# MINGGU 5 & 6: KALIBRASI SKOR-KE-LOGLR, METRIK FORENSIK, & FUSI

---

## 💡 Apa yang Harus Dipahami (Teori & Konsep Dasar)

### 1. Mengapa Skor Cosine 0.72 Tidak Boleh Disebut Likelihood Ratio?
- Nilai kesamaan kosinus 0.72 hanyalah angka geometris antara dua vektor di ruang matematika.
- Angka 0.72 tidak menjawab pertanyaan pengadilan: *"Berapa kali lebih mungkin bukti ini muncul jika pelakunya adalah tersangka dibanding orang lain?"*
- Untuk menjawab pertanyaan tersebut, kita membutuhkan **Score-to-LogLR Calibration**:
  - Mengubah skor kontinu menjadi nilai $\log_{e}(\text{LR})$ alami atau $\log_{10}(\text{LR})$.
  - Titik potong netral $\log \text{LR} = 0$ berarti bukti sama sekali tidak condong ke penuntut ataupun pembela.

### 2. Cara Kerja Kalibrator Regresi Logistik (Logistic Regression)
Model kalibrasi menghubungkan skor mentah $s$ dengan log-odds:
$$\log(\text{LR}) = \alpha \cdot s + \beta$$
- Parameter $\alpha$ (kemiringan/skala) dan $\beta$ (geseran/offset) dipelajari **HANYA** dari *Calibration Speakers*.
- **Koreksi Bobot Kelas Seimbang (*Equal Prior Weighting*):** Di dataset pengujian, jumlah trial impostor (non-target) biasanya jauh lebih banyak daripada target. Agar model tidak bias ke kelas mayoritas, bobot sampel target dan non-target diseimbangkan selama fitting.

### 3. Memahami Metrik Kunci Forensik: $C_{llr}$ dan $\min C_{llr}$
- **$C_{llr}$ (Log-Likelihood-Ratio Cost):**
  - Standar emas metrik forensik suara (diusulkan oleh Niko Brümmer & Johan du Preez, 2006).
  - Mengukur seberapa banyak informasi yang hilang dan penalti jika sistem memberikan LR yang salah.
  - $C_{llr} = 0$: Sistem sempurna tanpa kesalahan sama sekali.
  - $C_{llr} = 1$: Sistem tidak lebih baik daripada tidak punya bukti sama sekali (skor netral).
  - $C_{llr} > 1$: Sistem memberikan bukti menyesatkan (*misleading*).
- **$\min C_{llr}$ (Empirical Minimum $C_{llr}$):**
  - Menggunakan transformasi monotonik terbaik (*Isotonic Regression*) untuk melihat potensi batas terbaik daya pembeda (*discrimination*) sistem jika kalibrasinya sempurna.
- **Calibration Loss ($C_{llr} - \min C_{llr}$):**
  - Bagian kerugian yang murni disebabkan oleh salah skala/salah offset kalibrator, bukan kelemahan fitur.

### 4. Apa itu Score-Level Fusion?
Menggabungkan kelebihan masing-masing fitur:
$$\log(\text{LR}_{\text{fused}}) = w_1 \cdot s_{\text{MFCC}} + w_2 \cdot s_{\text{LFCC}} + w_3 \cdot s_{\text{ECAPA}} + b$$
- Jika MFCC dan ECAPA saling melengkapi (*complementary*), sistem gabungan akan menghasilkan $C_{llr}$ yang lebih rendah daripada sistem tunggal terbaik (*best single system*).

---

## 🛠️ Apa yang Harus Dikerjakan (Hands-on Step-by-Step)

### Langkah 1: Modul Kalibrasi (`src/calibration.py`)
- Buat class `LogLRCalibrator` yang mengemas `StandardScaler` dan `LogisticRegression(C=1.0)`.
- Terapkan `sample_weight` berbobot seimbang untuk menetralkan ketidakseimbangan jumlah non-target trials.
- Latih kalibrator pada `split == "calibration"`.
- Terapkan `transform` ke `split == "validation"`.
- Simpan model ke `models/calibrator_mfcc.joblib`, `models/calibrator_lfcc.joblib`, dan `models/calibrator_ecapa.joblib`.

### Langkah 2: Modul Metrik Forensik (`src/lr_metrics.py`)
Implementasikan fungsi:
1. `cllr(llr, y)`
2. `empirical_min_cllr(raw_score, y)`
3. `eer(raw_score, y)`
4. `misleading_rates(llr, y, strong_lr=10.0)`
   - *Misleading rate:* Persentase target yang dapat $\log \text{LR} < 0$ atau non-target yang dapat $\log \text{LR} > 0$.
   - *Strong misleading rate:* Persentase kesalahan fatal di mana $|\log \text{LR}| > \log(10)$ (memberikan bukti kuat yang berkebalikan dengan fakta).

### Langkah 3: Skrip Fusi Logistik Skor (`src/fusion.py`)
- Gabungkan 3 skor mentah untuk setiap `trial_id`: $[s_{\text{mfcc}}, s_{\text{lfcc}}, s_{\text{ecapa}}]$.
- Latih *Logistic Regression* dengan regularisasi $L_2$ ($C=0.3$) pada calibration set.
- Simpan hasil prediksi logLR fusi ke `scores/fused_loglr.csv`.

### Langkah 4: Visualisasi Awal (Tippett Plot & Distribusi Skor)
- Buat grafik **Tippett Plot**: kurva akumulasi kumulatif (CDF) dari $\log \text{LR}$ untuk target vs non-target.
- Simpan gambar ke `results/tippett_clean.png`.

---

## 📋 Checklist Luaran (Deliverables) Minggu 5 & 6
- [ ] File tabel hasil bersih `results/metrics_individual_clean.csv` berisi baris untuk MFCC, LFCC, dan ECAPA.
- [ ] Nilai $C_{llr}$, $\min C_{llr}$, *Calibration Loss*, dan EER terhitung untuk data validasi.
- [ ] Model fusi terlatih dan koefisien bobot tiap sistem tercatat.
- [ ] Grafik Tippett Plot bersih tersimpan dan dapat diinterpretasikan.

---

## 💬 Pertanyaan Dosen yang Harus Bisa Kamu Jawab
1. **Dosen:** *"Mengapa EER saja tidak cukup dalam evaluasi forensik?"*
   * **Jawaban:** *"EER hanya mengukur kemampuan diskriminasi (memisahkan dua kelompok) pada satu threshold titik potong optimal tertentu. Dalam hukum forensik, pengadilan tidak menggunakan threshold biner yes/no, melainkan membutuhkan nilai kekuatan bukti kontinu (Likelihood Ratio). Sistem dengan EER bagus bisa saja memiliki nilai LR yang sangat buruk dan menyesatkan jika kalibrasinya meleset (misalnya terlalu overconfident)."*
2. **Dosen:** *"Mengapa nilai bobot sampel harus seimbang saat melatih regresi logistik untuk kalibrasi?"*
   * **Jawaban:** *"Karena dalam pengujian empiris, jumlah trial non-target sengaja dibuat jauh lebih banyak untuk mengestimasi ekor distribusi impostor. Jika regresi logistik dilatih tanpa bobot penyeimbang, intercept $\beta$ akan tergeser ke arah non-target, sehingga menghasilkan probabilitas dan LR yang bias terhadap hipotesis penuntut."*
