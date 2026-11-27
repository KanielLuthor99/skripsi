# MINGGU 3 & 4: EKSTRAKSI FITUR (MFCC, LFCC, ECAPA) & RAW SCORING

---

## 💡 Apa yang Harus Dipahami (Teori & Konsep Dasar)

### 1. Apa itu Frame, Window, dan Hop?
- Audio adalah gelombang suara yang panjangnya berubah-ubah seiring waktu.
- Untuk menganalisisnya, kita memotong gelombang menjadi potongan-potongan kecil (frame):
  - **Panjang Frame (Window Length):** Biasanya 25 ms (400 sampel pada 16 kHz).
  - **Langkah Geser (Hop Length):** Biasanya 10 ms (160 sampel pada 16 kHz).
  - Pada setiap potongan kecil ini, sifat frekuensi suara dianggap relatif stasioner.

### 2. MFCC vs LFCC: Apa Perbedaannya?
- **MFCC (Mel-Frequency Cepstral Coefficients):**
  - Menggunakan filterbank segitiga yang jaraknya rapat di frekuensi rendah dan renggang di frekuensi tinggi (mengikuti kepekaan telinga manusia / skala Mel).
  - Menangkap bentuk saluran vokal pembicara (*vocal tract filter*).
- **LFCC (Linear-Frequency Cepstral Coefficients):**
  - Menggunakan filterbank segitiga dengan jarak linier seragam dari 0 hingga Nyquist (8000 Hz).
  - Memberikan perhatian yang sama besar pada frekuensi tinggi. Di ranah pemrosesan sinyal suara, pita frekuensi tinggi sering memuat detail akustik spesifik yang terabaikan oleh MFCC.

### 3. Mengapa Perlu Statistical Pooling (Mean & Std)?
- Kalimat yang diucapkan seseorang bisa panjangnya 2 detik (200 frame) atau 5 detik (500 frame).
- Agar bisa dibandingkan dengan mudah, kita merangkum matriks frame tersebut menjadi satu vektor tetap dengan menghitung:
  - **Rata-rata (*Mean*)** setiap koefisien di sepanjang waktu.
  - **Standar Deviasi (*Standard Deviation*)** setiap koefisien di sepanjang waktu.
  - Ditambah turunan pertama (**Delta**) untuk menangkap dinamika perubahan kecepatan bicara.

### 4. Apa itu Frozen ECAPA-TDNN?
- **ECAPA-TDNN (Emphasized Channel Attention, Propagation and Aggregation in Time Delay Neural Network):**
  - Salah satu arsitektur deep learning terbaik di dunia untuk pengenalan pembicara (*speaker recognition*).
  - Model yang kita gunakan sudah dilatih (*pretrained*) oleh komunitas SpeechBrain menggunakan jutaan rekaman di dataset VoxCeleb.
  - **Status Frozen:** Bobot jaringan saraf **TIDAK DIUBAH / TIDAK DILATIH ULANG**. Kita hanya memanfaatkannya sebagai ekstraktor fitur pintar (*feature extractor*) yang mengubah audio menjadi 1 vektor berukuran 192 dimensi.

### 5. Cara Menghitung Skor Kemiripan (*Scoring*)
- **Untuk ECAPA (Cosine Similarity):**
  $$\text{Score}(A, B) = \frac{\mathbf{v}_A \cdot \mathbf{v}_B}{\|\mathbf{v}_A\| \|\mathbf{v}_B\|}$$
  Nilai berkisar antara -1 (sangat berbeda) sampai +1 (sangat identik).
- **Untuk MFCC & LFCC (Negative Standardized Distance):**
  Menghitung jarak selisih kuadrat terstandarisasi (jarak Euclidean/Mahalanobis sederhana). Diberi tanda minus ($-$) agar semakin mirip suaranya, skornya semakin besar/positif.

---

## 🛠️ Apa yang Harus Dikerjakan (Hands-on Step-by-Step)

### Langkah 1: Ekstraksi MFCC (`src/spectral_features.py`)
- Resample audio ke 16 kHz mono.
- Hitung 30 koefisien MFCC + 30 delta MFCC.
- Hitung rata-rata (*mean*) dan standar deviasi (*std*) $\rightarrow$ total $30 \times 4 = 120$ dimensi fitur akustik per rekaman.
- Simpan ke `features/mfcc_features.csv`.

### Langkah 2: Ekstraksi LFCC (`src/lfcc_features.py`)
- Bangun filterbank frekuensi linier 60 kanal (0–8000 Hz) menggunakan `torchaudio`.
- Ambil 30 koefisien DCT pertama + delta + pooling mean/std.
- Simpan ke `features/lfcc_features.csv`.

### Langkah 3: Ekstraksi ECAPA-TDNN (`src/ecapa_embeddings.py`)
- Muat model resmi SpeechBrain: `speechbrain/spkrec-ecapa-voxceleb`.
- Masukkan audio 16 kHz, ekstrak embedding 192-dimensi.
- Terapkan normalisasi $L_2$ (norm = 1).
- Simpan ke format cepat `features/ecapa_embeddings.npz`.

### Langkah 4: Hitung Skor Mentah Per Trial (`src/compute_scores.py`)
- Untuk setiap speaker target di `manifests/trials.csv`:
  - Hitung rata-rata vektor dari beberapa rekaman reference-nya (**Reference Centroid**).
  - Bandingkan questioned embedding dengan reference centroid.
- Hasilkan 3 file skor mentah:
  1. `scores/mfcc_scores.csv`
  2. `scores/lfcc_scores.csv`
  3. `scores/ecapa_scores.csv`

---

## 📋 Checklist Luaran (Deliverables) Minggu 3 & 4
- [ ] Fitur MFCC terekstraksi untuk semua file tanpa nilai NaN atau infiniti.
- [ ] Fitur LFCC terekstraksi dengan filterbank linier yang diverifikasi.
- [ ] Embedding ECAPA 192-dim tersimpan dan ternormalisasi.
- [ ] Ketiga file skor memiliki jumlah baris dan urutan `trial_id` yang **100% identik**.
- [ ] Uji orientasi skor: Nilai median target trial ($H_p$) harus lebih tinggi daripada non-target trial ($H_d$).

---

## 💬 Pertanyaan Dosen yang Harus Bisa Kamu Jawab
1. **Dosen:** *"Kenapa kamu membekukan (freeze) model ECAPA-TDNN dan tidak fine-tuning pada data VCTK?"*
   * **Jawaban:** *"Sesuai dengan batasan scope penelitian dan praktik forensik, model pretrained digunakan secara zero-shot (frozen) untuk merepresentasikan kondisi di mana sistem harus mengevaluasi bukti tanpa overfitting pada domain spesifik kasus. Melatih ulang model deep learning rawan merusak generalisasi representasi speaker global."*
2. **Dosen:** *"Mengapa kamu menggunakan Reference Centroid alih-alih membandingkan satu questioned dengan satu reference secara berpasangan?"*
   * **Jawaban:** *"Dalam skenario investigasi nyata, pihak penyidik biasanya memiliki beberapa rekaman sampel suara tersangka yang diketahui (misal interogasi atau pembicaraan legal). Mengambil centroid (rata-rata) dari beberapa utterance tersangka menghasilkan estimasi profil suara pembicara yang jauh lebih stabil dan mengurangi variasi intra-speaker."*
