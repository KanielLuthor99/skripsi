# BAB I: PENDAHULUAN

**Tujuan:** Memberikan dasar alasan mengapa penelitian ini wajib dilakukan secara ilmiah dan legal forensik.

### 1.1 Latar Belakang (7 Paragraf sesuai standar FILKOM)
1. **Konteks Global:** Penggunaan rekaman suara sebagai barang bukti digital di persidangan pidana/perdata (kasus pemerasan, terorisme, penipuan telepon).
2. **Fenomena Spesifik:** Transisi pendekatan evaluasi suara dari subjektif auditori (ahli bahasa) ke objektif komputasional berbasis *Likelihood Ratio* (LR) sesuai pedoman internasional ENFSI (*European Network of Forensic Science Institutes*).
3. **Dampak Masalah:** Bahaya *misleading evidence* (bukti palsu) dan *overconfidence* di pengadilan. Jika sistem keliru mengidentifikasi suara berbeda sebagai orang yang sama ($H_p$), konsekuensinya adalah vonis keliru terhadap orang tak bersalah.
4. **Literatur Terkait:** Penggunaan representasi akustik spektral konvensional (MFCC dan LFCC) yang berbasis filterbank, dibandingkan dengan kemunculan *deep speaker‑embedding* terkini seperti ECAPA‑TDNN.
5. **Research Gap:** Belum adanya perbandingan komprehensif yang menguji sejauh mana representasi *spectral‑cepstral* vs *speaker‑embedding* mempertahankan reliabilitas kalibrasi bukti (*calibration robustness*) ketika dihadapkan pada rekaman barang bukti nyata yang mengalami *mismatch* (durasi singkat < 2 detik, derau lingkungan, kanal telepon analog, kompresi codec). Asumsi bahwa fusi multi‑fitur selalu lebih unggul juga belum teruji pada kondisi ekstrem.
6. **Solusi / Pendekatan:** Mengusulkan kerangka kerja komparatif menggunakan *calibrated log‑likelihood ratio* ($C_{llr}$), algoritma kalibrasi regresi logistik, serta pengujian ketahanan lintas skenario mismatch dan fusi multimodal.
7. **Urgensi & Arah Penelitian:** Kontribusi penelitian ini adalah memberikan rekomendasi pemilihan fitur dan batas toleransi operasional bukti suara forensik di laboratorium investigasi.

### 1.2 Rumusan Masalah
1. Apakah *raw score* dari *frozen* ECAPA‑TDNN embedding memiliki diskriminasi ($EER$, $C_{llr}^{\min}$) yang lebih baik dibandingkan *pooled* MFCC/LFCC pada kondisi *clean*?
2. Apakah sistem dengan EER terbaik juga menghasilkan $C_{llr}$ dan *calibration loss* terbaik setelah melalui proses *score‑to‑LR calibration*?
3. Seberapa besar pengaruh *mismatch* berupa durasi pendek (1–4 detik), derau (*noise*), kanal telepon, dan *codec* terhadap performa masing-masing representasi?
4. Apakah *calibrated fusion* antara bukti *spectral‑cepstral* dan *speaker‑embedding* dapat memperbaiki kekuatan bukti dibandingkan sistem tunggal terbaik, tanpa menimbulkan *overconfidence* pada kondisi *mismatch*?

### 1.3 Tujuan Penelitian
Mengevaluasi secara komparatif empat representasi akustik (MFCC, LFCC, ECAPA‑TDNN, dan fusion) dalam skenario 1‑on‑1 forensic speaker verification, serta menghasilkan pedoman praktis bagi saksi ahli digital forensik.

### 1.4 Batasan Masalah
- Dataset VCTK subset, speaker‑disjoint antara development, calibration, dan test set.
- Ekstraksi MFCC/LFCC menggunakan 30 filterbank + delta + statistical pooling (total 123 dimensi).
- Model ECAPA‑TDNN beku (pre‑trained SpeechBrain, 192 dimensi).
- Kalibrator logistik linear (parameter $w$, $b$).

### 1.5 Manfaat Penelitian
- **Teoritis:** Pengembangan metodologi forensik berbasis kalibrasi log‑likelihood ratio.
- **Praktis:** Panduan implementasi sistem verifikasi suara forensik yang transparan, reproducible, dan dapat dipertanggungjawabkan di pengadilan.

### 1.6 Sistematika Pembahasan
1. **BAB I – Pendahuluan** (latAr belakang, rumusan masalah, tujuan, batasan, manfaat, sistematika).
2. **BAB II – Landasan Kepustakaan** (kajian literatur, teori audio, model ECAPA‑TDNN, metrik forensik, kerangka pemikiran).
3. **BAB III – Metodologi Penelitian** (tipe penelitian, alur, data disjoint, skenario eksperimen, teknik analisis statistik).
4. **BAB IV – Rekayasa Persyaratan** … (lanjutan pada file *naskah_skripsi_bab4_sampai_bab7_farrel.md*).

---

# BAB II: LANDASAN KEPUSTAKAAN

**Tujuan:** Membangun fondasi teoritis dan menempatkan posisi riset di antara penelitian yang sudah ada.

### 2.1 Penelitian Terdahulu
Buat **Tabel 2.1** yang mengelompokkan studi menjadi:
1. **Spektral‑Cepstral (MFCC/LFCC)** – contoh: [Morrison et al., 2020];
2. **Deep Speaker Embedding (i‑vector, x‑vector, ECAPA‑TDNN)** – contoh: [Snyder et al., 2018];
3. **Kalibrasi LR Forensik** – contoh: [Brümmer & Doddington, 2005].
Analisis kelebihan, kelemahan, dan *research gap* yang akan dijawab.

### 2.2 Dasar Domain Audio & Forensik Suara
- Biometrik suara, anatomi vokal, saluran suara.
- Paradigma pembuktian hukum: $H_p$ (Penutur Sama) vs $H_d$ (Penutur Beda).
- Likelihood Ratio $LR = \frac{P(E|H_p)}{P(E|H_d)}$ dan skala verbal ENFSI.

### 2.3 Representasi & Pra‑proses Sinyal
- Sampling 16 kHz, framing 25 ms, hop 10 ms, window Hamming.
- MFCC: 30 Mel‑filterbank, DCT‑II, delta, statistical pooling (mean + std) → 123 dim.
- LFCC: 30 linear filterbank, prosedur serupa → 123 dim.
- ECAPA‑TDNN: arsitektur Squeeze‑Excitation, Res2Net, attentive statistics pooling → 192 dim.

### 2.4 Metode Utama & Kalibrasi
- Cosine similarity $s(\mathbf{x},\mathbf{y}) = \frac{\mathbf{x}\cdot\mathbf{y}}{\|\mathbf{x}\|\|\mathbf{y}\|}$.
- Kalibrasi log‑LR: $\text{logLR}= w\cdot s + b$ (regresi logistik).
- Fusion multivariat: $\text{logLR}_{\text{fused}} = \mathbf{w}^T\mathbf{s}+b$.

### 2.5 Evaluasi Kinerja (Metrik Forensik)
- **EER** (Equal Error Rate) – titik di ROC/DET dimana $FRR = FAR$.
- **$C_{llr}$** – biaya bukti, dekomposisi $C_{llr}=C_{llr}^{\min}+C_{llr}^{\text{cal}}$.
- **Misleading Evidence** – persentase keputusan yang memperkuat hipotesis salah.
- **Overconfidence Index** – selisih logLR dari nilai ideal.

### 2.6 Kerangka Pemikiran
Sertakan **Gambar 2.1** (Diagram Kerangka Pemikiran) yang menghubungkan masalah hukum → keterbatasan sinyal → solusi kalibrasi → keputusan persidangan.

---

# BAB III: METODOLOGI PENELITIAN

**Tujuan:** Menjelaskan protokol ilmiah agar penelitian dapat direplikasi secara objektif tanpa bias.

### 3.1 Tipe Penelitian
Eksperimental komparatif kuantitatif berbasis komputasi laboratorium.

### 3.2 Proses & Langkah Penelitian
Sertakan **Gambar 3.1** (Diagram Alir Penelitian) yang memetakan roadmap 12 minggu: persiapan data → ekstraksi fitur → scoring → kalibrasi → fusion → evaluasi.

### 3.3 Prapemrosesan & Pencegahan Leakage (Data Disjoint)
- Pembagian dataset menjadi **Development**, **Calibration**, **Test** (speaker‑disjoint).
- Dokumentasi di `manifests/speaker_split.csv`.
- Sertakan **Tabel 3.1** berisi ID penutur, jumlah utterance, dan jumlah trial target/non‑target.

### 3.4 Metode & Model yang Diuji
1. **MFCC Pipeline** – ekstraksi 123‑dim → cosine scoring.
2. **LFCC Pipeline** – ekstraksi 123‑dim → cosine scoring.
3. **ECAPA‑TDNN Pipeline** – embedding 192‑dim → cosine scoring.
4. **Fusion Pipeline** – logistic regression pada ketiga skor (total 438‑dim evidence).

### 3.5 Rancangan Skenario Eksperimen
| Eksperimen | Kondisi |
|-----------|----------|
| 1. Baseline Clean | Audio 16 kHz, tanpa degradasi |
| 2. Duration Mismatch | Potong menjadi 1 s, 2 s, 4 s |
| 3. Noise Mismatch | Tambah Gaussian noise SNR 20 dB & 10 dB |
| 4. Channel Mismatch | Band‑pass 300‑3400 Hz (telepon) |
| 5. Codec Mismatch | Kuantisasi 8‑bit PCM |

### 3.6 Teknik Analisis & Validasi Statistik
- Hitung $C_{llr}$, $C_{llr}^{\min}$, $C_{llr}^{\text{cal}}$, EER untuk tiap kondisi.
- **Bootstrap Resampling** (1000 iterasi) untuk 95 % CI.
- Uji signifikansi non‑parametrik (paired‑bootstrap) antara sistem.

---

*Lanjutan naskah Bab 4‑7 dapat dilihat pada file **naskah_skripsi_bab4_sampai_bab7_farrel.md**.*