# MINGGU 1 & 2: FONDASI LINGKUNGAN, AUDIT DATA, DAN PROTOKOL TRIAL

---

## 💡 Apa yang Harus Dipahami (Teori & Konsep Dasar)

### 1. Mengapa Kita Menggunakan Dataset VCTK?
- **VCTK Corpus (Voice Cloning Toolkit):** Dataset rekaman suara penutur bahasa Inggris dengan berbagai variasi aksen (Skotlandia, Inggris, Irlandia, Amerika, dll.) yang direkam di ruang kedap suara (*clean/anechoic chamber*).
- Menyediakan ~109 pembicara dengan masing-masing ~400 kalimat. Ini sangat ideal untuk membentuk:
  1. **Reference recordings:** Beberapa kalimat untuk mengenali profil pembicara (tersangka).
  2. **Questioned recordings:** Kalimat-kalimat terpisah sebagai bahan uji barang bukti.

### 2. Aturan Emas Forensik: *Speaker-Disjoint Split*
- **TIDAK BOLEH** ada pembicara yang muncul di data pelatihan/pengembangan sekaligus di data evaluasi validasi!
- Jika satu orang yang sama suaranya dipakai untuk melatih model lalu diuji pada orang yang sama, hasil akurasi menjadi palsu (*data leakage* / bocor).
- Pembagian 3 kelompok pembicara:
  - **Development Speakers (~50–60 speaker):** Dipakai untuk eksplorasi statistik dasar.
  - **Calibration Speakers (~18–22 speaker):** Khusus dipakai untuk melatih skala pengubah skor mentah menjadi Log-Likelihood Ratio ($\log \text{LR}$) dan bobot fusi.
  - **Independent Validation Speakers (Sisa speaker, ~25–35 speaker):** Benar-benar "orang asing" yang belum pernah dilihat model kalibrasi sama sekali. Di sinilah nilai $C_{llr}$ sesungguhnya dihitung.

### 3. Bagaimana Pengujian (Trial) Dibentuk?
Setiap pengujian membandingkan 1 rekaman bukti (*questioned*) dengan 1 model pembicara tersangka (*reference*):
- **Target Trial (Label = 1):** Questioned dari Pembicara A diuji terhadap Reference Pembicara A.
- **Non-Target / Impostor Trial (Label = 0):** Questioned dari Pembicara A diuji terhadap Reference Pembicara B, C, D (orang lain dalam kelompok gender/populasi yang sama).

---

## 🛠️ Apa yang Harus Dikerjakan (Hands-on Step-by-Step)

### Langkah 1: Setup Environment Python
Pastikan Python 3.10 atau 3.11 terinstal. Buat environment terisolasi:
```powershell
# Jalankan di terminal PowerShell:
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install numpy pandas scipy scikit-learn librosa soundfile matplotlib pyyaml tqdm joblib torch torchaudio speechbrain
```

### Langkah 2: Menyiapkan Modul Reproducibility
Memastikan semua *random seed* terkunci sehingga eksperimen selalu menghasilkan angka yang sama persis saat diulang.
File: `src/reproducibility.py`.

### Langkah 3: Menyiapkan Dataset Audio VCTK
- Unduh VCTK Corpus v0.92 (atau subset wav48/wav16).
- Letakkan di folder: `data/raw/VCTK-Corpus-0.92/wav48_silence_trimmed/` (atau link symlink/folder lokal Anda).
- *Catatan praktis:* Jika download data penuh memakan kuota/waktu, kita dapat memulai dengan subset 10–20 speaker terlebih dahulu untuk verifikasi alur kode.

### Langkah 4: Menjalankan Audit & Pembuatan Manifest
Jalankan skrip pembagi speaker (`src/build_manifest.py`):
1. Memindai semua file audio `.flac` / `.wav`.
2. Menyaring file yang terlalu pendek (< 1 detik).
3. Membagi daftar speaker menjadi: `development`, `calibration`, dan `validation`.
4. Menyimpan tabel `manifests/utterances.csv` dan `manifests/speaker_split.csv`.

### Langkah 5: Membentuk Daftar Pengujian (`manifests/trials.csv`)
Jalankan skrip pembentuk trial (`src/make_trials.py`):
1. Mengambil 3–5 utterance per speaker sebagai *reference model*.
2. Utterance sisanya menjadi *questioned recording*.
3. Untuk setiap questioned, bentuk 1 target trial dan 5–10 impostor trials acak dari speaker lain di split yang sama.

---

## 📋 Checklist Luaran (Deliverables) Minggu 1 & 2
- [ ] Virtual environment Python aktif dengan semua library terinstal.
- [ ] `manifests/speaker_split.csv` berisi daftar speaker dan status split-nya.
- [ ] Uji assertion: Pastikan tidak ada `speaker_id` yang muncul di lebih dari 1 split.
- [ ] `manifests/trials.csv` terbentuk dengan kolom:
  `trial_id`, `split`, `questioned_id`, `questioned_speaker`, `reference_speaker`, `target`, `condition`.

---

## 💬 Pertanyaan Dosen yang Harus Bisa Kamu Jawab
1. **Dosen:** *"Kenapa kamu memisahkan speaker ke dalam 3 kelompok (dev, cal, val) dan bukan langsung 80% train 20% test biasa?"*
   * **Jawaban:** *"Dalam kerangka evaluasi forensik, model evaluasi bukti harus diuji pada pembicara independen yang sama sekali tidak pernah didengar saat fase kalibrasi (speaker-disjoint). Set kalibrasi berfungsi melatih pemetaan skor ke log-LR, sedangkan set validasi independen menguji reliabilitas nilai LR tersebut tanpa bias."*
2. **Dosen:** *"Bagaimana kamu memastikan tidak ada data leakage?"*
   * **Jawaban:** *"Pemisahan data dilakukan pada level identitas speaker (`speaker_id`), bukan pada level file rekaman. Selain itu, rekaman yang dijadikan model reference dipisahkan secara ketat dari rekaman questioned."*
