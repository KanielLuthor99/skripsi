# DATASET REPLACEMENT PLAN
## Perencanaan Penggantian Dataset untuk Forensic Voice Comparison

**Tanggal:** 2026-11-24  
**Versi:** 2.0 (revisi dari v1.0 berdasarkan koreksi user)  
**Berdasarkan:** AUDIO_AUTHENTICITY_REPORT.md  
**Status:** Perencanaan — belum ada dataset yang diunduh atau dimodifikasi

---

## Bagian 1: Koreksi Inkonsistensi Laporan Lama

### 1.1 Hitungan Ulang Berdasarkan Manifest

Manifest `manifests/utterances.csv` diverifikasi menggunakan Python:

| Metrik | Nilai Terverifikasi |
|---|---|
| Total baris utterance | **64** |
| Total speaker unik | **14** |
| Split development | **35 utterance** |
| Split calibration | **7 utterance** |
| Split validation | **22 utterance** |

**Distribusi per speaker:**

| Speaker | Split | Utt | Status Keaslian |
|---|---|---|---|
| id10001_AJ_Buckley | development | 5 | ⚠️ LIKELY SYNTHETIC |
| id10002_AR_Rahman | development | 5 | ⚠️ LIKELY SYNTHETIC |
| id10003_Aamir_Khan | development | 5 | ⚠️ LIKELY SYNTHETIC |
| id10004_Aaron_Tveit | calibration | 5 | ⚠️ LIKELY SYNTHETIC |
| id10005_Aaron_Yoo | validation | 5 | ⚠️ LIKELY SYNTHETIC |
| id10006_Abbie_Cornish | validation | 5 | ❓ UNKNOWN |
| id10007_Abigail_Breslin | development | 5 | ⚠️ LIKELY SYNTHETIC |
| id10008_Abigail_Spencer | validation | 5 | ❓ UNKNOWN |
| id10009_Adam_Beach | development | 5 | ⚠️ LIKELY SYNTHETIC |
| id10010_Adam_Brody | development | 5 | ❓ UNKNOWN |
| p001 | validation | 2 | ⛔ PROVEN SYNTHETIC |
| p002 | calibration | 2 | ⛔ PROVEN SYNTHETIC |
| spk1 | development | 5 | ❓ UNKNOWN |
| spk2 | validation | 5 | ⚠️ LIKELY SYNTHETIC |
| **TOTAL** | | **64** | 0 VERIFIED REAL |

**Ringkasan per kategori:**

| Kategori | Jumlah File | Dasar Klasifikasi |
|---|---|---|
| ⛔ PROVEN SYNTHETIC | 4 | Bukti kode langsung (`create_sample_audio.py::create_demo_dataset()`), F0 hardcode terdeteksi |
| ⚠️ LIKELY SYNTHETIC | 40 | Karakteristik waveform (SE < 5 bit, HP > 0.85, SF rendah, ukuran identik, dibuat dalam 1 menit) |
| ❓ UNKNOWN | 20 | Tidak ada bukti provenance; waveform ambiguous |
| ✅ VERIFIED REAL | 0 | — |

### 1.2 Koreksi dari Laporan Sebelumnya

| Poin | Laporan Lama | Koreksi v2.0 |
|---|---|---|
| Jumlah PROVEN SYNTHETIC | Tidak dibedakan dari LIKELY | ✅ Dipisahkan: 4 PROVEN + 40 LIKELY = 44 total synthetic-tier |
| Jumlah UNKNOWN | Disebut "9 file" di satu tempat, "20" di tempat lain | ✅ Digunakan angka **20 UNKNOWN** (konservatif; tidak menyatakan sintetis tanpa bukti provenance langsung) |
| Total speaker | 14 | ✅ Benar: 14 speaker unik |
| Total utterance | 64 | ✅ Benar: 64 baris di manifest |

> [!NOTE] Klasifikasi LIKELY SYNTHETIC berbeda dengan PROVEN SYNTHETIC. File LIKELY SYNTHETIC diklasifikasikan berdasarkan karakteristik waveform teknis, bukan bukti kode. Klasifikasi ini tidak dapat dijadikan klaim definitif tanpa investigasi provenance lebih lanjut. Angka yang digunakan untuk pelaporan adalah **44 synthetic-tier + 20 UNKNOWN**.

---

## Bagian 2: Evaluasi VoxCeleb1 Test Set untuk Split 3-Way

### 2.1 Spesifikasi VoxCeleb1

**Sumber resmi:** https://www.robots.ox.ac.uk/~vgg/data/voxceleb/vox1.html  
**Paper:** Nagrani, A., Chung, J.S., & Zisserman, A. (2017). VoxCeleb: A Large-Scale Speaker Identification Dataset. INTERSPEECH 2017.

| Spesifikasi | Detail |
|---|---|
| **Jumlah speaker** | 1.251 selebriti (690 pria, 563 wanita) |
| **Jumlah utterance** | ~153.516 klip audio |
| **Total durasi** | ~352 jam |
| **Rata-rata utt/speaker** | ~122 klip per speaker |
| **Durasi per klip** | Min ~3.96 s, Max ~144.92 s, Rata-rata ~8.2 s |
| **Sample rate** | 16 kHz |
| **Format** | WAV (setelah konversi dari m4a), Mono, 16-bit |
| **Kondisi perekaman** | *In-the-wild* — YouTube interviews, talk shows, press conferences. Mengandung background noise, reverb, channel variation |
| **Verifikasi pipeline** | VGG-16 (pengenalan wajah) + SyncNet (audio-visual sync) |
| **Metadata speaker** | ID speaker, nama selebriti, gender, kebangsaan |
| **Split standar Oxford** | Dev (1.211 spk, ~108.000 utt) + Test-O/E/H (berbasis 40 speaker) |
| **Lisensi** | Creative Commons Attribution 4.0 (CC BY 4.0) |
| **Cara akses** | Registrasi di website Oxford → download link via email |
| **Checksum resmi** | MD5 tersedia per file zip di website resmi |
| **Ukuran download** | Dev ~32 GB + Test ~2.4 GB |

### 2.2 Kelayakan Test Set (40 Speaker) untuk Split 3-Way

**Masalah yang diidentifikasi:**

| Masalah | Penjelasan |
|---|---|
| **Jumlah speaker sangat terbatas** | Test set resmi hanya 40 speaker. Pembagian 3-way (misalnya 15/13/12) menghasilkan setiap split dengan ≤ 15 speaker. |
| **Trial pairs terlalu sedikit untuk calibration** | Dengan 13 speaker calibration dan 8 utt per speaker: genuine = 13 × C(8,2) = 364; impostor speaker pairs = C(13,2) = 78 → total impostor trials ~78–156 bergantung k. Ini di ambang batas minimum. |
| **Overlap dengan training ECAPA-TDNN** | Model `spkrec-ecapa-voxceleb` dari SpeechBrain dilatih pada VoxCeleb1 dev + VoxCeleb2. Jika menggunakan test set resmi, speaker dalam test set tidak termasuk dalam training (aman). Namun jika mengambil dari dev set, ada risiko **informasi speaker bocor** ke model pretrained. |
| **Custom split ≠ protokol benchmark resmi** | Memecah test set resmi menjadi subset dev/cal/val membuat hasil **tidak dapat dibandingkan** langsung dengan paper lain yang menggunakan protokol VoxCeleb1-O/E/H. Ini harus dijelaskan secara eksplisit dalam laporan. |
| **Generalisasi terbatas** | 40 speaker untuk 3 split menghasilkan setiap split dengan ~13 speaker — terlalu sedikit untuk estimasi LR calibration yang dapat dipercaya secara statistik. |

**Kesimpulan evaluasi test set:** Test set VoxCeleb1 (40 speaker) **tidak disarankan** sebagai satu-satunya sumber untuk split 3-way. Jumlah speaker yang sangat terbatas membuat estimasi LR calibration tidak stabil.

**Alternatif VoxCeleb1 yang lebih layak:** Gunakan subset dari **dev set** (1.211 speaker) dengan eliminasi speaker yang diketahui tumpang tindih dengan training ECAPA. Pilih misalnya 60 speaker (30 dev / 15 cal / 15 val), sehingga setiap split memiliki trial pairs yang memadai.

---

## Bagian 3: Perbandingan Dataset Resmi

### 3.1 VCTK Corpus

**Sumber resmi:** https://datashare.ed.ac.uk/handle/10283/3443  
**DOI:** 10.7488/ds/2645  
**Institution:** Centre for Speech Technology Research (CSTR), University of Edinburgh

| Spesifikasi | Detail |
|---|---|
| **Jumlah speaker** | 110 pembicara (berbagai aksen Inggris) |
| **Jumlah utterance** | ~44.000 klip (~400 kalimat per speaker) |
| **Total durasi** | ~44 jam |
| **Rata-rata utt/speaker** | ~400 kalimat |
| **Durasi per klip** | ~2–6 detik per kalimat (kalimat koran) |
| **Sample rate** | 48 kHz (original), tersedia versi downsampled 16 kHz |
| **Format** | FLAC/WAV, Mono |
| **Kondisi perekaman** | Hemi-anechoic chamber, studio professional (DPA 4035, Sennheiser MKH 800) — kondisi terkontrol |
| **Konten rekaman** | Kalimat koran (*The Herald*), Rainbow Passage (sama semua speaker), elicitation paragraph |
| **Metadata speaker** | ID speaker (p225–p376), gender, aksen, umur |
| **Split standar** | Tidak ada split resmi; peneliti mendefinisikan sendiri |
| **Lisensi** | ODC-By (Open Data Commons Attribution License) |
| **Cara akses** | Download langsung dari Edinburgh DataShare (tanpa registrasi) |
| **Checksum resmi** | Tidak tersedia secara resmi; verifikasi via jumlah file dan struktur direktori |
| **Ukuran download** | ~11 GB (wav48_silence_trimmed) |

### 3.2 Tabel Perbandingan Langsung

| Kriteria | VoxCeleb1 (dev subset) | VCTK |
|---|---|---|
| Jumlah speaker tersedia | ✅ 1.211 (dev) | ⚠️ 110 |
| Jumlah utterance | ✅ ~108.000 | ✅ ~44.000 |
| Durasi total | ✅ ~350 jam | ⚠️ ~44 jam |
| Sample rate | ✅ 16 kHz (native) | ⚠️ 48 kHz (perlu downsample ke 16 kHz) |
| Kondisi rekaman | ⚠️ In-the-wild (noisy) | ✅ Studio terkontrol |
| Speaker verification benchmark | ✅ Standar utama | ⚠️ Bukan benchmark utama |
| Metadata gender/nationality | ✅ Tersedia | ✅ Tersedia (gender, aksen, umur) |
| Lisensi akademik | ✅ CC BY 4.0 | ✅ ODC-By |
| Kemudahan download | ⚠️ Perlu registrasi | ✅ Langsung tanpa registrasi |
| Checksum resmi per file | ✅ MD5 tersedia | ⚠️ Tidak ada MD5 resmi |
| Ukuran download | ⚠️ ~32 GB (dev) | ✅ ~11 GB |
| Noise mismatch experiments | ✅ Alami (in-the-wild) | ⚠️ Harus disimulasi |
| Risiko overlap dengan ECAPA pretrained | ⚠️ Ada (perlu eliminasi speaker) | ✅ Distribusi berbeda — lebih aman |
| Tersedia versi device-recorded | ⚠️ Tidak ada resmi | ✅ DR-VCTK di Zenodo |

---

## Bagian 4: Rekomendasi Dataset

### 4.1 Rekomendasi Utama: **VCTK Corpus v0.92**

Alasan utama:

1. **Tersedia langsung tanpa registrasi** — tidak ada hambatan akses, dapat segera diunduh
2. **110 speaker cukup untuk split 3-way** yang bermakna secara statistik (misalnya 55 dev / 28 cal / 27 val)
3. **Rekaman studio berkualitas tinggi** — baseline jelas, tidak ada confounding dari noise kanal
4. **Distribusi audio BERBEDA dari training data ECAPA-TDNN** → evaluasi lebih objektif, tidak ada in-domain bias dari pretrained model
5. **Semua speaker membaca teks yang sama** (Rainbow Passage) → konstruksi genuine/impostor trial lebih terkontrol
6. **DOI resmi tersedia** → dapat dikutip dalam skripsi dengan provenance yang jelas
7. **Ukuran lebih kecil** (~11 GB) → lebih mudah dikelola dalam lingkungan penelitian

**Keterbatasan yang harus diakui dalam laporan:**
- Kondisi studio berbeda dari kondisi forensik nyata (in-the-wild)
- Mismatch experiments perlu disimulasi (augmentasi noise/codec)
- VCTK bukan benchmark speaker verification utama — perbandingan literatur terbatas

### 4.2 Alternatif: **VoxCeleb1 dev subset**

Gunakan jika:
- VoxCeleb1 registrasi berhasil
- Diperlukan perbandingan langsung dengan literatur benchmark
- Mismatch experiments alami (channel/noise) diprioritaskan

Syarat: eliminasi speaker yang termasuk dalam training set ECAPA-TDNN sebelum split (daftar ID speaker yang digunakan untuk training dapat diperiksa dari konfigurasi SpeechBrain).

---

## Bagian 5: Rancangan Dataset Penelitian

### 5.1 Jumlah Speaker yang Disarankan (VCTK)

Berdasarkan literature forensik voice comparison (Morrison et al., 2016; Gonzalez-Rodriguez, 2007):

| Split | Fungsi | Rekomendasi Speaker | Utterance per Speaker | Genuine Pairs | Impostor Pairs |
|---|---|---|---|---|---|
| Development | Membangun/training sistem, tuning hyperparameter | **55 speaker** | 8 | 55 × C(8,2) = 1.540 | C(55,2) × k |
| Calibration | Kalibrasi LR, estimasi prior | **28 speaker** | 8 | 28 × 28 = 784 | C(28,2) × k |
| Validation | Evaluasi akhir yang tidak disentuh selama development | **27 speaker** | 8 | 27 × 28 = 756 | C(27,2) × k |
| **Total** | | **110 speaker** | **8** | **~3.080** | variabel per k |

> [!NOTE] k adalah jumlah utterance pairs per speaker pair untuk impostor trials. Disarankan k=2 agar rasio genuine:impostor ≈ 1:1 untuk calibration.

### 5.2 Spesifikasi Minimum Audio

| Parameter | Spesifikasi |
|---|---|
| Sample rate | 16.000 Hz |
| Bit depth | 16-bit |
| Channels | Mono |
| Durasi per utterance | ≥ 3 detik (lebih disukai 5–10 detik) |
| Format output | WAV (PCM 16-bit) |

---

## Bagian 6: Rancangan Struktur Folder

```
data/
├── raw/
│   ├── vctk/                         # Dataset baru
│   │   ├── dev/                      # Speaker development set
│   │   │   ├── p225/
│   │   │   │   ├── p225_001.wav
│   │   │   │   └── ...
│   │   │   └── ...
│   │   ├── cal/                      # Speaker calibration set
│   │   │   └── ...
│   │   └── val/                      # Speaker validation set
│   │       └── ...
│   └── [dataset_lama]/               # Arsip lama, tidak dihapus
│       ├── real_samples/
│       └── demo_samples/
├── processed/                        # Jika ada preprocessing
└── ...

manifests/
├── utterances.csv                    # Manifest lama (tidak diubah)
├── speaker_split.csv                 # Split lama (tidak diubah)
├── utterances_v2.csv                 # Manifest baru (tidak menimpa lama)
├── speaker_split_v2.csv
├── trial_pairs_dev.csv               # Genuine + impostor pairs untuk development
├── trial_pairs_cal.csv
└── trial_pairs_val.csv

features/                             # Fitur yang diekstraksi
├── v2/
│   ├── mfcc_features.npz
│   ├── lfcc_features.npz
│   └── ecapa_embeddings.npz

results/
├── [lama]/                           # Hasil eksperimen lama (tidak dihapus)
└── real_experiment_v2/              # Semua hasil baru
```

---

## Bagian 7: Rancangan Manifest

### 7.1 `manifests/utterances_v2.csv`

```
utt_id,speaker_id,path,duration_s,sample_rate,channels,split,dataset_source,source_verified
vctk_p225_001,p225,data/raw/vctk/dev/p225/p225_001.wav,4.21,16000,1,development,VCTK-0.92,STRUCTURE_VERIFIED
vctk_p225_002,p225,data/raw/vctk/dev/p225/p225_002.wav,3.87,16000,1,development,VCTK-0.92,STRUCTURE_VERIFIED
...
```

**Kolom tambahan dibanding manifest lama:**
- `dataset_source` — nama dataset asal (VCTK-0.92 / VoxCeleb1)
- `source_verified` — status verifikasi integritas (MD5_VERIFIED / STRUCTURE_VERIFIED / WAVEFORM_CHECKED / UNVERIFIED)

### 7.2 `manifests/speaker_split_v2.csv`

```
speaker_id,split,num_utterances,gender,accent,dataset_source
p225,development,8,F,southern_english,VCTK-0.92
p226,development,8,M,southern_english,VCTK-0.92
...
```

### 7.3 `manifests/trial_pairs_cal.csv`

```
trial_id,utt_id_1,utt_id_2,speaker_id_1,speaker_id_2,label,split
trial_0001,vctk_p225_001,vctk_p225_002,p225,p225,1,calibration
trial_0002,vctk_p225_001,vctk_p226_001,p225,p226,0,calibration
...
```

**Kolom:**
- `label` = 1 untuk genuine (same speaker), 0 untuk impostor (different speaker)

---

## Bagian 8: Rancangan Speaker Split Tanpa Leakage

### 8.1 Prinsip Pembagian

> [!IMPORTANT] Speaker-disjoint split wajib dipatuhi: satu speaker **tidak boleh** muncul di lebih dari satu split (development / calibration / validation). Ini mencegah leakage informasi speaker ke set evaluasi.

### 8.2 Langkah Pembagian

```
1. Daftarkan semua speaker yang tersedia dari VCTK (p225–p376, cek yang ada)
2. Filter speaker dengan ≥ 8 utterance yang memenuhi kualitas minimum
3. Acak urutan speaker (dengan seed = 2026 untuk reprodusibilitas)
4. Tetapkan pembagian:
   - Development: 50% speaker
   - Calibration: 25% speaker
   - Validation: 25% speaker
5. Verifikasi: tidak ada speaker_id yang muncul di lebih dari satu split
6. Verifikasi: jumlah utterance per split cukup untuk membentuk trial pairs
```

### 8.3 Bootstrap Speaker-Stratified

> [!IMPORTANT] Bootstrap harus menggunakan unit resampling **speaker**, bukan trial individual. Resampling per trial melanggar asumsi independensi (trial dari speaker yang sama berkorelasi).

**Prosedur:**
```
1. Tentukan unit bootstrap = speaker (bukan trial)
2. Untuk setiap iterasi (n=1000):
   a. Resample speaker dengan replacement
   b. Hitung ulang semua trial pairs dari speaker yang ter-resample
   c. Hitung metrik (EER, Cllr, minDCF)
3. Hitung confidence interval dari distribusi 1000 iterasi
4. Laporkan CI sebagai [2.5th percentile, 97.5th percentile]
```

---

## Bagian 9: Prosedur Verifikasi Dataset

### 9.1 VCTK — Prosedur Verifikasi

```
Langkah 1: Download
  - URL resmi: https://datashare.ed.ac.uk/handle/10283/3443
  - Download: VCTK-Corpus-0.92.zip (~10.9 GB) atau wav48_silence_trimmed.zip
  - Tidak perlu registrasi

Langkah 2: Verifikasi integritas (tanpa MD5 resmi)
  - Hitung total file: should be ~44.000 audio files
  - Verifikasi jumlah speaker subfolder: should be 110 (p225 sampai p376)
  - Test ekstraksi: pastikan tidak ada "CRC error" saat unzip
  - Spot-check: buka 5 file acak dan dengarkan — pastikan terdengar suara manusia nyata

Langkah 3: Verifikasi kualitas audio
  - Sample rate: 48 kHz (wav48/) atau 22.05 kHz (wav22/)
  - Downsample ke 16 kHz menggunakan librosa atau ffmpeg
  - Pastikan tidak ada file kosong (0 byte) atau durasi <1 detik

Langkah 4: Dokumentasi
  - Catat DOI: 10.7488/ds/2645, versi 0.92
  - Screenshot halaman download sebagai bukti akses resmi
  - Hitung dan catat jumlah file per speaker sebagai baseline verifikasi
  - Simpan di: results/real_experiment_v2/DATASET_PROVENANCE.md
```

### 9.2 VoxCeleb1 (jika digunakan) — Prosedur Verifikasi

```
Langkah 1: Registrasi
  - Kunjungi: https://www.robots.ox.ac.uk/~vgg/data/voxceleb/vox1.html
  - Isi form registrasi → terima link download via email
  - JANGAN gunakan mirror tidak resmi (HuggingFace, dsb.) tanpa verifikasi

Langkah 2: Download
  - Download: vox1_dev_wav.zip (~32 GB) untuk dev subset
  - Simpan link download email sebagai bukti akses resmi

Langkah 3: Verifikasi MD5
  - Website Oxford menyediakan MD5 checksum per file zip
  - Jalankan: (Get-FileHash -Algorithm MD5 vox1_dev_wav.zip).Hash
  - Bandingkan dengan MD5 di website resmi
  - Jangan lanjutkan jika hash tidak cocok

Langkah 4: Ekstraksi dan struktur check
  - Extract zip → folder 'dev/aac/' berisi subfolder per speaker
  - Verifikasi jumlah speaker: should be ~1.211

Langkah 5: Konversi WAV (dari m4a/aac)
  - ffmpeg -i input.m4a -ar 16000 -ac 1 -c:a pcm_s16le output.wav
  - Verifikasi hasil: sr=16000, channel=1, bit=16

Langkah 6: Eliminasi speaker overlap ECAPA
  - Periksa daftar speaker training ECAPA-TDNN dari konfigurasi SpeechBrain
  - Hapus (dari pilihan subset) speaker yang ada di training set
```

### 9.3 Verifikasi Waveform (Teknis)

Setelah download, jalankan `scripts/audio_authenticity_analysis.py` pada subsample 10% file acak:

```
Kriteria LULUS untuk rekaman nyata:
  - Spectral Entropy (SE) > 7.0 bit untuk ≥ 90% file
  - Harmonic Purity (HP) < 0.65 untuk ≥ 85% file
  - Spectral Flatness (SF) > 0.05 untuk ≥ 80% file
  - Tidak ada file dengan ukuran identik persis antar speaker berbeda

Jika kriteria tidak terpenuhi: STOP dan laporkan sebelum melanjutkan.
```

---

## Bagian 10: Risiko dan Keterbatasan

| Risiko | Tingkat | Mitigasi |
|---|---|---|
| Download 11 GB (VCTK) butuh waktu dan storage | Sedang | Unduh ke drive dengan ≥ 20 GB kosong; estimasi waktu ~1–3 jam |
| Tidak ada MD5 resmi untuk VCTK | Sedang | Verifikasi via jumlah file + spot-check waveform |
| Format wav48 (48 kHz) perlu downsampling | Rendah | Gunakan librosa.load(sr=16000) atau ffmpeg |
| ECAPA in-domain bias (VCTK berbeda distribusi) | Rendah-Sedang | Ini justru lebih objektif; dokumentasikan dalam laporan bahwa evaluasi bersifat cross-corpus |
| Jumlah trial pairs untuk calibration | Rendah | Dengan 28 speaker × 8 utt: 784 genuine + ~756 impostor → memadai |
| Registrasi VoxCeleb1 memakan waktu lama | Sedang | Gunakan VCTK terlebih dahulu; mulai registrasi VoxCeleb paralel |
| Mismatch experiments memerlukan simulasi (VCTK) | Sedang | DR-VCTK di Zenodo menyediakan versi device-recorded dari speaker yang sama |

### 10.1 Keterbatasan Metodologis

1. **Dataset VCTK adalah rekaman studio** — kondisi berbeda dari kondisi forensik nyata (in-the-wild). Ini harus diakui sebagai limitasi penelitian.
2. **ECAPA-TDNN dilatih pada VoxCeleb** — menggunakan VCTK (distribusi berbeda) untuk evaluasi memberikan cross-corpus evaluation yang lebih objektif, tetapi hasil mungkin lebih rendah dari benchmark VoxCeleb1.
3. **Jumlah speaker moderat** (110 speaker) — kalibrasi LR dengan 28 speaker (calibration) menghasilkan ~780 genuine trials. Ini cukup, namun laporkan confidence interval via bootstrap speaker-stratified.
4. **Tidak ada ground-truth kondisi kanal** di VCTK clean — mismatch experiments perlu menggunakan DR-VCTK atau augmentasi sintetis (noise, codec).

---

## Bagian 11: Langkah Implementasi Berikutnya

### 11.1 Urutan Prioritas

```
[P0] PERSETUJUAN DATASET
  □ Pengguna memilih dataset: VCTK (rekomendasi) atau VoxCeleb1 dev subset

[P1] AKUISISI DATASET (belum dijalankan — perlu persetujuan)
  □ Jika VCTK:
      □ Download VCTK-Corpus-0.92.zip dari Edinburgh DataShare
      □ Verifikasi jumlah file dan struktur direktori
      □ Downsample 48 kHz → 16 kHz (ffmpeg atau librosa)
  □ Jika VoxCeleb1:
      □ Registrasi di website Oxford
      □ Download subset dev (pilih 60 speaker)
      □ Verifikasi MD5 resmi
      □ Konversi aac/m4a → WAV 16 kHz

[P2] VERIFIKASI KEASLIAN
  □ Jalankan audio_authenticity_analysis.py pada dataset baru (subsample 10%)
  □ Pastikan SE > 7.0 bit, HP < 0.65

[P3] PEMBANGUNAN MANIFEST BARU
  □ Build utterances_v2.csv dengan kolom source_verified
  □ Build speaker_split_v2.csv (seed=2026)
  □ Build trial_pairs_*.csv untuk masing-masing split

[P4] EKSTRAKSI FITUR
  □ Jalankan extract_all_mfcc.py → NPZ
  □ Jalankan extract_all_lfcc.py → NPZ
  □ Jalankan extract_all_ecapa.py → NPZ
  □ Verifikasi dimensi: MFCC=123, LFCC=123, ECAPA=192

[P5] SCORING & CALIBRATION
  □ Hitung cosine similarity ECAPA antar trial pairs
  □ Hitung distance MFCC/LFCC antar trial pairs
  □ Kalibrasi LR dengan calibration set
  □ Evaluasi pada validation set

[P6] BOOTSTRAP SPEAKER-STRATIFIED
  □ n=1000 iterasi, unit resampling = speaker
  □ Hitung CI untuk EER, Cllr, minDCF

[P7] LAPORAN AKHIR
  □ Hasilkan FINAL_DATASET_AUDIT_v2.md
  □ Hasilkan semua CSV di results/real_experiment_v2/
```

### 11.2 File yang Tidak Boleh Dihapus

| File/Folder | Alasan Dipertahankan |
|---|---|
| `data/raw/real_samples/` | Arsip untuk perbandingan dan audit historical |
| `data/raw/demo_samples/` | Arsip; jangan jadikan dataset penelitian |
| `manifests/utterances.csv` | Manifest lama; buat versi baru `utterances_v2.csv` |
| `results/` lama | Arsip baseline eksperimen lama |
| `src/pipeline_runner.py` lama | Arsip arsitektur pipeline |

### 11.3 File yang Perlu Dibuat Baru

| File | Keterangan |
|---|---|
| `scripts/download_vctk_subset.py` | Script download + konversi (dibuat setelah akses dataset dikonfirmasi) |
| `scripts/build_trial_pairs.py` | Pembuat trial pairs genuine/impostor dari manifest |
| `manifests/utterances_v2.csv` | Manifest baru dengan kolom provenance |
| `manifests/trial_pairs_*.csv` | Trial pairs per split |
| `results/real_experiment_v2/DATASET_PROVENANCE.md` | Dokumentasi resmi asal-usul dataset |

---

## Kesimpulan

| Item | Rekomendasi |
|---|---|
| **Dataset utama** | VCTK Corpus v0.92 (110 speaker, ~11 GB, DOI: 10.7488/ds/2645) |
| **Dataset cadangan** | VoxCeleb1 dev subset (60 speaker dari 1.211, perlu registrasi) |
| **Jumlah speaker** | 110 speaker (55 dev / 28 cal / 27 val) untuk VCTK |
| **Utterance per speaker** | Minimum 8, target 10 |
| **Verifikasi** | Struktur direktori + waveform analysis (VCTK); MD5 resmi (VoxCeleb1) |
| **Split method** | Speaker-disjoint, deterministik dengan random seed = 2026 |
| **Bootstrap** | Speaker-stratified, n=1000, unit = speaker |
| **Langkah pertama** | Konfirmasi pilihan dataset → download → verifikasi keaslian |

---

*Dokumen ini adalah rencana versi 2.0 — belum ada dataset yang diunduh, dimodifikasi, atau dihapus. Semua langkah membutuhkan persetujuan sebelum eksekusi.*
