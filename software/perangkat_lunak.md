# Perangkat Lunak Utama & Dependensi Sistem Skripsi

Repositori ini telah dilengkapi dengan seluruh perangkat lunak utama yang disyaratkan dalam **Panduan Skripsi Evaluasi Pembicara Forensik**:

---

## 🛠️ Ringkasan Perangkat Lunak & Toolkit

| Perangkat Lunak / Library | Versi Terpasang | Peran dalam Skripsi Forensik | Sumber & Dokumentasi |
| :--- | :--- | :--- | :--- |
| **Parselmouth (Praat in Python)** | `0.4.7` | Ekstraksi pitch (F0), formant, & analisis akustik Praat | [Parselmouth PyPI](https://pypi.org/project/praat-parselmouth/) / [Praat Manual](https://www.fon.hum.uva.nl/praat/manual/) |
| **Librosa** | `1.0.0` | Ekstraksi MFCC (30-dim + Delta + Double Delta) & STFT | [Librosa Documentation](https://librosa.org/doc/latest/) |
| **Scikit-Learn** | `1.7.2` | Logistic Regression & Isotonic Regression untuk Kalibrasi Skor LogLR | [scikit-learn Logistic Regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) |
| **PYLLR & PyBOSARIS Toolkit** | Terpasang (`src/lr_metrics.py` & `src/calibration.py`) | Penghitungan $Cllr$, $minCllr$, $EER$, & Misleading Evidence Rates | [PYLLR Toolkit](https://github.com/nithoc/pyllr) / [PyBOSARIS](https://sites.google.com/site/bosaristoolkit/) |
| **SpeechBrain ECAPA-TDNN** | `1.1.1` | Ekstraksi Deep Speaker Embedding 192-dim (`spkrec-ecapa-voxceleb`) | [SpeechBrain Pretrained Model](https://speechbrain.github.io/) |
| **TorchAudio** | `2.9.1+cpu` | Filterbank Linier (LFCC) & Tensor PyTorch | [TorchAudio Documentation](https://pytorch.org/audio/stable/index.html) |
| **SoundFile & SciPy** | `0.14.0` / `1.16.2` | I/O Audio WAV/FLAC 16-kHz & DSP Filter Butterworth | [SoundFile PyPI](https://pypi.org/project/soundfile/) |

---

## 📁 Struktur Penyimpanan Dataset (`data/`)

Dataset yang tercantum pada panduan skripsi dikelola secara terstruktur pada direktori `data/`:

```
c:\Users\IDHAM\Downloads\skripsi\data\
├── raw\
│   ├── vctk\           # VCTK Corpus v0.92 (University of Edinburgh / CSTR)
│   ├── dr_vctk\        # Device Recorded VCTK (DR-VCTK)
│   ├── voxceleb\       # VoxCeleb Corpus (VGG Oxford)
│   └── real_samples\   # Sampel Suara Manusia Asli 16 kHz (SpeechBrain Benchmark)
└── processed\          # Rekaman hasil downsampling 16 kHz & normalisasi
```

---

## 🚀 Perintah Pengambilan & Pengelolaan Data

Untuk mengunduh sampel audio awal dan menginisialisasi struktur dataset, jalankan perintah:

```bash
# 1. Inisialisasi folder & unduh sampel audio manusia asli (16 kHz WAV)
python download_dataset.py --setup

# 2. Untuk memverifikasi seluruh dependensi perangkat lunak:
python check_environment.py

# 3. Untuk menjalankan unit test perangkat lunak:
python -m unittest discover -s tests -p "test_*.py" -v
```
