"""
Modul Ekstraksi Fitur Akustik: LFCC (Linear Frequency Cepstral Coefficients)
=============================================================================
Tahap 2 Skripsi (Minggu 3): Representasi cepstral dengan filterbank linier.

Perbedaan kunci LFCC vs MFCC:
- MFCC menggunakan mel-filterbank (non-linier, perseptual manusia)
- LFCC menggunakan filterbank linier (jarak antar filter sama dalam Hz)
- LFCC menangkap detail frekuensi tinggi lebih baik daripada MFCC

Representasi yang diekstraksi:
- 30 koefisien LFCC (frame 25 ms, hop 10 ms, n_fft=512, 60 filter linier)
- 30 koefisien Delta LFCC (dinamika perubahan spektral)
- Statistical pooling: Mean dan Standard Deviation sepanjang waktu (total 120 dimensi)
- 3 fitur diagnostik spektral:
    * Spectral Centroid (pusat massa frekuensi)
    * Spectral Rolloff 95% (indikator batas cutoff kanal transmisi)
    * Spectral Flatness (tingkat kemiripan spektrum dengan derau vs tonal vokal)
Total dimensi vektor per rekaman: 123 fitur numerik.

Referensi:
- Sahidullah, M. & Saha, G. (2012). Design, analysis and experimental evaluation
  of block based transformation in MFCC computation for speaker recognition.
- Kinnunen, T. & Li, H. (2010). An overview of text-independent speaker recognition.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.fftpack import dct

try:
    import librosa
    import soundfile as sf
except ImportError:
    librosa = None
    sf = None

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Reuse pool() dari spectral_features untuk konsistensi
# ─────────────────────────────────────────────────────────────────────────────
def pool(M: np.ndarray, prefix: str) -> Dict[str, float]:
    """
    Menghitung temporal statistical pooling (mean dan standar deviasi)
    untuk setiap dimensi/koefisien sepanjang waktu (sumbu frame).

    Parameters
    ----------
    M : np.ndarray
        Matriks fitur 2D dengan bentuk (n_coefficients, n_frames).
    prefix : str
        Awalan untuk penamaan kolom fitur, misal 'lfcc_' atau 'dlfcc_'.

    Returns
    -------
    Dict[str, float]
        Kamus berisi pasangan key-value untuk mean dan std tiap koefisien.
    """
    d: Dict[str, float] = {}
    for i in range(M.shape[0]):
        d[f"{prefix}{i:02d}_mean"] = float(np.mean(M[i]))
        d[f"{prefix}{i:02d}_std"] = float(np.std(M[i]))
    return d


# ─────────────────────────────────────────────────────────────────────────────
# Custom Linear Filterbank
# ─────────────────────────────────────────────────────────────────────────────
def build_linear_filterbank(
    n_filter: int = 60,
    n_fft: int = 512,
    sr: int = 16000,
    f_min: float = 20.0,
    f_max: float = 8000.0,
) -> np.ndarray:
    """
    Membangun filterbank dengan center frequency berjarak LINIER (bukan mel).

    Ini adalah perbedaan fundamental antara LFCC dan MFCC:
    - Mel-filterbank: jarak antar filter semakin lebar di frekuensi tinggi
    - Linear filterbank: jarak antar filter SAMA di seluruh rentang frekuensi

    Parameters
    ----------
    n_filter : int, default=60
        Jumlah filter segitiga dalam filterbank.
    n_fft : int, default=512
        Ukuran FFT.
    sr : int, default=16000
        Sample rate audio.
    f_min : float, default=20.0
        Frekuensi minimum filterbank (Hz).
    f_max : float, default=8000.0
        Frekuensi maksimum filterbank (Hz). Tidak boleh melebihi sr/2.

    Returns
    -------
    np.ndarray
        Matriks filterbank berukuran (n_filter, n_fft//2 + 1).
        Setiap baris adalah satu filter segitiga.

    Raises
    ------
    ValueError
        Jika f_max melebihi Nyquist frequency (sr/2).
    """
    nyquist = sr / 2.0
    if f_max > nyquist:
        f_max = nyquist

    # n_filter + 2 titik berjarak sama secara LINIER dari f_min ke f_max
    # Inilah perbedaan utama: pada MFCC, titik-titik ini berjarak sama di skala mel
    linear_points = np.linspace(f_min, f_max, n_filter + 2)

    # Konversi frekuensi (Hz) ke indeks bin FFT
    freq_per_bin = sr / n_fft  # Resolusi frekuensi per bin
    bin_indices = np.floor(linear_points / freq_per_bin).astype(int)

    n_bins = n_fft // 2 + 1
    filterbank = np.zeros((n_filter, n_bins))

    for i in range(n_filter):
        left = bin_indices[i]
        center = bin_indices[i + 1]
        right = bin_indices[i + 2]

        # Sisi naik (ascending slope): dari left ke center
        if center > left:
            for j in range(left, center):
                if j < n_bins:
                    filterbank[i, j] = (j - left) / (center - left)

        # Sisi turun (descending slope): dari center ke right
        if right > center:
            for j in range(center, right):
                if j < n_bins:
                    filterbank[i, j] = (right - j) / (right - center)

        # Puncak (center point)
        if center < n_bins:
            filterbank[i, center] = 1.0

    return filterbank


def get_linear_filterbank_centers(
    n_filter: int = 60,
    f_min: float = 20.0,
    f_max: float = 8000.0,
    sr: int = 16000,
) -> np.ndarray:
    """
    Mengembalikan center frequency dari filterbank linier.
    Digunakan untuk verifikasi bahwa jarak antar filter benar-benar linier.

    Returns
    -------
    np.ndarray
        Array berisi n_filter center frequency dalam Hz.
    """
    nyquist = sr / 2.0
    if f_max > nyquist:
        f_max = nyquist
    points = np.linspace(f_min, f_max, n_filter + 2)
    # Center frequencies adalah titik ke-1 sampai ke-n_filter
    return points[1:-1]


# ─────────────────────────────────────────────────────────────────────────────
# Fungsi Ekstraksi LFCC
# ─────────────────────────────────────────────────────────────────────────────
def extract_lfcc(
    path_or_audio: Union[str, Path, np.ndarray, Tuple[np.ndarray, int]],
    sr: int = 16000,
    n_lfcc: int = 30,
    n_filter: int = 60,
    f_min: float = 20.0,
    f_max: float = 8000.0,
    n_fft: int = 512,
    win_length: int = 400,
    hop_length: int = 160,
    roll_percent: float = 0.95,
) -> Dict[str, float]:
    """
    Mengekstrak 30 LFCC, 30 Delta LFCC, pooling (mean & std), serta
    statistik diagnostik spektral (centroid, rolloff, flatness).

    Pipeline LFCC:
    1. Audio → STFT (frame 25 ms, hop 10 ms)
    2. |STFT|² → Power Spectrum
    3. Power Spectrum × Linear Filterbank (60 filter) → Filter Energies
    4. log(Filter Energies) → Log Filter Energies
    5. DCT(Log Filter Energies) → 30 koefisien LFCC per frame
    6. Delta LFCC (turunan temporal)
    7. Statistical Pooling (mean & std) → 123 dimensi tetap

    Parameters
    ----------
    path_or_audio : Union[str, Path, np.ndarray, Tuple[np.ndarray, int]]
        Jalur ke file audio atau tuple (y, sr) / array waveform mono.
    sr : int, default=16000
        Sample rate target untuk resampling audio.
    n_lfcc : int, default=30
        Jumlah koefisien LFCC yang diekstraksi (dari 60 filter).
    n_filter : int, default=60
        Jumlah filter segitiga dalam filterbank linier.
    f_min : float, default=20.0
        Frekuensi minimum filterbank (Hz).
    f_max : float, default=8000.0
        Frekuensi maksimum filterbank (Hz).
    n_fft : int, default=512
        Ukuran FFT.
    win_length : int, default=400
        Panjang windowing (400 sampel = 25 ms @ 16 kHz).
    hop_length : int, default=160
        Langkah geser frame (160 sampel = 10 ms @ 16 kHz).
    roll_percent : float, default=0.95
        Persentase energi kumulatif untuk spectral rolloff.

    Returns
    -------
    Dict[str, float]
        Kamus fitur berisi 123 nilai float:
        - 60 nilai LFCC pooled (30 mean + 30 std)
        - 60 nilai Delta LFCC pooled (30 mean + 30 std)
        - 3 nilai diagnostik spektral (centroid, rolloff, flatness)
    """
    if librosa is None:
        raise ImportError(
            "Library 'librosa' belum terinstal. Silakan jalankan: pip install librosa soundfile"
        )

    # ── 1. Load dan resample audio ke mono 16 kHz ──
    if isinstance(path_or_audio, (str, Path)):
        y, orig_sr = librosa.load(str(path_or_audio), sr=sr, mono=True)
    elif isinstance(path_or_audio, tuple):
        raw_y, raw_sr = path_or_audio
        if raw_sr != sr:
            y = librosa.resample(raw_y, orig_sr=raw_sr, target_sr=sr)
        else:
            y = raw_y
        if y.ndim > 1:
            y = np.mean(y, axis=0)
    elif isinstance(path_or_audio, np.ndarray):
        y = path_or_audio
        if y.ndim > 1:
            y = np.mean(y, axis=0)
    else:
        raise TypeError(f"Tipe input tidak didukung: {type(path_or_audio)}")

    # Pastikan sinyal bertipe float32 dan tidak kosong
    y = np.ascontiguousarray(y, dtype=np.float32)
    if len(y) < win_length:
        y = np.pad(y, (0, win_length - len(y)), mode="constant")

    # ── 2. Hitung STFT dan Power Spectrum ──
    S = np.abs(
        librosa.stft(y, n_fft=n_fft, win_length=win_length, hop_length=hop_length)
    )
    power_spectrum = S ** 2  # |STFT(x)|²

    # ── 3. Terapkan Linear Filterbank ──
    fb = build_linear_filterbank(
        n_filter=n_filter, n_fft=n_fft, sr=sr, f_min=f_min, f_max=f_max
    )
    # fb: (n_filter, n_fft//2+1), power_spectrum: (n_fft//2+1, n_frames)
    filter_energies = fb @ power_spectrum  # (n_filter, n_frames)

    # ── 4. Log compression (dengan floor untuk menghindari log(0)) ──
    log_filter_energies = np.log(np.maximum(filter_energies, 1e-10))

    # ── 5. DCT untuk mendapatkan koefisien cepstral (LFCC) ──
    # DCT Type-II, ambil n_lfcc koefisien pertama
    lfcc = dct(log_filter_energies, type=2, axis=0, norm="ortho")[:n_lfcc, :]

    # ── 6. Delta LFCC ──
    delta = librosa.feature.delta(lfcc)

    # ── 7. Statistical Pooling ──
    out = pool(lfcc, "lfcc_")
    out.update(pool(delta, "dlfcc_"))

    # ── 8. Diagnostik spektral (sama seperti MFCC untuk perbandingan) ──
    out["spectral_centroid"] = float(
        np.mean(librosa.feature.spectral_centroid(S=S, sr=sr))
    )
    out["spectral_rolloff"] = float(
        np.mean(
            librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=roll_percent)
        )
    )
    out["spectral_flatness"] = float(np.mean(librosa.feature.spectral_flatness(S=S)))

    return out


# ─────────────────────────────────────────────────────────────────────────────
# Konfigurasi
# ─────────────────────────────────────────────────────────────────────────────
def load_lfcc_config(
    config_path: Union[str, Path] = "configs/default.yaml",
) -> Dict[str, Any]:
    """
    Memuat konfigurasi LFCC dari file YAML dengan nilai fallback bawaan.

    Membaca bagian 'features.lfcc' dan 'audio' dari config file.
    """
    config_file = Path(config_path)
    if config_file.exists():
        with open(config_file, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
            audio_cfg = cfg.get("audio", {})
            lfcc_cfg = cfg.get("features", {}).get("lfcc", {})
            return {
                "target_sr": audio_cfg.get("target_sr", 16000),
                "n_lfcc": lfcc_cfg.get("n_lfcc", 30),
                "n_filter": lfcc_cfg.get("n_filter", 60),
                "f_min": lfcc_cfg.get("f_min", 20.0),
                "f_max": lfcc_cfg.get("f_max", 8000.0),
                "n_fft": lfcc_cfg.get("n_fft", 512),
                "win_length": lfcc_cfg.get("win_length", 400),
                "hop_length": lfcc_cfg.get("hop_length", 160),
                "roll_percent": 0.95,
            }

    # Fallback konfigurasi default
    return {
        "target_sr": 16000,
        "n_lfcc": 30,
        "n_filter": 60,
        "f_min": 20.0,
        "f_max": 8000.0,
        "n_fft": 512,
        "win_length": 400,
        "hop_length": 160,
        "roll_percent": 0.95,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Validasi
# ─────────────────────────────────────────────────────────────────────────────
def validate_lfcc_dataframe(
    df: pd.DataFrame, expected_dim: int = 123
) -> Tuple[bool, List[str]]:
    """
    Validasi dimensi fitur LFCC dan memeriksa adanya nilai NaN / Infinitas.
    """
    issues = []
    num_cols = [
        c for c in df.columns if c not in ["utt_id", "speaker_id", "path", "split"]
    ]

    if len(num_cols) != expected_dim:
        issues.append(
            f"Jumlah kolom fitur ({len(num_cols)}) tidak sesuai ekspektasi ({expected_dim})"
        )

    nan_counts = df[num_cols].isna().sum().sum()
    if nan_counts > 0:
        issues.append(f"Ditemukan {nan_counts} nilai NaN dalam tabel fitur!")

    inf_counts = np.isinf(df[num_cols].to_numpy()).sum()
    if inf_counts > 0:
        issues.append(
            f"Ditemukan {inf_counts} nilai Tak Hingga (Inf) dalam tabel fitur!"
        )

    is_valid = len(issues) == 0
    return is_valid, issues


# ─────────────────────────────────────────────────────────────────────────────
# Batch Extraction
# ─────────────────────────────────────────────────────────────────────────────
def extract_lfcc_dataset(
    input_source: Union[str, Path, List[Path]],
    output_csv: Union[str, Path] = "features/lfcc_features.csv",
    config_path: Union[str, Path] = "configs/default.yaml",
) -> pd.DataFrame:
    """
    Mengekstrak fitur LFCC untuk kumpulan rekaman audio,
    memvalidasi tidak adanya NaN, dan menyimpan hasilnya ke CSV.
    """
    cfg = load_lfcc_config(config_path)
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []

    # 1. Mendeteksi sumber input: CSV manifest, direktori, atau daftar path
    if isinstance(input_source, (str, Path)) and str(input_source).endswith(".csv"):
        manifest_path = Path(input_source)
        logger.info("Membaca daftar audio dari manifest: %s", manifest_path)
        manifest_df = pd.read_csv(manifest_path)
        for _, row in manifest_df.iterrows():
            audio_path = (
                Path(row["path"]) if "path" in row else Path(row["audio_path"])
            )
            utt_id = row.get("utt_id", audio_path.stem)
            speaker_id = row.get("speaker_id", "unknown")
            split = row.get("split", "all")
            if audio_path.exists():
                try:
                    feat = extract_lfcc(
                        audio_path,
                        sr=cfg["target_sr"],
                        n_lfcc=cfg["n_lfcc"],
                        n_filter=cfg["n_filter"],
                        f_min=cfg["f_min"],
                        f_max=cfg["f_max"],
                        n_fft=cfg["n_fft"],
                        win_length=cfg["win_length"],
                        hop_length=cfg["hop_length"],
                        roll_percent=cfg["roll_percent"],
                    )
                    row_data = {
                        "utt_id": utt_id,
                        "speaker_id": speaker_id,
                        "split": split,
                        "path": str(audio_path),
                        **feat,
                    }
                    records.append(row_data)
                except Exception as e:
                    logger.error("Gagal mengekstrak LFCC %s: %s", audio_path, e)
            else:
                logger.warning("File audio tidak ditemukan: %s", audio_path)
    else:
        # Scan direktori atau daftar file
        if isinstance(input_source, (str, Path)):
            input_dir = Path(input_source)
            logger.info("Memindai file audio di direktori: %s", input_dir)
            files = (
                list(input_dir.rglob("*.wav"))
                + list(input_dir.rglob("*.flac"))
                + list(input_dir.rglob("*.mp3"))
            )
        else:
            files = [Path(p) for p in input_source]

        logger.info("Ditemukan %d file audio untuk ekstraksi LFCC.", len(files))
        for audio_file in files:
            try:
                feat = extract_lfcc(
                    audio_file,
                    sr=cfg["target_sr"],
                    n_lfcc=cfg["n_lfcc"],
                    n_filter=cfg["n_filter"],
                    f_min=cfg["f_min"],
                    f_max=cfg["f_max"],
                    n_fft=cfg["n_fft"],
                    win_length=cfg["win_length"],
                    hop_length=cfg["hop_length"],
                    roll_percent=cfg["roll_percent"],
                )
                row_data = {
                    "utt_id": audio_file.stem,
                    "speaker_id": (
                        audio_file.parent.name
                        if audio_file.parent.name != ""
                        else "unknown"
                    ),
                    "path": str(audio_file),
                    **feat,
                }
                records.append(row_data)
            except Exception as e:
                logger.error("Gagal mengekstrak LFCC %s: %s", audio_file, e)

    df = pd.DataFrame(records)

    # 2. Validasi konsistensi & NaN
    if not df.empty:
        is_valid, issues = validate_lfcc_dataframe(df)
        if not is_valid:
            for issue in issues:
                logger.warning("Peringatan validasi fitur LFCC: %s", issue)
        else:
            logger.info(
                "Validasi sukses: Semua fitur LFCC konsisten (123 dimensi numerik) & bebas NaN/Inf."
            )

        # Simpan ke CSV
        df.to_csv(output_path, index=False)
        logger.info(
            "Fitur LFCC berhasil disimpan ke: %s (Total: %d sampel)",
            output_path,
            len(df),
        )

        # Simpan parameter feature config
        config_out = output_path.parent / "lfcc_config.json"
        saved_config = {
            "feature_name": "LFCC_30_Pooled_With_Spectral_Statistics",
            "feature_dim": 123,
            "filterbank_type": "linear",
            "components": {
                "lfcc_mean": 30,
                "lfcc_std": 30,
                "dlfcc_mean": 30,
                "dlfcc_std": 30,
                "spectral_centroid": 1,
                "spectral_rolloff": 1,
                "spectral_flatness": 1,
            },
            "parameters": cfg,
            "total_samples": len(df),
        }
        with open(config_out, "w", encoding="utf-8") as f:
            json.dump(saved_config, f, indent=2)
        logger.info("Parameter konfigurasi LFCC disimpan ke: %s", config_out)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Plot Diagnostik LFCC
# ─────────────────────────────────────────────────────────────────────────────
def plot_diagnostic_lfcc(
    audio_path: Union[str, Path, Tuple[np.ndarray, int]],
    output_figure: Union[str, Path] = "results/figures/lfcc_inspection.png",
    config_path: Union[str, Path] = "configs/default.yaml",
) -> None:
    """
    Menghasilkan visualisasi diagnostik LFCC:
    1. Waveform sinyal audio
    2. Spektrogram STFT dengan Spectral Centroid dan Rolloff 95%
    3. Matriks 30 Koefisien LFCC (dengan filterbank linier)
    4. Matriks 30 Koefisien Delta LFCC
    """
    if librosa is None:
        raise ImportError("Library 'librosa' diperlukan untuk membuat plot diagnostik.")

    cfg = load_lfcc_config(config_path)
    sr = cfg["target_sr"]
    win_length = cfg["win_length"]
    hop_length = cfg["hop_length"]
    n_fft = cfg["n_fft"]
    n_lfcc = cfg["n_lfcc"]
    n_filter = cfg["n_filter"]
    f_min = cfg["f_min"]
    f_max = cfg["f_max"]

    if isinstance(audio_path, tuple):
        y, orig_sr = audio_path
        if orig_sr != sr:
            y = librosa.resample(y, orig_sr=orig_sr, target_sr=sr)
        title_name = "Synthetic Audio Signal"
    else:
        path = Path(audio_path)
        y, _ = librosa.load(str(path), sr=sr, mono=True)
        title_name = path.name

    # Hitung STFT, power spectrum, LFCC
    S = np.abs(
        librosa.stft(y, n_fft=n_fft, win_length=win_length, hop_length=hop_length)
    )
    S_db = librosa.amplitude_to_db(S, ref=np.max)

    power_spectrum = S ** 2
    fb = build_linear_filterbank(
        n_filter=n_filter, n_fft=n_fft, sr=sr, f_min=f_min, f_max=f_max
    )
    filter_energies = fb @ power_spectrum
    log_filter_energies = np.log(np.maximum(filter_energies, 1e-10))
    lfcc = dct(log_filter_energies, type=2, axis=0, norm="ortho")[:n_lfcc, :]
    delta = librosa.feature.delta(lfcc)

    centroid = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(
        S=S, sr=sr, roll_percent=cfg["roll_percent"]
    )[0]
    times = librosa.times_like(centroid, sr=sr, hop_length=hop_length)

    out_fig_path = Path(output_figure)
    out_fig_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=False)
    plt.subplots_adjust(hspace=0.45)

    # 1. Waveform
    time_audio = np.linspace(0, len(y) / sr, num=len(y))
    axes[0].plot(time_audio, y, color="#2ca02c", linewidth=0.8)
    axes[0].set_title(
        f"1. Waveform Audio - {title_name} (16 kHz)", fontsize=11, fontweight="bold"
    )
    axes[0].set_ylabel("Amplitudo")
    axes[0].set_xlim([0, time_audio[-1]])
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # 2. Spectrogram dengan Centroid & Rolloff
    img = librosa.display.specshow(
        S_db,
        sr=sr,
        hop_length=hop_length,
        x_axis="time",
        y_axis="linear",
        ax=axes[1],
        cmap="magma",
    )
    axes[1].plot(
        times, centroid, color="#00ffcc", linewidth=1.5, label="Spectral Centroid"
    )
    axes[1].plot(
        times,
        rolloff,
        color="#ffcc00",
        linestyle="--",
        linewidth=1.5,
        label="Spectral Rolloff (95%)",
    )
    axes[1].set_title(
        "2. Spectrogram STFT & Diagnostik Spektral", fontsize=11, fontweight="bold"
    )
    axes[1].set_ylabel("Frekuensi (Hz)")
    axes[1].legend(loc="upper right", framealpha=0.8)
    fig.colorbar(img, ax=axes[1], format="%+2.0f dB")

    # 3. LFCC
    img_lfcc = axes[2].imshow(
        lfcc,
        aspect="auto",
        origin="lower",
        cmap="coolwarm",
        interpolation="nearest",
    )
    axes[2].set_title(
        f"3. Linear Frequency Cepstral Coefficients ({n_lfcc} Koefisien, {n_filter} filter linier)",
        fontsize=11,
        fontweight="bold",
    )
    axes[2].set_ylabel("Indeks LFCC")
    fig.colorbar(img_lfcc, ax=axes[2])

    # 4. Delta LFCC
    img_delta = axes[3].imshow(
        delta,
        aspect="auto",
        origin="lower",
        cmap="coolwarm",
        interpolation="nearest",
    )
    axes[3].set_title(
        f"4. Delta LFCC / Kecepatan Perubahan Spektral ({n_lfcc} Koefisien)",
        fontsize=11,
        fontweight="bold",
    )
    axes[3].set_ylabel("Indeks LFCC")
    axes[3].set_xlabel("Frame")
    fig.colorbar(img_delta, ax=axes[3])

    plt.savefig(out_fig_path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info("Plot inspeksi LFCC tersimpan di: %s", out_fig_path)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Ekstraksi LFCC (Linear Frequency Cepstral Coefficients) untuk Forensic Speaker Evaluation."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/raw",
        help="Path ke file audio tunggal, folder audio, atau CSV manifest.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="features/lfcc_features.csv",
        help="Path tujuan file CSV hasil ekstraksi fitur LFCC.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path ke file konfigurasi YAML.",
    )
    parser.add_argument(
        "--inspect",
        type=str,
        default=None,
        help="Path file audio untuk menghasilkan visualisasi LFCC diagnostik.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if args.inspect:
        inspect_file = Path(args.inspect)
        if inspect_file.exists():
            plot_diagnostic_lfcc(
                inspect_file,
                output_figure="results/figures/lfcc_inspection.png",
                config_path=args.config,
            )
        else:
            logger.error("File untuk inspeksi tidak ditemukan: %s", inspect_file)

    if input_path.exists():
        extract_lfcc_dataset(
            input_path, output_csv=args.output, config_path=args.config
        )
    else:
        logger.warning(
            "Input path '%s' belum ada. Anda dapat menjalankan dengan --input <audio_path>.",
            input_path,
        )


if __name__ == "__main__":
    main()
