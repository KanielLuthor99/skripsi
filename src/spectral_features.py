"""
Modul Ekstraksi Fitur Akustik: MFCC dan Statistik Spektral
==========================================================
Tahap 1 Skripsi: Membentuk baseline cepstral sederhana yang cepat dan dapat diaudit.

Representasi yang diekstraksi:
- 30 koefisien MFCC (frame 25 ms, hop 10 ms, n_fft=512)
- 30 koefisien Delta MFCC (dinamika perubahan spektral)
- Statistical pooling: Mean dan Standard Deviation sepanjang waktu (total 120 dimensi)
- 3 fitur diagnostik spektral:
    * Spectral Centroid (pusat massa frekuensi)
    * Spectral Rolloff 95% (indikator batas cutoff kanal transmisi)
    * Spectral Flatness (tingkat kemiripan spektrum dengan derau vs tonal vokal)
Total dimensi vektor per rekaman: 123 fitur numerik.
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


def pool(M: np.ndarray, prefix: str) -> Dict[str, float]:
    """
    Menghitung temporal statistical pooling (mean dan standar deviasi)
    untuk setiap dimensi/koefisien sepanjang waktu (sumbu frame).

    Parameters
    ----------
    M : np.ndarray
        Matriks fitur 2D dengan bentuk (n_coefficients, n_frames).
    prefix : str
        Awalan untuk penamaan kolom fitur, misal 'mfcc_' atau 'dmfcc_'.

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


def extract_spectral(
    path_or_audio: Union[str, Path, np.ndarray, Tuple[np.ndarray, int]],
    sr: int = 16000,
    n_mfcc: int = 30,
    n_fft: int = 512,
    win_length: int = 400,
    hop_length: int = 160,
    roll_percent: float = 0.95,
) -> Dict[str, float]:
    """
    Mengekstrak 30 MFCC, 30 Delta MFCC, pooling (mean & std), serta
    statistik diagnostik spektral (centroid, rolloff, flatness).

    Parameters
    ----------
    path_or_audio : Union[str, Path, np.ndarray, Tuple[np.ndarray, int]]
        Jalur ke file audio atau tuple (y, sr) / array waveform mono.
    sr : int, default=16000
        Sample rate target untuk resampling audio.
    n_mfcc : int, default=30
        Jumlah koefisien MFCC yang diekstraksi.
    n_fft : int, default=512
        Ukuran FFT (512 sampel untuk window 25 ms @ 16 kHz).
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
        - 60 nilai MFCC pooled (30 mean + 30 std)
        - 60 nilai Delta MFCC pooled (30 mean + 30 std)
        - 3 nilai diagnostik spektral (centroid, rolloff, flatness)
    """
    if librosa is None:
        raise ImportError(
            "Library 'librosa' belum terinstal. Silakan jalankan: pip install librosa soundfile"
        )

    # 1. Resample mono 16 kHz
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
        # Zero-pad jika durasi lebih pendek dari 1 window frame
        y = np.pad(y, (0, win_length - len(y)), mode="constant")

    # 2. Ekstraksi 30 MFCC dengan frame 25 ms (400) dan hop 10 ms (160)
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        win_length=win_length,
        hop_length=hop_length,
    )

    # 3. Tambahkan delta MFCC dan pooled mean/std
    delta = librosa.feature.delta(mfcc)
    out = pool(mfcc, "mfcc_")
    out.update(pool(delta, "dmfcc_"))

    # 4. Tambahkan spectral centroid, rolloff, flatness sebagai diagnostic
    S = np.abs(librosa.stft(y, n_fft=n_fft, win_length=win_length, hop_length=hop_length))
    out["spectral_centroid"] = float(np.mean(librosa.feature.spectral_centroid(S=S, sr=sr)))
    out["spectral_rolloff"] = float(
        np.mean(librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=roll_percent))
    )
    out["spectral_flatness"] = float(np.mean(librosa.feature.spectral_flatness(S=S)))

    return out


def load_feature_config(config_path: Union[str, Path] = "configs/default.yaml") -> Dict[str, Any]:
    """
    Memuat konfigurasi fitur dari file YAML dengan nilai fallback bawaan.
    """
    config_file = Path(config_path)
    if config_file.exists():
        with open(config_file, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
            audio_cfg = cfg.get("audio", {})
            mfcc_cfg = cfg.get("features", {}).get("mfcc", {})
            return {
                "target_sr": audio_cfg.get("target_sr", 16000),
                "n_mfcc": mfcc_cfg.get("n_mfcc", 30),
                "n_fft": mfcc_cfg.get("n_fft", 512),
                "win_length": mfcc_cfg.get("win_length", 400),
                "hop_length": mfcc_cfg.get("hop_length", 160),
                "roll_percent": 0.95,
            }

    # Fallback konfigurasi default sesuai spesifikasi skripsi
    return {
        "target_sr": 16000,
        "n_mfcc": 30,
        "n_fft": 512,
        "win_length": 400,
        "hop_length": 160,
        "roll_percent": 0.95,
    }


def validate_features_dataframe(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """
    Validasi dimensi fitur dan memeriksa adanya nilai NaN / Infinitas.
    """
    issues = []
    # Ekspektasi 123 fitur numerik
    expected_feature_count = 30 * 2 + 30 * 2 + 3  # 123
    num_cols = [c for c in df.columns if c not in ["utt_id", "speaker_id", "path", "split"]]

    if len(num_cols) != expected_feature_count:
        issues.append(
            f"Jumlah kolom fitur ({len(num_cols)}) tidak sesuai ekspektasi ({expected_feature_count})"
        )

    nan_counts = df[num_cols].isna().sum().sum()
    if nan_counts > 0:
        issues.append(f"Ditemukan {nan_counts} nilai NaN dalam tabel fitur!")

    inf_counts = np.isinf(df[num_cols].to_numpy()).sum()
    if inf_counts > 0:
        issues.append(f"Ditemukan {inf_counts} nilai Tak Hingga (Inf) dalam tabel fitur!")

    is_valid = len(issues) == 0
    return is_valid, issues


def extract_dataset(
    input_source: Union[str, Path, List[Path]],
    output_csv: Union[str, Path] = "features/mfcc_features.csv",
    config_path: Union[str, Path] = "configs/default.yaml",
) -> pd.DataFrame:
    """
    Mengekstrak fitur MFCC dan statistik spektral untuk kumpulan rekaman,
    memvalidasi tidak adanya NaN, dan menyimpan hasilnya ke CSV.
    """
    cfg = load_feature_config(config_path)
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []

    # 1. Mendeteksi sumber input: CSV manifest, direktori, atau daftar path
    if isinstance(input_source, (str, Path)) and str(input_source).endswith(".csv"):
        manifest_path = Path(input_source)
        logger.info("Membaca daftar audio dari manifest: %s", manifest_path)
        manifest_df = pd.read_csv(manifest_path)
        for _, row in manifest_df.iterrows():
            audio_path = Path(row["path"]) if "path" in row else Path(row["audio_path"])
            utt_id = row.get("utt_id", audio_path.stem)
            speaker_id = row.get("speaker_id", "unknown")
            split = row.get("split", "all")
            if audio_path.exists():
                try:
                    feat = extract_spectral(
                        audio_path,
                        sr=cfg["target_sr"],
                        n_mfcc=cfg["n_mfcc"],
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
                    logger.error("Gagal mengekstrak %s: %s", audio_path, e)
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

        logger.info("Ditemukan %d file audio untuk diekstraksi.", len(files))
        for audio_file in files:
            try:
                feat = extract_spectral(
                    audio_file,
                    sr=cfg["target_sr"],
                    n_mfcc=cfg["n_mfcc"],
                    n_fft=cfg["n_fft"],
                    win_length=cfg["win_length"],
                    hop_length=cfg["hop_length"],
                    roll_percent=cfg["roll_percent"],
                )
                row_data = {
                    "utt_id": audio_file.stem,
                    "speaker_id": audio_file.parent.name if audio_file.parent.name != "" else "unknown",
                    "path": str(audio_file),
                    **feat,
                }
                records.append(row_data)
            except Exception as e:
                logger.error("Gagal mengekstrak %s: %s", audio_file, e)

    df = pd.DataFrame(records)

    # 2. Validasi konsistensi & NaN
    if not df.empty:
        is_valid, issues = validate_features_dataframe(df)
        if not is_valid:
            for issue in issues:
                logger.warning("Peringatan validasi fitur: %s", issue)
        else:
            logger.info("Validasi sukses: Semua fitur konsisten (123 dimensi numerik) & bebas NaN/Inf.")

        # Simpan ke CSV
        df.to_csv(output_path, index=False)
        logger.info("Fitur berhasil disimpan ke: %s (Total: %d sampel)", output_path, len(df))

        # 5. Simpan parameter feature config
        config_out = output_path.parent / "mfcc_config.json"
        saved_config = {
            "feature_name": "MFCC_30_Pooled_With_Spectral_Statistics",
            "feature_dim": 123,
            "components": {
                "mfcc_mean": 30,
                "mfcc_std": 30,
                "dmfcc_mean": 30,
                "dmfcc_std": 30,
                "spectral_centroid": 1,
                "spectral_rolloff": 1,
                "spectral_flatness": 1,
            },
            "parameters": cfg,
            "total_samples": len(df),
        }
        with open(config_out, "w", encoding="utf-8") as f:
            json.dump(saved_config, f, indent=2)
        logger.info("Parameter konfigurasi fitur disimpan ke: %s", config_out)

    return df


def plot_diagnostic_spectrogram_mfcc(
    audio_path: Union[str, Path, Tuple[np.ndarray, int]],
    output_figure: Union[str, Path] = "results/figures/mfcc_inspection.png",
    config_path: Union[str, Path] = "configs/default.yaml",
) -> None:
    """
    Menghasilkan visualisasi diagnostik:
    1. Waveform sinyal audio
    2. Spektrogram STFT dengan kurva Spectral Centroid dan Rolloff 95%
    3. Matriks 30 Koefisien MFCC
    4. Matriks 30 Koefisien Delta MFCC
    """
    if librosa is None:
        raise ImportError("Library 'librosa' diperlukan untuk membuat plot diagnostik.")

    cfg = load_feature_config(config_path)
    sr = cfg["target_sr"]
    win_length = cfg["win_length"]
    hop_length = cfg["hop_length"]
    n_fft = cfg["n_fft"]
    n_mfcc = cfg["n_mfcc"]

    if isinstance(audio_path, tuple):
        y, orig_sr = audio_path
        if orig_sr != sr:
            y = librosa.resample(y, orig_sr=orig_sr, target_sr=sr)
        title_name = "Synthetic Audio Signal"
    else:
        path = Path(audio_path)
        y, _ = librosa.load(str(path), sr=sr, mono=True)
        title_name = path.name

    # Ekstraksi komponen visualisasi
    S = np.abs(librosa.stft(y, n_fft=n_fft, win_length=win_length, hop_length=hop_length))
    S_db = librosa.amplitude_to_db(S, ref=np.max)
    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, win_length=win_length, hop_length=hop_length
    )
    delta = librosa.feature.delta(mfcc)

    centroid = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=cfg["roll_percent"])[0]
    times = librosa.times_like(centroid, sr=sr, hop_length=hop_length)

    out_fig_path = Path(output_figure)
    out_fig_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=False)
    plt.subplots_adjust(hspace=0.45)

    # 1. Waveform
    time_audio = np.linspace(0, len(y) / sr, num=len(y))
    axes[0].plot(time_audio, y, color="#1f77b4", linewidth=0.8)
    axes[0].set_title(f"1. Waveform Audio - {title_name} (16 kHz)", fontsize=11, fontweight="bold")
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
    axes[1].plot(times, centroid, color="#00ffcc", linewidth=1.5, label="Spectral Centroid")
    axes[1].plot(times, rolloff, color="#ffcc00", linestyle="--", linewidth=1.5, label="Spectral Rolloff (95%)")
    axes[1].set_title("2. Spectrogram STFT & Diagnostik Spektral", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Frekuensi (Hz)")
    axes[1].legend(loc="upper right", framealpha=0.8)
    fig.colorbar(img, ax=axes[1], format="%+2.0f dB")

    # 3. MFCC
    img_mfcc = librosa.display.specshow(
        mfcc,
        sr=sr,
        hop_length=hop_length,
        x_axis="time",
        ax=axes[2],
        cmap="coolwarm",
    )
    axes[2].set_title(f"3. Mel-Frequency Cepstral Coefficients ({n_mfcc} Koefisien)", fontsize=11, fontweight="bold")
    axes[2].set_ylabel("Indeks MFCC")
    fig.colorbar(img_mfcc, ax=axes[2])

    # 4. Delta MFCC
    img_delta = librosa.display.specshow(
        delta,
        sr=sr,
        hop_length=hop_length,
        x_axis="time",
        ax=axes[3],
        cmap="coolwarm",
    )
    axes[3].set_title(f"4. Delta MFCC / Kecepatan Perubahan Spektral ({n_mfcc} Koefisien)", fontsize=11, fontweight="bold")
    axes[3].set_ylabel("Indeks MFCC")
    axes[3].set_xlabel("Waktu (detik)")
    fig.colorbar(img_delta, ax=axes[3])

    plt.savefig(out_fig_path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info("Plot inspeksi spektrogram dan MFCC tersimpan di: %s", out_fig_path)


def main():
    parser = argparse.ArgumentParser(
        description="Ekstraksi MFCC dan Statistik Spektral untuk Forensic Speaker Evaluation."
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
        default="features/mfcc_features.csv",
        help="Path tujuan file CSV hasil ekstraksi fitur.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path ke file konfigurasi YAML default.",
    )
    parser.add_argument(
        "--inspect",
        type=str,
        default=None,
        help="Path file audio untuk menghasilkan visualisasi spektrogram dan MFCC.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if args.inspect:
        inspect_file = Path(args.inspect)
        if inspect_file.exists():
            plot_diagnostic_spectrogram_mfcc(
                inspect_file,
                output_figure="results/figures/mfcc_inspection.png",
                config_path=args.config,
            )
        else:
            logger.error("File untuk inspeksi tidak ditemukan: %s", inspect_file)

    if input_path.exists():
        extract_dataset(input_path, output_csv=args.output, config_path=args.config)
    else:
        logger.warning(
            "Input path '%s' belum ada. Anda dapat menjalankan dengan --input <audio_path> atau membuat sampel.",
            input_path,
        )


if __name__ == "__main__":
    main()
