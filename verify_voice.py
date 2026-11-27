"""
Demo Verifikasi Suara Forensik 1-on-1 (Seminar Hasil FVC - VCTK v0.92)
=======================================================================
Membandingkan dua rekaman suara (Referensi Tersangka vs Barang Bukti Uji)
menggunakan pipeline aktual (MFCC, LFCC, Frozen ECAPA-TDNN, LogLR Calibration,
dan Logistic Regression Fusion) serta mendukung simulasi 4 kondisi mismatch
secara langsung (live filtering).

Contoh penggunaan saat demo seminar:
  1. Uji Penutur Sama (Clean):
     python verify_voice.py

  2. Uji Penutur Sama dengan Filter Noise 10 dB:
     python verify_voice.py --mismatch noise_10db

  3. Uji Penutur Sama dengan Filter Kanal Telepon (300-3400 Hz):
     python verify_voice.py --mismatch telephone

  4. Uji Penutur Beda (Impostor):
     python verify_voice.py --test data/raw/vctk/wav48_silence_trimmed/p251/p251_001_mic1.flac
"""

import argparse
from pathlib import Path
import numpy as np
import librosa
import joblib
from scipy.signal import butter, sosfilt

from src.spectral_features import extract_spectral
from src.lfcc_features import extract_lfcc
from src.ecapa_features import ECAPAExtractor, compute_cosine_similarity
from src.calibration import LogLRCalibrator


# ─── FILTER MISMATCH AUDIO AKTUAL ────────────────────────────────────────────

def apply_mismatch_filter(audio: np.ndarray, sr: int, mode: str, seed: int = 2026) -> np.ndarray:
    """Menerapkan transformasi/filter degradasi audio sesuai protokol eksperimen."""
    if mode == "clean":
        return audio
    if mode == "duration_1s":
        target = int(1.0 * sr)
        if len(audio) <= target:
            return np.pad(audio, (0, target - len(audio)), mode="wrap")
        start = (len(audio) - target) // 2
        return audio[start : start + target].copy()
    if mode == "duration_2s":
        target = int(2.0 * sr)
        if len(audio) <= target:
            return np.pad(audio, (0, target - len(audio)), mode="wrap")
        start = (len(audio) - target) // 2
        return audio[start : start + target].copy()
    if mode in ("noise_20db", "noise_10db"):
        snr_db = 20.0 if mode == "noise_20db" else 10.0
        rng = np.random.RandomState(seed)
        sig_power = np.mean(audio ** 2)
        if sig_power < 1e-12:
            return audio.copy()
        noise_power = sig_power / (10.0 ** (snr_db / 10.0))
        noisy = audio + rng.normal(0.0, np.sqrt(noise_power), size=len(audio))
        max_val = np.max(np.abs(noisy))
        return (noisy / max_val if max_val > 1.0 else noisy).astype(np.float32)
    if mode == "telephone":
        nyq = 0.5 * sr
        sos = butter(6, [300.0 / nyq, 3400.0 / nyq], btype="bandpass", output="sos")
        filtered = sosfilt(sos, audio)
        max_val = np.max(np.abs(filtered))
        return (filtered / max_val if max_val > 1e-6 else filtered).astype(np.float32)
    if mode == "codec_8bit":
        clipped = np.clip(audio, -1.0, 1.0)
        levels = 2 ** 8
        quantized = np.round((clipped + 1.0) / 2.0 * (levels - 1)) / (levels - 1) * 2.0 - 1.0
        return quantized.astype(np.float32)
    raise ValueError(f"Mode mismatch tidak dikenal: {mode}")


def get_verbal_scale_interpretation(loglr: float) -> str:
    """Mengubah nilai natural logLR menjadi Skala Verbal Forensik standar ENFSI."""
    lr = float(np.exp(np.clip(loglr, -20.0, 20.0)))
    abs_loglr = abs(loglr)
    hyp = "Penutur Sama (H_p)" if loglr > 0 else "Penutur Berbeda (H_d)"

    if abs_loglr < 1.0:
        strength = "Bukti sangat lemah / terbatas"
    elif abs_loglr < 2.3:
        strength = "Bukti sedang (moderate)"
    elif abs_loglr < 4.6:
        strength = "Bukti cukup kuat (moderately strong)"
    elif abs_loglr < 6.9:
        strength = "Bukti kuat (strong)"
    else:
        strength = "Bukti sangat kuat (very strong)"
    return f"{strength} mendukung hipotesis {hyp} [LR = {lr:.2f}]"


def _extract_vectors(audio: np.ndarray, sr: int, ecapa: ECAPAExtractor):
    mfcc_dict = extract_spectral(audio, sr)
    vec_mfcc = np.array([mfcc_dict[k] for k in sorted(mfcc_dict.keys())], dtype=np.float32)

    lfcc_dict = extract_lfcc(audio, sr)
    vec_lfcc = np.array([lfcc_dict[k] for k in sorted(lfcc_dict.keys())], dtype=np.float32)

    vec_ecapa = ecapa.extract_embedding_from_array(audio, sample_rate=sr)
    norm = np.linalg.norm(vec_ecapa)
    if norm > 1e-12:
        vec_ecapa = vec_ecapa / norm
    return vec_mfcc, vec_lfcc, vec_ecapa


def verify_pair_1on1(
    ref_audio_path: str,
    test_audio_path: str,
    mismatch_mode: str = "clean",
    models_dir: str = "models/v2",
    target_sr: int = 16000,
):
    ref_path = Path(ref_audio_path)
    test_path = Path(test_audio_path)
    models_path = Path(models_dir)

    if not ref_path.exists():
        print(f"[ERR] File audio referensi tidak ditemukan: {ref_path}")
        return
    if not test_path.exists():
        print(f"[ERR] File audio uji tidak ditemukan: {test_path}")
        return

    print("\n" + "=" * 75)
    print("       DEMO VERIFIKASI SUARA FORENSIK 1-ON-1 (VCTK CORPUS v0.92)       ")
    print("=" * 75)
    print(f"Audio 1 (Known / Referensi) : {ref_path}")
    print(f"Audio 2 (Questioned / Uji)  : {test_path}")
    print(f"Kondisi Audio Uji           : {mismatch_mode.upper()}")

    # 1. Load & Downsample konsisten ke 16 kHz mono
    audio_ref, sr_ref = librosa.load(str(ref_path), sr=target_sr, mono=True)
    audio_test_raw, sr_test = librosa.load(str(test_path), sr=target_sr, mono=True)
    audio_test = apply_mismatch_filter(audio_test_raw, sr_test, mismatch_mode)

    print(f"Durasi Audio 1              : {len(audio_ref)/sr_ref:.2f} detik (16 kHz mono)")
    print(f"Durasi Audio 2 (setelah fx) : {len(audio_test)/sr_test:.2f} detik (16 kHz mono)")

    # 2. Ekstraksi Fitur (MFCC 123-d, LFCC 123-d, Frozen ECAPA-TDNN 192-d)
    ecapa = ECAPAExtractor(use_mock=False, device="cpu")
    m_ref, l_ref, e_ref = _extract_vectors(audio_ref, sr_ref, ecapa)
    m_test, l_test, e_test = _extract_vectors(audio_test, sr_test, ecapa)

    # 3. Cosine Similarity Raw Scores
    score_mfcc = compute_cosine_similarity(m_ref, m_test)
    score_lfcc = compute_cosine_similarity(l_ref, l_test)
    score_ecapa = compute_cosine_similarity(e_ref, e_test)

    # 4. Calibrated LogLR & Logistic Regression Fusion
    cal_mfcc = LogLRCalibrator.load(str(models_path / "calibrator_mfcc.joblib"))
    cal_lfcc = LogLRCalibrator.load(str(models_path / "calibrator_lfcc.joblib"))
    cal_ecapa = LogLRCalibrator.load(str(models_path / "calibrator_ecapa.joblib"))
    fuser = joblib.load(models_path / "fusion_model.joblib")

    loglr_mfcc = float(cal_mfcc.transform([score_mfcc])[0])
    loglr_lfcc = float(cal_lfcc.transform([score_lfcc])[0])
    loglr_ecapa = float(cal_ecapa.transform([score_ecapa])[0])
    loglr_fused = float(fuser.transform([[score_mfcc, score_lfcc, score_ecapa]])[0])

    print("\n" + "-" * 75)
    print("1. RAW SCORE (COSINE SIMILARITY):")
    print("-" * 75)
    print(f"  * MFCC  (123-dim)     : {score_mfcc:+.4f}")
    print(f"  * LFCC  (123-dim)     : {score_lfcc:+.4f}")
    print(f"  * ECAPA (192-dim)     : {score_ecapa:+.4f}")

    print("\n" + "-" * 75)
    print("2. CALIBRATED EVIDENCE STRENGTH (LOG-LIKELIHOOD RATIO / LogLR):")
    print("-" * 75)
    print(f"  * logLR MFCC          : {loglr_mfcc:+.4f}  (LR = {np.exp(np.clip(loglr_mfcc, -20, 20)):.2f})")
    print(f"  * logLR LFCC          : {loglr_lfcc:+.4f}  (LR = {np.exp(np.clip(loglr_lfcc, -20, 20)):.2f})")
    print(f"  * logLR ECAPA (Single): {loglr_ecapa:+.4f}  (LR = {np.exp(np.clip(loglr_ecapa, -20, 20)):.2f})")
    print(f"  * logLR FUSION        : {loglr_fused:+.4f}  (LR = {np.exp(np.clip(loglr_fused, -20, 20)):.2f})")

    print("\n" + "=" * 75)
    print("3. INTERPRETASI SKALA VERBAL FORENSIK (STANDAR ENFSI):")
    print("=" * 75)
    print(f"  * ECAPA Single : {get_verbal_scale_interpretation(loglr_ecapa)}")
    print(f"  * Fusion       : {get_verbal_scale_interpretation(loglr_fused)}")
    print("=" * 75 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Demo Verifikasi Suara Forensik 1-on-1 (VCTK)")
    parser.add_argument(
        "--ref",
        type=str,
        default="data/raw/vctk/wav48_silence_trimmed/p230/p230_001_mic1.flac",
        help="Path file audio referensi (Known)",
    )
    parser.add_argument(
        "--test",
        type=str,
        default="data/raw/vctk/wav48_silence_trimmed/p230/p230_002_mic1.flac",
        help="Path file audio uji (Questioned)",
    )
    parser.add_argument(
        "--mismatch",
        type=str,
        default="clean",
        choices=["clean", "duration_1s", "duration_2s", "noise_20db", "noise_10db", "telephone", "codec_8bit"],
        help="Simulasi kondisi mismatch pada audio uji",
    )
    args = parser.parse_args()
    verify_pair_1on1(args.ref, args.test, mismatch_mode=args.mismatch)
