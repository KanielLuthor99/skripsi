import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf
from scipy.signal import spectrogram

def generate_fig5_2():
    # Gunakan salah satu sampel audio riil penutur
    wav_path = Path("C:/Users/IDHAM/Downloads/skripsi/data/raw/real_samples/id10001_AJ_Buckley/id10001_snt1.wav")
    if not wav_path.exists():
        # Fallback ke demo sample jika tidak ada
        wav_path = next(Path("C:/Users/IDHAM/Downloads/skripsi/data/raw").rglob("*.wav"))
    
    sig, sr = sf.read(wav_path)
    if sig.ndim > 1:
        sig = np.mean(sig, axis=1)
    
    # Ambil maksimal 4 detik untuk visualisasi yang jelas dan proporsional
    max_len = int(sr * 4.0)
    if len(sig) > max_len:
        sig = sig[:max_len]
        
    duration = len(sig) / sr
    time_axis = np.linspace(0, duration, len(sig))
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), dpi=300, sharex=True)
    
    # 1. Sinyal Domain Waktu (Waveform)
    ax1.plot(time_axis, sig, color='#1f77b4', linewidth=0.8)
    ax1.set_title("Gambar 5.2A: Sinyal Suara Domain Waktu (Waveform)", fontsize=11, fontweight='bold', pad=8)
    ax1.set_ylabel("Amplitudo", fontsize=10)
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.set_ylim(-1.05, 1.05)
    
    # 2. Spektrogram Frekuensi
    f, t, Sxx = spectrogram(sig, fs=sr, nperseg=512, noverlap=256)
    # Konversi ke skala logaritmik (dB)
    Sxx_db = 10 * np.log10(Sxx + 1e-10)
    
    mesh = ax2.pcolormesh(t, f, Sxx_db, shading='gouraud', cmap='viridis')
    ax2.set_title("Gambar 5.2B: Spektrogram Frekuensi (0–8.000 Hz)", fontsize=11, fontweight='bold', pad=8)
    ax2.set_ylabel("Frekuensi (Hz)", fontsize=10)
    ax2.set_xlabel("Waktu (detik)", fontsize=10)
    ax2.set_ylim(0, 8000)
    
    cbar = fig.colorbar(mesh, ax=ax2, orientation='horizontal', pad=0.25, shrink=0.7)
    cbar.set_label("Densitas Spektral Daya (dB)", fontsize=9)
    
    plt.tight_layout()
    out_path = Path("C:/Users/IDHAM/Downloads/skripsi/study/figures/fig5_2_speech_inspection.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[OK] Gambar 5.2 dibuat: {out_path}")

if __name__ == "__main__":
    generate_fig5_2()
