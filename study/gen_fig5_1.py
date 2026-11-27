"""
Generate Figure 5.1 - Arsitektur Pipeline Sistem Verifikasi Forensik 1-on-1
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patheffects as pe
from pathlib import Path

FIGS_DIR = Path("C:/Users/IDHAM/Downloads/skripsi/study/figures")
FIGS_DIR.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(16, 10), dpi=300)
ax.set_xlim(0, 16)
ax.set_ylim(0, 10)
ax.axis('off')

# ── helper functions ─────────────────────────────────────────────────────────

def box(ax, x, y, w, h, label, sublabel=None,
        fc='#ddeeff', ec='#2255aa', fs=9, sfs=7.5, lw=1.5, radius=0.25):
    rect = FancyBboxPatch((x - w/2, y - h/2), w, h,
                          boxstyle=f"round,pad={radius}",
                          facecolor=fc, edgecolor=ec, linewidth=lw)
    ax.add_patch(rect)
    if sublabel:
        ax.text(x, y + 0.13, label, ha='center', va='center',
                fontsize=fs, fontweight='bold', color='#1a1a2e')
        ax.text(x, y - 0.22, sublabel, ha='center', va='center',
                fontsize=sfs, color='#333355', style='italic')
    else:
        ax.text(x, y, label, ha='center', va='center',
                fontsize=fs, fontweight='bold', color='#1a1a2e')

def arrow(ax, x1, y1, x2, y2, color='#444488', lw=1.6):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color,
                                lw=lw, connectionstyle='arc3,rad=0'))

def label_arrow(ax, x, y, txt, fs=7.5):
    ax.text(x, y, txt, ha='center', va='center',
            fontsize=fs, color='#555577',
            bbox=dict(fc='white', ec='none', pad=1))

# ── TITLE ────────────────────────────────────────────────────────────────────
ax.text(8, 9.6, "Gambar 5.1 – Arsitektur Pipeline Sistem Verifikasi Forensik 1-on-1",
        ha='center', va='center', fontsize=11, fontweight='bold', color='#1a1a2e')
ax.text(8, 9.25, "Calibrated Likelihood-Based Fusion for Forensic Speaker Verification",
        ha='center', va='center', fontsize=8.5, color='#555577', style='italic')

# ── ROW 1 : INPUT AUDIO ───────────────────────────────────────────────────────
box(ax,  4.0, 8.4, 2.6, 0.7, "[ Q ]  Audio Questioned",
    sublabel="Rekaman Bukti Tersangka", fc='#fff3cd', ec='#cc8800')
box(ax, 12.0, 8.4, 2.6, 0.7, "[ K ]  Audio Known",
    sublabel="Rekaman Referensi Pembanding", fc='#d4edda', ec='#1a7a35')

# ── ROW 2 : PREPROCESSING ─────────────────────────────────────────────────────
box(ax,  4.0, 7.2, 2.6, 0.75, "Pra-Pemrosesan",
    sublabel="Resample 16kHz · Mono · Normalisasi", fc='#e9d8fd', ec='#6610f2')
box(ax, 12.0, 7.2, 2.6, 0.75, "Pra-Pemrosesan",
    sublabel="Resample 16kHz · Mono · Normalisasi", fc='#e9d8fd', ec='#6610f2')

# arrows input → preproc
arrow(ax,  4.0, 8.05,  4.0, 7.57)
arrow(ax, 12.0, 8.05, 12.0, 7.57)

# ── MISMATCH LABEL (optional simulator box) ───────────────────────────────────
box(ax, 8.0, 7.2, 2.4, 0.65, "Simulator Gangguan",
    sublabel="Noise / Kanal / Codec / Durasi", fc='#fde8e8', ec='#cc3300', lw=1.2)
ax.annotate('', xy=(5.3, 7.2), xytext=(6.8, 7.2),
            arrowprops=dict(arrowstyle='->', color='#cc3300', lw=1.2, linestyle='dashed'))
ax.annotate('', xy=(10.7, 7.2), xytext=(9.2, 7.2),
            arrowprops=dict(arrowstyle='->', color='#cc3300', lw=1.2, linestyle='dashed'))

# ── ROW 3 : FEATURE EXTRACTION (3 parallel lanes) ───────────────────────────
# Q side
box(ax,  2.0, 5.9, 2.0, 0.75, "MFCC",
    sublabel="123-dim Mel-Cepstral", fc='#cce5ff', ec='#004085')
box(ax,  4.6, 5.9, 2.0, 0.75, "LFCC",
    sublabel="123-dim Linear-Freq", fc='#d1ecf1', ec='#0c5460')
box(ax,  7.2, 5.9, 2.0, 0.75, "ECAPA-TDNN",
    sublabel="192-dim Deep Embed.", fc='#d4edda', ec='#1a7a35')

# K side
box(ax,  9.6, 5.9, 2.0, 0.75, "MFCC",
    sublabel="123-dim Mel-Cepstral", fc='#cce5ff', ec='#004085')
box(ax, 12.2, 5.9, 2.0, 0.75, "LFCC",
    sublabel="123-dim Linear-Freq", fc='#d1ecf1', ec='#0c5460')
box(ax, 14.8, 5.9, 2.0, 0.75, "ECAPA-TDNN",
    sublabel="192-dim Deep Embed.", fc='#d4edda', ec='#1a7a35')

# preproc → extractors
for xd, xk in [(2.0, 9.6), (4.6, 12.2), (7.2, 14.8)]:
    arrow(ax,  4.0, 6.82, xd, 6.28)
    arrow(ax, 12.0, 6.82, xk, 6.28)

# ── ROW 4 : COSINE SCORING ───────────────────────────────────────────────────
box(ax,  5.6, 4.6, 2.5, 0.65, "Cosine Scoring",
    sublabel="s = vQ · vK / ‖vQ‖·‖vK‖  ∈ [−1,+1]", fc='#fff3cd', ec='#856404')
box(ax,  8.0, 4.6, 2.5, 0.65, "Cosine Scoring",
    sublabel="s = vQ · vK / ‖vQ‖·‖vK‖  ∈ [−1,+1]", fc='#fff3cd', ec='#856404')
box(ax, 10.4, 4.6, 2.5, 0.65, "Cosine Scoring",
    sublabel="s = vQ · vK / ‖vQ‖·‖vK‖  ∈ [−1,+1]", fc='#fff3cd', ec='#856404')

# extractors → cosine scoring (pair-wise)
arrow(ax,  2.0, 5.52,  5.6, 4.93)   # MFCC Q
arrow(ax,  9.6, 5.52,  5.6, 4.93)   # MFCC K
arrow(ax,  4.6, 5.52,  8.0, 4.93)   # LFCC Q
arrow(ax, 12.2, 5.52,  8.0, 4.93)   # LFCC K
arrow(ax,  7.2, 5.52, 10.4, 4.93)   # ECAPA Q
arrow(ax, 14.8, 5.52, 10.4, 4.93)   # ECAPA K

label_arrow(ax, 3.4, 5.1,  "s_MFCC", 7.2)
label_arrow(ax, 7.0, 5.1,  "s_LFCC", 7.2)
label_arrow(ax, 11.3, 5.1, "s_ECAPA", 7.2)

# ── ROW 5 : CALIBRATION ──────────────────────────────────────────────────────
box(ax,  5.6, 3.5, 2.5, 0.65, "Kalibrasi Log-LR",
    sublabel="log₁₀(LR) = (w·s + b)/ln(10)", fc='#f8d7da', ec='#842029')
box(ax,  8.0, 3.5, 2.5, 0.65, "Kalibrasi Log-LR",
    sublabel="log₁₀(LR) = (w·s + b)/ln(10)", fc='#f8d7da', ec='#842029')
box(ax, 10.4, 3.5, 2.5, 0.65, "Kalibrasi Log-LR",
    sublabel="log₁₀(LR) = (w·s + b)/ln(10)", fc='#f8d7da', ec='#842029')

arrow(ax,  5.6, 4.27,  5.6, 3.83)
arrow(ax,  8.0, 4.27,  8.0, 3.83)
arrow(ax, 10.4, 4.27, 10.4, 3.83)

# ── ROW 6 : LOGISTIC FUSION ──────────────────────────────────────────────────
box(ax, 8.0, 2.4, 5.0, 0.75, "Logistic Fusion",
    sublabel="log₁₀(LR)_fusi = Σ wᵢ · log₁₀(LR)ᵢ + b   (Regresi Logistik Multivariat)",
    fc='#e2d9f3', ec='#4b2d8f')

arrow(ax,  5.6, 3.17,  8.0 - 1.5, 2.77)
arrow(ax,  8.0, 3.17,  8.0,       2.77)
arrow(ax, 10.4, 3.17,  8.0 + 1.5, 2.77)

# ── ROW 7 : OUTPUT ───────────────────────────────────────────────────────────
box(ax, 8.0, 1.3, 7.5, 0.80,
    "KELUARAN: Nilai log₁₀(LR) per Sistem + Fusi",
    sublabel="Interpretasi Skala Verbal ENFSI  →  Mendukung Hp atau Hd",
    fc='#1a7a35', ec='#0a3d1a', fs=9.5, sfs=8, lw=2)

ax.text(8.0, 1.3 + 0.0, '', ha='center')   # placeholder kept

arrow(ax, 8.0, 2.02, 8.0, 1.70)

# ── ENFSI SCALE legend ────────────────────────────────────────────────────────
legend_items = [
    mpatches.Patch(color='#fff3cd', label='Audio Input (Q dan K)'),
    mpatches.Patch(color='#e9d8fd', label='Pra-Pemrosesan'),
    mpatches.Patch(color='#cce5ff', label='Ekstraksi Fitur Spektral (MFCC/LFCC)'),
    mpatches.Patch(color='#d4edda', label='Ekstraksi Deep Embedding (ECAPA-TDNN)'),
    mpatches.Patch(color='#fff3cd', label='Penghitungan Skor Kosinus'),
    mpatches.Patch(color='#f8d7da', label='Kalibrasi Log-Likelihood Ratio'),
    mpatches.Patch(color='#e2d9f3', label='Fusi Logistik Multivariat'),
    mpatches.Patch(color='#1a7a35', label='Keluaran & Interpretasi ENFSI'),
]
ax.legend(handles=legend_items, loc='lower left', fontsize=7,
          frameon=True, framealpha=0.95, bbox_to_anchor=(0.0, 0.0),
          title='Keterangan Komponen', title_fontsize=7.5)

plt.tight_layout(pad=0.5)
out = FIGS_DIR / "fig5_1_architecture.png"
plt.savefig(out, dpi=300, bbox_inches='tight')
plt.close()
print(f"[OK] Gambar 5.1 disimpan: {out}")
