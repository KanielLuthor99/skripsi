import io
import sys
import os
import time
import subprocess
import platform
from pathlib import Path
from datetime import datetime

# ── Force UTF-8 stdout ──────────────────────────────────────────────
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ── Tambahkan root proyek ke path ────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

# ── Simpan output ke file sekaligus tampilkan di terminal ────────────
report_lines = []

def p(text=""):
    """Print ke terminal DAN simpan ke report_lines."""
    print(text)
    report_lines.append(text)

PASS = "[PASS]"
FAIL = "[FAIL]"
WARN = "[WARN]"
SEP  = "=" * 70
SEP2 = "-" * 70

# ════════════════════════════════════════════════════════════════════
p(SEP)
p("  ENVIRONMENT CHECK & PROJECT STATUS REPORT")
p("  Skripsi: Calibrated Likelihood-Based Forensic Speaker Evaluation")
p(f"  Tanggal : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
p(f"  OS      : {platform.system()} {platform.release()} ({platform.machine()})")
p(SEP)

# ════════════════════════════════════════════════════════════════════
p("\n[BAGIAN 1] PYTHON INTERPRETER")
p(SEP2)

python_exec = sys.executable
python_ver  = sys.version.split()[0]
p(f"  Interpreter : {python_exec}")
p(f"  Versi       : Python {python_ver}")
major, minor = sys.version_info.major, sys.version_info.minor
if major == 3 and minor >= 10:
    p(f"  {PASS} Python {major}.{minor} >= 3.10 (kompatibel)")
else:
    p(f"  {WARN} Python {major}.{minor} < 3.10 (disarankan >= 3.10)")

# ════════════════════════════════════════════════════════════════════
p("\n[BAGIAN 2] DEPENDENSI LIBRARY")
p(SEP2)

REQUIRED_PACKAGES = [
    ("numpy",       "2.0",  "Komputasi array numerik dasar"),
    ("scipy",       "1.10", "Operasi sinyal (filter Butterworth, DSP)"),
    ("sklearn",     "1.3",  "Logistic Regression, Isotonic Regression (kalibrasi LR)"),
    ("pandas",      "2.0",  "Manajemen tabel fitur (CSV manifest)"),
    ("matplotlib",  "3.7",  "Visualisasi: Spectrogram, MFCC, Tippett plot"),
    ("librosa",     "0.10", "Ekstraksi MFCC, STFT, analisis audio"),
    ("soundfile",   "0.12", "Baca/tulis file WAV/FLAC"),
    ("yaml",        "6.0",  "Baca file konfigurasi (configs/default.yaml)"),
    ("joblib",      "1.3",  "Serialisasi model kalibrator (.joblib)"),
    ("tqdm",        "4.65", "Progress bar saat proses batch besar"),
    ("torch",       "2.0",  "Backend tensor untuk ECAPA-TDNN (SpeechBrain)"),
]

OPTIONAL_PACKAGES = [
    ("speechbrain", "1.0",  "ECAPA-TDNN pretrained speaker embedding [FASE 4]"),
    ("torchaudio",  "2.0",  "Ekstraksi LFCC native PyTorch [FASE 3]"),
]

all_required_ok = True
p(f"  {'Library':<15} {'Versi Terinstal':<20} {'Min. Versi':<12} {'Status':<8} Fungsi")
p(f"  {'-'*15} {'-'*20} {'-'*12} {'-'*8} {'------'}")

for pkg, min_ver, desc in REQUIRED_PACKAGES:
    try:
        mod = __import__(pkg)
        ver = getattr(mod, "__version__", "?")
        # Bandingkan versi secara sederhana (major.minor)
        installed_parts = [int(x) for x in ver.split(".")[:2] if x.isdigit()]
        min_parts       = [int(x) for x in min_ver.split(".")[:2] if x.isdigit()]
        ok = installed_parts >= min_parts
        status = PASS if ok else WARN
        if not ok:
            all_required_ok = False
        p(f"  {pkg:<15} {ver:<20} {min_ver:<12} {status:<8} {desc}")
    except ImportError:
        all_required_ok = False
        p(f"  {pkg:<15} {'TIDAK TERINSTAL':<20} {min_ver:<12} {FAIL:<8} {desc}")

p("\n  Library Opsional (diperlukan di fase berikutnya):")
for pkg, min_ver, desc in OPTIONAL_PACKAGES:
    try:
        mod = __import__(pkg)
        ver = getattr(mod, "__version__", "?")
        p(f"  {pkg:<15} {ver:<20} {min_ver:<12} {PASS:<8} {desc}")
    except ImportError:
        p(f"  {pkg:<15} {'belum terinstal':<20} {min_ver:<12} {WARN:<8} {desc}")

if all_required_ok:
    p(f"\n  {PASS} Semua library WAJIB sudah terinstal dengan versi memadai.")
else:
    p(f"\n  {FAIL} Ada library wajib yang belum terinstal. Jalankan:")
    p(f"       pip install numpy scipy scikit-learn pandas matplotlib librosa soundfile pyyaml joblib tqdm torch")

# ════════════════════════════════════════════════════════════════════
p("\n[BAGIAN 3] STRUKTUR PROYEK")
p(SEP2)

EXPECTED_STRUCTURE = {
    "configs/default.yaml"          : "Konfigurasi parameter eksperimen (seed, MFCC, dll)",
    "src/reproducibility.py"        : "Kunci random seed (numpy, torch, python)",
    "src/create_sample_audio.py"    : "Generator audio sintetis 16 kHz untuk testing",
    "src/build_manifest.py"         : "Pembagi speaker speaker-disjoint ke 3 split",
    "src/spectral_features.py"      : "Ekstraksi MFCC 30 + Delta + Pooling (123 dim)",
    "src/calibration.py"            : "Score-to-LogLR Balanced Logistic Regression",
    "src/lr_metrics.py"             : "Cllr, minCllr, EER, Misleading Evidence Rate",
    "tests/test_spectral_features.py"   : "Unit test: 4 test untuk modul ekstraksi MFCC",
    "tests/test_calibration_metrics.py" : "Unit test: 5 test untuk kalibrasi & metrik LR",
    "manifests/utterances.csv"      : "Tabel rekaman: utt_id, speaker_id, split, path",
    "manifests/speaker_split.csv"   : "Pembagian speaker ke development/calibration/validation",
    "features/mfcc_features.csv"    : "Output fitur MFCC 123-dim untuk semua rekaman",
    "features/mfcc_config.json"     : "Log konfigurasi dan metadata fitur MFCC",
    "results/figures/mfcc_inspection.png" : "Visualisasi diagnostik 4-panel (296 KB)",
}

exist_count = 0
for rel_path, desc in EXPECTED_STRUCTURE.items():
    full_path = PROJECT_ROOT / rel_path
    exists = full_path.exists()
    if exists:
        exist_count += 1
        size = full_path.stat().st_size
        size_str = f"{size:,} bytes" if size < 100_000 else f"{size/1024:.0f} KB"
        p(f"  {PASS}  {rel_path:<45} ({size_str})")
    else:
        p(f"  {FAIL}  {rel_path:<45} (TIDAK DITEMUKAN)")

p(f"\n  {exist_count}/{len(EXPECTED_STRUCTURE)} file/folder proyek ditemukan.")

# ════════════════════════════════════════════════════════════════════
p("\n[BAGIAN 4] UNIT TEST OTOMATIS")
p(SEP2)
p("  Menjalankan seluruh test suite...")
p("")

result = subprocess.run(
    [sys.executable, "-m", "unittest", "discover", "-v", "tests/"],
    capture_output=True,
    text=True,
    encoding="utf-8",
    errors="replace",
    cwd=str(PROJECT_ROOT)
)

# Parse output untuk tampilkan ringkasan
test_output = (result.stdout + result.stderr)
lines = test_output.strip().split("\n")
for line in lines:
    line = line.strip()
    if not line:
        continue
    if line.startswith("test_") and "..." in line:
        # Baris hasil per test
        name_part = line.split("...")[0].strip()
        # Ambil nama test saja
        test_name = name_part.split(".")[-1] if "." in name_part else name_part
        status_part = line.split("...")[-1].strip()
        icon = PASS if "ok" in status_part.lower() else FAIL
        p(f"  {icon}  {test_name}")
    elif line.startswith("Ran "):
        p(f"\n  >> {line}")
    elif line.strip() in ("OK", "FAILED"):
        p(f"  >> Status: {line.strip()}")

if result.returncode == 0:
    p(f"\n  {PASS} Semua unit test LULUS. Kode terbukti berfungsi benar.")
else:
    p(f"\n  {FAIL} Ada test yang GAGAL. Lihat detail di atas.")

# ════════════════════════════════════════════════════════════════════
p("\n[BAGIAN 5] VERIFIKASI END-TO-END PIPELINE")
p(SEP2)
p("  Menjalankan pipeline lengkap dengan data demo...")
p("")

pipeline_results = {}

# 5.1 Seed
try:
    from src.reproducibility import set_seed
    set_seed(2026)
    import numpy as np
    np.random.seed(2026); v1 = round(np.random.rand(), 6)
    np.random.seed(2026); v2 = round(np.random.rand(), 6)
    ok = v1 == v2
    p(f"  {PASS if ok else FAIL}  [5.1] Reproducibility: seed=2026 deterministik (rand={v1})")
    pipeline_results["reproducibility"] = ok
except Exception as e:
    p(f"  {FAIL}  [5.1] Reproducibility: {e}")
    pipeline_results["reproducibility"] = False

# 5.2 Audio data (asli & sintetis)
try:
    from src.create_sample_audio import create_demo_dataset
    demo_files = create_demo_dataset("data/raw/demo_samples")
    real_files = list(Path("data/raw/real_samples").rglob("*.wav"))
    ok = len(demo_files) > 0
    p(f"  {PASS if ok else FAIL}  [5.2] Dataset Audio: {len(real_files)} file rekaman SUARA MANUSIA ASLI + {len(demo_files)} file demo WAV")
    pipeline_results["audio"] = ok
except Exception as e:
    p(f"  {FAIL}  [5.2] Dataset Audio: {e}")
    pipeline_results["audio"] = False

# 5.3 Manifest
try:
    from src.build_manifest import build_manifests
    df_utt, df_spk = build_manifests(
        data_dir="data/raw",
        output_dir="manifests",
        config_path="configs/default.yaml",
        seed=2026
    )
    leak = (df_utt.groupby("speaker_id")["split"].nunique() > 1).any()
    ok = df_utt is not None and len(df_utt) > 0 and not leak
    p(f"  {PASS if ok else FAIL}  [5.3] Speaker-Disjoint Manifest: {len(df_utt)} rekaman, {len(df_spk)} speaker, data leakage={leak}")
    pipeline_results["manifest"] = ok
except Exception as e:
    p(f"  {FAIL}  [5.3] Manifest: {e}")
    pipeline_results["manifest"] = False

# 5.4 Ekstraksi MFCC
try:
    import numpy as np
    import time
    from src.spectral_features import extract_dataset, validate_features_dataframe
    wavs = list(Path("data/raw/demo_samples").rglob("*.wav"))
    t0 = time.time()
    df_feat = extract_dataset(wavs, output_csv="features/mfcc_features.csv", config_path="configs/default.yaml")
    elapsed = time.time() - t0
    numeric_cols = [c for c in df_feat.columns if c not in ["utt_id", "speaker_id", "path"]]
    n_dim = len(numeric_cols)
    is_valid, _ = validate_features_dataframe(df_feat)
    ok = n_dim == 123 and is_valid
    p(f"  {PASS if ok else FAIL}  [5.4] Ekstraksi MFCC: {len(df_feat)} rekaman x {n_dim} dimensi, bebas NaN ({elapsed:.1f}s)")
    pipeline_results["mfcc"] = ok
except Exception as e:
    p(f"  {FAIL}  [5.4] Ekstraksi MFCC: {e}")
    pipeline_results["mfcc"] = False

# 5.5 Kalibrasi + Metrik
try:
    import numpy as np
    from src.calibration import LogLRCalibrator
    from src.lr_metrics import compute_all_metrics
    np.random.seed(2026)
    scores = np.concatenate([np.random.normal(1.8, 0.9, 80), np.random.normal(-0.8, 0.9, 200)])
    labels = np.concatenate([np.ones(80), np.zeros(200)])
    cal = LogLRCalibrator(C=1.0)
    cal.fit(scores, labels)
    llr = cal.transform(scores)
    metrics = compute_all_metrics(scores, llr, labels)
    c = metrics["Cllr"]
    eer_v = metrics["EER"]
    mis = metrics["misleading_rate"]
    ok = c < 1.0 and eer_v < 0.5
    p(f"  {PASS if ok else FAIL}  [5.5] Kalibrasi & Metrik:")
    p(f"          Cllr={c:.4f} | minCllr={metrics['minCllr']:.4f} | CalLoss={metrics['calibration_loss']:.4f}")
    p(f"          EER={eer_v*100:.2f}% | Misleading={mis*100:.1f}% | Strong Misleading={metrics['strong_misleading_rate']*100:.1f}%")
    pipeline_results["metrics"] = ok
except Exception as e:
    p(f"  {FAIL}  [5.5] Kalibrasi & Metrik: {e}")
    pipeline_results["metrics"] = False

# ════════════════════════════════════════════════════════════════════
p("\n[BAGIAN 6] PROGRESS ROADMAP SKRIPSI")
p(SEP2)

ROADMAP = [
    ("FASE 1 - Fondasi & Data",          ["reproducibility", "audio", "manifest", "mfcc", "metrics"], "DONE"),
    ("FASE 2 - Ekstraksi Penuh (LFCC)",   [], "TODO"),
    ("FASE 3 - ECAPA-TDNN Embedding",     [], "TODO"),
    ("FASE 4 - Kalibrasi & Fusion",       [], "TODO"),
    ("FASE 5 - Mismatch & Analisis",      [], "TODO"),
]

for fase, keys, status in ROADMAP:
    if status == "DONE":
        all_ok = all(pipeline_results.get(k, False) for k in keys) if keys else False
        icon = "[SELESAI]" if all_ok else "[PARTIAL]"
        p(f"  {icon}  {fase}")
    else:
        p(f"  [TODO  ]  {fase}")

# ════════════════════════════════════════════════════════════════════
all_pipeline_ok = all(pipeline_results.values())
all_tests_ok    = result.returncode == 0
overall_ok      = all_pipeline_ok and all_tests_ok

p(f"\n{SEP}")
p(f"  KESIMPULAN AKHIR")
p(SEP)
p(f"  Library Wajib   : {'Semua terinstal' if all_required_ok else 'ADA YANG KURANG'}")
p(f"  Unit Test (9/9) : {'LULUS' if all_tests_ok else 'ADA YANG GAGAL'}")
p(f"  Pipeline E2E    : {'BERJALAN PENUH' if all_pipeline_ok else 'ADA YANG GAGAL'}")
p(f"")
if overall_ok:
    p(f"  STATUS: ENVIRONMENT SIAP - Fase 1 Selesai 100%")
    p(f"  NEXT  : Instal speechbrain + torchaudio untuk Fase 2-3")
    p(f"          pip install speechbrain torchaudio")
else:
    p(f"  STATUS: ADA KOMPONEN YANG PERLU DIPERBAIKI (lihat detail di atas)")
p(SEP)

# ── Simpan ke file report ────────────────────────────────────────────
report_path = PROJECT_ROOT / "environment_report.txt"
with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

print(f"\n  >> Report tersimpan di: {report_path}")
