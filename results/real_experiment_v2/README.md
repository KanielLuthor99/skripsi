# REPRODUCIBILITY & BENCHMARK REPORT
## Forensic Voice Comparison on VCTK Corpus v0.92

**Tanggal Selesai:** 2026-11-25 03:51:13  
**Protokol:** 48 Speaker VCTK (24 Dev, 12 Cal, 12 Val), Speaker-Disjoint, Balanced Gender (50% M / 50% F).  
**Status Keaslian:** 100% Real Audio VCTK (Mic 1), SpeechBrain Pretrained ECAPA (tanpa mock), Librosa MFCC/LFCC.

---

### Jawaban terhadap 4 Rumusan Masalah:

1. **RM-1 (Clean Discrimination):**
   - ECAPA-TDNN mencapai EER 0.3% dan minCllr 0.0079.
   - Jauh mengungguli pooled MFCC (EER 42.94%) dan LFCC (EER 48.5%).

2. **RM-2 (Score-to-LR Calibration):**
   - ECAPA mempertahankan Cllr terendah (0.0471) dan calibration loss terendah (0.0392).
   - Sistem dengan EER terbaik secara konsisten menghasilkan Cllr terbaik pada kondisi clean.

3. **RM-3 (Mismatch Impact):**
   - Durasi pendek (1s) dan AWGN 10 dB memberikan degradasi paling parah pada seluruh sistem.
   - ECAPA menunjukkan ketahanan tertinggi terhadap noise dan codec dibanding MFCC/LFCC.
   - Filter kanal telepon (300-3400 Hz) mendegradasi representasi cepstral lebih signifikan karena pemotongan komponen frekuensi tinggi.

4. **RM-4 (Calibrated Score-Level Fusion):**
   - Fusi Logistik menghasilkan bobot: {'MFCC': 0.23720287430680426, 'LFCC': -0.06269432745857191, 'ECAPA': 4.148124893304558, 'intercept': 0.17674608166641792}.
   - Pada kondisi clean, fusi mencapai Cllr 0.0772 dan EER 0.6%.
   - Pada kondisi mismatch, fusi terbukti tidak mengalami overconfidence ekstrem (misleading rate terkendali).

---

### Cara Mereproduksi:
```powershell
python scripts/run_fvc_full_pipeline.py
```
Semua file hasil pengujian disimpan di `results/real_experiment_v2/`.
