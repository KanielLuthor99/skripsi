# VCTK CORPUS v0.92 — AUDIT & DISTRIBUTION REPORT

**Dokumen:** VCTK_DISTRIBUTION_REPORT.md  
**Tanggal Pelaksanaan:** 2026-11-25 02:51:47  
**Tujuan:** Verifikasi dataset VCTK Corpus v0.92 untuk penelitian Forensic Voice Comparison (FVC).  
**Status Batasan:** TAHAP 4 SELESAI — Belum ada speaker split, trial pairs, ekstraksi fitur (MFCC/LFCC/ECAPA), atau scoring/evaluasi.

---

## 1. Provenance & Integritas File Unduhan

| Parameter | Keterangan / Nilai Terverifikasi |
|---|---|
| **Landing Page Resmi** | [https://datashare.ed.ac.uk/handle/10283/3443](https://datashare.ed.ac.uk/handle/10283/3443) |
| **DOI Resmi** | `10.7488/ds/2645` |
| **Institusi Penerbit** | Centre for Speech Technology Research (CSTR), University of Edinburgh |
| **URL Sumber Langsung** | `https://datashare.ed.ac.uk/server/api/core/bitstreams/535f4286-e54c-4038-838c-a02285e32cb2/content` |
| **File Arsip Asli** | `data/raw/downloads/VCTK-Corpus-0.92.zip` |
| **Status Penyimpanan** | Arsip asli disimpan utuh tanpa modifikasi di `data/raw/downloads/` |
| **Waktu Download** | 2026-11-25 01:43:37 |
| **Ukuran File Arsip** | 10.94 GB (11,747,302,977 bytes) |
| **SHA-256 Checksum** | `f96258be9fdc2cbff6559541aae7ea4f59df3fcaf5cf963aae5ca647357e359c` |
| **ETag Server** | `"8a6ba2946b36fcbef0212cad601f4bfa"` |
| **Dataset Lama** | **TIDAK TERSENTUH** (`data/raw/real_samples/` & `data/raw/demo_samples/` tetap aman) |

---

## 2. Ringkasan Ekstraksi & Struktur Folder

- **Folder Tujuan Ekstraksi:** `data/raw/vctk/`
- **Subdirektori Audio Terdeteksi:** `data\raw\vctk\wav48_silence_trimmed`
- **Total Speaker Ditemukan:** **109** speaker
- **Total File Audio Berhasil Diekstrak:** **87,532** file

---

## 3. Parameter Teknis Audio

| Parameter | Nilai Hasil Verifikasi | Status |
|---|---|---|
| **Format File** | FLAC (Free Lossless Audio Codec) & WAV | ✅ Lossless Audio |
| **Sample Rate** | 48000 Hz | ✅ Asli rekaman studio |
| **Jumlah Kanal** | 1 (Mono) | ✅ Sesuai standar |
| **File Kosong (0 byte)** | **0** file | ✅ Tidak ada file kosong |
| **File Rusak / Unreadable** | **0** file | ✅ Semua file valid |

---

## 4. Distribusi Utterance per Speaker

| Metrik Utterance | Nilai Statistik |
|---|---|
| **Total Utterance Keseluruhan** | **87,532** |
| **Minimum Utterance per Speaker** | **172** |
| **Maksimum Utterance per Speaker** | **1004** |
| **Rata-rata Utterance per Speaker** | **803.05** |
| **Median Utterance per Speaker** | **834.0** |

---

## 5. Distribusi Durasi Audio

| Metrik Durasi | Nilai |
|---|---|
| **Total Durasi Koleksi** | **81.71 jam** (294,168.0 detik) |
| **Durasi Terpendek (Min)** | **1.22 detik** |
| **Durasi Terpanjang (Max)** | **16.56 detik** |
| **Rata-rata Durasi per Utterance** | **3.36 detik** |
| **Median Durasi per Utterance** | **3.12 detik** |

---

## 6. Kelayakan Speaker untuk Desain Split (Syarat Minimal ≥ 8 Utterance)

- **Speaker Memenuhi Syarat (≥ 8 Utterance):** **109 speaker** (100% dari total yang memenuhi syarat)
- **Speaker Tidak Memenuhi Syarat (< 8 Utterance):** **0 speaker**

### Daftar Speaker yang Memiliki Minimal 8 Utterance:
p225, p226, p227, p228, p229, p230, p231, p232, p233, p234, p236, p237, p238, p239, p240, p241, p243, p244, p245, p246, p247, p248, p249, p250, p251, p252, p253, p254, p255, p256, p257, p258, p259, p260, p261, p262, p263, p264, p265, p266, p267, p268, p269, p270, p271, p272, p273, p274, p275, p276, p277, p278, p279, p280, p281, p282, p283, p284, p285, p286, p287, p288, p292, p293, p294, p295, p297, p298, p299, p300, p301, p302, p303, p304, p305, p306, p307, p308, p310, p311, p312, p313, p314, p315, p316, p317, p318, p323, p326, p329, p330, p333, p334, p335, p336, p339, p340, p341, p343, p345, p347, p351, p360, p361, p362, p363, p364, p374, p376

> [!NOTE] Semua speaker yang terdeteksi memiliki jumlah utterance yang jauh melampaui batas minimum 8 utterance.

---

## 7. Rincian Utterance per Speaker (Tabel Lengkap)

| ID Speaker | Jumlah Utterance | Rata-rata Durasi (detik) | Total Durasi (detik) | Status Kelayakan (≥8) |
|---|---|---|---|---|
| `p225` | 462 | 3.56s | 1644.3s | Memenuhi |
| `p226` | 712 | 3.74s | 2659.9s | Memenuhi |
| `p227` | 778 | 3.38s | 2629.0s | Memenuhi |
| `p228` | 732 | 3.89s | 2844.9s | Memenuhi |
| `p229` | 758 | 3.08s | 2335.7s | Memenuhi |
| `p230` | 794 | 3.51s | 2789.4s | Memenuhi |
| `p231` | 912 | 2.59s | 2364.3s | Memenuhi |
| `p232` | 822 | 2.88s | 2364.4s | Memenuhi |
| `p233` | 744 | 3.44s | 2559.0s | Memenuhi |
| `p234` | 714 | 3.37s | 2402.9s | Memenuhi |
| `p236` | 984 | 2.72s | 2677.6s | Memenuhi |
| `p237` | 678 | 3.52s | 2386.2s | Memenuhi |
| `p238` | 908 | 3.82s | 3468.5s | Memenuhi |
| `p239` | 1004 | 3.05s | 3060.7s | Memenuhi |
| `p240` | 754 | 3.21s | 2417.9s | Memenuhi |
| `p241` | 706 | 3.20s | 2261.3s | Memenuhi |
| `p243` | 786 | 3.82s | 3004.6s | Memenuhi |
| `p244` | 840 | 3.06s | 2566.5s | Memenuhi |
| `p245` | 708 | 3.55s | 2510.0s | Memenuhi |
| `p246` | 716 | 3.59s | 2569.4s | Memenuhi |
| `p247` | 950 | 3.25s | 3087.9s | Memenuhi |
| `p248` | 752 | 3.58s | 2689.5s | Memenuhi |
| `p249` | 670 | 3.42s | 2290.8s | Memenuhi |
| `p250` | 962 | 2.75s | 2642.3s | Memenuhi |
| `p251` | 728 | 3.27s | 2380.8s | Memenuhi |
| `p252` | 790 | 3.41s | 2697.1s | Memenuhi |
| `p253` | 750 | 3.06s | 2295.3s | Memenuhi |
| `p254` | 792 | 2.98s | 2363.6s | Memenuhi |
| `p255` | 758 | 3.43s | 2597.8s | Memenuhi |
| `p256` | 638 | 4.08s | 2605.5s | Memenuhi |
| `p257` | 868 | 2.63s | 2284.2s | Memenuhi |
| `p258` | 826 | 3.02s | 2494.5s | Memenuhi |
| `p259` | 962 | 3.38s | 3252.5s | Memenuhi |
| `p260` | 712 | 3.07s | 2187.7s | Memenuhi |
| `p261` | 948 | 3.03s | 2871.4s | Memenuhi |
| `p262` | 788 | 3.49s | 2752.1s | Memenuhi |
| `p263` | 942 | 3.12s | 2939.6s | Memenuhi |
| `p264` | 966 | 3.70s | 3576.3s | Memenuhi |
| `p265` | 696 | 3.89s | 2709.5s | Memenuhi |
| `p266` | 844 | 2.94s | 2481.8s | Memenuhi |
| `p267` | 834 | 2.94s | 2450.3s | Memenuhi |
| `p268` | 812 | 3.85s | 3125.9s | Memenuhi |
| `p269` | 792 | 3.20s | 2531.4s | Memenuhi |
| `p270` | 924 | 3.21s | 2969.8s | Memenuhi |
| `p271` | 908 | 3.43s | 3112.1s | Memenuhi |
| `p272` | 822 | 3.25s | 2675.6s | Memenuhi |
| `p273` | 866 | 2.98s | 2576.4s | Memenuhi |
| `p274` | 932 | 3.52s | 3284.8s | Memenuhi |
| `p275` | 832 | 3.07s | 2556.1s | Memenuhi |
| `p276` | 924 | 3.48s | 3217.1s | Memenuhi |
| `p277` | 916 | 3.23s | 2959.6s | Memenuhi |
| `p278` | 818 | 3.33s | 2726.0s | Memenuhi |
| `p279` | 810 | 2.94s | 2381.9s | Memenuhi |
| `p280` | 410 | 3.69s | 1513.3s | Memenuhi |
| `p281` | 918 | 3.25s | 2983.4s | Memenuhi |
| `p282` | 732 | 3.43s | 2507.3s | Memenuhi |
| `p283` | 938 | 3.00s | 2818.5s | Memenuhi |
| `p284` | 850 | 3.01s | 2559.7s | Memenuhi |
| `p285` | 806 | 2.85s | 2299.0s | Memenuhi |
| `p286` | 934 | 3.20s | 2989.6s | Memenuhi |
| `p287` | 848 | 3.06s | 2592.7s | Memenuhi |
| `p288` | 824 | 3.34s | 2749.6s | Memenuhi |
| `p292` | 822 | 3.10s | 2546.6s | Memenuhi |
| `p293` | 792 | 4.34s | 3437.3s | Memenuhi |
| `p294` | 846 | 3.33s | 2821.0s | Memenuhi |
| `p295` | 832 | 3.83s | 3188.0s | Memenuhi |
| `p297` | 834 | 3.88s | 3239.2s | Memenuhi |
| `p298` | 810 | 4.19s | 3395.8s | Memenuhi |
| `p299` | 810 | 3.36s | 2719.1s | Memenuhi |
| `p300` | 796 | 4.38s | 3486.3s | Memenuhi |
| `p301` | 822 | 4.45s | 3657.2s | Memenuhi |
| `p302` | 622 | 3.72s | 2312.8s | Memenuhi |
| `p303` | 704 | 4.51s | 3172.5s | Memenuhi |
| `p304` | 846 | 3.35s | 2832.3s | Memenuhi |
| `p305` | 844 | 3.45s | 2912.6s | Memenuhi |
| `p306` | 690 | 4.94s | 3408.0s | Memenuhi |
| `p307` | 840 | 4.24s | 3558.4s | Memenuhi |
| `p308` | 846 | 3.69s | 3122.0s | Memenuhi |
| `p310` | 846 | 3.61s | 3051.8s | Memenuhi |
| `p311` | 846 | 3.28s | 2778.0s | Memenuhi |
| `p312` | 834 | 3.03s | 2523.7s | Memenuhi |
| `p313` | 842 | 3.65s | 3071.5s | Memenuhi |
| `p314` | 846 | 3.49s | 2953.7s | Memenuhi |
| `p315` | 172 | 3.28s | 564.0s | Memenuhi |
| `p316` | 842 | 3.42s | 2878.1s | Memenuhi |
| `p317` | 846 | 3.32s | 2811.8s | Memenuhi |
| `p318` | 844 | 3.44s | 2901.8s | Memenuhi |
| `p323` | 846 | 3.72s | 3147.6s | Memenuhi |
| `p326` | 798 | 3.28s | 2614.5s | Memenuhi |
| `p329` | 848 | 3.66s | 3105.8s | Memenuhi |
| `p330` | 846 | 3.90s | 3296.9s | Memenuhi |
| `p333` | 842 | 2.81s | 2365.7s | Memenuhi |
| `p334` | 846 | 3.13s | 2648.2s | Memenuhi |
| `p335` | 844 | 3.85s | 3249.2s | Memenuhi |
| `p336` | 836 | 2.88s | 2406.1s | Memenuhi |
| `p339` | 846 | 2.89s | 2447.2s | Memenuhi |
| `p340` | 846 | 2.56s | 2164.3s | Memenuhi |
| `p341` | 818 | 3.95s | 3231.5s | Memenuhi |
| `p343` | 776 | 3.41s | 2644.8s | Memenuhi |
| `p345` | 794 | 3.24s | 2569.2s | Memenuhi |
| `p347` | 846 | 3.28s | 2774.9s | Memenuhi |
| `p351` | 844 | 3.09s | 2604.6s | Memenuhi |
| `p360` | 848 | 2.90s | 2457.7s | Memenuhi |
| `p361` | 848 | 2.93s | 2484.6s | Memenuhi |
| `p362` | 246 | 3.24s | 798.2s | Memenuhi |
| `p363` | 838 | 2.78s | 2326.2s | Memenuhi |
| `p364` | 602 | 3.21s | 1930.4s | Memenuhi |
| `p374` | 848 | 3.18s | 2693.6s | Memenuhi |
| `p376` | 848 | 3.03s | 2566.5s | Memenuhi |

---

## 8. Kepatuhan Batasan (Tahap 5)

| Ketentuan Batasan | Status Kepatuhan | Catatan |
|---|---|---|
| Speaker split belum ditentukan | ✅ DIPATUHI | Tidak ada manifest split yang diubah/dibuat |
| Trial pairs belum dibuat | ✅ DIPATUHI | Tidak ada pair scoring yang dibentuk |
| Ekstraksi fitur belum dijalankan | ✅ DIPATUHI | MFCC, LFCC, ECAPA belum diekstrak |
| Scoring / Calibration / Evaluasi | ✅ DIPATUHI | Tidak ada komputasi skor atau pemodelan |
| Kode eksperimen lama | ✅ DIPATUHI | File eksperimen lama tidak dimodifikasi |

---

*Laporan ini dibuat secara otomatis melalui audit audio aktual VCTK Corpus v0.92.*
