# DOKUMEN MASTER TABEL & ANALISIS PENGUJIAN SKRIPSI
## Forensic Voice Comparison (FVC) Menggunakan VCTK Corpus v0.92
**Peneliti:** Farrel  
**Dataset:** VCTK Corpus v0.92 (Edinburgh DataShare, DOI: `10.7488/ds/2645`)  
**Protokol:** 48 Speaker VCTK (24 Dev, 12 Cal, 12 Val), *Speaker-Disjoint*, 384 Utterances (Mic 1, 16 kHz)  
**Evaluasi:** 666 Pasangan Uji Validasi (336 Target / Same-Speaker, 330 Non-Target / Different-Speaker)  
**Status Keaslian:** 100% Real Audio Waveform (Tanpa Skor Simulasi, Tanpa Mock Embedding)

---

## DAFTAR ISI TABEL UTAMA

1. **TABEL 1:** Evaluasi Komparatif Kondisi Bersih (*Clean Baseline*) — Menjawab RM-1 & RM-2
2. **TABEL 2:** Evaluasi Lengkap Ketahanan 4 Kondisi Mismatch Audio Aktual — Menjawab RM-3
3. **TABEL 3:** Komparasi Fusi Terkalibrasi (*Calibrated Fusion*) vs Sistem Tunggal Terbaik (*ECAPA*) & Diagnosis *Overconfidence* — Menjawab RM-4
4. **TABEL 4:** Matriks Sintesis Jawaban Terhadap 4 Rumusan Masalah Penelitian
5. **PANDUAN INTERPRETASI:** Formula Matematis, Metrik Forensik, & Skala Verbal ENFSI

---

# TABEL 1: EVALUASI KOMPARATIF KONDISI BERSIH (CLEAN BASELINE)
### Menjawab Rumusan Masalah 1 (RM-1) dan Rumusan Masalah 2 (RM-2)

Tabel ini merangkum kinerja diskriminasi mentah (*raw score*) dan kalibrasi logistik (*score-to-LR*) pada Validation Set (666 trial pairs) yang penuturnya tidak pernah dilatihkan (*unseen speakers*).

| No | Sistem Representasi | Tipe Evidence | Dimensi Fitur | EER (%) | $\min C_{llr}$ | $C_{llr}$ Aktual | $C_{llr}^{loss}$ | Misleading Rate (%) | Strong Misleading (%) | Interpretasi Nilai Pembuktian Forensik |
|:---:|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **1** | **MFCC (Pooled)** | Akustik Spektral | 123-dim | 42,94% | 0,8993 | 0,9653 | 0,0660 | 42,49% | 0,00% | **Sangat Lemah / Tidak Informatif.** Nilai $C_{llr} \approx 1,0$ menandakan sistem hampir tidak memberikan kekuatan bukti pembeda penutur. |
| **2** | **LFCC (Pooled)** | Akustik Spektral Linier | 123-dim | 48,50% | 0,9510 | 0,9884 | 0,0374 | 48,35% | 0,00% | **Mendekati Tebakan Acak.** EER mendekati 50% dan $C_{llr} \approx 1,0$. Fitur linier tanpa pemodelan temporal mikro gagal memisahkan identitas teks-bebas. |
| **3** | **ECAPA-TDNN** | Deep Speaker Embedding | 192-dim | **0,30%** | **0,0079** | **0,0471** | **0,0392** | **0,60%** | **0,00%** | **Unggul Mutlak (Sangat Kuat).** EER sangat rendah (0,30%), $C_{llr} = 0,0471$ membuktikan nilai bukti sangat tajam dengan kesalahan salah arah hanya 0,60%. |
| **4** | **Calibrated Fusion** | Fusi Skor Logistik | 3 skor | 0,60% | 0,0083 | 0,0772 | 0,0689 | 0,60% | 0,00% | **Kuat, Namun Sedikit Terdistorsi.** Performa sangat baik tetapi sedikit di bawah ECAPA tunggal karena masuknya komponen noise dari MFCC/LFCC. |

### Penjelasan & Catatan Analisis Akademis Tabel 1:
1. **Analisis RM-1 (Diskriminasi Mentah):**
   * Vektor *deep embedding* ECAPA-TDNN membuktikan superioritas mutlak atas representasi pooled cepstral (EER 0,30% vs 42,94% pada MFCC dan 48,50% pada LFCC).
   * Nilai $\min C_{llr}$ ECAPA yang mencapai 0,0079 menunjukkan bahwa potensi diskriminasi intrinsik arsitektur *Time-Delay Neural Network* yang dipadukan dengan *Squeeze-and-Excitation* (SE) mampu mengekstraksi karakteristik saluran vokal secara invarian terhadap variasi teks kalimat.
2. **Analisis RM-2 (Kalibrasi Skor ke Log-Likelihood Ratio):**
   * Sistem dengan EER terbaik secara konsisten menghasilkan nilai $C_{llr}$ terbaik. Kalibrasi regresi logistik univariat berhasil mempertahankan kualitas probabilitas ECAPA dengan *calibration loss* ($C_{llr}^{loss}$) yang sangat minim yaitu 0,0392 ($C_{llr} = 0,0471$).
   * Tingkat bukti menyesatkan (*misleading evidence rate*) pada ECAPA hanya 0,60% (hanya 4 dari 666 trial), dan persentase *strong misleading* adalah 0,00%, memenuhi standar keandalan alat bukti ilmiah di pengadilan (*Daubert standard*).

---

# TABEL 2: EVALUASI LENGKAP KETAHANAN 4 KONDISI MISMATCH AUDIO AKTUAL
### Menjawab Rumusan Masalah 3 (RM-3)

Tabel ini menyajikan seluruh metrik evaluasi ketika rekaman barang bukti uji (*questioned speech*) mengalami **transformasi sinyal digital aktual** pada 6 skenario mismatch, dibandingkan terhadap kondisi bersih (*clean baseline*).

| Kondisi Akustik / Kanal | Sistem Representasi | EER (%) | $\Delta$ EER vs Clean | $\min C_{llr}$ | $C_{llr}$ | $\Delta C_{llr}$ vs Clean | $C_{llr}^{loss}$ | Misleading Rate (%) | Strong Misleading (%) | Status Ketahanan & Tingkat Degradasi Forensik |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **Clean Baseline**<br>*(Audio Asli Studio)* | MFCC<br>LFCC<br>**ECAPA-TDNN** | 42,94%<br>48,50%<br>**0,30%** | —<br>—<br>— | 0,8993<br>0,9510<br>**0,0079** | 0,9653<br>0,9884<br>**0,0471** | —<br>—<br>— | 0,0660<br>0,0374<br>**0,0392** | 42,49%<br>48,35%<br>**0,60%** | 0,00%<br>0,00%<br>**0,00%** | **Baseline Rujukan.** Nilai dasar untuk mengukur seluruh pergeseran akibat degradasi sinyal. |
| **1. Durasi 2,0 Detik**<br>*(Short Duration)* | MFCC<br>LFCC<br>**ECAPA-TDNN** | 44,59%<br>46,85%<br>**0,90%** | +1,65%<br>-1,65%<br>+0,60% | 0,9655<br>0,9772<br>**0,0381** | 1,0114<br>0,9992<br>**0,1263** | +0,0461<br>+0,0108<br>+0,0792 | 0,0459<br>0,0220<br>**0,0882** | 44,29%<br>46,85%<br>**2,85%** | 0,00%<br>0,00%<br>**0,00%** | **Degradasi Ringan pada ECAPA.** $C_{llr}$ naik menjadi 0,1263 namun bukti tetap sangat kuat. MFCC melampaui batas $C_{llr} = 1,0$. |
| **2. Durasi 1,0 Detik**<br>*(Extreme Short Duration)* | MFCC<br>LFCC<br>**ECAPA-TDNN** | 43,24%<br>45,80%<br>**3,45%** | +0,30%<br>-2,70%<br>**+3,15%** | 0,9664<br>0,9759<br>**0,1048** | 1,0433<br>1,0043<br>**0,3465** | +0,0780<br>+0,0159<br>**+0,2994** | 0,0769<br>0,0284<br>**0,2417** | 44,59%<br>46,55%<br>**10,66%** | 0,00%<br>0,00%<br>**0,00%** | **Faktor Paling Merusak ECAPA.** Lonjakan $\Delta C_{llr} = +0,2994$ dan $C_{llr}^{loss} = 0,2417$. Keterbatasan bingkai fonetik trans-segmental. |
| **3. AWGN Noise (SNR 20 dB)**<br>*(Moderate Noise)* | MFCC<br>LFCC<br>**ECAPA-TDNN** | 43,24%<br>43,24%<br>**1,65%** | +0,30%<br>-5,26%<br>+1,35% | 0,9814<br>0,9624<br>**0,0270** | 1,6293<br>1,0266<br>**0,1108** | +0,6640<br>+0,0382<br>+0,0637 | 0,6479<br>0,0642<br>**0,0838** | 44,59%<br>43,24%<br>**3,00%** | 0,00%<br>0,00%<br>**0,00%** | **MFCC Runtuh ($C_{llr} = 1,6293$).** ECAPA sangat tangguh ($C_{llr} = 0,1108$), hanya mengalami peningkatan error minor. |
| **4. AWGN Noise (SNR 10 dB)**<br>*(Heavy Noise)* | MFCC<br>LFCC<br>**ECAPA-TDNN** | 45,95%<br>44,29%<br>**1,35%** | +3,01%<br>-4,21%<br>+1,05% | 0,9882<br>0,9745<br>**0,0415** | **2,5673**<br>1,2998<br>**0,2042** | **+1,6020**<br>+0,3114<br>+0,1571 | **1,5791**<br>0,3253<br>**0,1627** | 47,45%<br>45,80%<br>**6,46%** | 0,00%<br>0,00%<br>**0,00%** | **Kerusakan Ekstrem pada Akustik.** $C_{llr}$ MFCC mencapai 2,5673 (kegagalan fatal). ECAPA tetap kokoh di bawah 0,21. |
| **5. Kanal Telepon (300–3400 Hz)**<br>*(Bandpass Filter G.711)* | MFCC<br>LFCC<br>**ECAPA-TDNN** | 48,20%<br>48,20%<br>**1,80%** | +5,26%<br>-0,30%<br>+1,50% | 0,9973<br>0,9884<br>**0,0644** | **1,6871**<br>1,4588<br>**0,2445** | **+0,7218**<br>+0,4704<br>+0,1974 | **0,6898**<br>0,4625<br>**0,1801** | 50,00%<br>48,35%<br>**8,71%** | 0,00%<br>0,00%<br>**0,00%** | **Pemotongan Pita Frekuensi.** MFCC/LFCC kehilangan informasi formant atas ($C_{llr} > 1,4$). ECAPA bertahan dengan baik ($C_{llr} = 0,2445$). |
| **6. Kuantisasi Codec 8-bit**<br>*(Digital Companding)* | MFCC<br>LFCC<br>**ECAPA-TDNN** | 49,25%<br>52,10%<br>**0,90%** | +6,31%<br>+3,60%<br>+0,60% | 0,9823<br>0,9892<br>**0,0124** | 1,1159<br>1,0160<br>**0,0650** | +0,1506<br>+0,0276<br>+0,0179 | 0,1336<br>0,0268<br>**0,0526** | 49,55%<br>52,10%<br>**0,90%** | 0,00%<br>0,00%<br>**0,00%** | **Ketahanan Tertinggi ECAPA.** $C_{llr}$ hanya naik tipis menjadi 0,0650 ($\Delta = +0,0179$). Distorsi non-linear kuantisasi tidak merusak embedding. |

### Penjelasan & Catatan Analisis Akademis Tabel 2:
1. **Hierarki Kerentanan Sistem Terhadap Mismatch:**
   * **Durasi 1,0 Detik Merupakan Ancaman Terbesar bagi Deep Embedding:** Berbeda dengan noise yang dapat diredam oleh representasi invarian model, pemangkasan durasi menjadi 1 detik secara fisis memotong siklus suku kata ujaran (*syllable cycles*). Lapisan *temporal pooling* ECAPA kehilangan kestabilan kovarians, memicu lonjakan $\Delta C_{llr} = +0,2994$ dan *calibration loss* menjadi 0,2417.
   * **Noise Rendah & Kanal Telepon Menghancurkan Akustik Spektral:** Nilai $C_{llr}$ MFCC melonjak hingga 2,5673 (pada AWGN 10 dB) dan 1,6871 (pada kanal telepon). Dalam ilmu forensik suara, nilai $C_{llr} > 1,0$ membuktikan bahwa sistem tidak dapat dipercaya karena tingkat kesalahannya lebih berbahaya dibanding tidak menyajikan bukti sama sekali.
   * **Superioritas ECAPA pada Codec 8-bit:** ECAPA hampir tidak terpengaruh oleh kompresi kuantisasi 8-bit ($C_{llr} = 0,0650$, EER 0,90%), membuktikan model pretrained SpeechBrain memiliki ketahanan representasional terhadap degradasi resolusi amplitudo PCM.

---

# TABEL 3: KOMPARASI FUSI TERKALIBRASI VS SISTEM TUNGGAL TERBAIK (ECAPA)
### Menjawab Rumusan Masalah 4 (RM-4) & Pembuktian Empiris Bahaya *Overconfidence*

Persamaan Regresi Logistik Fusi Terlatih:
$$\text{log}_{e}(LR)_{fusion} = 0,1767 + 4,1481 \cdot s_{ECAPA} + 0,2372 \cdot s_{MFCC} - 0,0627 \cdot s_{LFCC}$$

| Kondisi Uji | Model Evidence | EER (%) | $\min C_{llr}$ | $C_{llr}$ | $C_{llr}^{loss}$ | Misleading Rate (%) | Strong Misleading (%) | Status Evaluasi & Diagnosis *Overconfidence* |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **Clean** | **Best Single (ECAPA)**<br>Calibrated Fusion | **0,30%**<br>0,60% | **0,0079**<br>0,0083 | **0,0471**<br>0,0772 | **0,0392**<br>0,0689 | **0,60%**<br>0,60% | 0,00%<br>0,00% | **Best Single Lebih Unggul.** Fusi sedikit terdegradasi karena skor MFCC/LFCC mendilusi kemurnian embedding. |
| **Duration 2.0s** | **Best Single (ECAPA)**<br>Calibrated Fusion | **0,90%**<br>1,20% | **0,0381**<br>0,0462 | **0,1263**<br>0,1778 | **0,0882**<br>0,1316 | **2,85%**<br>4,65% | 0,00%<br>0,00% | **Best Single Lebih Unggul.** Fusi menaikkan persentase bukti menyesatkan sebesar +1,80%. |
| **Duration 1.0s** | **Best Single (ECAPA)**<br>Calibrated Fusion | **3,45%**<br>3,60% | **0,1048**<br>0,1104 | **0,3465**<br>0,4050 | **0,2417**<br>0,2946 | **10,66%**<br>13,51% | 0,00%<br>0,00% | **Best Single Lebih Unggul.** Fusi menghasilkan bukti salah arah 13,51% vs 10,66% pada sistem tunggal. |
| **AWGN 20 dB** | **Best Single (ECAPA)**<br>Calibrated Fusion | **1,65%**<br>1,95% | **0,0270**<br>0,0488 | **0,1108**<br>0,2659 | **0,0838**<br>0,2171 | **3,00%**<br>8,26% | 0,00%<br>0,00% | **Mulai Terjadi Overconfidence.** $C_{llr}^{loss}$ fusi melonjak ke 0,2171; misleading rate naik hampir 3 kali lipat. |
| **AWGN 10 dB** | **Best Single (ECAPA)**<br>Calibrated Fusion | **1,35%**<br>**3,15%** | **0,0415**<br>**0,0976** | **0,2042**<br>**0,6193** | **0,1627**<br>**0,5217** | **6,46%**<br>**18,47%** | 0,00%<br>0,00% | **OVERCONFIDENCE EKSTREM TERBUKTI.** $C_{llr}$ fusi melonjak ke 0,6193 dengan 18,47% bukti menyesatkan di peradilan. |
| **Telephone** | **Best Single (ECAPA)**<br>Calibrated Fusion | **1,80%**<br>3,75% | **0,0644**<br>0,1066 | **0,2445**<br>0,4122 | **0,1801**<br>0,3056 | **8,71%**<br>12,16% | 0,00%<br>0,00% | **Best Single Jauh Lebih Aman.** Filter kanal telepon merusak skor MFCC yang kemudian merusak akurasi fusi. |
| **Codec 8-bit** | Best Single (ECAPA)<br>**Calibrated Fusion** | 0,90%<br>**0,60%** | 0,0124<br>**0,0189** | **0,0650**<br>0,1163 | **0,0526**<br>0,0974 | **0,90%**<br>2,25% | 0,00%<br>0,00% | **Trade-off:** Fusi sedikit memperbaiki EER (0,60%) tetapi $C_{llr}$ dan bukti menyesatkan tetap lebih tinggi. |

### Penjelasan & Catatan Analisis Akademis Tabel 3:
1. **Analisis RM-4 (Kekuatan Bukti Fusi vs Sistem Tunggal Terbaik):**
   * Hipotesis klasik bahwa penggabungan representasi spektral-akustik dan deep embedding selalu menghasilkan performa lebih baik **TIDAK TERBUKTI**. Di seluruh kondisi pengujian, **Best Single System (ECAPA-TDNN) secara konsisten mengungguli Calibrated Fusion.**
   * Pada kondisi *clean*, ECAPA mandiri menghasilkan $C_{llr} = 0,0471$ dibandingkan Fusi sebesar $0,0772$. Bobot fusi yang terbentuk didominasi penuh oleh ECAPA ($w = 4,1481$), sementara bobot MFCC ($w = 0,2372$) dan LFCC ($w = -0,0627$) bertindak sebagai gangguan minor (*dilution effect*).
2. **Diagnosis Pembuktian Fenomena Overconfidence:**
   * Fenomena *overconfidence* terbukti secara dramatis pada kondisi **AWGN 10 dB**, di mana nilai *Calibration Loss* ($C_{llr}^{loss}$) pada fusi melonjak menjadi **0,5217** (dibandingkan sistem tunggal ECAPA yang hanya 0,1627).
   * Persentase bukti menyesatkan (*misleading evidence rate*) pada fusi meningkat drastis menjadi **18,47%** (hampir 3 kali lipat lebih tinggi dari ECAPA sebesar 6,46%).
   * **Mekanisme Kausal:** Kalibrator fusi logistik dilatih pada data *clean* di mana skor MFCC berkorelasi dengan label penutur. Ketika diuji pada audio bising (AWGN 10 dB), nilai kesamaan MFCC terdistorsi secara acak. Model fusi yang mengasumsikan parameter tetap melipatgandakan skor yang keliru tersebut, menghasilkan estimasi nilai $\text{log}(LR)$ yang memiliki keyakinan terlampau tinggi (*overconfident*) pada arah keputusan yang salah.

---

# TABEL 4: MATRIKS SINTESIS JAWABAN 4 RUMUSAN MASALAH PENELITIAN
### Ringkasan Eksekutif untuk Bab Kesimpulan (BAB VII)

| Rumusan Masalah (RM) | Temuan Utama Penelitian | Bukti Empiris Kuantitatif | Implikasi Yuridis & Forensik di Peradilan |
|:---|:---|:---|:---|
| **RM-1: Diskriminasi Bersih (*Clean Discrimination*)** | Frozen ECAPA-TDNN embedding **unggul mutlak** atas pooled MFCC dan LFCC pada kondisi bersih. | - ECAPA: **EER 0,30%**, $\min C_{llr} = 0,0079$<br>- MFCC: EER 42,94%, $\min C_{llr} = 0,8993$<br>- LFCC: EER 48,50%, $\min C_{llr} = 0,9510$ | Fitur pooled akustik konvensional tidak layak digunakan sebagai pembanding identitas penutur independen teks (*text-independent FVC*). |
| **RM-2: Kalibrasi Skor ke LR (*Score-to-LR*)** | Sistem dengan EER terbaik **secara konsisten menghasilkan $C_{llr}$ terbaik** dan *calibration loss* terendah. | - ECAPA: **$C_{llr} = 0,0471$**, $C_{llr}^{loss} = 0,0392$<br>- Misleading rate ECAPA: **0,60%** (0% strong misleading)<br>- MFCC/LFCC: $C_{llr} > 0,96$, misleading $>42\%$ | Kalibrasi univariat regresi logistik efektif mengonversi skor deep embedding ke dalam LR tanpa penalti kalibrasi yang besar. |
| **RM-3: Ketahanan Terhadap 4 Mismatch** | - **Durasi 1,0s** paling mendegradasi diskriminasi ECAPA ($\Delta \text{EER} = +3,15\%$).<br>- **Noise 10 dB & Telepon** menghancurkan MFCC/LFCC ($C_{llr} > 1,6$).<br>- ECAPA sangat tahan terhadap kuantisasi codec 8-bit. | - Durasi 1,0s ECAPA: $C_{llr} = 0,3465$, $C_{llr}^{loss} = 0,2417$<br>- AWGN 10 dB MFCC: $C_{llr} = 2,5673$<br>- Telepon MFCC: $C_{llr} = 1,6871$<br>- Codec 8-bit ECAPA: $C_{llr} = 0,0650$ | Ahli forensik wajib memberlakukan ambang batas penerimaan barang bukti: **durasi minimal ujaran $\ge 2,0$ detik** untuk mencegah kegagalan inferensi LLR. |
| **RM-4: Fusi Terkalibrasi & Overconfidence** | Calibrated Fusion **TIDAK MENGUNTUNGKAN** dibanding sistem tunggal terbaik, dan memicu bahaya **overconfidence berat** pada mismatch ekstrem. | - Clean: ECAPA ($C_{llr} = 0,0471$) vs Fusi ($C_{llr} = 0,0772$)<br>- AWGN 10dB: $C_{llr}^{loss}$ Fusi melonjak ke **0,5217**<br>- Misleading rate Fusi pada noise 10dB: **18,47%** vs ECAPA 6,46% | Merekomendasikan penggunaan **sistem tunggal ECAPA terkalibrasi** daripada fusi multivariat untuk meminimalkan risiko peradilan sesat (*miscarriage of justice*). |

---

# PANDUAN INTERPRETASI: FORMULA, METRIK, & SKALA VERBAL ENFSI

Untuk memudahkan rujukan pada penulisan naskah skripsi:

### 1. Formulasi Metrik $C_{llr}$ (Brümmer & du Preez, 2006)
$$C_{llr} = \frac{1}{2} \left[ \frac{1}{N_{tar}} \sum_{i \in \text{target}} \log_2 \left( 1 + 10^{-\log_{10}(LR)_i} \right) + \frac{1}{N_{non}} \sum_{j \in \text{non-target}} \log_2 \left( 1 + 10^{\log_{10}(LR)_j} \right) \right]$$
* **Dekomposisi Metrik:**
  $$C_{llr} = \min C_{llr} + C_{llr}^{loss}$$
  * $\min C_{llr}$: Batas diskriminasi teoritis terbaik yang dapat dicapai dengan transformasi monotonik optimal (*Pool Adjacent Violators* / PAV).
  * $C_{llr}^{loss}$: Biaya penalti akibat kalibrasi yang tidak sempurna.

### 2. Skala Verbal Likelihood Ratio ENFSI (Morrison, 2013)
Tingkat kekuatan nilai pembuktian bukti suara di pengadilan:

| Rentang Nilai $\text{log}_{10}(LR)$ | Nilai Rasio Kemungkinan ($LR$) | Definisi Verbal ENFSI (*Evidential Strength*) |
|:---|:---|:---|
| $\text{log}_{10}(LR) \ge +4$ | $LR \ge 10.000$ | Bukti sangat kuat mendukung hipotesis penutur sama ($H_p$) |
| $+2 \le \text{log}_{10}(LR) < +4$ | $100 \le LR < 10.000$ | Bukti kuat mendukung hipotesis penutur sama ($H_p$) |
| $+1 \le \text{log}_{10}(LR) < +2$ | $10 \le LR < 100$ | Bukti moderat mendukung hipotesis penutur sama ($H_p$) |
| $0 < \text{log}_{10}(LR) < +1$ | $1 < LR < 10$ | Bukti lemah / terbatas mendukung hipotesis penutur sama ($H_p$) |
| $\text{log}_{10}(LR) = 0$ | $LR = 1$ | Bukti netral / tidak informatif (*inconclusive*) |
| $-1 < \text{log}_{10}(LR) < 0$ | $0,1 < LR < 1$ | Bukti lemah / terbatas mendukung hipotesis penutur berbeda ($H_d$) |
| $-2 < \text{log}_{10}(LR) \le -1$ | $0,01 < LR \le 0,1$ | Bukti moderat mendukung hipotesis penutur berbeda ($H_d$) |
| $-4 < \text{log}_{10}(LR) \le -2$ | $0,0001 < LR \le 0,01$ | Bukti kuat mendukung hipotesis penutur berbeda ($H_d$) |
| $\text{log}_{10}(LR) \le -4$ | $LR \le 0,0001$ | Bukti sangat kuat mendukung hipotesis penutur berbeda ($H_d$) |

---

### Berkas Terkait:
- Dokumen ini tersimpan secara fisik di: [`results/real_experiment_v2/LAPORAN_LENGKAP_PENGUJIAN_SKRIPSI.md`](file:///C:/Users/IDHAM/Downloads/skripsi/results/real_experiment_v2/LAPORAN_LENGKAP_PENGUJIAN_SKRIPSI.md)
- Grafik visualisasi:
  * Gambar 6.1 (Clean Comparison): [`results/real_experiment_v2/figures/fig1_clean_comparison.png`](file:///C:/Users/IDHAM/Downloads/skripsi/results/real_experiment_v2/figures/fig1_clean_comparison.png)
  * Gambar 6.2 (Mismatch Degradation): [`results/real_experiment_v2/figures/fig2_mismatch_cllr.png`](file:///C:/Users/IDHAM/Downloads/skripsi/results/real_experiment_v2/figures/fig2_mismatch_cllr.png)
