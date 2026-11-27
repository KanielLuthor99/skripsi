"""
Modul perhitungan metrik evaluasi forensik:
- Cllr (Cost of log-likelihood-ratio)
- Empirical minCllr (potensi diskriminasi optimal)
- Calibration Loss (Cllr - minCllr)
- EER (Equal Error Rate)
- Misleading & Strong Misleading rates
"""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_curve

LOG2 = np.log(2.0)

def cllr(llr, y):
    """
    Menghitung Cllr (Cost of log-likelihood-ratio).
    llr: array-like nilai log_e(LR) alami
    y: array-like ground truth label (1 = same-speaker, 0 = different-speaker)
    """
    llr = np.asarray(llr, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    tar = llr[y == 1]
    non = llr[y == 0]
    
    if len(tar) == 0 or len(non) == 0:
        return np.nan
        
    a = np.mean(np.logaddexp(0.0, -tar)) / LOG2
    b = np.mean(np.logaddexp(0.0, non)) / LOG2
    return float(0.5 * (a + b))

def empirical_min_cllr(raw_score, y):
    """
    Menghitung minCllr empiris menggunakan Isotonic Regression
    (estimasi batas diskriminasi terbaik jika kalibrasi optimal).
    """
    s = np.asarray(raw_score, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    nt = max(int(y.sum()), 1)
    nn = max(int((1 - y).sum()), 1)
    
    # Prior seimbang
    w = np.where(y == 1, 0.5 / nt, 0.5 / nn)
    
    iso = IsotonicRegression(
        y_min=1e-6, 
        y_max=1.0 - 1e-6,
        increasing=True, 
        out_of_bounds="clip"
    )
    p = iso.fit_transform(s, y, sample_weight=w)
    llr_opt = np.log(p) - np.log1p(-p)
    return cllr(llr_opt, y)

def eer(raw_score, y):
    """
    Menghitung EER (Equal Error Rate) konvensional.
    """
    fpr, tpr, _ = roc_curve(y, raw_score, pos_label=1)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    return float((fpr[idx] + fnr[idx]) / 2.0)

def misleading_rates(llr, y, strong_lr=10.0):
    """
    Menghitung persentase bukti menyesatkan:
    - misleading: logLR < 0 untuk target, atau logLR > 0 untuk non-target
    - strong_misleading: |logLR| > ln(strong_lr) dengan arah yang salah
    """
    llr = np.asarray(llr, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    
    wrong = np.where(y == 1, llr < 0, llr > 0)
    t = np.log(strong_lr)
    strong = np.where(y == 1, llr < -t, llr > t)
    
    return {
        "misleading_rate": float(wrong.mean()),
        "strong_misleading_rate": float(strong.mean())
    }

def compute_all_metrics(raw_scores, loglr, y):
    """
    Menggabungkan seluruh metrik ke dalam satu dictionary ringkas.
    """
    c_val = cllr(loglr, y)
    min_c = empirical_min_cllr(raw_scores, y)
    # Clamp ke 0: floating-point inconsistency bisa menghasilkan selisih negatif kecil
    cal_loss = max(0.0, c_val - min_c)
    eer_val = eer(raw_scores, y)
    mis_dict = misleading_rates(loglr, y)
    
    return {
        "Cllr": c_val,
        "minCllr": min_c,
        "calibration_loss": cal_loss,
        "EER": eer_val,
        **mis_dict
    }
