"""
Modul Score-to-LogLR Calibration berbasis Logistic Regression
dengan equal prior class weighting sesuai standar forensik.
"""
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

class LogLRCalibrator:
    def __init__(self, C: float = 1.0):
        self.C = C
        self.scaler = StandardScaler()
        self.model = LogisticRegression(
            C=self.C, 
            solver="lbfgs", 
            max_iter=2000, 
            random_state=2026
        )
        self.is_fitted = False

    def fit(self, scores, y):
        """
        Melatih kalibrator pada calibration set.
        scores: array raw score 1D
        y: ground truth (1: target, 0: non-target)
        """
        X = np.asarray(scores, dtype=np.float64).reshape(-1, 1)
        y = np.asarray(y, dtype=np.int64)
        
        X_scaled = self.scaler.fit_transform(X)
        
        nt = max(int(y.sum()), 1)
        nn = max(int((1 - y).sum()), 1)
        
        # Bobot seimbang untuk menetralkan rasio target:non-target yang tidak seimbang
        sample_weights = np.where(y == 1, len(y) / (2.0 * nt), len(y) / (2.0 * nn))
        
        self.model.fit(X_scaled, y, sample_weight=sample_weights)
        self.is_fitted = True
        return self

    def transform(self, scores):
        """
        Mengubah raw score menjadi natural log-likelihood ratio (ln LR).
        """
        if not self.is_fitted:
            raise RuntimeError("Calibrator belum di-fit! Panggil fit() terlebih dahulu.")
        X = np.asarray(scores, dtype=np.float64).reshape(-1, 1)
        X_scaled = self.scaler.transform(X)
        # decision_function mengembalikan log-odds (ln LR alami di bawah asumsi equal prior)
        return self.model.decision_function(X_scaled)

    def save(self, filepath: str):
        joblib.dump(self, filepath)
        print(f"[CALIBRATION] Model kalibrator disimpan di: {filepath}")

    @classmethod
    def load(cls, filepath: str):
        obj = joblib.load(filepath)
        print(f"[CALIBRATION] Model kalibrator dimuat dari: {filepath}")
        return obj
