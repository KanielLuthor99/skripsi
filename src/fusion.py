"""
Modul Fusi Skor Baseline (Minggu 6)
==================================
Membandingkan tiga strategi fusi sesuai roadmap skripsi:
1. Best Single System (sistem individual dengan Cllr terendah dari Minggu 5)
2. Naive Fusion (rata-rata tanpa bobot / equal weight + kalibrasi)
3. Logistic Regression Fusion (fusi linier terbobot multi-skor):
   logLR_fusion = w_0 + w_MFCC * s_MFCC + w_LFCC * s_LFCC + w_ECAPA * s_ECAPA

Menghasilkan tabel evaluasi forensik komparatif dan bobot kontribusi fitur.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.calibration import LogLRCalibrator
from src.lr_metrics import compute_all_metrics, cllr, empirical_min_cllr, eer


def load_fusion_config(config_path: str = "configs/default.yaml") -> dict:
    """Membaca konfigurasi fusi dari YAML sentral."""
    cfg_file = Path(config_path)
    if cfg_file.exists():
        with open(cfg_file, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
            return cfg.get("fusion", {
                "c_param": 0.3,
                "systems": ["mfcc", "lfcc", "ecapa"]
            })
    return {"c_param": 0.3, "systems": ["mfcc", "lfcc", "ecapa"]}


class LogisticRegressionFusion:
    """
    Fusi multivariat berbasis Logistic Regression teratur (L2 penalty)
    untuk mengombinasikan raw scores dari beberapa subsistem menjadi satu logLR terpadu.
    """
    def __init__(self, c_param: float = 0.3, random_state: int = 2026):
        self.c_param = c_param
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.model = LogisticRegression(
            C=self.c_param,
            solver="lbfgs",
            max_iter=2000,
            random_state=self.random_state
        )
        self.is_fitted = False
        self.feature_names: List[str] = []

    def fit(self, X_scores: np.ndarray, y: np.ndarray, feature_names: Optional[List[str]] = None):
        """
        Melatih bobot fusi pada data kalibrasi.
        X_scores: matriks berukuran (N, M) berisi skor dari M subsistem.
        y: label biner ground truth (1: target, 0: non-target).
        """
        X = np.asarray(X_scores, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        self.feature_names = feature_names or [f"system_{i}" for i in range(X.shape[1])]

        X_scaled = self.scaler.fit_transform(X)

        nt = max(int(y.sum()), 1)
        nn = max(int((1 - y).sum()), 1)
        sample_weights = np.where(y == 1, len(y) / (2.0 * nt), len(y) / (2.0 * nn))

        self.model.fit(X_scaled, y, sample_weight=sample_weights)
        self.is_fitted = True
        return self

    def transform(self, X_scores: np.ndarray) -> np.ndarray:
        """Mentransformasikan matriks skor uji menjadi logLR terfusi."""
        if not self.is_fitted:
            raise RuntimeError("Fuser belum di-fit!")
        X = np.asarray(X_scores, dtype=np.float64)
        X_scaled = self.scaler.transform(X)
        return self.model.decision_function(X_scaled)

    def get_weights_summary(self) -> Dict[str, float]:
        """Mengembalikan koefisien bobot tiap subsistem."""
        if not self.is_fitted:
            raise RuntimeError("Fuser belum di-fit!")
        coefs = self.model.coef_.flatten()
        summary = {name: float(coefs[i]) for i, name in enumerate(self.feature_names)}
        summary["intercept"] = float(self.model.intercept_[0])
        return summary


class FusionEvaluator:
    """
    Evaluator pembanding: Best Single System vs Naive Fusion vs Logistic Fusion.
    """
    def __init__(self, config_path: str = "configs/default.yaml"):
        self.cfg = load_fusion_config(config_path)
        self.c_param = self.cfg.get("c_param", 0.3)
        self.logistic_fuser = LogisticRegressionFusion(c_param=self.c_param)
        self.naive_calibrator = LogLRCalibrator(C=1.0)

    def evaluate_fusion_strategies(
        self,
        cal_scores_dict: Dict[str, np.ndarray],
        cal_labels: np.ndarray,
        test_scores_dict: Dict[str, np.ndarray],
        test_labels: np.ndarray,
        individual_metrics_df: Optional[pd.DataFrame] = None
    ) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
        """
        Menjalankan perbandingan lengkap:
        1. Best Single
        2. Naive Fusion
        3. Logistic Regression Fusion
        """
        system_names = list(cal_scores_dict.keys())
        cal_labels = np.asarray(cal_labels, dtype=np.int64)
        test_labels = np.asarray(test_labels, dtype=np.int64)

        # 1. Best Single System
        # Tentukan sistem terbaik berdasarkan Cllr individu terendah
        best_sys_name = system_names[0]
        if individual_metrics_df is not None and "Cllr" in individual_metrics_df.columns:
            sorted_df = individual_metrics_df.sort_values(by="Cllr")
            best_sys_name = sorted_df.iloc[0]["System"]

        # Kalibrasi Best Single
        best_calibrator = LogLRCalibrator(C=1.0)
        best_calibrator.fit(cal_scores_dict[best_sys_name], cal_labels)
        best_single_loglr = best_calibrator.transform(test_scores_dict[best_sys_name])
        best_single_metrics = compute_all_metrics(
            test_scores_dict[best_sys_name],
            best_single_loglr,
            test_labels
        )

        # 2. Naive Fusion (Rata-rata tidak berbobot)
        X_cal_matrix = np.column_stack([cal_scores_dict[s] for s in system_names])
        X_test_matrix = np.column_stack([test_scores_dict[s] for s in system_names])

        naive_cal_score = np.mean(X_cal_matrix, axis=1)
        naive_test_score = np.mean(X_test_matrix, axis=1)

        self.naive_calibrator.fit(naive_cal_score, cal_labels)
        naive_loglr = self.naive_calibrator.transform(naive_test_score)
        naive_metrics = compute_all_metrics(naive_test_score, naive_loglr, test_labels)

        # 3. Logistic Regression Fusion
        self.logistic_fuser.fit(X_cal_matrix, cal_labels, feature_names=system_names)
        logistic_loglr = self.logistic_fuser.transform(X_test_matrix)
        # Raw representative score untuk logistic fusion bisa menggunakan rata-rata terbobot atau loglr itu sendiri
        logistic_metrics = compute_all_metrics(logistic_loglr, logistic_loglr, test_labels)

        results = [
            {
                "Strategy": f"Best Single ({best_sys_name})",
                "Cllr": round(best_single_metrics["Cllr"], 4),
                "minCllr": round(best_single_metrics["minCllr"], 4),
                "CalLoss": round(best_single_metrics["calibration_loss"], 4),
                "EER (%)": round(best_single_metrics["EER"] * 100.0, 2),
                "Misleading (%)": round(best_single_metrics["misleading_rate"] * 100.0, 2),
            },
            {
                "Strategy": "Naive Fusion (Equal Weight)",
                "Cllr": round(naive_metrics["Cllr"], 4),
                "minCllr": round(naive_metrics["minCllr"], 4),
                "CalLoss": round(naive_metrics["calibration_loss"], 4),
                "EER (%)": round(naive_metrics["EER"] * 100.0, 2),
                "Misleading (%)": round(naive_metrics["misleading_rate"] * 100.0, 2),
            },
            {
                "Strategy": "Logistic Regression Fusion",
                "Cllr": round(logistic_metrics["Cllr"], 4),
                "minCllr": round(logistic_metrics["minCllr"], 4),
                "CalLoss": round(logistic_metrics["calibration_loss"], 4),
                "EER (%)": round(logistic_metrics["EER"] * 100.0, 2),
                "Misleading (%)": round(logistic_metrics["misleading_rate"] * 100.0, 2),
            }
        ]

        results_df = pd.DataFrame(results)
        fused_loglrs = {
            "best_single": best_single_loglr,
            "naive_fusion": naive_loglr,
            "logistic_fusion": logistic_loglr
        }
        return results_df, fused_loglrs


def save_fusion_report(
    results_df: pd.DataFrame,
    output_path: str = "results/fusion_baseline_results.csv"
) -> Path:
    """Menyimpan hasil fusi baseline ke CSV."""
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(p, index=False)
    print(f"[FUSION] Hasil fusi baseline tersimpan di: {p}")
    return p
