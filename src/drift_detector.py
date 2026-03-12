"""
drift_detector.py — Detects statistical drift between train and test datasets.

Numerical columns  → Kolmogorov-Smirnov (KS) test
Categorical columns → Chi-square test
"""

import numpy as np
import pandas as pd
from scipy import stats


class DriftDetector:
    def __init__(self, alpha: float = 0.05):
        self.alpha       = alpha
        self.drift_report = {}

    def detect(self, train_df: pd.DataFrame, test_df: pd.DataFrame, ignore_cols: list):
        shared_cols = [
            c for c in train_df.columns
            if c not in ignore_cols and c in test_df.columns
        ]

        for col in shared_cols:
            train_col = train_df[col].dropna()
            test_col  = test_df[col].dropna()

            if pd.api.types.is_numeric_dtype(train_col):
                self._ks_test(col, train_col, test_col)
            else:
                self._chi_square_test(col, train_col, test_col)

        return self.drift_report

    def _ks_test(self, col: str, train_col, test_col):
        _, p_value = stats.ks_2samp(train_col, test_col)
        self.drift_report[col] = {
            "type":    "numerical (KS test)",
            "p_value": round(p_value, 6),
            "drift":   p_value < self.alpha,
        }

    def _chi_square_test(self, col: str, train_col, test_col):
        all_cats     = set(train_col.unique()) | set(test_col.unique())
        train_freq   = train_col.value_counts()
        test_freq    = test_col.value_counts()
        train_counts = np.array([train_freq.get(c, 0) for c in all_cats], dtype=float)
        test_counts  = np.array([test_freq.get(c, 0)  for c in all_cats], dtype=float)

        if train_counts.sum() == 0 or test_counts.sum() == 0:
            return

        # Normalise test counts to same total as train
        test_counts = test_counts / test_counts.sum() * train_counts.sum()
        test_counts = np.maximum(test_counts, 1e-10)

        _, p_value = stats.chisquare(f_obs=train_counts, f_exp=test_counts)
        self.drift_report[col] = {
            "type":    "categorical (Chi-square)",
            "p_value": round(p_value, 6),
            "drift":   p_value < self.alpha,
        }

    @property
    def drifted_columns(self):
        return [col for col, info in self.drift_report.items() if info["drift"]]

    @property
    def num_drifted(self):
        return len(self.drifted_columns)
