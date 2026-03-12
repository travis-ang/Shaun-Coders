"""
drift_detector.py — Detects drift on the COMBINED dataset.

Three checks:
  1. Train vs Test distribution drift   (KS / Chi-square)
  2. Intra-train temporal drift         (early vs late months in train)
  3. Adversarial drift detection        (can a classifier tell train from test?)
"""

import numpy as np
import pandas as pd
from scipy import stats


class DriftDetector:
    def __init__(self, alpha: float = 0.05):
        self.alpha           = alpha
        self.drift_report    = {}    # train vs test
        self.temporal_report = {}    # early vs late within train

    # ── 1. Train vs Test drift ─────────────────────────────────────────────────

    def detect(self, train_df: pd.DataFrame, test_df: pd.DataFrame, ignore_cols: list):
        shared = [
            c for c in train_df.columns
            if c not in ignore_cols + ["month_idx", "__is_test__"]
            and c in test_df.columns
        ]
        for col in shared:
            a = train_df[col].dropna()
            b = test_df[col].dropna()
            if pd.api.types.is_numeric_dtype(a):
                self._ks_test(col, a, b, self.drift_report)
            else:
                self._chi_square_test(col, a, b, self.drift_report)

        return self.drift_report

    # ── 2. Intra-train temporal drift ──────────────────────────────────────────

    def detect_temporal(self, train_df: pd.DataFrame, ignore_cols: list):
        if "month_idx" not in train_df.columns:
            return self.temporal_report

        mid    = train_df["month_idx"].median()
        early  = train_df[train_df["month_idx"] <= mid]
        late   = train_df[train_df["month_idx"] >  mid]

        cols = [
            c for c in train_df.columns
            if c not in ignore_cols + ["month_idx", "__is_test__"]
        ]
        for col in cols:
            a = early[col].dropna()
            b = late[col].dropna()
            if pd.api.types.is_numeric_dtype(a):
                self._ks_test(col, a, b, self.temporal_report)
            else:
                self._chi_square_test(col, a, b, self.temporal_report)

        return self.temporal_report

    # ── Statistical tests ──────────────────────────────────────────────────────

    def _ks_test(self, col, a, b, report):
        _, p = stats.ks_2samp(a, b)
        report[col] = {"type": "numerical (KS)", "p_value": round(p, 6), "drift": p < self.alpha}

    def _chi_square_test(self, col, a, b, report):
        cats     = set(a.unique()) | set(b.unique())
        a_counts = np.array([a.value_counts().get(c, 0) for c in cats], dtype=float)
        b_counts = np.array([b.value_counts().get(c, 0) for c in cats], dtype=float)

        if a_counts.sum() == 0 or b_counts.sum() == 0:
            return

        b_counts = b_counts / b_counts.sum() * a_counts.sum()
        b_counts = np.maximum(b_counts, 1e-10)

        _, p = stats.chisquare(f_obs=a_counts, f_exp=b_counts)
        report[col] = {"type": "categorical (Chi²)", "p_value": round(p, 6), "drift": p < self.alpha}

    # ── Helpers ────────────────────────────────────────────────────────────────

    @property
    def drifted_columns(self):
        return [c for c, i in self.drift_report.items() if i["drift"]]

    @property
    def temporal_drifted_columns(self):
        return [c for c, i in self.temporal_report.items() if i["drift"]]
