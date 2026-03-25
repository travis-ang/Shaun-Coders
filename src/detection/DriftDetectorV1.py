"""
drift_detector.py — Detects drift on the COMBINED dataset.

Approach:
  1. Combine train+test into a single chronological timeline (via month_idx).
  2. Rolling month-by-month KS / Chi-square across ALL months → monthly_report.
  3. Temporal report  — BH-corrected drift across consecutive train month pairs.
  4. Drift report     — each test month vs full train baseline; BH-corrected.

Output structure is identical to before so DriftMitigator needs no changes.
"""

import numpy as np
import pandas as pd
from scipy import stats
from data_loader import DataLoader


class DriftDetectorV1:
    def __init__(self, alpha: float = 0.05, psi_threshold: float = 0.1, drift_month_fraction: float = 0.5):
        self.alpha = alpha
        self.psi_threshold = psi_threshold
        self.drift_month_fraction = drift_month_fraction

        # drift_report: { col -> {type, p_value, psi, drift} }
        #   Answers: "which features drifted between train and test?"
        #   BH-corrected p-values across all test months vs the full train baseline.
        #   Used by DriftMitigator to decide what to fix.
        self.drift_report = {}

        # temporal_report: { col -> {type, p_value, psi, drift} }
        #   Answers: "did any features drift *within* the training period?"
        #   BH-corrected across consecutive train month pairs.
        #   Flags unstable features even before test data is seen.
        self.temporal_report = {}

        # monthly_report: { (m_prev, m_curr) -> { col -> {type, p_value, psi, drift} } }
        #   Raw pairwise results for every consecutive month pair (train and test).
        #   Used as input to build drift_report and temporal_report — not consumed directly downstream.
        self.monthly_report = {}

        # train_month_similarity: { month_name -> avg_ks_p_value }
        #   Answers: "which train months look most like the test distribution?"
        #   Higher score = more similar to test. Used to weight training samples
        #   so that recent, test-like months contribute more to the model.
        self.train_month_similarity = {}

        # Lol 

    # ── Main entry point ───────────────────────────────────────────────────────

    def detect(self, combined_df: pd.DataFrame, ignore_cols: list):
        """
        Takes the combined train+test dataframe (with month_idx and __is_test__).
        Returns (drift_report, temporal_report, train_month_similarity).
        """
        if "month_idx" not in combined_df.columns:
            return self.drift_report, self.temporal_report, self.train_month_similarity

        combined = combined_df.sort_values("month_idx").reset_index(drop=True)
        months   = sorted(combined["month_idx"].unique())

        cols = [
            c for c in combined.columns
            if c not in ignore_cols + ["month_idx", "__is_test__"]
        ]

        # Identify which months belong to train vs test
        is_test_map  = combined.groupby("month_idx")["__is_test__"].max()
        train_months = [m for m in months if is_test_map[m] == 0]
        test_months  = [m for m in months if is_test_map[m] == 1]

        train_df = combined[combined["__is_test__"] == 0]

        # ── 1. Rolling pairwise across all consecutive months ─────────────────
        for i in range(1, len(months)):
            m_prev     = months[i - 1]
            m_curr     = months[i]
            prev_data  = combined[combined["month_idx"] == m_prev]
            curr_data  = combined[combined["month_idx"] == m_curr]
            pair_key   = (m_prev, m_curr)
            self.monthly_report[pair_key] = {}

            for col in cols:
                a = prev_data[col].dropna()
                b = curr_data[col].dropna()
                if pd.api.types.is_numeric_dtype(a):
                    self._ks_test(col, a, b, self.monthly_report[pair_key])
                else:
                    self._chi_square_test(col, a, b, self.monthly_report[pair_key])

        # ── 2. Temporal report — each month vs train baseline (leave-one-out) ──
        self._create_temporal_report(combined, train_months, train_df, cols)

        # ── 3. Drift report — each test month vs full train baseline ──────────
        self._create_drift_report(combined, test_months, train_df, cols)

        # ── 4. Per-train-month similarity vs full test distribution ──────────
        self._create_train_month_similarity_report(combined, train_months, cols)

        return self.drift_report, self.temporal_report, self.train_month_similarity

    def _create_temporal_report(self, combined: pd.DataFrame, train_months: list, train_df: pd.DataFrame, cols: list):
        """
        Compares every month (train + test) against the train baseline.
        For train months, uses leave-one-out (excludes that month from baseline)
        to avoid comparing a distribution partly against itself.
        Stores per-month breakdown in each feature entry under "monthly".
        Top-level p_value/psi/drift remain for mitigator compatibility.
        """
        # Collect raw per-month results per feature (train months only)
        col_monthly = {}  # { col: { month_label: result_dict } }

        for m in train_months:
            label      = DataLoader.MONTH_ORDER[m] if m < len(DataLoader.MONTH_ORDER) else str(m)
            month_data = combined[combined["month_idx"] == m]
            baseline   = train_df[train_df["month_idx"] != m]  # leave-one-out

            if len(baseline) == 0:
                continue

            for col in cols:
                a = baseline[col].dropna()
                b = month_data[col].dropna()
                if len(a) == 0 or len(b) == 0:
                    continue
                tmp = {}
                if pd.api.types.is_numeric_dtype(a):
                    self._ks_test(col, a, b, tmp)
                else:
                    self._chi_square_test(col, a, b, tmp)
                if col in tmp:
                    col_monthly.setdefault(col, {})[label] = tmp[col]

        # BH-correct p-values across all months per column, then flag per month
        for col, monthly in col_monthly.items():
            labels  = list(monthly.keys())
            raw_p   = np.array([monthly[l]["p_value"] for l in labels])
            adj_p   = self._bh_correct(raw_p)
            for i, label in enumerate(labels):
                monthly[label]["p_value"] = round(float(adj_p[i]), 6)
                monthly[label]["drift"]   = bool(adj_p[i] < self.alpha and monthly[label]["psi"] >= self.psi_threshold)

        # Build temporal_report entries — require drift in a fraction of months + PSI gate
        for col, monthly in col_monthly.items():
            labels         = list(monthly.keys())
            drifted_months = [l for l in labels if monthly[l]["drift"]]
            drift_fraction = len(drifted_months) / len(labels) if labels else 0
            has_drift      = drift_fraction >= self.drift_month_fraction

            best_lbl = min(labels, key=lambda l: monthly[l]["p_value"])
            max_psi  = round(float(max(monthly[l]["psi"] for l in labels)), 6)

            entry = {
                "type":    monthly[best_lbl]["type"],
                "p_value": monthly[best_lbl]["p_value"],
                "psi":     max_psi,
                "drift":   has_drift,
                "monthly": monthly,
            }
            if "wasserstein" in monthly[best_lbl]:
                entry["wasserstein"] = round(float(max(monthly[l].get("wasserstein", 0) for l in labels)), 6)
            if "new_category_ratio" in monthly[best_lbl]:
                entry["new_category_ratio"] = round(float(max(monthly[l].get("new_category_ratio", 0) for l in labels)), 6)

            self.temporal_report[col] = entry

    def _create_drift_report(self, combined: pd.DataFrame, test_months: list, train_df: pd.DataFrame, cols: list):
        """
        Builds drift_report by comparing each test month against the full train baseline.
        Runs KS (numeric) or Chi² (categorical) per feature, then BH-corrects across all
        test months so we don't get false positives from testing many months at once.
        A feature is flagged if it drifted in *any* test month.
        """
        test_month_reports = {}
        for m in test_months:
            test_month_data = combined[combined["month_idx"] == m]
            key = ("train_baseline", m)
            test_month_reports[key] = {}
            for col in cols:
                a = train_df[col].dropna()
                b = test_month_data[col].dropna()
                if pd.api.types.is_numeric_dtype(a):
                    self._ks_test(col, a, b, test_month_reports[key])
                else:
                    self._chi_square_test(col, a, b, test_month_reports[key])
        self._aggregate(list(test_month_reports.keys()), self.drift_report, test_month_reports)

    def _create_train_month_similarity_report(self, combined: pd.DataFrame, train_months: list, cols: list):
        """
        Builds train_month_similarity by comparing each train month against the full test set.
        Averages KS p-values across all numeric features — higher average p-value means the
        train month's distributions are closer to test (less drift). This score is used
        downstream to up-weight train months that resemble the test environment.
        """
        test_df      = combined[combined["__is_test__"] == 1]
        numeric_cols = [c for c in cols if pd.api.types.is_numeric_dtype(combined[c])]

        for m in train_months:
            month_data = combined[combined["month_idx"] == m]
            p_values   = []
            for col in numeric_cols:
                a = month_data[col].dropna()
                b = test_df[col].dropna()
                if len(a) > 0 and len(b) > 0:
                    _, p = stats.ks_2samp(a, b)
                    p_values.append(p)
            label = DataLoader.MONTH_ORDER[m] if m < len(DataLoader.MONTH_ORDER) else str(m)
            self.train_month_similarity[label] = round(float(np.mean(p_values)), 6) if p_values else float("nan")

    # ── Aggregation ───────────────────────────────────────────────────────────

    def _aggregate(self, pairs, report, source):
        """
        Collapses per-pair monthly_report results into a single per-column verdict.
        For each feature: collect raw p-values across all pairs → apply BH correction
        to control false discovery rate → flag drift if the minimum adjusted p-value
        is below alpha. Also surfaces the worst-case PSI across all pairs.
        """
        col_results = {}
        for pair in pairs:
            if pair not in source:
                continue
            for col, result in source[pair].items():
                col_results.setdefault(col, []).append(result)

        for col, results in col_results.items():
            raw_p     = np.array([r["p_value"] for r in results])
            adj_p     = self._bh_correct(raw_p)
            best_idx  = int(np.argmin(adj_p))
            min_adj_p = float(adj_p[best_idx])
            max_psi   = round(float(max(r["psi"] for r in results)), 6)

            entry = {
                "type":    results[best_idx]["type"],
                "p_value": round(min_adj_p, 6),
                "psi":     max_psi,
                "drift":   min_adj_p < self.alpha and max_psi >= self.psi_threshold,
            }
            # Numerical extra: worst-case Wasserstein distance across all pairs
            if any("wasserstein" in r for r in results):
                entry["wasserstein"] = round(float(max(r.get("wasserstein", 0) for r in results)), 6)
            # Categorical extra: worst-case new category ratio across all pairs
            if any("new_category_ratio" in r for r in results):
                entry["new_category_ratio"] = round(float(max(r.get("new_category_ratio", 0) for r in results)), 6)
            report[col] = entry

    def _bh_correct(self, p_values: np.ndarray) -> np.ndarray:
        """Benjamini-Hochberg adjusted p-values (controls false discovery rate)."""
        m = len(p_values)
        if m <= 1:
            return p_values.copy()

        order      = np.argsort(p_values)
        ranks      = np.arange(1, m + 1)           # 1-based ranks after sorting
        adj_sorted = p_values[order] * m / ranks   # BH adjustment
        adj_sorted = np.minimum(adj_sorted, 1.0)

        # Enforce monotonicity right-to-left so adjusted p-values don't decrease
        for i in range(m - 2, -1, -1):
            adj_sorted[i] = min(adj_sorted[i], adj_sorted[i + 1])

        adjusted          = np.empty(m)
        adjusted[order]   = adj_sorted
        return adjusted

    # ── Statistical tests ──────────────────────────────────────────────────────

    def _compute_psi(self, a: pd.Series, b: pd.Series, bins: int = 10) -> float:
        """PSI between reference (a) and current (b) distributions."""
        if pd.api.types.is_numeric_dtype(a):
            breakpoints       = np.linspace(a.min(), a.max(), bins + 1)
            breakpoints[0]    = -np.inf
            breakpoints[-1]   = np.inf
            a_counts = np.histogram(a, bins=breakpoints)[0].astype(float)
            b_counts = np.histogram(b, bins=breakpoints)[0].astype(float)
        else:
            cats     = list(set(a.unique()) | set(b.unique()))
            a_vc     = a.value_counts()
            b_vc     = b.value_counts()
            a_counts = np.array([a_vc.get(c, 0) for c in cats], dtype=float)
            b_counts = np.array([b_vc.get(c, 0) for c in cats], dtype=float)

        a_pct = np.where(a_counts == 0, 1e-8, a_counts / a_counts.sum())
        b_pct = np.where(b_counts == 0, 1e-8, b_counts / b_counts.sum())
        return round(float(np.sum((b_pct - a_pct) * np.log(b_pct / a_pct))), 6)

    def _ks_test(self, col, a, b, report):
        _, p = stats.ks_2samp(a, b)
        report[col] = {
            "type":         "numerical (KS)",
            "p_value":      round(p, 6),
            "psi":          self._compute_psi(a, b),
            "wasserstein":  round(float(stats.wasserstein_distance(a, b)), 6),
            "drift":        p < self.alpha,
        }

    def _chi_square_test(self, col, a, b, report):
        cats     = set(a.unique()) | set(b.unique())
        a_counts = np.array([a.value_counts().get(c, 0) for c in cats], dtype=float)
        b_counts = np.array([b.value_counts().get(c, 0) for c in cats], dtype=float)

        if a_counts.sum() == 0 or b_counts.sum() == 0:
            return

        # New category ratio: proportion of values in b that were never seen in a
        known_cats        = set(a.unique())
        new_category_ratio = round(float((~b.isin(known_cats)).mean()), 6)

        b_counts = b_counts / b_counts.sum() * a_counts.sum()
        b_counts = np.maximum(b_counts, 1e-10)

        _, p = stats.chisquare(f_obs=a_counts, f_exp=b_counts)
        report[col] = {
            "type":               "categorical (Chi²)",
            "p_value":            round(p, 6),
            "psi":                self._compute_psi(a, b),
            "new_category_ratio": new_category_ratio,
            "drift":              p < self.alpha,
        }

    # ── Helpers ────────────────────────────────────────────────────────────────

    @property
    def drifted_columns(self):
        return [c for c, i in self.drift_report.items() if i["drift"]]

    @property
    def temporal_drifted_columns(self):
        return [c for c, i in self.temporal_report.items() if i["drift"]]
