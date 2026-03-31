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
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform


class DriftDetectorV1:
    def __init__(self, alpha: float = 0.05, min_psi: float = 0.01, min_drifted_months: int = 2, regime_psi_threshold: float = 0.05, max_categorical_cardinality: int = 10):
        self.alpha = alpha
        self.min_psi = min_psi                                  # minimum PSI for a flag to count as practical drift
        self.min_drifted_months = min_drifted_months            # min train months that must differ from test to flag drift
        self.regime_psi_threshold = regime_psi_threshold        # PSI distance threshold for separating months into regimes
        self.max_categorical_cardinality = max_categorical_cardinality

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

        # train_month_similarity: { month_name -> {avg_p_value, avg_psi} }
        #   Answers: "which train months look most like the test distribution?"
        #   avg_p_value: average p-value across all features (KS for numeric, Chi-sq for categorical).
        #     Higher = fail to reject similarity = more test-like train month.
        #   avg_psi: average PSI across all features. Lower = more similar to test.
        #   Used to weight training samples so that test-like months contribute more.
        self.train_month_similarity = {}
        self._idx_to_label = {}

    # ── Main entry point ───────────────────────────────────────────────────────

    def detect(self, combined_df: pd.DataFrame, ignore_cols: list):
        """
        Takes the combined train+test dataframe (with month_idx and __is_test__).
        Returns (drift_report, temporal_report, train_month_similarity).
        """
        if "month_idx" not in combined_df.columns:
            return self.drift_report, self.temporal_report, self.train_month_similarity

        combined = combined_df.sort_values("month_idx").reset_index(drop=True)

        # Build idx -> label map from the data itself (no hardcoded MONTH_ORDER)
        if "Month" in combined.columns:
            self._idx_to_label = (
                combined.drop_duplicates("month_idx")
                .set_index("month_idx")["Month"]
                .to_dict()
            )
        else:
            self._idx_to_label = {}
        months   = sorted(combined["month_idx"].unique())

        cols = [
            c for c in combined.columns
            if c not in ignore_cols + ["month_idx", "__is_test__"]
            and self._is_driftable(combined[c])
        ]

        # Identify which months belong to train vs test
        is_test_map  = combined.groupby("month_idx")["__is_test__"].max()
        train_months = [m for m in months if is_test_map[m] == 0]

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
        self._create_temporal_report(combined, months, train_months, train_df, cols)

        # ── 3. Regime detection — cluster months by distribution similarity ───
        self._detect_regimes(combined, months, cols)

        # ── 4. Drift report — each train month vs full test distribution ────────
        self._create_drift_report(combined, train_df, cols)

        # ── 5. Per-train-month similarity vs full test distribution ──────────
        self._create_train_month_similarity_report(combined, train_months, cols)

        return self.drift_report, self.temporal_report, self.train_month_similarity 

    def _create_temporal_report(self, combined: pd.DataFrame, months: list, train_months: list, train_df: pd.DataFrame, cols: list):
        """
        Compares every month (except the first) against the first month as a fixed baseline.
        This tracks how each feature changes over time relative to the starting distribution.
        Stores per-month breakdown in each feature entry under "monthly".
        Top-level p_value/psi/drift remain for mitigator compatibility.
        """
        col_monthly = {}  # { col: { month_label: result_dict } }

        first_month     = months[0]
        baseline_data   = combined[combined["month_idx"] == first_month]

        for m in months[1:]:
            label      = self._idx_to_label.get(m, str(m))
            month_data = combined[combined["month_idx"] == m]

            for col in cols:
                a = baseline_data[col].dropna()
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

        # Flag each month: both statistically significant AND practically meaningful
        for col, monthly in col_monthly.items():
            for label, result in monthly.items():
                result["drift"]    = bool(result["p_value"] < self.alpha and result["psi"] > self.min_psi)
                result["severity"] = self._psi_severity(result["psi"])

        # Build temporal_report entries
        for col, monthly in col_monthly.items():
            labels    = list(monthly.keys())
            any_drift = any(monthly[l]["drift"] for l in labels)
            best_lbl  = min(labels, key=lambda l: monthly[l]["p_value"])
            max_psi   = round(float(max(monthly[l]["psi"] for l in labels)), 6)

            entry = {
                "type":     monthly[best_lbl]["type"],
                "p_value":  monthly[best_lbl]["p_value"],
                "psi":      max_psi,
                "drift":    any_drift,
                "severity": self._psi_severity(max_psi),
                "monthly":  monthly,
            }
            if "wasserstein" in monthly[best_lbl]:
                entry["wasserstein"] = round(float(max(monthly[l].get("wasserstein", 0) for l in labels)), 6)
            if "new_category_ratio" in monthly[best_lbl]:
                entry["new_category_ratio"] = round(float(max(monthly[l].get("new_category_ratio", 0) for l in labels)), 6)

            self.temporal_report[col] = entry

    def _create_drift_report(self, combined: pd.DataFrame, train_df: pd.DataFrame, cols: list):
        """
        Builds drift_report by comparing each individual train month against the full test
        distribution. A feature is flagged only if the MAJORITY of train months look different
        from test (median PSI > min_psi). This avoids the full-train-baseline problem where
        mixing pre/post-shift months dilutes or inverts the signal.

        drift_report entry:
          psi              — median PSI across train months vs test (primary drift signal)
          max_psi          — worst-case train month vs test
          drifted_train_months / total_train_months — how many months drove the flag
        """


        test_df = combined[combined["__is_test__"] == 1]
        train_month_idxs = sorted(train_df["month_idx"].unique())
        n_months = len(train_month_idxs)

        col_data = {}  # col -> {psi_list, p_list, type, optional extra lists}

        for m in train_month_idxs:
            month_data = train_df[train_df["month_idx"] == m]

            for col in cols:
                a = month_data[col].dropna()
                b = test_df[col].dropna()
                if len(a) == 0 or len(b) == 0:
                    continue
                tmp = {}
                if pd.api.types.is_numeric_dtype(a):
                    self._ks_test(col, a, b, tmp)
                else:
                    self._chi_square_test(col, a, b, tmp)
                if col in tmp:
                    d = col_data.setdefault(col, {"psi_list": [], "p_list": [], "type": tmp[col]["type"]})
                    d["psi_list"].append(tmp[col]["psi"])
                    d["p_list"].append(tmp[col]["p_value"])
                    for k in ("wasserstein", "new_category_ratio", "tvd"):
                        if k in tmp[col]:
                            d.setdefault(k + "_list", []).append(tmp[col][k])
                    if "majority_class_switch" in tmp[col]:
                        d.setdefault("majority_class_switch_list", []).append(tmp[col]["majority_class_switch"])

        for col, data in col_data.items():
            psi_arr = np.array(data["psi_list"])
            p_arr   = np.array(data["p_list"])
            median_psi = float(np.median(psi_arr))
            max_psi    = float(np.max(psi_arr))

            # Flag drift if at least 2 train months differ from test
            drifted_count = int(np.sum((p_arr < self.alpha) & (psi_arr > self.min_psi)))
            drift = drifted_count >= self.min_drifted_months

            entry = {
                "type":                 data["type"],
                "p_value":              round(float(np.min(p_arr)), 6),
                "psi":                  round(median_psi, 6),
                "max_psi":              round(max_psi, 6),
                "drift":                drift,
                "severity":             self._psi_severity(round(median_psi, 6)),
                "drifted_train_months": drifted_count,
                "total_train_months":   n_months,
            }
            for k in ("wasserstein", "new_category_ratio", "tvd"):
                if k + "_list" in data:
                    entry[k] = round(float(np.max(data[k + "_list"])), 6)
            if "majority_class_switch_list" in data:
                entry["majority_class_switch"] = any(data["majority_class_switch_list"])
            self.drift_report[col] = entry

    def _create_train_month_similarity_report(self, combined: pd.DataFrame, train_months: list, cols: list):


        """
        Builds train_month_similarity by comparing each train month against the full test
        distribution across ALL features using p-values from KS test (numeric) and
        Chi-square test (categorical).
        Higher average p-value = distributions are more similar = better training data.
        """


        test_df = combined[combined["__is_test__"] == 1]

        for m in train_months:
            month_data = combined[combined["month_idx"] == m]
            label      = self._idx_to_label.get(m, str(m))

            p_values  = []
            psi_values = []
            for col in cols:
                a = month_data[col].dropna()
                b = test_df[col].dropna()
                if len(a) == 0 or len(b) == 0:
                    continue
                tmp = {}
                if pd.api.types.is_numeric_dtype(a):
                    self._ks_test(col, a, b, tmp)
                else:
                    self._chi_square_test(col, a, b, tmp)
                if col in tmp:
                    p_values.append(tmp[col]["p_value"])
                    psi_values.append(tmp[col]["psi"])

            avg_p = round(float(np.nanmean(p_values)),   6) if p_values  else float("nan")
            self.train_month_similarity[label] = {
                "avg_p_value": avg_p,
                "avg_psi":     round(float(np.nanmean(psi_values)), 6) if psi_values else float("nan"),
                "signal":      self._similarity_signal(avg_p),
            }

    def _detect_regimes(self, combined: pd.DataFrame, months: list, cols: list):
        """
        For each feature, builds a pairwise PSI matrix across all months and uses
        hierarchical clustering to group months into distinct distribution regimes.

        Adds a 'regimes' key to each temporal_report entry:
          n_regimes  — number of distinct distribution states found
          pattern    — 'stable' | 'step shift' | 'cyclical' | 'complex'
          assignment — { month_label: regime_id }
        """
        month_labels = [
            self._idx_to_label.get(m, str(m))
            for m in months
        ]
        n = len(months)

        for col in cols:
            # ── Build pairwise PSI matrix ─────────────────────────────────────
            psi_matrix = np.zeros((n, n))
            for i, m1 in enumerate(months):
                for j, m2 in enumerate(months):
                    if i >= j:
                        continue
                    a = combined[combined["month_idx"] == m1][col].dropna()
                    b = combined[combined["month_idx"] == m2][col].dropna()
                    if len(a) == 0 or len(b) == 0:
                        continue
                    dist = self._distribution_distance(a, b)
                    psi_matrix[i][j] = dist
                    psi_matrix[j][i] = dist

            # ── Cluster months by PSI distance ────────────────────────────────
            condensed = squareform(psi_matrix)
            if condensed.max() < self.regime_psi_threshold:
                # All months look alike — single stable regime
                regime_info = {
                    "n_regimes":  1,
                    "pattern":    "stable",
                    "assignment": {label: 1 for label in month_labels},
                }
            else:
                Z      = linkage(condensed, method="average")
                labels = fcluster(Z, t=self.regime_psi_threshold, criterion="distance")
                n_regimes = len(set(labels))
                assignment = {month_labels[i]: int(labels[i]) for i in range(n)}

                # ── Classify the drift pattern ────────────────────────────────
                if n_regimes == 1:
                    pattern = "stable"
                elif n_regimes == 2:
                    r_indices = {}
                    for i, lbl in enumerate(labels):
                        r_indices.setdefault(lbl, []).append(i)
                    # Step shift = both regimes are contiguous blocks in time
                    def is_contiguous(idxs):
                        s = sorted(idxs)
                        return s == list(range(s[0], s[-1] + 1))
                    if all(is_contiguous(idxs) for idxs in r_indices.values()):
                        pattern = "step shift"
                    else:
                        pattern = "cyclical"
                else:
                    pattern = "complex"

                regime_info = {
                    "n_regimes":  n_regimes,
                    "pattern":    pattern,
                    "assignment": assignment,
                }

            # Attach to temporal_report if the feature exists there
            if col in self.temporal_report:
                self.temporal_report[col]["regimes"] = regime_info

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
                "drift":   min_adj_p < self.alpha and max_psi > self.min_psi,
            }
            # Numerical extra: worst-case Wasserstein distance across all pairs
            if any("wasserstein" in r for r in results):
                entry["wasserstein"] = round(float(max(r.get("wasserstein", 0) for r in results)), 6)
            # Categorical extra: worst-case new category ratio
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

    def _compute_tvd(self, a: pd.Series, b: pd.Series) -> float:
        """Total Variation Distance — sum of absolute probability differences / 2.
        Better than PSI for low-cardinality categoricals where log-ratio compression
        understates the severity of majority class switches."""
        cats  = set(a.unique()) | set(b.unique())
        a_pct = a.value_counts(normalize=True)
        b_pct = b.value_counts(normalize=True)
        return round(float(sum(abs(a_pct.get(c, 0) - b_pct.get(c, 0)) for c in cats) / 2), 6)

    def _frequency_encode(self, a: pd.Series, b: pd.Series):
        """Encode categorical series by reference (a) frequencies.
        Unseen categories in b get frequency 0 (worst-case novelty signal).
        """
        freq_map = a.value_counts(normalize=True).to_dict()
        return a.map(freq_map).fillna(0.0), b.map(freq_map).fillna(0.0)

    def _distribution_distance(self, a: pd.Series, b: pd.Series) -> float:
        """Routes to TVD for low-cardinality categoricals (≤5 unique values),
        PSI for everything else."""
        if pd.api.types.is_numeric_dtype(a):
            return self._compute_psi(a, b)
        n_unique = len(set(a.unique()) | set(b.unique()))
        if n_unique <= 5:
            return self._compute_tvd(a, b)
        return self._compute_psi(a, b)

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
        cats = set(a.unique()) | set(b.unique())

        # High-cardinality (> max_categorical_cardinality): Chi-square is unreliable
        # with too many sparse bins. Frequency-encode by reference (a) frequencies,
        # then run KS test on the encoded numeric values.
        if len(cats) > self.max_categorical_cardinality:
            a_enc, b_enc = self._frequency_encode(a, b)
            known_cats = set(a.unique())
            new_category_ratio = round(float((~b.isin(known_cats)).mean()), 6)
            _, p = stats.ks_2samp(a_enc, b_enc)
            report[col] = {
                "type":               "categorical (freq-KS)",
                "p_value":            round(p, 6),
                "psi":                self._compute_psi(a_enc, b_enc),
                "wasserstein":        round(float(stats.wasserstein_distance(a_enc, b_enc)), 6),
                "new_category_ratio": new_category_ratio,
                "drift":              p < self.alpha,
            }
            return

        a_counts = np.array([a.value_counts().get(c, 0) for c in cats], dtype=float)
        b_counts = np.array([b.value_counts().get(c, 0) for c in cats], dtype=float)

        if a_counts.sum() == 0 or b_counts.sum() == 0:
            return

        known_cats         = set(a.unique())
        new_category_ratio = round(float((~b.isin(known_cats)).mean()), 6)

        b_counts_scaled = b_counts / b_counts.sum() * a_counts.sum()
        b_counts_scaled = np.maximum(b_counts_scaled, 1e-10)

        _, p = stats.chisquare(f_obs=a_counts, f_exp=b_counts_scaled)

        # Low-cardinality (≤5 categories): use TVD as primary severity metric and
        # flag majority class switches, which PSI systematically understates.
        if len(cats) <= 5:
            tvd              = self._compute_tvd(a, b)
            a_majority       = a.value_counts().index[0]
            b_majority       = b.value_counts().index[0]
            majority_switch  = bool(a_majority != b_majority)
            report[col] = {
                "type":                "categorical (TVD)",
                "p_value":             round(p, 6),
                "psi":                 tvd,          # TVD stored in psi so downstream gates work
                "tvd":                 tvd,
                "majority_class_switch": majority_switch,
                "drift":               p < self.alpha,
            }
        else:
            report[col] = {
                "type":               "categorical (Chi²)",
                "p_value":            round(p, 6),
                "psi":                self._compute_psi(a, b),
                "new_category_ratio": new_category_ratio,
                "drift":              p < self.alpha,
            }

    # ── Severity / signal helpers ─────────────────────────────────────────────

    @staticmethod
    def _psi_severity(psi: float) -> str:
        if psi < 0.05:
            return "very low"
        elif psi < 0.1:
            return "low"
        elif psi < 0.2:
            return "moderate"
        elif psi < 0.25:
            return "high"
        return "very high"

    @staticmethod
    def _similarity_signal(avg_p_value: float) -> str:
        import math
        if math.isnan(avg_p_value):
            return "insufficient data"
        elif avg_p_value > 0.1:
            return "similar"
        elif avg_p_value > 0.05:
            return "moderate drift"
        return "dissimilar"

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _is_driftable(self, series: pd.Series) -> bool:
        """Returns False for columns that produce unreliable drift statistics:
        - Cardinality <= 1: constant, no distribution to compare.
        High-cardinality categoricals are handled via frequency encoding → KS test
        rather than being excluded.
        """
        return series.nunique() > 1

    @property
    def drifted_columns(self):
        return [c for c, i in self.drift_report.items() if i["drift"]]

    @property
    def temporal_drifted_columns(self):
        return [c for c, i in self.temporal_report.items() if i["drift"]]
