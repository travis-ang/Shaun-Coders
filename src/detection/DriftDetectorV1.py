import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, fcluster

class DriftDetectorV1:
    def __init__(self, alpha: float = 0.05, min_psi: float = 0.01, min_drifted_months: int = 2, regime_psi_threshold: float = 0.05, max_categorical_cardinality: int = 10):
        self.alpha = alpha
        self.min_psi = min_psi                                  
        self.min_drifted_months = min_drifted_months            
        self.regime_psi_threshold = regime_psi_threshold        
        self.max_categorical_cardinality = max_categorical_cardinality

        self.drift_report = {}
        self.temporal_report = {}
        self.monthly_report = {}
        self.train_month_similarity = {}
        self._idx_to_label = {}
        self.auprc: float = None   # set by detect() — LOO AUPRC on univariate features
        
        self._cache = {}
        self._test_cache = {}
        self._is_numeric = {}
        self._cat_max_val = {}

    # ── Main entry point ───────────────────────────────────────────────────────

    def detect(self, combined_df: pd.DataFrame, ignore_cols: list):
        if "month_idx" not in combined_df.columns:
            return self.drift_report, self.temporal_report, self.train_month_similarity

        combined = combined_df.sort_values("month_idx").reset_index(drop=True)

        if "Month" in combined.columns:
            self._idx_to_label = combined.drop_duplicates("month_idx").set_index("month_idx")["Month"].to_dict()
        else:
            self._idx_to_label = {}
            
        months = sorted(combined["month_idx"].unique())

        cols = [
            c for c in combined.columns
            if c not in ignore_cols + ["month_idx", "__is_test__"]
            and self._is_driftable(combined[c])
        ]

        # GLOBAL INTEGER ENCODING: The core optimization for massive speedup
        for c in cols:
            is_num = pd.api.types.is_numeric_dtype(combined[c])
            self._is_numeric[c] = is_num
            if not is_num:
                combined[c], uniques = pd.factorize(combined[c])
                self._cat_max_val[c] = len(uniques)

        is_test_map  = combined.groupby("month_idx")["__is_test__"].max()
        train_months = [m for m in months if is_test_map[m] == 0]

        # ── Pre-Slice Data into Memory
        for m in months:
            m_mask = (combined["month_idx"] == m).values
            self._cache[m] = {}
            for c in cols:
                arr = combined[c].values[m_mask]
                self._cache[m][c] = arr[~pd.isna(arr)] if self._is_numeric[c] else arr[arr != -1]
                
        test_mask = (combined["__is_test__"] == 1).values
        for c in cols:
            arr = combined[c].values[test_mask]
            self._test_cache[c] = arr[~pd.isna(arr)] if self._is_numeric[c] else arr[arr != -1]

        # ── 1. Rolling pairwise across all consecutive months 
        for i in range(1, len(months)):
            m_prev, m_curr = months[i - 1], months[i]
            pair_key = (m_prev, m_curr)
            self.monthly_report[pair_key] = {}

            for col in cols:
                a, b = self._cache[m_prev][col], self._cache[m_curr][col]
                if len(a) == 0 or len(b) == 0: continue
                
                if self._is_numeric[col]:
                    self._ks_test(col, a, b, self.monthly_report[pair_key])
                else:
                    self._chi_square_test(col, a, b, self.monthly_report[pair_key])

        # ── Remaining workflows
        self._create_temporal_report(months, cols)
        self._detect_regimes(months, cols)
        self._create_drift_report(train_months, cols)
        self._create_train_month_similarity_report(train_months, cols)

        # ── AUPRC estimate: LOO on raw univariate-encoded features ────────────
        # Uses the globally factorized feature set produced by this detect() run.
        # No drift correction applied — this is the pure univariate baseline.
        self.auprc = self._compute_loo_auprc(combined, train_months, cols)

        return self.drift_report, self.temporal_report, self.train_month_similarity

    def _compute_loo_auprc(self, combined: pd.DataFrame, train_months: list, cols: list) -> float:
        """
        Leave-one-month-out AUPRC on the globally factorized feature set.

        For each training month M:
          - Train a LightGBM binary classifier on all other training months
          - Evaluate on month M
          - AUPRC is average_precision_score(y_true, y_prob)
        The mean across months is self.auprc.

        This gives a model-quality estimate BEFORE any drift mitigation is applied,
        reflecting what the univariate detector alone can tell us about P(Y|X) stability.
        Requires ChurnStatus in the combined DataFrame; returns None if absent.
        """
        if "ChurnStatus" not in combined.columns or len(train_months) < 3:
            return None

        try:
            from lightgbm import LGBMClassifier
            from sklearn.metrics import average_precision_score
        except ImportError:
            return None

        feature_cols = [
            c for c in cols
            if c in combined.columns and combined[c].nunique() > 1
        ]

        train_df = combined[combined["__is_test__"] == 0].copy()

        # Impute numeric columns with training median
        for c in feature_cols:
            if pd.api.types.is_numeric_dtype(train_df[c]):
                med = train_df[c].median()
                train_df[c] = train_df[c].fillna(med)
            else:
                train_df[c] = train_df[c].fillna(-1)

        X_arr     = train_df[feature_cols].values.astype(float)
        y_arr     = (train_df["ChurnStatus"].str.strip().str.lower() == "yes").astype(int).values
        month_arr = train_df["month_idx"].values

        auprcs = []
        for held_out in train_months:
            mask       = month_arr == held_out
            X_tr, y_tr = X_arr[~mask], y_arr[~mask]
            X_ev, y_ev = X_arr[mask],  y_arr[mask]
            if len(X_ev) == 0 or len(np.unique(y_ev)) < 2:
                continue
            try:
                m = LGBMClassifier(
                    verbosity=-1, objective="binary", is_unbalance=True,
                    random_state=42, n_estimators=100,
                )
                m.fit(X_tr, y_tr)
                auprc = float(average_precision_score(y_ev, m.predict_proba(X_ev)[:, 1]))
                auprcs.append(auprc)
            except Exception:
                continue

        return round(float(np.mean(auprcs)), 4) if auprcs else None

    def _create_temporal_report(self, months: list, cols: list):
        col_monthly = {} 
        first_month = months[0]

        for m in months[1:]:
            label = self._idx_to_label.get(m, str(m))
            for col in cols:
                a, b = self._cache[first_month][col], self._cache[m][col]
                if len(a) == 0 or len(b) == 0: continue
                
                tmp = {}
                if self._is_numeric[col]:
                    self._ks_test(col, a, b, tmp)
                else:
                    self._chi_square_test(col, a, b, tmp)
                    
                if col in tmp:
                    col_monthly.setdefault(col, {})[label] = tmp[col]

        for col, monthly in col_monthly.items():
            labels    = list(monthly.keys())
            for l in labels:
                monthly[l]["drift"] = bool(monthly[l]["p_value"] < self.alpha and monthly[l]["psi"] > self.min_psi)
                monthly[l]["severity"] = self._psi_severity(monthly[l]["psi"])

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

    def _create_drift_report(self, train_months: list, cols: list):
        n_months = len(train_months)
        col_data = {} 

        for m in train_months:
            for col in cols:
                a, b = self._cache[m][col], self._test_cache[col]
                if len(a) == 0 or len(b) == 0: continue
                
                tmp = {}
                if self._is_numeric[col]:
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
            psi_arr, p_arr = np.array(data["psi_list"]), np.array(data["p_list"])
            median_psi, max_psi = float(np.median(psi_arr)), float(np.max(psi_arr))
            drifted_count = int(np.sum((p_arr < self.alpha) & (psi_arr > self.min_psi)))

            entry = {
                "type":                 data["type"],
                "p_value":              round(float(np.min(p_arr)), 6),
                "psi":                  round(median_psi, 6),
                "max_psi":              round(max_psi, 6),
                "drift":                drifted_count >= self.min_drifted_months,
                "severity":             self._psi_severity(round(median_psi, 6)),
                "drifted_train_months": drifted_count,
                "total_train_months":   n_months,
            }
            for k in ("wasserstein", "new_category_ratio", "tvd"):
                if k + "_list" in data: entry[k] = round(float(np.max(data[k + "_list"])), 6)
            if "majority_class_switch_list" in data:
                entry["majority_class_switch"] = any(data["majority_class_switch_list"])
            self.drift_report[col] = entry

    def _create_train_month_similarity_report(self, train_months: list, cols: list):
        for m in train_months:
            label = self._idx_to_label.get(m, str(m))
            p_values, psi_values = [], []
            
            for col in cols:
                a, b = self._cache[m][col], self._test_cache[col]
                if len(a) == 0 or len(b) == 0: continue
                
                tmp = {}
                if self._is_numeric[col]: self._ks_test(col, a, b, tmp)
                else: self._chi_square_test(col, a, b, tmp)
                    
                if col in tmp:
                    p_values.append(tmp[col]["p_value"])
                    psi_values.append(tmp[col]["psi"])

            avg_p = round(float(np.nanmean(p_values)), 6) if p_values else float("nan")
            self.train_month_similarity[label] = {
                "avg_p_value": avg_p,
                "avg_psi":     round(float(np.nanmean(psi_values)), 6) if psi_values else float("nan"),
                "signal":      self._similarity_signal(avg_p),
            }

    def _detect_regimes(self, months: list, cols: list):
        month_labels = [self._idx_to_label.get(m, str(m)) for m in months]
        n = len(months)

        for col in cols:
            psi_matrix = np.zeros((n, n))
            for i, m1 in enumerate(months):
                for j, m2 in enumerate(months):
                    if i >= j: continue
                    a, b = self._cache[m1][col], self._cache[m2][col]
                    if len(a) == 0 or len(b) == 0: continue
                    
                    dist = self._distribution_distance(col, a, b)
                    psi_matrix[i][j] = psi_matrix[j][i] = dist

            condensed = squareform(psi_matrix)
            if condensed.max() < self.regime_psi_threshold:
                regime_info = {"n_regimes": 1, "pattern": "stable", "assignment": {label: 1 for label in month_labels}}
            else:
                Z = linkage(condensed, method="average")
                labels = fcluster(Z, t=self.regime_psi_threshold, criterion="distance")
                n_regimes = len(set(labels))
                assignment = {month_labels[i]: int(labels[i]) for i in range(n)}

                if n_regimes == 1:
                    pattern = "stable"
                elif n_regimes == 2:
                    r_indices = {}
                    for idx, lbl in enumerate(labels): r_indices.setdefault(lbl, []).append(idx)
                    is_contiguous = lambda idxs: sorted(idxs) == list(range(min(idxs), max(idxs) + 1))
                    pattern = "step shift" if all(is_contiguous(idxs) for idxs in r_indices.values()) else "cyclical"
                else:
                    pattern = "complex"

                regime_info = {"n_regimes": n_regimes, "pattern": pattern, "assignment": assignment}

            if col in self.temporal_report:
                self.temporal_report[col]["regimes"] = regime_info

    # ── Statistical tests (Zero Dictionaries, True Vectorization) ──────────────

    def _compute_psi_num(self, a: np.ndarray, b: np.ndarray, bins: int = 10) -> float:
        breakpoints = np.linspace(a.min(), a.max(), bins + 1)
        breakpoints[0], breakpoints[-1] = -np.inf, np.inf
        a_counts = np.histogram(a, bins=breakpoints)[0].astype(float)
        b_counts = np.histogram(b, bins=breakpoints)[0].astype(float)
        a_pct = np.where(a_counts == 0, 1e-8, a_counts / a_counts.sum())
        b_pct = np.where(b_counts == 0, 1e-8, b_counts / b_counts.sum())
        return round(float(np.sum((b_pct - a_pct) * np.log(b_pct / a_pct))), 6)

    def _compute_psi_cat(self, a: np.ndarray, b: np.ndarray, max_cat: int) -> float:
        a_counts = np.bincount(a, minlength=max_cat).astype(float)
        b_counts = np.bincount(b, minlength=max_cat).astype(float)
        a_pct = np.where(a_counts == 0, 1e-8, a_counts / a_counts.sum())
        b_pct = np.where(b_counts == 0, 1e-8, b_counts / b_counts.sum())
        return round(float(np.sum((b_pct - a_pct) * np.log(b_pct / a_pct))), 6)

    def _compute_tvd_cat(self, a: np.ndarray, b: np.ndarray, max_cat: int) -> float:
        a_pct = np.bincount(a, minlength=max_cat) / len(a)
        b_pct = np.bincount(b, minlength=max_cat) / len(b)
        return round(float(np.sum(np.abs(a_pct - b_pct)) / 2), 6)

    def _frequency_encode(self, a: np.ndarray, b: np.ndarray, max_cat: int):
        # High speed frequency mapping via advanced indexing
        a_counts = np.bincount(a, minlength=max_cat)
        freqs = a_counts / len(a)
        return freqs[a], freqs[b]

    def _distribution_distance(self, col: str, a: np.ndarray, b: np.ndarray) -> float:
        if self._is_numeric[col]:
            return self._compute_psi_num(a, b)
        
        # Determine number of active categories quickly
        max_cat = self._cat_max_val[col]
        a_counts = np.bincount(a, minlength=max_cat)
        b_counts = np.bincount(b, minlength=max_cat)
        n_unique = ((a_counts > 0) | (b_counts > 0)).sum()
        
        if n_unique <= 5:
            return self._compute_tvd_cat(a, b, max_cat)
        return self._compute_psi_cat(a, b, max_cat)

    def _ks_test(self, col, a, b, report):
        _, p = stats.ks_2samp(a, b)
        report[col] = {
            "type":         "numerical (KS)",
            "p_value":      round(p, 6),
            "psi":          self._compute_psi_num(a, b),
            "wasserstein":  round(float(stats.wasserstein_distance(a, b)), 6),
            "drift":        p < self.alpha,
        }

    def _chi_square_test(self, col, a, b, report):
        max_cat = self._cat_max_val[col]
        a_counts = np.bincount(a, minlength=max_cat).astype(float)
        b_counts = np.bincount(b, minlength=max_cat).astype(float)
        active_cats = (a_counts > 0) | (b_counts > 0)
        n_unique = active_cats.sum()

        if n_unique > self.max_categorical_cardinality:
            a_enc, b_enc = self._frequency_encode(a, b, max_cat)
            known_cats_mask = a_counts > 0
            # Identify elements in b that are not in known_cats
            new_cat_count = b_counts[~known_cats_mask].sum()
            new_category_ratio = round(float(new_cat_count / len(b)), 6)
            
            _, p = stats.ks_2samp(a_enc, b_enc)
            report[col] = {
                "type":               "categorical (freq-KS)",
                "p_value":            round(p, 6),
                "psi":                self._compute_psi_num(a_enc, b_enc),
                "wasserstein":        round(float(stats.wasserstein_distance(a_enc, b_enc)), 6),
                "new_category_ratio": new_category_ratio,
                "drift":              p < self.alpha,
            }
            return

        a_obs, b_obs = a_counts[active_cats], b_counts[active_cats]
        if a_obs.sum() == 0 or b_obs.sum() == 0: return

        known_cats_mask = a_counts > 0
        new_cat_count = b_counts[~known_cats_mask].sum()
        new_category_ratio = round(float(new_cat_count / len(b)), 6)

        b_exp = np.maximum((b_obs / b_obs.sum()) * a_obs.sum(), 1e-10)
        _, p = stats.chisquare(f_obs=a_obs, f_exp=b_exp)

        if n_unique <= 5:
            tvd = self._compute_tvd_cat(a, b, max_cat)
            a_majority = int(np.argmax(a_counts)) if a_counts.max() > 0 else None
            b_majority = int(np.argmax(b_counts)) if b_counts.max() > 0 else None
            
            report[col] = {
                "type":                  "categorical (TVD)",
                "p_value":               round(p, 6),
                "psi":                   tvd,
                "tvd":                   tvd,
                "majority_class_switch": bool(a_majority != b_majority),
                "drift":                 p < self.alpha,
            }
        else:
            report[col] = {
                "type":               "categorical (Chi²)",
                "p_value":            round(p, 6),
                "psi":                self._compute_psi_cat(a, b, max_cat),
                "new_category_ratio": new_category_ratio,
                "drift":              p < self.alpha,
            }

    # ── Helpers ────────────────────────────────────────────────────────────────

    @staticmethod
    def _psi_severity(psi: float) -> str:
        if psi < 0.05: return "very low"
        elif psi < 0.1: return "low"
        elif psi < 0.2: return "moderate"
        elif psi < 0.25: return "high"
        return "very high"

    @staticmethod
    def _similarity_signal(avg_p_value: float) -> str:
        import math
        if math.isnan(avg_p_value): return "insufficient data"
        elif avg_p_value > 0.1: return "similar"
        elif avg_p_value > 0.05: return "moderate drift"
        return "dissimilar"

    def _is_driftable(self, series: pd.Series) -> bool:
        # Optimization: Early exit if uniqueness check finds more than 1
        return len(series.dropna().unique()) > 1

    @property
    def drifted_columns(self):
        return [c for c, i in self.drift_report.items() if i["drift"]]

    @property
    def temporal_drifted_columns(self):
        return [c for c, i in self.temporal_report.items() if i["drift"]]
