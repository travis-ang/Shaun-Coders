"""
multivariate.py — Multivariate drift detection + CBDT-based mitigation.

Provides two classes that plug into the existing pipeline:

  MultivariateDriftDetector
    Subclasses DriftDetectorV1. detect() returns a 4-tuple:
      (drift_report, temporal_report, train_month_similarity, mv_report)
    mv_report contains six sections:
      joint       — CBDT + MMD + PCA + Covariance (full train vs test)
      temporal_mv — same four tests, first train month vs each later month
      impact      — PSI x LightGBM gain importance (damage ranking)
      concept     — leave-one-month-out AUPRC  (P(Y|X) stability)
      target      — churn rate stability across months
      missing     — null-rate drift across months / train vs test

  MultivariateMitigator
    Wraps ZenMitigator2000 and adds CBDT density-ratio importance weighting.
    Uses cross-validated RF domain classifier to estimate P(test|x) for every
    training row and weights them by P(test|x)/(1-P(test|x)) — the theoretically
    optimal covariate-shift correction. Also downweights months flagged for
    concept drift.

Usage (main.py):
    from detection.multivariate import MultivariateDriftDetector, MultivariateMitigator
    detector = MultivariateDriftDetector(alpha=0.05)
    drift_report, temporal_report, tms, mv_report = detector.detect(combined, DROP_COLS)
    mitigator = MultivariateMitigator()
    combined_corrected, weights = mitigator.mitigate(
        combined, drift_report, temporal_report, tms, mv_report
    )
"""

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import rbf_kernel, euclidean_distances
from lightgbm import LGBMClassifier

from detection.DriftDetectorV1 import DriftDetectorV1
from mitigation.ZenMitigator2000 import ZenMitigator2000


# =============================================================================
# MultivariateDriftDetector
# =============================================================================

class MultivariateDriftDetector(DriftDetectorV1):
    """
    Extends DriftDetectorV1 with six multivariate drift sections.

    detect() returns a 4-tuple instead of the parent's 3-tuple:
        (drift_report, temporal_report, train_month_similarity, mv_report)
    """

    def __init__(
        self,
        alpha: float = 0.05,
        n_pca_components: int = 20,
        mmd_subsample: int = 2000,
        cbdt_n_estimators: int = 100,
        cbdt_auroc_threshold: float = 0.60,
        random_state: int = 42,
        **kwargs,
    ):
        super().__init__(alpha=alpha, **kwargs)
        self.n_pca_components      = n_pca_components
        self.mmd_subsample         = mmd_subsample
        self.cbdt_n_estimators     = cbdt_n_estimators
        self.cbdt_auroc_threshold  = cbdt_auroc_threshold
        self.random_state          = random_state

    # ── Entry point ───────────────────────────────────────────────────────────

    def detect(self, combined_df: pd.DataFrame, ignore_cols: list):
        """
        Run univariate detection (parent) then add multivariate sections.
        Returns (drift_report, temporal_report, train_month_similarity, mv_report).
        """
        drift_report, temporal_report, train_month_similarity = super().detect(
            combined_df, ignore_cols
        )

        combined = combined_df.sort_values("month_idx").reset_index(drop=True)
        months       = sorted(combined["month_idx"].unique())
        is_test_map  = combined.groupby("month_idx")["__is_test__"].max()
        train_months = [m for m in months if is_test_map[m] == 0]

        cols = [
            c for c in combined.columns
            if c not in ignore_cols + ["month_idx", "__is_test__"]
            and self._is_driftable(combined[c])
        ]

        mv_report = self._run_multivariate(combined, train_months, cols, ignore_cols)
        return drift_report, temporal_report, train_month_similarity, mv_report

    # ── Multivariate orchestration ────────────────────────────────────────────

    def _run_multivariate(self, combined, train_months, cols, ignore_cols):
        train_df = combined[combined["__is_test__"] == 0]
        test_df  = combined[combined["__is_test__"] == 1]

        print("  [MV 1/6] Joint distribution (CBDT+MMD+PCA+Cov)...")
        joint = self._compare_multivariate(train_df, test_df, cols)

        temporal_mv = {}
        if len(train_months) >= 2:
            baseline_df = combined[combined["month_idx"] == train_months[0]]
            for m in train_months[1:]:
                label    = self._idx_to_label.get(m, str(m))
                month_df = combined[combined["month_idx"] == m]
                temporal_mv[label] = self._compare_multivariate(baseline_df, month_df, cols)

        print("  [MV 3/6] Drift impact score...")
        impact = self._compute_drift_impact(combined, self.drift_report, ignore_cols)

        print("  [MV 4/6] Concept drift (leave-one-month-out)...")
        concept = self._compute_concept_drift(combined, ignore_cols)

        target  = self._compute_target_drift(combined)
        missing = self._compute_missing_drift(combined, ignore_cols)

        return {
            "joint":       joint,
            "temporal_mv": temporal_mv,
            "impact":      impact,
            "concept":     concept,
            "target":      target,
            "missing":     missing,
        }

    # ── Four multivariate tests ───────────────────────────────────────────────

    def _compare_multivariate(self, reference, current, cols):
        num_cols = [
            c for c in cols
            if pd.api.types.is_numeric_dtype(reference[c]) and c in current.columns
        ]
        if not num_cols:
            return {"error": "No numeric features"}

        ref_raw = reference[num_cols].copy()
        cur_raw = current[num_cols].copy()
        for c in num_cols:
            med = ref_raw[c].median()
            ref_raw[c] = ref_raw[c].fillna(med)
            cur_raw[c] = cur_raw[c].fillna(med)

        scaler = StandardScaler()
        X_ref  = scaler.fit_transform(ref_raw.values)
        X_cur  = scaler.transform(cur_raw.values)

        cbdt = self._cbdt(X_ref, X_cur, num_cols)
        mmd  = self._mmd_rbf(X_ref, X_cur)
        pca  = self._pca_drift(X_ref, X_cur)
        cov  = self._covariance_drift(X_ref, X_cur)

        votes = [cbdt["drift"], mmd["drift"], pca["drift"], cov["drift"]]
        return {
            "n_ref": len(X_ref), "n_cur": len(X_cur), "n_features": len(num_cols),
            "cbdt": cbdt, "mmd": mmd, "pca": pca, "covariance": cov,
            "overall_drift": sum(votes) >= 2,
            "drift_vote_count": sum(votes),
        }

    def _cbdt(self, X_ref, X_cur, feature_names):
        """Classifier-Based Drift Test using Random Forest."""
        n   = min(self.mmd_subsample, len(X_ref), len(X_cur))
        rng = np.random.RandomState(self.random_state)
        X_r = X_ref[rng.choice(len(X_ref), n, replace=False)]
        X_c = X_cur[rng.choice(len(X_cur), n, replace=False)]
        X_all = np.vstack([X_r, X_c])
        y_all = np.array([0] * n + [1] * n)

        clf = RandomForestClassifier(
            n_estimators=self.cbdt_n_estimators, max_depth=6,
            min_samples_leaf=10, random_state=self.random_state, n_jobs=-1,
        )
        try:
            cv     = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.random_state)
            y_prob = cross_val_predict(clf, X_all, y_all, cv=cv, method="predict_proba")[:, 1]
            auroc  = float(roc_auc_score(y_all, y_prob))
        except Exception:
            auroc = 0.5

        clf.fit(X_all, y_all)
        imps     = clf.feature_importances_
        top_idx  = np.argsort(imps)[::-1][:min(15, len(feature_names))]
        top_feat = [(feature_names[i], round(float(imps[i]), 4)) for i in top_idx]

        return {
            "auroc":             round(auroc, 4),
            "h_divergence":      round(max(0.0, 2 * (auroc - 0.5)), 4),
            "drift":             auroc > self.cbdt_auroc_threshold,
            "top_drift_drivers": top_feat,
        }

    def _mmd_rbf(self, X, Y):
        """Maximum Mean Discrepancy with RBF kernel."""
        n   = min(self.mmd_subsample, len(X), len(Y))
        rng = np.random.RandomState(self.random_state)
        X_s = X[rng.choice(len(X), n, replace=False)]
        Y_s = Y[rng.choice(len(Y), n, replace=False)]

        sub   = np.vstack([X_s[:200], Y_s[:200]])
        dists = euclidean_distances(sub)
        sigma = max(float(np.median(dists[dists > 0])), 1e-6)
        gamma = 1.0 / (2 * sigma ** 2)

        kxx = rbf_kernel(X_s, X_s, gamma=gamma)
        kxy = rbf_kernel(X_s, Y_s, gamma=gamma)
        kyy = rbf_kernel(Y_s, Y_s, gamma=gamma)
        nx, ny = len(X_s), len(Y_s)

        mmd2 = float(max(0.0,
            (kxx.sum() - np.diag(kxx).sum()) / (nx * (nx - 1))
            - 2 * kxy.mean()
            + (kyy.sum() - np.diag(kyy).sum()) / (ny * (ny - 1))
        ))
        return {"score": round(mmd2, 6), "sigma": round(sigma, 4), "drift": mmd2 > 0.005}

    def _pca_drift(self, X_ref, X_cur):
        """KS test on each PCA component fitted on reference only."""
        n_comp = max(1, min(self.n_pca_components, X_ref.shape[1] - 1,
                            len(X_ref) - 1, len(X_cur) - 1))
        pca = PCA(n_components=n_comp, random_state=self.random_state)
        pca.fit(X_ref)
        Z_ref = pca.transform(X_ref)
        Z_cur = pca.transform(X_cur)

        drifted_pcs = []
        for i in range(n_comp):
            _, p = stats.ks_2samp(Z_ref[:, i], Z_cur[:, i])
            if p < self.alpha:
                drifted_pcs.append((
                    f"PC{i+1}",
                    round(float(pca.explained_variance_ratio_[i]), 4),
                    round(p, 6),
                ))

        drifted_var = round(sum(ev for _, ev, _ in drifted_pcs), 4)
        return {
            "n_components_tested":        n_comp,
            "n_drifted_pcs":              len(drifted_pcs),
            "drifted_explained_variance": drifted_var,
            "drift":                      len(drifted_pcs) > 0,
            "drifted_pcs":                drifted_pcs,
        }

    def _covariance_drift(self, X_ref, X_cur):
        """Frobenius distance between correlation matrices."""
        if X_ref.shape[1] < 2:
            return {"frobenius_norm": 0.0, "frobenius_normalized": 0.0, "drift": False}
        C_ref     = np.nan_to_num(np.corrcoef(X_ref.T), nan=0.0)
        C_cur     = np.nan_to_num(np.corrcoef(X_cur.T), nan=0.0)
        frob      = float(np.linalg.norm(C_ref - C_cur, "fro"))
        frob_norm = round(frob / X_ref.shape[1], 4)
        return {
            "frobenius_norm":       round(frob, 4),
            "frobenius_normalized": frob_norm,
            "drift":                frob_norm > 0.05,
        }

    # ── Section 3: Drift impact score ────────────────────────────────────────

    def _compute_drift_impact(self, combined, drift_report_univariate, ignore_cols):
        """PSI × LightGBM gain importance = predicted damage per feature."""
        train_df = combined[combined["__is_test__"] == 0].copy()
        if "ChurnStatus" not in train_df.columns:
            return {}

        feature_cols = [
            c for c in train_df.columns
            if c not in ignore_cols + ["month_idx", "__is_test__", "ChurnStatus"]
            and train_df[c].nunique() > 1
        ]

        X = train_df[feature_cols].copy()
        for c in feature_cols:
            if pd.api.types.is_numeric_dtype(X[c]):
                X[c] = X[c].fillna(X[c].median())
            else:
                X[c] = X[c].fillna("Unknown")
        for c in X.select_dtypes(include="object").columns:
            X[c] = pd.factorize(X[c])[0]

        y = (train_df["ChurnStatus"].str.strip().str.lower() == "yes").astype(int).values

        model = LGBMClassifier(
            verbosity=-1, objective="binary", is_unbalance=True,
            random_state=self.random_state, importance_type="gain", n_estimators=100,
        )
        model.fit(X.values, y)

        gain_imp  = dict(zip(feature_cols, model.feature_importances_))
        total_imp = sum(gain_imp.values()) + 1e-9

        impact_scores = {}
        for col, info in drift_report_univariate.items():
            if col not in gain_imp:
                continue
            psi = info.get("psi", info.get("tvd", 0.0))
            imp = gain_imp[col] / total_imp
            impact_scores[col] = {
                "psi":             round(psi, 4),
                "gain_importance": round(imp, 6),
                "impact_score":    round(psi * imp * 1000, 4),
                "drifted":         info.get("drift", False),
            }
        return impact_scores

    # ── Section 4: Concept drift ─────────────────────────────────────────────

    def _compute_concept_drift(self, combined, ignore_cols):
        """Leave-one-month-out AUPRC to detect P(Y|X) instability."""
        if "ChurnStatus" not in combined.columns:
            return {"error": "ChurnStatus not available"}

        train_df     = combined[combined["__is_test__"] == 0].copy()
        train_months = sorted(train_df["month_idx"].unique())
        if len(train_months) < 3:
            return {"error": "Need >= 3 training months"}

        feature_cols = [
            c for c in train_df.columns
            if c not in ignore_cols + ["month_idx", "__is_test__", "ChurnStatus"]
            and train_df[c].nunique() > 1
        ]

        # Fit encoding on full training set once — consistent codes across folds
        X_full = train_df[feature_cols].copy()
        for c in feature_cols:
            if pd.api.types.is_numeric_dtype(X_full[c]):
                X_full[c] = X_full[c].fillna(X_full[c].median())
            else:
                X_full[c] = X_full[c].fillna("Unknown")
        for c in X_full.select_dtypes(include="object").columns:
            X_full[c] = pd.factorize(X_full[c])[0]

        X_arr     = X_full.values.astype(float)
        y_arr     = (train_df["ChurnStatus"].str.strip().str.lower() == "yes").astype(int).values
        month_arr = train_df["month_idx"].values

        month_auprc = {}
        for held_out in train_months:
            mask       = month_arr == held_out
            X_tr, y_tr = X_arr[~mask], y_arr[~mask]
            X_ev, y_ev = X_arr[mask],  y_arr[mask]
            if len(X_ev) == 0 or len(np.unique(y_ev)) < 2:
                continue
            try:
                m = LGBMClassifier(verbosity=-1, objective="binary", is_unbalance=True,
                                   random_state=self.random_state, n_estimators=100)
                m.fit(X_tr, y_tr)
                auprc = float(average_precision_score(y_ev, m.predict_proba(X_ev)[:, 1]))
            except Exception:
                auprc = float("nan")
            label = self._idx_to_label.get(held_out, str(held_out))
            month_auprc[label] = round(auprc, 4)

        valid = [v for v in month_auprc.values() if not np.isnan(v)]
        if not valid:
            return {"error": "All months failed"}

        avg     = round(float(np.mean(valid)), 4)
        thresh  = avg - 0.10
        drifted = {m: v for m, v in month_auprc.items()
                   if not np.isnan(v) and v < thresh}
        return {
            "month_auprc":            month_auprc,
            "avg_auprc":              avg,
            "concept_drift_detected": len(drifted) > 0,
            "drifted_months":         drifted,
            "drift_type":             "concept_drift_present" if drifted else "covariate_only",
            "threshold_used":         round(thresh, 4),
        }

    # ── Section 5: Target distribution drift ─────────────────────────────────

    def _compute_target_drift(self, combined):
        """Churn rate stability across training months."""
        if "ChurnStatus" not in combined.columns:
            return {"error": "ChurnStatus not available"}

        train_df = combined[combined["__is_test__"] == 0].copy()
        overall  = round(
            float((train_df["ChurnStatus"].str.strip().str.lower() == "yes").mean()), 4
        )

        month_rates = {}
        for m in sorted(train_df["month_idx"].unique()):
            mdf   = train_df[train_df["month_idx"] == m]
            rate  = float((mdf["ChurnStatus"].str.strip().str.lower() == "yes").mean())
            label = self._idx_to_label.get(m, str(m))
            month_rates[label] = round(rate, 4)

        deviations = {m: round(abs(r - overall), 4) for m, r in month_rates.items()}
        max_dev    = max(deviations.values()) if deviations else 0.0
        flagged    = {m: d for m, d in deviations.items() if d > 0.05}
        return {
            "overall_churn_rate":    overall,
            "month_rates":           month_rates,
            "deviations":            deviations,
            "max_deviation":         round(max_dev, 4),
            "target_drift_detected": max_dev > 0.05,
            "flagged_months":        flagged,
        }

    # ── Section 6: Missing value pattern drift ───────────────────────────────

    def _compute_missing_drift(self, combined, ignore_cols, threshold: float = 0.05):
        """Null-rate changes across months and train vs test."""
        feature_cols = [
            c for c in combined.columns
            if c not in ignore_cols + ["month_idx", "__is_test__", "ChurnStatus"]
            and combined[c].nunique() > 1
        ]

        train_df  = combined[combined["__is_test__"] == 0]
        test_df   = combined[combined["__is_test__"] == 1]
        months    = sorted(train_df["month_idx"].unique())

        test_null = {
            c: round(float(test_df[c].isna().mean()), 4)
            for c in feature_cols if c in test_df.columns
        }

        flagged = {}
        for col in feature_cols:
            rates = [
                round(float(train_df[train_df["month_idx"] == m][col].isna().mean()), 4)
                for m in months
            ]
            max_delta = (
                max(abs(rates[i] - rates[i - 1]) for i in range(1, len(rates)))
                if len(rates) > 1 else 0.0
            )
            train_avg  = float(np.mean(rates))
            test_rate  = test_null.get(col, train_avg)
            test_delta = abs(test_rate - train_avg)

            if max_delta > threshold or test_delta > threshold:
                flagged[col] = {
                    "max_consecutive_delta": round(max_delta, 4),
                    "train_avg_null_rate":   round(train_avg, 4),
                    "test_null_rate":        round(test_rate, 4),
                    "test_delta":            round(test_delta, 4),
                    "temporal_flag":         max_delta > threshold,
                    "test_flag":             test_delta > threshold,
                }

        return {
            "flagged_features": flagged,
            "n_flagged":        len(flagged),
            "threshold":        threshold,
        }


# =============================================================================
# MultivariateMitigator
# =============================================================================

class MultivariateMitigator:
    """
    Enhances ZenMitigator2000 with CBDT density-ratio importance weighting.

    Under the covariate-shift assumption, the optimal importance weight for a
    training row x is:

        w(x) = p_test(x) / p_train(x)

    Using Bayes' theorem with balanced domain-classifier sampling:

        w(x) ∝ P(domain=test | x) / P(domain=train | x)
              = p_hat(x) / (1 - p_hat(x))

    where p_hat(x) is the RF classifier's cross-validated probability that row
    x comes from the test distribution. This captures JOINT distribution shift
    that per-feature proximity reweighting (ZenMitigator) cannot see.

    Additionally, months identified as having concept drift (P(Y|X) instability)
    are heavily downweighted since reweighting alone cannot fix them.
    """

    _SPLIT_COL = "__is_test__"

    def __init__(
        self,
        n_estimators:  int = 150,
        max_depth:     int = 5,
        random_state:  int = 42,
    ):
        self.n_estimators  = n_estimators
        self.max_depth     = max_depth
        self.random_state  = random_state
        self.mitigation_log: dict = {}

    def mitigate(
        self,
        combined: pd.DataFrame,
        drift_report: dict,
        temporal_report: dict,
        train_month_similarity: dict = None,
        mv_report: dict = None,
    ):
        """
        Returns (combined_corrected, sample_weights).
        Delegates to ZenMitigator2000 for base weights, then applies
        concept-drift month downweighting if P(Y|X) instability is detected.
        test rows always get weight 1.0.
        """
        # ── Step 1: ZenMitigator2000 base weights ─────────────────────────────
        zen = ZenMitigator2000()
        combined_out, zen_weights = zen.mitigate(
            combined, drift_report, temporal_report, train_month_similarity
        )
        self.mitigation_log = zen.mitigation_log.copy()

        is_train = (combined_out[self._SPLIT_COL] == 0).values

        # ── Step 2: Add drift-robust features ────────────────────────────────
        # Uses multivariate analysis (CBDT drivers + impact scores) to create
        # within-month z-scores and ratio features that are stable under drift.
        print("  [Multivariate] Creating drift-robust features...")
        combined_out = self._add_drift_robust_features(combined_out, is_train, mv_report)

        # ── Step 3: Continuous concept-drift weighting ────────────────────────
        # Instead of a hard 0.2× penalty for flagged months, use each month's
        # leave-one-month-out AUPRC (relative to the average) as a continuous
        # multiplier. High-AUPRC months contribute more; unstable months less.
        # Months missing from the AUPRC map keep weight = 1.0.
        concept_mult = np.ones(int(is_train.sum()), dtype=float)
        if mv_report:
            concept    = mv_report.get("concept", {})
            month_auprc = concept.get("month_auprc", {})
            avg_auprc   = concept.get("avg_auprc")

            if month_auprc and avg_auprc and avg_auprc > 0 and "Month" in combined_out.columns:
                months_arr = combined_out.loc[is_train, "Month"].values
                for i, m in enumerate(months_arr):
                    score = month_auprc.get(m)
                    if score is not None and not np.isnan(score):
                        concept_mult[i] = float(np.clip(score / avg_auprc, 0.1, 2.0))
                self.mitigation_log["__concept_continuous_weight__"] = (
                    f"Continuous concept weights by AUPRC/avg "
                    f"(avg={avg_auprc:.4f}), "
                    f"range [{concept_mult.min():.3f}, {concept_mult.max():.3f}]"
                )

        # ── Step 4: Apply concept multiplier and normalise ────────────────────
        combined_w  = zen_weights[is_train] * concept_mult
        combined_w  = np.clip(combined_w, 0.05, 20.0)
        combined_w  = np.log1p(combined_w)
        combined_w /= combined_w.mean()

        zen_weights[is_train]  = combined_w
        zen_weights[~is_train] = 1.0

        return combined_out, zen_weights

    # ── Drift-robust feature engineering ──────────────────────────────────────

    def _add_drift_robust_features(
        self, combined: pd.DataFrame, is_train: np.ndarray, mv_report: dict
    ) -> pd.DataFrame:
        """
        Creates new features that are stable under covariate drift, using
        multivariate analysis to identify which columns need treatment.

        Two types of features:

        1. Within-month z-scores for top CBDT drift drivers
           z = (x - month_mean) / month_std
           Removes the between-month temporal trend (the covariate shift) while
           keeping within-month variation (the actual churn signal). All month
           statistics are computed on training data only — no leakage.
           For test rows: falls back to overall training statistics.

        2. Ratio features: high-drift driver / low-drift anchor
           Ratios cancel multiplicative distribution shifts — if charges drift
           upward uniformly, the ratio to a stable feature stays constant.
           Anchors are numeric features with PSI < 0.10 from the impact report.

        PDF reference: "Delta-Based Features" + "Binning / Discretization" (slide 12).
        """
        if not mv_report:
            return combined

        eps = 1e-6

        # ── Identify top CBDT drift drivers ──────────────────────────────────
        top_drivers_raw = (
            mv_report.get("joint", {})
                     .get("cbdt", {})
                     .get("top_drift_drivers", [])
        )
        driver_cols = [
            col for col, _ in top_drivers_raw[:8]
            if col in combined.columns
            and pd.api.types.is_numeric_dtype(combined[col])
        ]

        # ── Identify low-drift anchor columns (PSI < 0.10) ───────────────────
        impact = mv_report.get("impact", {})
        anchor_cols = [
            col for col, v in sorted(impact.items(), key=lambda x: x[1].get("psi", 1.0))
            if v.get("psi", 1.0) < 0.10
            and col in combined.columns
            and pd.api.types.is_numeric_dtype(combined[col])
            and col not in driver_cols
        ][:3]

        if not driver_cols:
            return combined

        train_df = combined[is_train]
        new_feats: dict = {}

        # ── Feature type 1: within-month z-scores ────────────────────────────
        if "month_idx" in combined.columns:
            for col in driver_cols[:5]:
                overall_mean = float(train_df[col].mean())
                overall_std  = max(float(train_df[col].std()), eps)

                month_means = train_df.groupby("month_idx")[col].mean()
                month_stds  = train_df.groupby("month_idx")[col].std().clip(lower=eps)

                row_means = combined["month_idx"].map(month_means).fillna(overall_mean)
                row_stds  = combined["month_idx"].map(month_stds).fillna(overall_std)

                z = ((combined[col] - row_means) / row_stds).fillna(0.0).clip(-5.0, 5.0)
                new_feats[f"fe_mv_z_{col[:25]}"] = z.astype(np.float32)

        # ── Feature type 2: ratio features (driver / anchor) ─────────────────
        for driver in driver_cols[:4]:
            for anchor in anchor_cols[:2]:
                anchor_median = float(train_df[anchor].median())
                denom = combined[anchor].fillna(anchor_median).clip(lower=eps)
                ratio = (combined[driver].fillna(0.0) / denom).clip(-50.0, 50.0)
                key   = f"fe_mv_r_{driver[:18]}_{anchor[:12]}"
                new_feats[key] = ratio.astype(np.float32)

        for name, vals in new_feats.items():
            combined[name] = vals

        if new_feats:
            self.mitigation_log["__mv_drift_robust_features__"] = (
                f"Added {len(new_feats)} drift-robust features "
                f"({min(len(driver_cols), 5)} z-scores, "
                f"{min(len(driver_cols), 4) * min(len(anchor_cols), 2)} ratios) "
                f"for CBDT drivers: {driver_cols[:5]}"
            )

        return combined

    # ── CBDT density-ratio estimation ─────────────────────────────────────────

    def _cbdt_density_weights(
        self, combined: pd.DataFrame, is_train: np.ndarray
    ) -> np.ndarray:
        """
        Train RF domain classifier with 3-fold CV to get unbiased P(test|x)
        for every training row, then return density-ratio weights.
        """
        num_cols = [
            c for c in combined.columns
            if pd.api.types.is_numeric_dtype(combined[c])
            and c not in [self._SPLIT_COL, "month_idx"]
            and combined[c].nunique() > 1
        ]

        if not num_cols:
            return np.ones(int(is_train.sum()))

        # Impute with train medians only (no leakage)
        train_medians = combined.loc[is_train, num_cols].median()
        X_raw = combined[num_cols].fillna(train_medians).values.astype(float)

        # Scale: fit on train, apply to all
        scaler   = StandardScaler()
        X_scaled = np.empty_like(X_raw)
        X_scaled[is_train]  = scaler.fit_transform(X_raw[is_train])
        X_scaled[~is_train] = scaler.transform(X_raw[~is_train])

        y = combined[self._SPLIT_COL].values.astype(int)  # 0=train, 1=test

        clf = RandomForestClassifier(
            n_estimators  = self.n_estimators,
            max_depth     = self.max_depth,
            max_features  = "sqrt",
            min_samples_leaf = 10,
            n_jobs        = -1,
            random_state  = self.random_state,
        )
        cv        = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.random_state)
        probs_all = cross_val_predict(clf, X_scaled, y, cv=cv, method="predict_proba")[:, 1]

        # Density ratio for train rows
        p_hat  = np.clip(probs_all[is_train], 0.02, 0.98)
        dr     = p_hat / (1.0 - p_hat)
        dr     = np.clip(dr, 0.1, 10.0)
        dr    /= dr.mean()
        return dr
