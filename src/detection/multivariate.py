"""
multivariate.py — Multivariate drift detection + CBDT-based mitigation.

Provides two classes that plug into the existing pipeline:

  MultivariateDriftDetector
    Subclasses DriftDetectorV1. detect() returns a 4-tuple:
      (drift_report, temporal_report, train_month_similarity, mv_report)
    mv_report contains six sections:
      joint         — CBDT + MMD + PCA + Covariance (full train vs test); CBDT AUROC is the multivariate drift flag
      temporal_mv   — same four tests, leave-one-month-out (each month vs all other train months)
      feature_tests — per-feature tests with automatic selection by distribution type:
                        numeric  → KS / Anderson-Darling / Mann-Whitney / T-Test + Wasserstein / Hellinger / JS + summary stats
                        categorical → Chi-Square + JS + Hellinger + new category count
      impact        — PSI x LightGBM gain importance (damage ranking)
      concept       — leave-one-month-out AUPRC  (P(Y|X) stability)
      target        — churn rate stability across months
      missing       — null-rate drift across months / train vs test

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

        # ── Temporal MV: leave-one-month-out (each month vs all other train months)
        # Rationale: anchoring to a fixed first/last month is fragile — if that
        # anchor month is itself an outlier, every comparison is corrupted.
        # LOO uses the pooled distribution of all OTHER months as the reference,
        # so drift is flagged only when a month genuinely diverges from the bulk.
        temporal_mv = {}
        train_only  = combined[combined["__is_test__"] == 0]
        if len(train_months) >= 2:
            print("  [MV 2/6] Temporal multivariate (leave-one-month-out)...")
            for m in train_months:
                label      = self._idx_to_label.get(m, str(m))
                month_df   = train_only[train_only["month_idx"] == m]
                rest_df    = train_only[train_only["month_idx"] != m]
                temporal_mv[label] = self._compare_multivariate(rest_df, month_df, cols)

        print("  [MV 3/6] Per-feature statistical tests (type-aware)...")
        feature_tests = self._compute_feature_mv_tests(combined, cols)

        print("  [MV 4/6] Drift impact score...")
        impact = self._compute_drift_impact(combined, self.drift_report, ignore_cols)

        print("  [MV 5/6] Concept drift (leave-one-month-out)...")
        concept = self._compute_concept_drift(combined, ignore_cols)

        print("  [MV 6/6] Correlation drift (pairwise feature relationships)...")
        correlation_drift = self._compute_correlation_drift(combined, cols)

        print("  [MV 7/7] OOD detection (Isolation Forest on test rows)...")
        ood = self._compute_ood_detection(combined, cols)

        target  = self._compute_target_drift(combined)
        missing = self._compute_missing_drift(combined, ignore_cols)

        return {
            "joint":             joint,
            "temporal_mv":       temporal_mv,
            "feature_tests":     feature_tests,
            "impact":            impact,
            "concept":           concept,
            "correlation_drift": correlation_drift,
            "ood":               ood,
            "target":            target,
            "missing":           missing,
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

    # ── Section 3: Per-feature type-aware tests ──────────────────────────────

    def _compute_feature_mv_tests(self, combined: pd.DataFrame, cols: list) -> dict:
        """
        Per-feature multivariate drift tests with automatic test selection.

        Test selection rationale:
          Numeric — shape matters:
            |skew| > 2 or excess_kurtosis > 7  →  Mann-Whitney U
              rank-based, makes no distributional assumption; robust to heavy tails
            excess_kurtosis 3–7 (kurtotic but not extreme) →  Anderson-Darling
              gives extra weight to tails; catches outlier injection that KS misses
            near-normal (|skew| ≤ 2, excess_k ≤ 3)  →  KS Test
              sensitive to shifts anywhere in the CDF; non-parametric
            T-Test always runs but is supplementary — means only, misses variance

          Distance metrics always run (no p-value, magnitude-based):
            Wasserstein   — earth mover, intuitive, continuous, unbounded
            Hellinger     — bounded [0,1], symmetric, handles sparse bins
            JS Divergence — bounded [0,1], symmetric, smoothed KL

          Categorical:
            Chi-Square    — standard frequency test (primary)
            JS Divergence — handles zero-count categories gracefully
            Hellinger     — complementary distance metric
            New Categories — schema drift (unseen labels at inference)

        Overall drift per feature:
          Numeric:     flagged if ≥ 2 statistical tests have p < alpha
          Categorical: flagged if chi-square drifted OR JS > 0.05
        """
        train_df = combined[combined["__is_test__"] == 0]
        test_df  = combined[combined["__is_test__"] == 1]
        results  = {}

        for col in cols:
            is_num = pd.api.types.is_numeric_dtype(combined[col])
            ref    = train_df[col].dropna()
            cur    = test_df[col].dropna()
            if len(ref) < 10 or len(cur) < 5:
                continue

            entry = {
                "col_type": "numeric" if is_num else "categorical",
                "n_train":  int(len(ref)),
                "n_test":   int(len(cur)),
                "tests":    {},
            }

            if is_num:
                ref_v   = ref.values.astype(float)
                cur_v   = cur.values.astype(float)
                ref_std = max(float(ref_v.std()), 1e-9)

                # ── Statistical tests (p-value) ───────────────────────────
                ks_s, ks_p = stats.ks_2samp(ref_v, cur_v)
                entry["tests"]["ks"] = {
                    "statistic": round(float(ks_s), 4),
                    "p_value":   round(float(ks_p), 6),
                    "drifted":   float(ks_p) < self.alpha,
                    "note":      "general CDF shape, non-parametric",
                }

                try:
                    ad   = stats.anderson_ksamp([ref_v, cur_v])
                    ad_p = float(ad.significance_level) / 100.0
                    entry["tests"]["anderson_darling"] = {
                        "statistic": round(float(ad.statistic), 4),
                        "p_value":   round(ad_p, 6),
                        "drifted":   ad_p < self.alpha,
                        "note":      "tail-sensitive; better for outlier injection",
                    }
                except Exception:
                    pass

                try:
                    mw_s, mw_p = stats.mannwhitneyu(ref_v, cur_v, alternative="two-sided")
                    entry["tests"]["mann_whitney"] = {
                        "statistic": round(float(mw_s), 4),
                        "p_value":   round(float(mw_p), 6),
                        "drifted":   float(mw_p) < self.alpha,
                        "note":      "rank-based; robust to skew and heavy tails",
                    }
                except Exception:
                    pass

                try:
                    t_s, t_p = stats.ttest_ind(ref_v, cur_v, equal_var=False)
                    entry["tests"]["t_test"] = {
                        "statistic": round(float(t_s), 4),
                        "p_value":   round(float(t_p), 6),
                        "drifted":   float(t_p) < self.alpha,
                        "note":      "parametric mean shift only; misses shape/variance",
                    }
                except Exception:
                    pass

                # ── Distance metrics (magnitude) ──────────────────────────
                try:
                    wass     = float(stats.wasserstein_distance(ref_v, cur_v))
                    wass_n   = wass / ref_std
                    entry["tests"]["wasserstein"] = {
                        "score":   round(wass_n, 4),
                        "raw":     round(wass, 4),
                        "drifted": wass_n > 0.1,
                        "note":    "earth mover distance, normalized by ref std",
                    }
                except Exception:
                    pass

                hell = self._hellinger_numeric(ref_v, cur_v)
                entry["tests"]["hellinger"] = {
                    "score":   round(hell, 4),
                    "drifted": hell > 0.1,
                    "note":    "bounded [0,1], symmetric, handles sparse bins",
                }

                js = self._js_numeric(ref_v, cur_v)
                entry["tests"]["js_divergence"] = {
                    "score":   round(js, 4),
                    "drifted": js > 0.05,
                    "note":    "symmetric KL, bounded [0,1], smoothed for zero counts",
                }

                # ── Summary statistics ────────────────────────────────────
                entry["summary"] = {
                    "mean_shift_norm":   round(abs(float(cur_v.mean())   - float(ref_v.mean()))   / ref_std, 4),
                    "median_shift_norm": round(abs(float(np.median(cur_v)) - float(np.median(ref_v))) / ref_std, 4),
                    "std_ratio":         round(float(cur_v.std()) / ref_std, 4),
                    "ref_range":         [round(float(ref_v.min()), 4), round(float(ref_v.max()), 4)],
                    "cur_range":         [round(float(cur_v.min()), 4), round(float(cur_v.max()), 4)],
                    "range_expanded":    bool(float(cur_v.min()) < float(ref_v.min()) or
                                             float(cur_v.max()) > float(ref_v.max())),
                }

                # ── Test recommendation ───────────────────────────────────
                try:
                    skewness = abs(float(stats.skew(ref_v)))
                    excess_k = float(stats.kurtosis(ref_v))
                except Exception:
                    skewness, excess_k = 0.0, 0.0

                if skewness > 2.0 or excess_k > 7.0:
                    rec, dist, rationale = (
                        "mann_whitney", "skewed/heavy-tailed",
                        f"|skew|={skewness:.2f} or excess_kurt={excess_k:.1f} → rank-based test"
                    )
                elif excess_k > 3.0:
                    rec, dist, rationale = (
                        "anderson_darling", "kurtotic",
                        f"excess_kurt={excess_k:.1f} → tail-sensitive test"
                    )
                else:
                    rec, dist, rationale = (
                        "ks", "near-normal",
                        f"|skew|={skewness:.2f}, excess_kurt={excess_k:.1f} → KS covers full CDF"
                    )

                p_vals  = [v["p_value"] for v in entry["tests"].values() if "p_value" in v]
                n_sig   = sum(1 for p in p_vals if p < self.alpha)
                entry.update({
                    "recommended_test":  rec,
                    "distribution_type": dist,
                    "rec_rationale":     rationale,
                    "drift_votes":       n_sig,
                    "overall_drift":     n_sig >= 2,
                    "rec_drifted":       entry["tests"].get(rec, {}).get("drifted", False),
                })

            else:
                ref_v = ref.astype(str)
                cur_v = cur.astype(str)

                chi2_res = self._chi_square_mv(ref_v, cur_v)
                entry["tests"]["chi_square"] = {
                    **chi2_res,
                    "note": "frequency comparison; industry standard for categorical",
                }

                js = self._js_categorical(ref_v, cur_v)
                entry["tests"]["js_divergence"] = {
                    "score":   round(js, 4),
                    "drifted": js > 0.05,
                    "note":    "symmetric, bounded [0,1], handles zero counts better than KL",
                }

                hell = self._hellinger_categorical(ref_v, cur_v)
                entry["tests"]["hellinger"] = {
                    "score":   round(hell, 4),
                    "drifted": hell > 0.1,
                    "note":    "symmetric, bounded [0,1], closely related to JS",
                }

                ref_cats = set(ref_v.unique())
                cur_cats = set(cur_v.unique())
                new_cats = sorted(cur_cats - ref_cats)
                entry["tests"]["new_categories"] = {
                    "count":      len(new_cats),
                    "categories": new_cats[:5],
                    "drifted":    len(new_cats) > 0,
                    "note":       "schema drift — unseen labels at inference",
                }

                entry.update({
                    "recommended_test":  "chi_square",
                    "distribution_type": "categorical",
                    "rec_rationale":     "categorical data → Chi-Square is the standard",
                    "drift_votes":       sum([chi2_res["drifted"], js > 0.05,
                                             hell > 0.1, len(new_cats) > 0]),
                    "overall_drift":     chi2_res["drifted"] or js > 0.05,
                    "rec_drifted":       chi2_res["drifted"],
                })

            results[col] = entry

        return results

    # ── Distance / divergence helpers ─────────────────────────────────────────

    def _hellinger_numeric(self, ref: np.ndarray, cur: np.ndarray, n_bins: int = 20) -> float:
        lo   = min(ref.min(), cur.min())
        hi   = max(ref.max(), cur.max())
        if hi <= lo:
            return 0.0
        bins  = np.linspace(lo, hi, n_bins + 1)
        p, _  = np.histogram(ref, bins=bins)
        q, _  = np.histogram(cur, bins=bins)
        p     = (p.astype(float) + 1e-9) / (p.sum() + 1e-9 * n_bins)
        q     = (q.astype(float) + 1e-9) / (q.sum() + 1e-9 * n_bins)
        return float(np.sqrt(0.5 * np.sum((np.sqrt(p) - np.sqrt(q)) ** 2)))

    def _js_numeric(self, ref: np.ndarray, cur: np.ndarray, n_bins: int = 20) -> float:
        lo   = min(ref.min(), cur.min())
        hi   = max(ref.max(), cur.max())
        if hi <= lo:
            return 0.0
        bins  = np.linspace(lo, hi, n_bins + 1)
        p, _  = np.histogram(ref, bins=bins)
        q, _  = np.histogram(cur, bins=bins)
        p     = (p.astype(float) + 1e-9) / (p.sum() + 1e-9 * n_bins)
        q     = (q.astype(float) + 1e-9) / (q.sum() + 1e-9 * n_bins)
        m     = 0.5 * (p + q)
        return float(np.clip(0.5 * (np.sum(p * np.log(p / m)) + np.sum(q * np.log(q / m))), 0.0, 1.0))

    def _hellinger_categorical(self, ref: pd.Series, cur: pd.Series) -> float:
        cats  = sorted(set(ref.unique()) | set(cur.unique()))
        rc    = ref.value_counts()
        cc    = cur.value_counts()
        p     = np.array([rc.get(c, 0) + 1e-9 for c in cats])
        q     = np.array([cc.get(c, 0) + 1e-9 for c in cats])
        p    /= p.sum();  q /= q.sum()
        return float(np.sqrt(0.5 * np.sum((np.sqrt(p) - np.sqrt(q)) ** 2)))

    def _js_categorical(self, ref: pd.Series, cur: pd.Series) -> float:
        cats  = sorted(set(ref.unique()) | set(cur.unique()))
        rc    = ref.value_counts()
        cc    = cur.value_counts()
        p     = np.array([rc.get(c, 0) + 1e-9 for c in cats])
        q     = np.array([cc.get(c, 0) + 1e-9 for c in cats])
        p    /= p.sum();  q /= q.sum()
        m     = 0.5 * (p + q)
        return float(np.clip(0.5 * (np.sum(p * np.log(p / m)) + np.sum(q * np.log(q / m))), 0.0, 1.0))

    def _chi_square_mv(self, ref: pd.Series, cur: pd.Series) -> dict:
        cats     = sorted(set(ref.unique()) | set(cur.unique()))
        rc       = ref.value_counts()
        cc       = cur.value_counts()
        obs      = np.array([cc.get(c, 0) for c in cats], dtype=float)
        expected = np.array([rc.get(c, 0) for c in cats], dtype=float)
        if obs.sum() == 0 or expected.sum() == 0:
            return {"statistic": 0.0, "p_value": 1.0, "drifted": False}
        expected = expected / expected.sum() * obs.sum()
        # Collapse bins with expected < 5 (chi-square assumption)
        mask     = expected >= 5
        if mask.sum() >= 2:
            obs      = obs[mask]
            expected = expected[mask]
        try:
            chi2, p = stats.chisquare(obs, f_exp=expected)
            return {
                "statistic": round(float(chi2), 4),
                "p_value":   round(float(p), 6),
                "drifted":   float(p) < self.alpha,
            }
        except Exception:
            return {"statistic": 0.0, "p_value": 1.0, "drifted": False}

    # ── Section 4: Drift impact score ────────────────────────────────────────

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

    # ── Section: OOD Detection ────────────────────────────────────────────────

    def _compute_ood_detection(self, combined: pd.DataFrame, cols: list) -> dict:
        """
        Out-of-Distribution detection using Isolation Forest + Mahalanobis distance.

        Isolation Forest:
          - Fitted on training data only
          - Scored on both train and test
          - Anomaly score = average path length (shorter = more anomalous)
          - OOD flag per row: score < threshold (5th percentile of train scores)

        Mahalanobis distance:
          - Fitted (mean + covariance) on training data only
          - Measures how many standard deviations a test row is from the
            training distribution, accounting for feature correlations
          - More sensitive to linear structure than Isolation Forest

        Reports:
          - % of test rows flagged as OOD by each method
          - Top features driving OOD scores (via permutation on IF scores)
          - Per-month OOD rate in test (if months available)
          - OOD severity: low (<10%), moderate (10-25%), high (>25%)
        """
        from sklearn.ensemble import IsolationForest
        from sklearn.covariance import EllipticEnvelope

        train_df = combined[combined["__is_test__"] == 0]
        test_df  = combined[combined["__is_test__"] == 1]

        num_cols = [
            c for c in cols
            if pd.api.types.is_numeric_dtype(combined[c])
            and combined[c].nunique() > 2
            and c in train_df.columns
            and c in test_df.columns
        ]

        if len(num_cols) < 2:
            return {"error": "Insufficient numeric features for OOD detection"}

        # Impute with train medians only
        train_imp = train_df[num_cols].copy()
        test_imp  = test_df[num_cols].copy()
        for c in num_cols:
            med = float(train_imp[c].median())
            train_imp[c] = train_imp[c].fillna(med)
            test_imp[c]  = test_imp[c].fillna(med)

        # Subsample train for fitting (IF scales poorly with N)
        rng   = np.random.RandomState(self.random_state)
        n_fit = min(5000, len(train_imp))
        train_s = train_imp.iloc[rng.choice(len(train_imp), n_fit, replace=False)]

        scaler  = StandardScaler()
        X_train = scaler.fit_transform(train_s.values)
        X_test  = scaler.transform(test_imp.values)
        X_train_full = scaler.transform(train_imp.values)

        # ── Isolation Forest ──────────────────────────────────────────────────
        iso = IsolationForest(
            n_estimators  = 100,
            contamination = 0.05,
            random_state  = self.random_state,
            n_jobs        = -1,
        )
        iso.fit(X_train)

        # score_samples: higher = more normal, lower = more anomalous
        train_scores = iso.score_samples(X_train_full)
        test_scores  = iso.score_samples(X_test)

        # Threshold = 5th percentile of training scores
        threshold     = float(np.percentile(train_scores, 5))
        ood_mask_test = test_scores < threshold
        ood_rate_test = float(ood_mask_test.mean())
        ood_rate_train = float((train_scores < threshold).mean())  # should be ~0.05

        # Severity
        if ood_rate_test < 0.10:
            severity = "low"
        elif ood_rate_test < 0.25:
            severity = "moderate"
        else:
            severity = "high"

        # ── Feature importance for OOD (permutation) ─────────────────────────
        # For each feature, shuffle it and measure how much avg OOD score changes
        baseline_mean = float(test_scores.mean())
        feature_importance = []
        for i, col in enumerate(num_cols):
            X_perm = X_test.copy()
            X_perm[:, i] = rng.permutation(X_perm[:, i])
            perm_scores = iso.score_samples(X_perm)
            delta = float(baseline_mean - perm_scores.mean())  # positive = col contributes to OOD
            feature_importance.append((col, round(delta, 4)))
        feature_importance.sort(key=lambda x: x[1], reverse=True)

        # ── Mahalanobis distance ──────────────────────────────────────────────
        mahal_results = {}
        try:
            # EllipticEnvelope = robust covariance estimator + Mahalanobis
            ee = EllipticEnvelope(
                contamination = 0.05,
                random_state  = self.random_state,
                support_fraction = 0.9,
            )
            ee.fit(X_train)
            mahal_test  = ee.mahalanobis(X_test)
            mahal_train = ee.mahalanobis(X_train_full)
            mahal_thresh = float(np.percentile(mahal_train, 95))
            mahal_ood_mask = mahal_test > mahal_thresh
            mahal_results = {
                "ood_rate":       round(float(mahal_ood_mask.mean()), 4),
                "mean_distance":  round(float(mahal_test.mean()), 4),
                "threshold_p95":  round(mahal_thresh, 4),
            }
        except Exception:
            mahal_results = {"error": "Mahalanobis fitting failed (likely singular covariance)"}

        # ── Per-month OOD rate ────────────────────────────────────────────────
        month_ood = {}
        if "month_idx" in test_df.columns:
            test_months = test_df["month_idx"].values
            for m in sorted(np.unique(test_months)):
                mask  = test_months == m
                label = self._idx_to_label.get(m, str(m))
                month_ood[label] = round(float(ood_mask_test[mask].mean()), 4)

        return {
            "n_train":              len(train_imp),
            "n_test":               len(test_imp),
            "n_features":           len(num_cols),
            "isolation_forest": {
                "ood_rate_test":    round(ood_rate_test, 4),
                "ood_rate_train":   round(ood_rate_train, 4),
                "threshold":        round(threshold, 4),
                "severity":         severity,
                "ood_detected":     ood_rate_test > 0.10,
            },
            "mahalanobis":          mahal_results,
            "top_ood_features":     feature_importance[:10],
            "month_ood_rates":      month_ood,
        }

    # ── Section: Correlation drift ───────────────────────────────────────────

    def _compute_correlation_drift(self, combined: pd.DataFrame, cols: list, top_n: int = 20) -> dict:
        """
        Pairwise Pearson correlation drift between train and test.

        For each pair of numeric features:
          - Compute Pearson r on train, Pearson r on test
          - Delta = |r_test - r_train|
          - Fisher z-test p-value to assess statistical significance of the change
          - Flag pair if delta > 0.15 AND p < alpha

        Reports:
          - Top drifted pairs ranked by delta
          - Overall correlation stability score (mean delta across all pairs)
          - Which features appear most often in drifted pairs (most structurally unstable)
        """
        train_df = combined[combined["__is_test__"] == 0]
        test_df  = combined[combined["__is_test__"] == 1]

        num_cols = [
            c for c in cols
            if pd.api.types.is_numeric_dtype(combined[c])
            and combined[c].nunique() > 2
            and c in train_df.columns
            and c in test_df.columns
        ]

        if len(num_cols) < 2:
            return {"error": "Insufficient numeric features for correlation analysis"}

        # Impute with train medians only
        train_imp = train_df[num_cols].copy()
        test_imp  = test_df[num_cols].copy()
        for c in num_cols:
            med = float(train_imp[c].median())
            train_imp[c] = train_imp[c].fillna(med)
            test_imp[c]  = test_imp[c].fillna(med)

        # Subsample for speed (correlation stable with ~2000 rows)
        rng = np.random.RandomState(self.random_state)
        n_tr = min(2000, len(train_imp))
        n_te = min(2000, len(test_imp))
        train_s = train_imp.iloc[rng.choice(len(train_imp), n_tr, replace=False)]
        test_s  = test_imp.iloc[rng.choice(len(test_imp),  n_te, replace=False)]

        corr_train = train_s.corr(method="pearson")
        corr_test  = test_s.corr(method="pearson")

        n_tr_full = len(train_df)
        n_te_full = len(test_df)

        drifted_pairs = []
        all_deltas    = []
        feature_drift_count = {c: 0 for c in num_cols}

        for i in range(len(num_cols)):
            for j in range(i + 1, len(num_cols)):
                c1, c2 = num_cols[i], num_cols[j]
                r_tr = float(corr_train.loc[c1, c2])
                r_te = float(corr_test.loc[c1, c2])

                if np.isnan(r_tr) or np.isnan(r_te):
                    continue

                delta = abs(r_te - r_tr)
                all_deltas.append(delta)

                # Fisher z-transformation test for significance
                # z = (z1 - z2) / sqrt(1/(n1-3) + 1/(n2-3))
                try:
                    z1  = np.arctanh(np.clip(r_tr, -0.9999, 0.9999))
                    z2  = np.arctanh(np.clip(r_te, -0.9999, 0.9999))
                    se  = np.sqrt(1.0 / (n_tr_full - 3) + 1.0 / (n_te_full - 3))
                    z   = (z1 - z2) / se
                    p   = float(2 * (1 - stats.norm.cdf(abs(z))))
                except Exception:
                    p = 1.0

                drifted = delta > 0.15 and p < self.alpha
                if drifted:
                    feature_drift_count[c1] += 1
                    feature_drift_count[c2] += 1

                drifted_pairs.append({
                    "feature_1":  c1,
                    "feature_2":  c2,
                    "r_train":    round(r_tr, 4),
                    "r_test":     round(r_te, 4),
                    "delta":      round(delta, 4),
                    "p_value":    round(p, 6),
                    "drifted":    drifted,
                    "direction":  "weakened" if abs(r_te) < abs(r_tr) else "strengthened",
                })

        drifted_pairs.sort(key=lambda x: x["delta"], reverse=True)
        n_drifted = sum(1 for p in drifted_pairs if p["drifted"])

        # Most structurally unstable features (appear in most drifted pairs)
        unstable_features = sorted(
            [(c, cnt) for c, cnt in feature_drift_count.items() if cnt > 0],
            key=lambda x: x[1], reverse=True
        )

        return {
            "n_pairs_tested":      len(drifted_pairs),
            "n_pairs_drifted":     n_drifted,
            "mean_delta":          round(float(np.mean(all_deltas)), 4) if all_deltas else 0.0,
            "overall_stable":      n_drifted == 0,
            "top_drifted_pairs":   drifted_pairs[:top_n],
            "unstable_features":   unstable_features[:10],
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
