"""
MultivariateMitigator.py — CBDT density-ratio + concept-drift mitigation.

Enhances ZenMitigator2000 with:
  1. Within-month z-score and ratio drift-robust features (from CBDT drivers)
  2. Continuous concept-drift month weighting (LOO AUPRC per month)

Usage:
    from mitigation.MultivariateMitigator import MultivariateMitigator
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from mitigation.ZenMitigator2000 import ZenMitigator2000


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
        print("  [Multivariate] Creating drift-robust features...")
        combined_out = self._add_drift_robust_features(combined_out, is_train, mv_report)

        # ── Step 3: Continuous concept-drift weighting ────────────────────────
        concept_mult = np.ones(int(is_train.sum()), dtype=float)
        if mv_report:
            concept     = mv_report.get("concept", {})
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
        if not mv_report:
            return combined

        eps = 1e-6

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
        num_cols = [
            c for c in combined.columns
            if pd.api.types.is_numeric_dtype(combined[c])
            and c not in [self._SPLIT_COL, "month_idx"]
            and combined[c].nunique() > 1
        ]

        if not num_cols:
            return np.ones(int(is_train.sum()))

        train_medians = combined.loc[is_train, num_cols].median()
        X_raw = combined[num_cols].fillna(train_medians).values.astype(float)

        scaler   = StandardScaler()
        X_scaled = np.empty_like(X_raw)
        X_scaled[is_train]  = scaler.fit_transform(X_raw[is_train])
        X_scaled[~is_train] = scaler.transform(X_raw[~is_train])

        y = combined[self._SPLIT_COL].values.astype(int)

        clf = RandomForestClassifier(
            n_estimators     = self.n_estimators,
            max_depth        = self.max_depth,
            max_features     = "sqrt",
            min_samples_leaf = 10,
            n_jobs           = -1,
            random_state     = self.random_state,
        )
        cv        = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.random_state)
        probs_all = cross_val_predict(clf, X_scaled, y, cv=cv, method="predict_proba")[:, 1]

        p_hat  = np.clip(probs_all[is_train], 0.02, 0.98)
        dr     = p_hat / (1.0 - p_hat)
        dr     = np.clip(dr, 0.1, 10.0)
        dr    /= dr.mean()
        return dr
