"""
MultivariateMitigator.py — Concept-drift mitigation on top of ZenMitigator2000.

Enhances ZenMitigator2000 with:
  1. Within-month z-score and ratio drift-robust features (from CBDT drivers)
  2. Continuous concept-drift month weighting (LOO AUPRC per month)

Accepts train_df and test_df directly — no combined DataFrame needed.
Returns (train_df, test_df, sample_weights) where sample_weights has len(train_df).
"""

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from mitigation.ZenMitigator2000 import ZenMitigator2000


class MultivariateMitigator:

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
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        drift_report: dict,
        temporal_report: dict,
        train_month_similarity: dict = None,
        mv_report: dict = None,
    ):
        """
        Returns (train_df, test_df, sample_weights).
        train_df and test_df may have new drift-robust feature columns added.
        sample_weights has length len(train_df).
        """
        # ── Step 1: ZenMitigator2000 base weights ─────────────────────────────
        zen = ZenMitigator2000()
        zen_weights = zen.mitigate(
            train_df, test_df, drift_report, temporal_report, train_month_similarity
        )
        self.mitigation_log = zen.mitigation_log.copy()

        # ── Step 2: CBDT density-ratio weights ───────────────────────────────
        # w(x) = p(test|x) / p(train|x) — optimal covariate-shift correction
        print("  [Multivariate] Computing CBDT density-ratio weights...")
        cbdt_dr = self._cbdt_density_weights(train_df, test_df)
        self.mitigation_log["__cbdt_density_ratio__"] = (
            f"CBDT density-ratio weights: range [{cbdt_dr.min():.3f}, {cbdt_dr.max():.3f}]"
        )

        # ── Step 3: Add drift-robust features to train and test separately ────
        print("  [Multivariate] Creating drift-robust features...")
        train_df, test_df = self._add_drift_robust_features(train_df, test_df, mv_report)

        # ── Step 4: Continuous concept-drift weighting ────────────────────────
        concept_mult = np.ones(len(train_df), dtype=float)
        if mv_report:
            concept     = mv_report.get("concept", {})
            month_auprc = concept.get("month_auprc", {})
            avg_auprc   = concept.get("avg_auprc")

            if month_auprc and avg_auprc and avg_auprc > 0 and "Month" in train_df.columns:
                concept_mult = (
                    train_df["Month"]
                    .map(month_auprc)
                    .div(avg_auprc)
                    .clip(0.1, 2.0)
                    .fillna(1.0)
                    .values
                )
                self.mitigation_log["__concept_continuous_weight__"] = (
                    f"Continuous concept weights by AUPRC/avg "
                    f"(avg={avg_auprc:.4f}), "
                    f"range [{concept_mult.min():.3f}, {concept_mult.max():.3f}]"
                )

        # ── Step 5: Combine all weights and normalise ─────────────────────────
        combined_w  = zen_weights * cbdt_dr * concept_mult
        combined_w  = np.clip(combined_w, 0.05, 20.0)
        combined_w  = np.log1p(combined_w)
        combined_w /= combined_w.mean()

        return train_df, test_df, combined_w

    # ── CBDT density-ratio estimation ─────────────────────────────────────────

    def _cbdt_density_weights(
        self, train_df: pd.DataFrame, test_df: pd.DataFrame
    ) -> np.ndarray:
        """
        Train a domain classifier to distinguish train vs test rows.
        Returns importance weights w(x) = p(test|x) / p(train|x) for every
        train row — the theoretically optimal covariate-shift correction.

        Trains on a 50k subsample for speed, predicts on all train rows.
        """
        num_cols = [
            c for c in train_df.columns
            if pd.api.types.is_numeric_dtype(train_df[c])
            and train_df[c].nunique() > 1
        ]

        if not num_cols:
            return np.ones(len(train_df))

        # Subsample for classifier training
        MAX_CBDT  = 50_000
        n_tr_sub  = min(MAX_CBDT // 2, len(train_df))
        n_te_sub  = min(MAX_CBDT // 2, len(test_df))
        rng       = np.random.default_rng(self.random_state)
        tr_idx    = rng.choice(len(train_df), n_tr_sub, replace=False)
        te_idx    = rng.choice(len(test_df),  n_te_sub,  replace=False)

        train_medians = train_df[num_cols].median()
        tr_sub = train_df.iloc[tr_idx][num_cols].fillna(train_medians).values.astype(np.float32)
        te_sub = test_df.iloc[te_idx][num_cols].fillna(train_medians).values.astype(np.float32)

        X_sub = np.vstack([tr_sub, te_sub])
        y_sub = np.array([0] * n_tr_sub + [1] * n_te_sub)

        scaler    = StandardScaler()
        X_sub_sc  = scaler.fit_transform(X_sub)

        clf = RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            max_features="sqrt",
            min_samples_leaf=10,
            n_jobs=-1,
            random_state=self.random_state,
        )
        clf.fit(X_sub_sc, y_sub)

        # Predict on all train rows
        X_train_all = train_df[num_cols].fillna(train_medians).values.astype(np.float32)
        X_train_sc  = scaler.transform(X_train_all)
        p_hat       = clf.predict_proba(X_train_sc)[:, 1]

        # Density ratio: p(test|x) / p(train|x)
        p_hat = np.clip(p_hat, 0.02, 0.98)
        dr    = p_hat / (1.0 - p_hat)
        dr    = np.clip(dr, 0.1, 10.0)
        dr   /= dr.mean()
        return dr

    # ── Drift-robust feature engineering ──────────────────────────────────────

    def _add_drift_robust_features(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        mv_report: dict,
    ):
        if not mv_report:
            return train_df, test_df

        eps = 1e-6

        top_drivers_raw = (
            mv_report.get("joint", {})
                     .get("cbdt", {})
                     .get("top_drift_drivers", [])
        )
        driver_cols = [
            col for col, _ in top_drivers_raw[:8]
            if col in train_df.columns
            and pd.api.types.is_numeric_dtype(train_df[col])
        ]

        impact = mv_report.get("impact", {})
        anchor_cols = [
            col for col, v in sorted(impact.items(), key=lambda x: x[1].get("psi", 1.0))
            if v.get("psi", 1.0) < 0.10
            and col in train_df.columns
            and pd.api.types.is_numeric_dtype(train_df[col])
            and col not in driver_cols
        ][:3]

        if not driver_cols:
            return train_df, test_df

        # ── Z-score features: stats from train, applied to both ───────────────
        if "month_idx" in train_df.columns:
            z_cols        = driver_cols[:5]
            grouped       = train_df.groupby("month_idx")[z_cols]
            all_means     = grouped.mean()
            all_stds      = grouped.std().clip(lower=eps)
            overall_means = train_df[z_cols].mean()
            overall_stds  = train_df[z_cols].std().clip(lower=eps)

            for df in [train_df, test_df]:
                for col in z_cols:
                    row_means = df["month_idx"].map(all_means[col]).fillna(overall_means[col])
                    row_stds  = df["month_idx"].map(all_stds[col]).fillna(overall_stds[col])
                    z = ((df[col] - row_means) / row_stds).fillna(0.0).clip(-5.0, 5.0)
                    df[f"fe_mv_z_{col[:25]}"] = z.astype(np.float32)

        # ── Ratio features: anchor median from train, applied to both ─────────
        n_feats = 0
        for driver in driver_cols[:4]:
            for anchor in anchor_cols[:2]:
                anchor_median = float(train_df[anchor].median())
                key = f"fe_mv_r_{driver[:18]}_{anchor[:12]}"
                for df in [train_df, test_df]:
                    denom = df[anchor].fillna(anchor_median).clip(lower=eps)
                    df[key] = (df[driver].fillna(0.0) / denom).clip(-50.0, 50.0).astype(np.float32)
                n_feats += 1

        z_count = min(len(driver_cols), 5)
        if z_count or n_feats:
            self.mitigation_log["__mv_drift_robust_features__"] = (
                f"Added {z_count + n_feats} drift-robust features "
                f"({z_count} z-scores, {n_feats} ratios) "
                f"for CBDT drivers: {driver_cols[:5]}"
            )

        return train_df, test_df
