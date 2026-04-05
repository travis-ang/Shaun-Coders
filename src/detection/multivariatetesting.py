"""
multivariatetesting.py — Experimental multivariate mitigator extensions.

Adds three new improvements on top of MultivariateMitigator (from multivariate.py):

  1. Temporal trend residuals
     For each top CBDT drift driver, fit a linear trend over month_idx on
     training data, then use residual (actual − trend) as a feature.
     Complements the existing z-scores: z-scores normalise within each month,
     trend residuals remove the overall temporal drift direction across months.

  2. Stable PCA component features
     Fit PCA on training numeric features. Use the PCA drift results from
     mv_report to identify which principal components did NOT drift between
     train and test. Project both train and test onto those stable PCs and
     add as features — they capture covariance structure that's invariant
     to the distribution shift.

  3. Domain-adversarial feature removal
     Cross CBDT importance (how discriminative a feature is between train/test)
     with LightGBM gain importance (how useful it is for churn prediction).
     Features with HIGH CBDT importance but LOW gain are pure drift noise —
     they confuse the model between distributions without adding predictive
     value. Remove them selectively.

Usage in main_v2.py:
    from detection.multivariatetesting import MultivariateMitigatorV2
    mitigator = MultivariateMitigatorV2()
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
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from detection.multivariate import MultivariateMitigator


class MultivariateMitigatorV2(MultivariateMitigator):
    """
    Extends MultivariateMitigator with three additional experimental improvements.
    Inherits all base behaviour (ZenMitigator2000 + concept weighting +
    within-month z-scores + ratio features) and adds on top.
    """

    def __init__(
        self,
        n_estimators: int   = 150,
        max_depth:    int   = 5,
        random_state: int   = 42,
        # Trend residuals
        n_trend_drivers: int   = 4,     # how many CBDT drivers to detrend
        # Stable PCA
        n_stable_pcs:    int   = 5,     # max stable PCs to add as features
        # Domain-adversarial removal
        cbdt_threshold:  float = 0.08,  # CBDT fraction above which feature is "adversarial"
        gain_threshold:  float = 0.005, # LightGBM gain below which feature is "useless"
    ):
        super().__init__(n_estimators=n_estimators, max_depth=max_depth, random_state=random_state)
        self.n_trend_drivers = n_trend_drivers
        self.n_stable_pcs    = n_stable_pcs
        self.cbdt_threshold  = cbdt_threshold
        self.gain_threshold  = gain_threshold

    def mitigate(
        self,
        combined,
        drift_report,
        temporal_report,
        train_month_similarity=None,
        mv_report=None,
    ):
        # ── Base: ZenMitigator + concept weighting + z-scores + ratios ─────────
        combined_out, weights = super().mitigate(
            combined, drift_report, temporal_report, train_month_similarity, mv_report
        )

        if not mv_report:
            return combined_out, weights

        is_train = (combined_out[self._SPLIT_COL] == 0).values

        # ── Improvement 1: Temporal trend residuals ───────────────────────────
        print("  [V2] Adding temporal trend residual features...")
        combined_out = self._add_trend_residuals(combined_out, is_train, mv_report)

        # ── Improvement 2: Stable PCA component features ──────────────────────
        print("  [V2] Adding stable PCA component features...")
        combined_out = self._add_stable_pca_features(combined_out, is_train, mv_report)

        # ── Improvement 3: Domain-adversarial feature removal ─────────────────
        print("  [V2] Removing domain-adversarial features...")
        combined_out = self._remove_adversarial_features(combined_out, mv_report)

        return combined_out, weights

    # ── Improvement 1: Temporal trend residuals ───────────────────────────────

    def _add_trend_residuals(
        self, combined: pd.DataFrame, is_train: np.ndarray, mv_report: dict
    ) -> pd.DataFrame:
        """
        For each top CBDT drift driver: fit a linear trend (col ~ month_idx)
        on training data. Add residual = actual − predicted_trend as a new feature.

        Why: if MonthlyCharges trends upward Jan→Dec, the raw value conflates
        the drift (trend) with the within-period churn signal (residual).
        Separating them gives the model a drift-free version of the feature.
        """
        if "month_idx" not in combined.columns:
            return combined

        top_drivers_raw = (
            mv_report.get("joint", {})
                     .get("cbdt", {})
                     .get("top_drift_drivers", [])
        )
        # Skip columns already getting z-score treatment
        existing_z = {c.replace("fe_mv_z_", "") for c in combined.columns if c.startswith("fe_mv_z_")}
        driver_cols = [
            col for col, _ in top_drivers_raw[:self.n_trend_drivers + 4]
            if col in combined.columns
            and pd.api.types.is_numeric_dtype(combined[col])
            and col not in existing_z
        ][:self.n_trend_drivers]

        if not driver_cols:
            return combined

        train_df   = combined[is_train]
        month_vals = train_df["month_idx"].values.astype(float)
        new_feats  = {}

        for col in driver_cols:
            fill_val = float(train_df[col].median())
            y        = train_df[col].fillna(fill_val).values.astype(float)

            # OLS: slope & intercept on training months only
            slope, intercept = np.polyfit(month_vals, y, 1)

            trend    = slope * combined["month_idx"].values.astype(float) + intercept
            residual = combined[col].fillna(fill_val).values.astype(float) - trend

            # Clip to 5× train residual std to avoid outlier explosion
            train_resid_std = max(float(np.std(residual[is_train])), 1e-6)
            residual        = np.clip(residual, -5 * train_resid_std, 5 * train_resid_std)

            new_feats[f"fe_mv_trend_{col[:25]}"] = residual.astype(np.float32)

        for name, vals in new_feats.items():
            combined[name] = vals

        if new_feats:
            self.mitigation_log["__trend_residuals__"] = (
                f"Added {len(new_feats)} trend-residual features for: {driver_cols}"
            )

        return combined

    # ── Improvement 2: Stable PCA component features ──────────────────────────

    def _add_stable_pca_features(
        self, combined: pd.DataFrame, is_train: np.ndarray, mv_report: dict
    ) -> pd.DataFrame:
        """
        Identify principal components that did NOT drift (from mv_report PCA test).
        Project both train and test onto those stable PCs and add as features.

        Stable PCs capture variance that is consistent between train and test —
        they represent the parts of the joint distribution the model can rely on.
        All PCA/scaler parameters are fit on training data only.
        """
        pca_info    = mv_report.get("joint", {}).get("pca", {})
        n_tested    = pca_info.get("n_components_tested", 0)
        drifted_pcs = {pc for pc, _, _ in pca_info.get("drifted_pcs", [])}

        if n_tested == 0:
            return combined

        stable_pc_indices = [
            i for i in range(n_tested)
            if f"PC{i + 1}" not in drifted_pcs
        ][:self.n_stable_pcs]

        if not stable_pc_indices:
            return combined

        # Numeric columns only, exclude pipeline/meta cols and already-added fe_mv cols
        _exclude = {self._SPLIT_COL, "month_idx"}
        num_cols = [
            c for c in combined.columns
            if pd.api.types.is_numeric_dtype(combined[c])
            and c not in _exclude
            and not c.startswith("fe_mv_")
        ]

        if len(num_cols) < 2:
            return combined

        train_df      = combined[is_train]
        train_medians = train_df[num_cols].median()

        X_raw              = combined[num_cols].fillna(train_medians).values.astype(float)
        scaler             = StandardScaler()
        X_scaled           = np.empty_like(X_raw)
        X_scaled[is_train] = scaler.fit_transform(X_raw[is_train])
        X_scaled[~is_train] = scaler.transform(X_raw[~is_train])

        n_comp = min(n_tested, X_scaled.shape[1] - 1, len(X_scaled[is_train]) - 1)
        if n_comp < 1:
            return combined

        pca = PCA(n_components=n_comp, random_state=self.random_state)
        pca.fit(X_scaled[is_train])
        Z = pca.transform(X_scaled)

        added = []
        for i in stable_pc_indices:
            if i < Z.shape[1]:
                feat_name        = f"fe_mv_stablepc{i + 1}"
                combined[feat_name] = Z[:, i].astype(np.float32)
                added.append(i + 1)

        if added:
            self.mitigation_log["__stable_pca__"] = (
                f"Added {len(added)} stable PC features (PCs: {added}); "
                f"{len(drifted_pcs)}/{n_tested} PCs drifted"
            )

        return combined

    # ── Improvement 3: Domain-adversarial feature removal ─────────────────────

    def _remove_adversarial_features(
        self, combined: pd.DataFrame, mv_report: dict
    ) -> pd.DataFrame:
        """
        Remove features that are highly discriminative between train and test
        (high CBDT importance) but contribute little to churn prediction
        (low LightGBM gain). These features add drift noise without adding signal.

        cbdt_threshold: fraction of total CBDT importance above which a feature
                        is considered "domain-discriminative".
        gain_threshold: LightGBM gain below which a feature is "not predictive".
        """
        top_drivers = (
            mv_report.get("joint", {})
                     .get("cbdt", {})
                     .get("top_drift_drivers", [])
        )
        impact = mv_report.get("impact", {})

        if not top_drivers or not impact:
            return combined

        total_cbdt = sum(imp for _, imp in top_drivers) + 1e-9
        _protected = {"CustomerID", "Month", "__is_test__", "month_idx", "ChurnStatus"}

        drop_cols = []
        for col, cbdt_imp in top_drivers:
            if col in _protected or col not in combined.columns:
                continue
            cbdt_frac = cbdt_imp / total_cbdt
            gain_imp  = impact.get(col, {}).get("gain_importance", 1.0)

            if cbdt_frac > self.cbdt_threshold and gain_imp < self.gain_threshold:
                drop_cols.append((col, round(cbdt_frac, 4), round(gain_imp, 6)))

        if drop_cols:
            cols_to_drop = [c for c, _, _ in drop_cols]
            combined     = combined.drop(columns=cols_to_drop)
            self.mitigation_log["__adversarial_removed__"] = (
                f"Domain-adversarial removal: dropped {len(cols_to_drop)} features "
                f"(CBDT>{self.cbdt_threshold}, gain<{self.gain_threshold}): "
                f"{[(c, cf, g) for c, cf, g in drop_cols]}"
            )

        return combined
