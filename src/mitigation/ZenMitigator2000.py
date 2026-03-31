"""
drift_mitigator.py — Mitigates drift on the COMBINED dataset before splitting.

Strategies applied to the combined train+test dataframe:
  1. Temporal weighting     — exponentially upweight recent months
  2. Numerical alignment    — align train distributions toward test using clipping
  3. Categorical alignment  — reweight train rows by test/train frequency ratio

Only train rows receive sample weights (test rows are set to 1.0).
The combined df is returned with corrections applied, ready to be split back.
"""

import numpy as np
import pandas as pd


class ZenMitigator2000:
    _SPLIT_COL = "__is_test__" 

    def __init__(self):
        self.mitigation_log = {}

    def mitigate(
        self,
        combined: pd.DataFrame,
        drift_report: dict,
        temporal_report: dict,
        train_month_similarity: dict = None,
    ):
        """
        Applies corrections to the combined dataframe in-place.
        Returns:
            corrected_combined  — dataframe with aligned distributions
            sample_weights      — per-row weights (only train rows are weighted)
        """
        combined = combined.copy()
        n = len(combined)
        sample_weights = np.ones(n)

        is_train = combined[self._SPLIT_COL] == 0 #creates true/false list
        is_test = combined[self._SPLIT_COL] == 1

        train_df = combined[is_train]
        test_df = combined[is_test]

        # ── 2. Distribution alignment on drifted columns ───────────────────────
        all_drifted = set(
            [c for c, i in drift_report.items()    if i["drift"]] +
            [c for c, i in temporal_report.items() if i["drift"]]
        ) - {"month_idx", self._SPLIT_COL}

        for col in all_drifted:
            if col not in combined.columns:
                continue

            psi = (
                drift_report[col].get("psi", 0)
                if col in drift_report
                else temporal_report[col].get("psi", 0)
            )

            if pd.api.types.is_numeric_dtype(combined[col]):
                combined, col_weights = self._align_numerical(
                    combined, train_df, test_df, col, is_train, psi=psi
                )
            else:
                col_weights = self._align_categorical(
                    combined, train_df, test_df, col, is_train
                )

            p_drift    = drift_report.get(col, {}).get("p_value", 1.0)
            p_temporal = temporal_report.get(col, {}).get("p_value", 1.0)
            p_value    = min(p_drift, p_temporal)
            if p_value < 0.01:
                strength = 1.0
            elif p_value < 0.05:
                strength = 0.4
            else:
                strength = 0.05
            col_weights = 1 + (col_weights - 1) * strength

            sample_weights[is_train.values] *= col_weights

        # ── Temporal similarity weighting ──────────────────────────────────────
        if train_month_similarity and "Month" in combined.columns:
            month_col = combined.loc[is_train, "Month"]

            # Extract avg_p_value from each month's dict (higher = more similar to test)
            def get_p(v):
                if isinstance(v, dict):
                    psi = v.get("avg_psi", float("nan"))
                    return 1.0 / np.log(psi + 1.1) if psi == psi else float("nan")
                return float(v)

            sim_map = {m: get_p(v) for m, v in train_month_similarity.items()}
            fallback = np.nanmean(list(sim_map.values()))
            raw_sim  = month_col.map(sim_map).fillna(fallback).values.astype(float)
            raw_sim  = np.where(np.isnan(raw_sim), fallback, raw_sim)
            raw_sim  = raw_sim / raw_sim.mean()
            sample_weights[is_train.values] *= raw_sim

            self.mitigation_log["__temporal_similarity__"] = (
                f"applied avg_psi similarity weights from {list(sim_map.keys())}"
            )

        # ── Sanitise: replace any NaN/inf with 1.0 ────────────────────────────
        sample_weights = np.where(np.isfinite(sample_weights), sample_weights, 1.0)

        # ── Log-transform to compress extreme weights ──────────────────────────
        sample_weights[is_train.values] = np.log1p(sample_weights[is_train.values])

        # ── Normalise weights (train only) ─────────────────────────────────────
        train_weights = sample_weights[is_train.values]
        train_weights /= train_weights.mean()
        sample_weights[is_train.values] = train_weights

        # Test rows get weight 1.0 (not used in training)
        sample_weights[is_test.values] = 1.0

        return combined, sample_weights

    # ── Numerical alignment ────────────────────────────────────────────────────

    def _align_numerical(self, combined, train_df, test_df, col, is_train, psi=0):
        # Clip train values to test distribution range
        test_min = test_df[col].quantile(0.01)
        test_max = test_df[col].quantile(0.99)
        clipped = combined.loc[is_train, col].clip(test_min, test_max)
        combined.loc[is_train, col] = clipped.astype(combined[col].dtype)

        # Upweight train rows whose values are close to the test median
        test_median = test_df[col].median()
        test_std    = test_df[col].std() + 1e-9
        train_vals  = combined.loc[is_train, col].fillna(test_median).values
        distances   = np.abs(train_vals - test_median) / test_std
        if psi >= 0.25:
            proximity_factor = -2.0
        elif psi >= 0.1:
            proximity_factor = -1.5
        else:
            proximity_factor = -1.0
        col_weights = np.exp(proximity_factor * distances)
        col_weights /= col_weights.mean()

        self.mitigation_log[col] = "proximity reweighting"
        return combined, col_weights

    # ── Categorical alignment ──────────────────────────────────────────────────

    def _align_categorical(self, combined, train_df, test_df, col, is_train):
        train_freq = train_df[col].value_counts(normalize=True)
        test_freq  = test_df[col].value_counts(normalize=True)
        all_cats   = set(train_freq.index) | set(test_freq.index)

        ratio_map = {
            cat: test_freq.get(cat, 1e-6) / train_freq.get(cat, 1e-6)
            for cat in all_cats
        }

        col_weights = combined.loc[is_train, col].map(ratio_map).fillna(1.0).values
        col_weights = np.clip(col_weights, 0.3, 3.0)
        col_weights /= col_weights.mean()

        self.mitigation_log[col] = "reweighted by test/train frequency ratio"
        return col_weights
