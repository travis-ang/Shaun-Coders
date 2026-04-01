"""
drift_mitigator.py — Mitigates drift on the COMBINED dataset before splitting.

Strategies applied to the combined train+test dataframe:
  1. Per-feature alignment  — univariate proximity/frequency reweighting on drifted cols
  2. Temporal weighting     — upweight months whose distribution resembles test

Only train rows receive sample weights (test rows are set to 1.0).
The combined df is returned unchanged, ready to be split back.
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
        Computes sample weights for train rows to correct for distribution drift.
        Returns:
            combined        — dataframe unchanged
            sample_weights  — per-row weights (only train rows are weighted)
        """
        combined = combined.copy()
        n = len(combined)
        sample_weights = np.ones(n)

        is_train = combined[self._SPLIT_COL] == 0
        is_test  = combined[self._SPLIT_COL] == 1

        train_df = combined[is_train]
        test_df  = combined[is_test]

        # ── 1. Per-feature distribution alignment ─────────────────────────────
        all_drifted = set(
            [c for c, i in drift_report.items()    if i["drift"]] +
            [c for c, i in temporal_report.items() if i["drift"]]
        ) - {"month_idx", self._SPLIT_COL}

        for col in all_drifted:
            if col not in combined.columns:
                continue

            p_drift    = drift_report.get(col, {}).get("p_value", 1.0)
            p_temporal = temporal_report.get(col, {}).get("p_value", 1.0)
            p_value    = min(p_drift, p_temporal)

            # Skip features with non-significant drift — correction would add noise
            if p_value >= 0.05:
                continue

            psi = (
                drift_report[col].get("psi", 0)
                if col in drift_report
                else temporal_report[col].get("psi", 0)
            )


            if pd.api.types.is_numeric_dtype(combined[col]):
                col_weights = self._align_numerical(
                    combined, train_df, test_df, col, is_train, psi=psi
                )
            else:
                col_weights = self._align_categorical(
                    combined, train_df, test_df, col, is_train
                )

            # Base strength from p-value
            if p_value < 0.01:
                strength = 1.0
            else:
                strength = 0.4   # 0.01 <= p < 0.05


            # Scale by fraction of train months showing drift
            drifted_months = drift_report.get(col, {}).get("drifted_train_months")
            total_months   = drift_report.get(col, {}).get("total_train_months")
            if drifted_months is not None and total_months:
                strength *= drifted_months / total_months

            col_weights = 1 + (col_weights - 1) * strength
            sample_weights[is_train.values] *= col_weights

        # ── 2. Temporal similarity weighting ──────────────────────────────────
        if train_month_similarity and "Month" in combined.columns:
            month_col = combined.loc[is_train, "Month"]

            def get_sim(v):
                if isinstance(v, dict):
                    psi = v.get("avg_psi", float("nan"))
                    return float(np.exp(-3.0 * psi)) if psi == psi else float("nan")
                return float(v)

            sim_map  = {m: get_sim(v) for m, v in train_month_similarity.items()}
            fallback = float(np.nanmean(list(sim_map.values())))
            raw_sim  = month_col.map(sim_map).fillna(fallback).values.astype(float)
            raw_sim  = np.where(np.isnan(raw_sim), fallback, raw_sim)
            raw_sim  = raw_sim / raw_sim.mean()
            sample_weights[is_train.values] *= raw_sim

            self.mitigation_log["__temporal_similarity__"] = (
                f"applied exp(-3*avg_psi) similarity weights from {list(sim_map.keys())}"
            )

        # ── Sanitise: replace any NaN/inf with 1.0 ────────────────────────────
        sample_weights = np.where(np.isfinite(sample_weights), sample_weights, 1.0)

        # ── Hard clip before log-transform to prevent extreme stacking ─────────
        sample_weights[is_train.values] = np.clip(
            sample_weights[is_train.values], 0.05, 20.0
        )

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
        """
        Pure reweighting — no value modification.
        Upweights train rows whose values are close to the test median.
        Decay strength scales with PSI severity.
        """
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
        return col_weights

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
        col_weights = np.clip(col_weights, 0.5, 2.0)
        col_weights /= col_weights.mean()

        self.mitigation_log[col] = "reweighted by test/train frequency ratio"
        return col_weights
