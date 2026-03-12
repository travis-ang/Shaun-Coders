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


class DriftMitigator:
    _SPLIT_COL = "__is_test__"

    def __init__(self, temporal_decay: float = 2.0):
        self.temporal_decay = temporal_decay
        self.mitigation_log = {}

    def mitigate(
        self,
        combined: pd.DataFrame,
        drift_report: dict,
        temporal_report: dict,
    ):
        """
        Applies corrections to the combined dataframe in-place.
        Returns:
            corrected_combined  — dataframe with aligned distributions
            sample_weights      — per-row weights (only train rows are weighted)
        """
        combined       = combined.copy()
        n              = len(combined)
        sample_weights = np.ones(n)

        is_train = combined[self._SPLIT_COL] == 0
        is_test  = combined[self._SPLIT_COL] == 1

        train_df = combined[is_train]
        test_df  = combined[is_test]

        # ── 1. Temporal weighting on train rows ────────────────────────────────
        if "month_idx" in combined.columns:
            tw = self._temporal_weights(combined, is_train)
            sample_weights[is_train.values] *= tw
            self.mitigation_log["[temporal weighting]"] = (
                f"exponential decay={self.temporal_decay} applied to train rows"
            )

        # ── 2. Distribution alignment on drifted columns ───────────────────────
        all_drifted = set(
            [c for c, i in drift_report.items()    if i["drift"]] +
            [c for c, i in temporal_report.items() if i["drift"]]
        ) - {"month_idx", self._SPLIT_COL}

        for col in all_drifted:
            if col not in combined.columns:
                continue

            if pd.api.types.is_numeric_dtype(combined[col]):
                combined, col_weights = self._align_numerical(
                    combined, train_df, test_df, col, is_train
                )
            else:
                col_weights = self._align_categorical(
                    combined, train_df, test_df, col, is_train
                )

            sample_weights[is_train.values] *= col_weights

        # ── Normalise weights (train only) ─────────────────────────────────────
        train_weights = sample_weights[is_train.values]
        train_weights /= train_weights.mean()
        sample_weights[is_train.values] = train_weights

        # Test rows get weight 1.0 (not used in training)
        sample_weights[is_test.values] = 1.0

        return combined, sample_weights

    # ── Temporal weighting ─────────────────────────────────────────────────────

    def _temporal_weights(self, combined, is_train):
        train_month = combined.loc[is_train, "month_idx"].values
        min_m, max_m = train_month.min(), train_month.max()
        norm  = (train_month - min_m) / max(max_m - min_m, 1)
        tw    = np.exp(self.temporal_decay * norm)
        tw   /= tw.mean()
        return tw

    # ── Numerical alignment ────────────────────────────────────────────────────

    def _align_numerical(self, combined, train_df, test_df, col, is_train):
        # Clip train values to test distribution range
        test_min = test_df[col].quantile(0.01)
        test_max = test_df[col].quantile(0.99)
        combined.loc[is_train, col] = combined.loc[is_train, col].clip(test_min, test_max)

        # Upweight train rows whose values are close to the test mean
        test_mean   = test_df[col].mean()
        test_std    = test_df[col].std() + 1e-9
        train_vals  = combined.loc[is_train, col].fillna(test_mean).values
        distances   = np.abs(train_vals - test_mean) / test_std
        col_weights = np.exp(-0.5 * distances)
        col_weights /= col_weights.mean()

        self.mitigation_log[col] = "clipped to test [1%,99%] + proximity reweighting"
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
        col_weights = np.clip(col_weights, 0.1, 10.0)
        col_weights /= col_weights.mean()

        self.mitigation_log[col] = "reweighted by test/train frequency ratio"
        return col_weights
