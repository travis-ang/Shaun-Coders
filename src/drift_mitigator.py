"""
drift_mitigator.py — Mitigates detected drift between train and test datasets.

Numerical drift    → Clip to test distribution range + reweight samples
Categorical drift  → Reweight by test/train frequency ratio
"""

import numpy as np
import pandas as pd


class DriftMitigator:
    def __init__(self):
        self.mitigation_log = {}
        self.sample_weights = None

    def mitigate(self, train_df: pd.DataFrame, test_df: pd.DataFrame, drift_report: dict):
        train_df       = train_df.copy()
        sample_weights = np.ones(len(train_df))

        drifted_cols = [col for col, info in drift_report.items() if info["drift"]]

        for col in drifted_cols:
            if col not in train_df.columns or col not in test_df.columns:
                continue

            if pd.api.types.is_numeric_dtype(train_df[col]):
                train_df, col_weights = self._mitigate_numerical(train_df, test_df, col)
            else:
                col_weights = self._mitigate_categorical(train_df, test_df, col)

            sample_weights *= col_weights

        # Normalise final weights
        sample_weights       /= sample_weights.mean()
        self.sample_weights   = sample_weights

        return train_df, sample_weights

    def _mitigate_numerical(self, train_df, test_df, col):
        # Clip to test distribution range
        test_min = test_df[col].quantile(0.01)
        test_max = test_df[col].quantile(0.99)
        train_df[col] = train_df[col].clip(test_min, test_max)
        self.mitigation_log[col] = "clipped to test [1%, 99%] + sample reweighting"

        # Upweight train samples whose values are close to the test mean
        test_mean   = test_df[col].mean()
        test_std    = test_df[col].std() + 1e-9
        distances   = np.abs(train_df[col].fillna(test_mean) - test_mean) / test_std
        col_weights = np.exp(-0.5 * distances)
        col_weights /= col_weights.mean()

        return train_df, col_weights

    def _mitigate_categorical(self, train_df, test_df, col):
        train_freq = train_df[col].value_counts(normalize=True)
        test_freq  = test_df[col].value_counts(normalize=True)
        all_cats   = set(train_freq.index) | set(test_freq.index)

        ratio_map = {
            cat: test_freq.get(cat, 1e-6) / train_freq.get(cat, 1e-6)
            for cat in all_cats
        }
        self.mitigation_log[col] = "reweighted by test/train frequency ratio"

        col_weights = train_df[col].map(ratio_map).fillna(1.0).values
        col_weights = np.clip(col_weights, 0.1, 10.0)
        col_weights /= col_weights.mean()

        return col_weights
