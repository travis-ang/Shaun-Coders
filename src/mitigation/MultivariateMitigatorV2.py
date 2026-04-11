"""
MultivariateMitigatorV2.py — Extends MultivariateMitigator with missing value indicators.

For features identified by mv_report.missing as having drifting null rates,
creates a binary fe_mv_isnull_{col} indicator feature on both train and test.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

from mitigation.MultivariateMitigator import MultivariateMitigator


class MultivariateMitigatorV2(MultivariateMitigator):

    def __init__(
        self,
        n_estimators: int = 150,
        max_depth:    int = 5,
        random_state: int = 42,
    ):
        super().__init__(n_estimators=n_estimators, max_depth=max_depth, random_state=random_state)

    def mitigate(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        drift_report: dict,
        temporal_report: dict,
        train_month_similarity=None,
        mv_report=None,
    ):
        train_df, test_df, weights = super().mitigate(
            train_df, test_df, drift_report, temporal_report, train_month_similarity, mv_report
        )

        if not mv_report:
            return train_df, test_df, weights

        print("  [V2] Adding missing value indicator features...")
        train_df, test_df = self._add_missing_indicators(train_df, test_df, mv_report)

        return train_df, test_df, weights

    def _add_missing_indicators(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        mv_report: dict,
    ):
        missing_info = mv_report.get("missing", {})
        flagged      = missing_info.get("flagged_features", {})

        if not flagged:
            return train_df, test_df

        added = []
        for col in flagged:
            if col not in train_df.columns:
                continue
            feat_name = f"fe_mv_isnull_{col[:30]}"
            train_df[feat_name] = train_df[col].isna().astype(np.int8)
            test_df[feat_name]  = test_df[col].isna().astype(np.int8)
            added.append(col)

        if added:
            self.mitigation_log["__missing_indicators__"] = (
                f"Added {len(added)} is_null indicators for "
                f"drifting-null features: {added}"
            )

        return train_df, test_df
