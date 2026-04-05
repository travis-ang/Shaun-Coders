"""
MultivariateMitigatorV2.py — Extends MultivariateMitigator with missing value indicators.

For features identified by mv_report.missing as having drifting null rates,
creates a binary is_null_{col} indicator feature.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

from mitigation.MultivariateMitigator import MultivariateMitigator


class MultivariateMitigatorV2(MultivariateMitigator):
    """
    Extends MultivariateMitigator with missing value indicator features.
    Inherits all base behaviour (ZenMitigator2000 + concept weighting +
    within-month z-scores + ratio features) and adds on top.
    """

    def __init__(
        self,
        n_estimators: int = 150,
        max_depth:    int = 5,
        random_state: int = 42,
    ):
        super().__init__(n_estimators=n_estimators, max_depth=max_depth, random_state=random_state)

    def mitigate(
        self,
        combined,
        drift_report,
        temporal_report,
        train_month_similarity=None,
        mv_report=None,
    ):
        combined_out, weights = super().mitigate(
            combined, drift_report, temporal_report, train_month_similarity, mv_report
        )

        if not mv_report:
            return combined_out, weights

        print("  [V2] Adding missing value indicator features...")
        combined_out = self._add_missing_indicators(combined_out, mv_report)

        return combined_out, weights

    def _add_missing_indicators(
        self, combined: pd.DataFrame, mv_report: dict
    ) -> pd.DataFrame:
        missing_info = mv_report.get("missing", {})
        flagged      = missing_info.get("flagged_features", {})

        if not flagged:
            return combined

        added = []
        for col in flagged:
            if col not in combined.columns:
                continue
            feat_name           = f"fe_mv_isnull_{col[:30]}"
            combined[feat_name] = combined[col].isna().astype(np.int8)
            added.append(col)

        if added:
            self.mitigation_log["__missing_indicators__"] = (
                f"Added {len(added)} is_null indicators for "
                f"drifting-null features: {added}"
            )

        return combined
