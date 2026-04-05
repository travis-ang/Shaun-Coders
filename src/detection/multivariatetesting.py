"""
multivariatetesting.py — Experimental multivariate mitigator extensions.

Current experiment: Missing value indicators

For features identified by mv_report.missing as having drifting null rates
(either temporal drift within training, or train vs test null rate difference),
create a binary is_null_{col} indicator feature.

Why this helps:
  - Whether a value is missing is often informative itself (e.g. a customer
    with no TotalRefunds recorded may behave differently from one with 0.0)
  - Binary indicators are structurally stable under distribution shift —
    no mean/std/trend to extrapolate, no risk of overfitting to training scale
  - The mv_report.missing section already identifies exactly which features
    have unstable null patterns, so we only add indicators where they matter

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

from detection.multivariate import MultivariateMitigator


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
        # ── Base: ZenMitigator + concept weighting + z-scores + ratios ─────────
        combined_out, weights = super().mitigate(
            combined, drift_report, temporal_report, train_month_similarity, mv_report
        )

        if not mv_report:
            return combined_out, weights

        # ── Missing value indicators ───────────────────────────────────────────
        print("  [V2] Adding missing value indicator features...")
        combined_out = self._add_missing_indicators(combined_out, mv_report)

        return combined_out, weights

    # ── Missing value indicators ──────────────────────────────────────────────

    def _add_missing_indicators(
        self, combined: pd.DataFrame, mv_report: dict
    ) -> pd.DataFrame:
        """
        For each feature flagged in mv_report.missing, create a binary
        is_null_{col} indicator (1 if value is NaN, 0 otherwise).

        Only creates indicators for features with drifting null patterns —
        if a feature's null rate is stable, an indicator adds no new information.

        No training statistics required — the indicator is purely structural,
        so there is zero risk of train/test leakage or distribution mismatch.
        """
        missing_info = mv_report.get("missing", {})
        flagged      = missing_info.get("flagged_features", {})

        if not flagged:
            return combined

        added = []
        for col in flagged:
            if col not in combined.columns:
                continue
            feat_name        = f"fe_mv_isnull_{col[:30]}"
            combined[feat_name] = combined[col].isna().astype(np.int8)
            added.append(col)

        if added:
            self.mitigation_log["__missing_indicators__"] = (
                f"Added {len(added)} is_null indicators for "
                f"drifting-null features: {added}"
            )

        return combined
