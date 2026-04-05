"""
DriftDetectorV2.py — V2 drift detector: identical report to DriftDetectorV1 + multivariate analysis.

Drop-in upgrade from DriftDetectorV1. Produces the same univariate drift_report,
temporal_report, and train_month_similarity as V1 (so the RobustReporter output is
unchanged), plus a fourth mv_report with six multivariate sections:

  joint       — CBDT (Classifier-Based Drift Test), MMD, PCA KS, covariance distance
  temporal_mv — same four tests, first training month vs each subsequent month
  impact      — PSI × LightGBM gain importance = predicted AUPRC damage per feature
  concept     — leave-one-month-out AUPRC to detect P(Y|X) instability
  target      — churn rate stability across months
  missing     — null-rate drift across months and train vs test

The mv_report is consumed by MultivariateMitigator to add CBDT density-ratio sample
weighting on top of ZenMitigator2000, which is the primary mechanism for improving AUPRC.

Usage in main.py:
    from detection.DriftDetectorV2 import DriftDetectorV2
    from detection.multivariate import MultivariateMitigator

    detector = DriftDetectorV2(alpha=0.05)
    drift_report, temporal_report, tms, mv_report = detector.detect(combined, ignore_cols)

    mitigator = MultivariateMitigator()
    combined_corrected, weights = mitigator.mitigate(
        combined, drift_report, temporal_report, tms, mv_report
    )
"""

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from detection.multivariate import MultivariateDriftDetector  # noqa: F401


class DriftDetectorV2(MultivariateDriftDetector):
    """
    V2 drift detector. Subclasses MultivariateDriftDetector → DriftDetectorV1.

    detect() returns a 4-tuple:
        (drift_report, temporal_report, train_month_similarity, mv_report)

    The first three items are structurally identical to DriftDetectorV1 output —
    same keys, same field names — so RobustReporter.print_drift_summary() works
    without any changes.

    The fourth (mv_report) is passed to MultivariateMitigator to add CBDT
    density-ratio sample weighting and concept-drift month downweighting on top of
    ZenMitigator2000's proximity reweighting.

    self.auprc — LOO AUPRC from multivariate concept drift analysis (mv_report["concept"]["avg_auprc"]).
                 Compare with DriftDetectorV1.auprc (univariate baseline) to see how much
                 multivariate drift detection changes the expected model performance.

    Constructor arguments are forwarded to DriftDetectorV1 / MultivariateDriftDetector:
        alpha                 — BH-corrected significance level (default 0.05)
        min_psi               — minimum PSI for practical drift (default 0.01)
        min_drifted_months    — months that must differ to flag drift (default 2)
        n_pca_components      — PCA components for multivariate test (default 20)
        mmd_subsample         — rows subsampled for MMD / CBDT (default 2000)
        cbdt_n_estimators     — trees in the RF domain classifier (default 100)
        cbdt_auroc_threshold  — AUROC above which CBDT flags drift (default 0.60)
    """

    def detect(self, combined_df, ignore_cols):
        drift_report, temporal_report, train_month_similarity, mv_report = super().detect(
            combined_df, ignore_cols
        )

        # Surface multivariate concept-drift LOO AUPRC as self.auprc.
        # This replaces the univariate LOO AUPRC set by DriftDetectorV1.detect()
        # with the richer multivariate estimate computed by _compute_concept_drift.
        concept    = (mv_report or {}).get("concept", {})
        mv_auprc   = concept.get("avg_auprc")
        if mv_auprc is not None:
            self.auprc = mv_auprc

        return drift_report, temporal_report, train_month_similarity, mv_report
