"""
multivariate_traj.py — Experimental: drift trajectory instead of OOD detection.

Subclasses MultivariateDriftDetector and replaces the OOD section with
drift trajectory analysis — classifying HOW each feature drifted over time
(monotonic decay, sudden jump, oscillating, or stable).

Used by main_traj.py for A/B comparison against main_v2.py (OOD version).
"""

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from scipy import stats

from detection.multivariate import MultivariateDriftDetector


class MultivariateDriftDetectorTraj(MultivariateDriftDetector):
    """
    Replaces OOD detection with drift trajectory analysis.
    All other sections (joint, temporal LOO, feature tests, impact,
    concept, correlation drift, target, missing) are inherited unchanged.
    """

    def _run_multivariate(self, combined, train_months, cols, ignore_cols):
        train_df   = combined[combined["__is_test__"] == 0]
        test_df    = combined[combined["__is_test__"] == 1]
        train_only = combined[combined["__is_test__"] == 0]

        print("  [MV 1/6] Joint distribution (CBDT+MMD+PCA+Cov)...")
        joint = self._compare_multivariate(train_df, test_df, cols)

        temporal_mv = {}
        if len(train_months) >= 2:
            print("  [MV 2/6] Temporal multivariate (leave-one-month-out)...")
            for m in train_months:
                label    = self._idx_to_label.get(m, str(m))
                month_df = train_only[train_only["month_idx"] == m]
                rest_df  = train_only[train_only["month_idx"] != m]
                temporal_mv[label] = self._compare_multivariate(rest_df, month_df, cols)

        print("  [MV 3/6] Per-feature statistical tests (type-aware)...")
        feature_tests = self._compute_feature_mv_tests(combined, cols)

        print("  [MV 4/6] Drift impact score...")
        impact = self._compute_drift_impact(combined, self.drift_report, ignore_cols)

        print("  [MV 5/6] Concept drift (leave-one-month-out)...")
        concept = self._compute_concept_drift(combined, ignore_cols)

        print("  [MV 6/6] Correlation drift (pairwise feature relationships)...")
        correlation_drift = self._compute_correlation_drift(combined, cols)

        print("  [MV 7/7] OOD detection (Isolation Forest on test rows)...")
        ood = self._compute_ood_detection(combined, cols)

        print("  [MV 8/8] Drift trajectory (how each feature drifted over time)...")
        drift_trajectory = self._compute_drift_trajectory(combined, train_months, cols)

        target  = self._compute_target_drift(combined)
        missing = self._compute_missing_drift(combined, ignore_cols)

        return {
            "joint":             joint,
            "temporal_mv":       temporal_mv,
            "feature_tests":     feature_tests,
            "impact":            impact,
            "concept":           concept,
            "correlation_drift": correlation_drift,
            "ood":               ood,
            "drift_trajectory":  drift_trajectory,
            "target":            target,
            "missing":           missing,
        }

    # ── Drift trajectory ──────────────────────────────────────────────────────

    def _compute_drift_trajectory(
        self, combined: pd.DataFrame, train_months: list, cols: list
    ) -> dict:
        """
        For each feature, classifies the SHAPE of drift across training months.

        Uses PSI between each consecutive month pair (already in monthly_report
        from DriftDetectorV1) and applies pattern classification:

        Trajectory types:
          monotonic_increase — PSI rises consistently each month (gradual decay)
          monotonic_decrease — PSI falls consistently (distribution stabilising)
          sudden_jump        — one month has PSI >> neighbours (event-driven shift)
          oscillating        — alternating high/low PSI (seasonal or noisy)
          stable             — PSI stays low throughout (no real drift)

        Why this matters:
          - monotonic_increase → model is going stale, recency weighting helps
          - sudden_jump        → a specific event (policy change, data issue);
                                 dropping that month may help more than reweighting
          - oscillating        → seasonal pattern; month_sin/cos features already handle this
          - stable             → safe feature, no mitigation needed

        PSI sequence is computed fresh here using the _cache already built by V1.
        """
        if len(train_months) < 3:
            return {"error": "Need >= 3 training months for trajectory analysis"}

        results = {}

        for col in cols:
            # PSI series: use per-month PSI already computed in drift_report monthly data
            # drift_report[col]["monthly"] has {label: {psi: ...}} from _create_drift_report
            dr = self.drift_report.get(col, {})
            monthly = dr.get("monthly", {})
            if not monthly:
                continue

            psi_series = {
                label: round(float(info.get("psi", 0.0)), 4)
                for label, info in monthly.items()
            }

            if len(psi_series) < 3:
                continue

            labels = list(psi_series.keys())
            values = np.array([psi_series[l] for l in labels])

            trajectory = self._classify_trajectory(values)
            trend_slope, trend_p = self._trend_test(values)

            results[col] = {
                "psi_series":    psi_series,
                "trajectory":    trajectory,
                "trend_slope":   round(float(trend_slope), 6),
                "trend_p_value": round(float(trend_p), 6),
                "mean_psi":      round(float(values.mean()), 4),
                "max_psi":       round(float(values.max()), 4),
                "psi_std":       round(float(values.std()), 4),
            }

        # Summary counts
        counts = {}
        for v in results.values():
            t = v["trajectory"]
            counts[t] = counts.get(t, 0) + 1

        return {
            "features":           results,
            "trajectory_counts":  counts,
            "n_features_analysed": len(results),
        }

    def _classify_trajectory(self, values: np.ndarray) -> str:
        """Classify a PSI time series into a trajectory type."""
        if values.max() < 0.05:
            return "stable"

        n    = len(values)
        diff = np.diff(values)

        # Monotonic: all diffs same sign
        if np.all(diff > 0):
            return "monotonic_increase"
        if np.all(diff < 0):
            return "monotonic_decrease"

        # Sudden jump: one value is > 2× the median of neighbours
        med = np.median(values)
        for i in range(n):
            neighbours = np.concatenate([values[:i], values[i+1:]])
            if values[i] > 2.0 * np.median(neighbours) and values[i] > 0.10:
                return "sudden_jump"

        # Oscillating: sign alternates in diffs
        sign_changes = np.sum(np.diff(np.sign(diff)) != 0)
        if sign_changes >= max(1, (n - 2) // 2):
            return "oscillating"

        return "gradual_mixed"

    def _trend_test(self, values: np.ndarray):
        """Mann-Kendall-style linear trend: slope and p-value via scipy linregress."""
        x = np.arange(len(values), dtype=float)
        try:
            slope, _, _, p_value, _ = stats.linregress(x, values)
            return slope, p_value
        except Exception:
            return 0.0, 1.0
