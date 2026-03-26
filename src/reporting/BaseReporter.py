"""
reporter.py — Console output and prediction CSV saving.
"""

import pandas as pd

DIVIDER = "=" * 65


class BaseReporter:

    def print_drift_summary(self, drift_report, temporal_report, train_month_similarity=None):
        drifted          = {c: i for c, i in drift_report.items()    if i["drift"]}
        temporal_drifted = {c: i for c, i in temporal_report.items() if i["drift"]}

        print(f"\n{DIVIDER}")
        print("              DATA DRIFT DETECTION SUMMARY")
        print(DIVIDER)

        # Train vs Test
        print(f"\n  📊 Train vs Test Drift  ({len(drifted)} / {len(drift_report)} features drifted)")
        if not drifted:
            print("     ✅ No drift detected.")
        else:
            print(f"\n  {'Column':<38} {'Type':<22} {'p-value':<12} {'PSI':<8} {'Severity'}")
            print(f"  {'-'*38} {'-'*22} {'-'*12} {'-'*8} {'-'*10}")
            for col, info in drifted.items():
                print(f"  {col:<38} {info['type']:<22} {info['p_value']:<12} {info['psi']:<8} {self._psi_severity(info['psi'], info['type'])}")

        # Temporal drift
        print(f"\n  📅 Full Timeline Drift  ({len(temporal_drifted)} / {len(temporal_report)} features drifted)")
        if not temporal_drifted:
            print("     ✅ No temporal drift detected.")
        else:
            print(f"\n  {'Column':<38} {'Type':<22} {'p-value':<12} {'PSI':<8} {'Severity'}")
            print(f"  {'-'*38} {'-'*22} {'-'*12} {'-'*8} {'-'*10}")
            for col, info in temporal_drifted.items():
                print(f"  {col:<38} {info['type']:<22} {info['p_value']:<12} {info['psi']:<8} {self._psi_severity(info['psi'], info['type'])}")

        # Per-train-month similarity
        if train_month_similarity:
            print(f"\n  📈 Train Month Similarity to Test Distribution  (avg KS p-value, higher = more similar)")
            print(f"\n  {'Month':<10} {'Similarity Score':<20} {'Signal'}")
            print(f"  {'-'*10} {'-'*20} {'-'*15}")
            for month, score in sorted(train_month_similarity.items()):
                if score != score:
                    signal = "insufficient data"
                elif score >= 0.5:
                    signal = "similar"
                elif score >= 0.1:
                    signal = "moderate drift"
                else:
                    signal = "dissimilar"
                print(f"  {month:<10} {score:<20.6f} {signal}")

        print(f"\n{DIVIDER}")

    def print_mitigation_summary(self, mitigation_log):
        print(f"\n{DIVIDER}")
        print("              DRIFT MITIGATION SUMMARY")
        print(DIVIDER)
        if not mitigation_log:
            print("     ✅ No mitigation applied.")
        else:
            print(f"\n  {'Column':<38} {'Method'}")
            print(f"  {'-'*38} {'-'*30}")
            for col, method in mitigation_log.items():
                print(f"  {col:<38} {method}")
        print(f"\n{DIVIDER}")

    def _psi_severity(self, psi: float, feature_type: str = "") -> str:
        if psi < 0.05:
            return "very low"
        elif psi < 0.1:
            return "low"
        elif psi < 0.2:
            return "moderate"
        elif psi < 0.25:
            return "high"
        return "very high"

    def print_runtime(self, drift_elapsed: float, mitigation_elapsed: float):
        print(f"\n{DIVIDER}")
        print("                          RUNTIME")
        print(DIVIDER)
        print(f"  Drift detection : {drift_elapsed:.2f}s")
        print(f"  Mitigation      : {mitigation_elapsed:.2f}s")
        print(f"  Combined        : {drift_elapsed + mitigation_elapsed:.2f}s")
        print(DIVIDER)

    def print_performance(self, auprc_train: float, auprc_test: float):
        print(f"\n{DIVIDER}")
        print("                    MODEL PERFORMANCE")
        print(DIVIDER)
        print(f"  AU-PRC on training set : {auprc_train:.4f}")
        print(f"  AU-PRC on test set     : {auprc_test:.4f}")
        print(DIVIDER + "\n")

    def save_predictions(self, test_ids, probabilities, path: str = "prediction.csv"):
        pd.DataFrame({
            "CustomerID":        test_ids,
            "probability_score": probabilities,
        }).to_csv(path, index=False)
        print(f"📄 Predictions saved to {path}")
