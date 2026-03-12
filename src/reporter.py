"""
reporter.py — Handles all console output and saving prediction.csv.
"""

import pandas as pd


DIVIDER = "=" * 62


class Reporter:
    def print_drift_summary(self, drift_report: dict, mitigation_log: dict):
        drifted = {col: info for col, info in drift_report.items() if info["drift"]}

        print(f"\n{DIVIDER}")
        print("       DATA DRIFT DETECTION & MITIGATION SUMMARY")
        print(DIVIDER)

        if not drifted:
            print("\n  ✅ No drift detected across all features.\n")
        else:
            print(f"\n  ⚠️  Drift detected in {len(drifted)} / {len(drift_report)} feature(s):\n")
            print(f"  {'Column':<35} {'Type':<28} {'p-value':<10} Mitigation")
            print(f"  {'-'*35} {'-'*28} {'-'*10} {'-'*28}")
            for col, info in drifted.items():
                mitigation = mitigation_log.get(col, "reweighted")
                print(f"  {col:<35} {info['type']:<28} {info['p_value']:<10} {mitigation}")

        print(f"\n  Total features checked : {len(drift_report)}")
        print(f"  Features with drift    : {len(drifted)}")
        print(DIVIDER)

    def print_runtime(self, elapsed: float):
        print(f"\n{DIVIDER}")
        print("                        RUNTIME")
        print(DIVIDER)
        print(f"  Drift detection & mitigation : {elapsed:.2f} seconds")
        print(DIVIDER)

    def print_performance(self, auprc_train: float, auprc_test: float):
        print(f"\n{DIVIDER}")
        print("                   MODEL PERFORMANCE")
        print(DIVIDER)
        print(f"  AU-PRC on training set : {auprc_train:.4f}")
        print(f"  AU-PRC on test set     : {auprc_test:.4f}")
        print(DIVIDER + "\n")

    def save_predictions(self, test_ids, probabilities, path: str = "prediction.csv"):
        df = pd.DataFrame({
            "CustomerID":        test_ids,
            "probability_score": probabilities,
        })
        df.to_csv(path, index=False)
        print(f"📄 Predictions saved to {path}")
