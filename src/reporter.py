"""
reporter.py — Console output and prediction CSV saving.
"""

import pandas as pd

DIVIDER = "=" * 65


class Reporter:

    def print_drift_summary(self, drift_report, temporal_report, mitigation_log, train_month_similarity=None):
        drifted          = {c: i for c, i in drift_report.items()    if i["drift"]}
        temporal_drifted = {c: i for c, i in temporal_report.items() if i["drift"]}

        print(f"\n{DIVIDER}")
        print("        DATA DRIFT DETECTION & MITIGATION SUMMARY")
        print(DIVIDER)

        # Train vs Test
        print(f"\n  📊 Train vs Test Drift  ({len(drifted)} / {len(drift_report)} features drifted)")
        if not drifted:
            print("     ✅ No drift detected.")
        else:
            print(f"\n  {'Column':<38} {'Type':<22} {'p-value':<12} {'PSI':<8} {'Severity'}")
            print(f"  {'-'*38} {'-'*22} {'-'*12} {'-'*8} {'-'*10}")
            for col, info in drifted.items():
                print(f"  {col:<38} {info['type']:<22} {info['p_value']:<12} {info['psi']:<8} {self._psi_severity(info['psi'])}")

        # Temporal drift
        print(f"\n  📅 Intra-Train Temporal Drift  ({len(temporal_drifted)} / {len(temporal_report)} features drifted)")
        if not temporal_drifted:
            print("     ✅ No temporal drift detected within training data.")
        else:
            print(f"\n  {'Column':<38} {'Type':<22} {'p-value':<12} {'PSI':<8} {'Severity'}")
            print(f"  {'-'*38} {'-'*22} {'-'*12} {'-'*8} {'-'*10}")
            for col, info in temporal_drifted.items():
                print(f"  {col:<38} {info['type']:<22} {info['p_value']:<12} {info['psi']:<8} {self._psi_severity(info['psi'])}")

        # Per-train-month similarity
        if train_month_similarity:
            print(f"\n  📈 Train Month Similarity to Test Distribution")
            print(f"     p-value: higher = more similar  |  PSI: lower = more similar")
            print(f"\n  {'Month':<10} {'Avg p-value':<16} {'Avg PSI':<12} {'Signal'}")
            print(f"  {'-'*10} {'-'*16} {'-'*12} {'-'*15}")
            for month, entry in sorted(train_month_similarity.items()):
                p_val = entry.get("avg_p_value", float("nan"))
                psi   = entry.get("avg_psi",     float("nan"))
                if p_val != p_val:  # nan check
                    signal = "insufficient data"
                elif p_val >= 0.5:
                    signal = "similar"
                elif p_val >= 0.1:
                    signal = "moderate drift"
                else:
                    signal = "dissimilar"
                p_str  = f"{p_val:.6f}" if p_val == p_val else "nan"
                psi_str = f"{psi:.6f}"  if psi  == psi  else "nan"
                print(f"  {month:<10} {p_str:<16} {psi_str:<12} {signal}")

        # Mitigation
        print(f"\n  🛠️  Mitigation Applied:")
        for col, method in mitigation_log.items():
            print(f"     {col:<38} {method}")

        print(f"\n{DIVIDER}")

    def _psi_severity(self, psi: float) -> str:
        if psi < 0.1:
            return "low"
        elif psi < 0.25:
            return "moderate"
        return "high"

    def print_runtime(self, elapsed: float):
        print(f"\n{DIVIDER}")
        print("                          RUNTIME")
        print(DIVIDER)
        print(f"  Drift detection & mitigation : {elapsed:.2f} seconds")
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
