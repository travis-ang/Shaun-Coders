"""
RobustReporter.py — Extended reporter that surfaces all drift metrics,
including Wasserstein distance (numerical), new_category_ratio (categorical),
and per-month drift breakdown for the temporal report.
"""

from reporting.BaseReporter import BaseReporter

DIVIDER = "=" * 95


class RobustReporter(BaseReporter):

    def print_drift_summary(self, drift_report, temporal_report, train_month_similarity=None):
        drifted          = {c: i for c, i in drift_report.items()    if i["drift"]}
        temporal_drifted = {c: i for c, i in temporal_report.items() if i["drift"]}

        print(f"\n{DIVIDER}")
        print("                         DATA DRIFT DETECTION SUMMARY (ROBUST)")
        print(DIVIDER)

        self._print_drift_table("Train vs Test Drift", drift_report, drifted)
        self._print_temporal_table(temporal_report, temporal_drifted)

        if train_month_similarity:
            print(f"\n  📈 Train Month Similarity to Test Distribution")
            print(f"\n  {'Month':<10} {'Avg P-Value':<16} {'Avg PSI':<16} {'Signal'}")
            print(f"  {'-'*10} {'-'*16} {'-'*16} {'-'*15}")
            for month, score in sorted(train_month_similarity.items()):
                if isinstance(score, dict):
                    p_val = score.get("avg_p_value", float("nan"))
                    psi   = score.get("avg_psi", float("nan"))
                else:
                    p_val = score
                    psi   = float("nan")
                if p_val != p_val:
                    signal = "insufficient data"
                elif p_val > 0.1:
                    signal = "similar"
                elif p_val > 0.05:
                    signal = "moderate drift"
                else:
                    signal = "dissimilar"
                p_str  = f"{p_val:.6f}" if p_val == p_val else "nan"
                psi_str = f"{psi:.6f}"  if psi  == psi  else "nan"
                print(f"  {month:<10} {p_str:<16} {psi_str:<16} {signal}")

        print(f"\n{DIVIDER}")

    def print_mitigation_summary(self, mitigation_log):
        print(f"\n{DIVIDER}")
        print("                         DRIFT MITIGATION SUMMARY (ROBUST)")
        print(DIVIDER)
        if not mitigation_log:
            print("     ✅ No mitigation applied.")
        else:
            print(f"\n  {'Column':<40} {'Method'}")
            print(f"  {'-'*40} {'-'*30}")
            for col, method in mitigation_log.items():
                print(f"  {col:<40} {method}")
        print(f"\n{DIVIDER}")

    # ── Train vs Test table (flat summary) ───────────────────────────────────

    def _print_drift_table(self, label: str, full_report: dict, drifted: dict):
        print(f"\n  📊 {label}  ({len(drifted)} / {len(full_report)} features drifted)")

        if not full_report:
            print("     (no data)")
            return
        if not drifted:
            print("     ✅ No drift detected.")
            return

        numerical    = {c: i for c, i in drifted.items() if "wasserstein"          in i}
        low_card_cat = {c: i for c, i in drifted.items() if "tvd"                  in i}
        hi_card_cat  = {c: i for c, i in drifted.items() if "new_category_ratio"   in i}
        other        = {c: i for c, i in drifted.items() if c not in numerical and c not in low_card_cat and c not in hi_card_cat}

        if numerical:
            print(f"\n  [Numerical — KS test]")
            print(f"  {'Column':<38} {'p-value':<14} {'PSI':<10} {'Wasserstein':<14} {'Severity'}")
            print(f"  {'-'*38} {'-'*14} {'-'*10} {'-'*14} {'-'*10}")
            for col, info in numerical.items():
                print(f"  {col:<38} {info['p_value']:<14.6f} {info['psi']:<10.6f} {info['wasserstein']:<14.6f} {self._psi_severity(info['psi'])}")

        if low_card_cat:
            print(f"\n  [Categorical low-cardinality — TVD]")
            print(f"  {'Column':<38} {'p-value':<14} {'TVD':<10} {'Majority Switch':<18} {'Severity'}")
            print(f"  {'-'*38} {'-'*14} {'-'*10} {'-'*18} {'-'*10}")
            for col, info in low_card_cat.items():
                switch = "YES ⚠" if info.get("majority_class_switch") else "no"
                print(f"  {col:<38} {info['p_value']:<14.6f} {info['tvd']:<10.6f} {switch:<18} {self._psi_severity(info['tvd'])}")

        if hi_card_cat:
            print(f"\n  [Categorical high-cardinality — Chi² test]")
            print(f"  {'Column':<38} {'p-value':<14} {'PSI':<10} {'New Cat Ratio':<16} {'Severity'}")
            print(f"  {'-'*38} {'-'*14} {'-'*10} {'-'*16} {'-'*10}")
            for col, info in hi_card_cat.items():
                print(f"  {col:<38} {info['p_value']:<14.6f} {info['psi']:<10.6f} {info['new_category_ratio']:<16.6f} {self._psi_severity(info['psi'])}")

        if other:
            print(f"\n  [Other]")
            print(f"  {'Column':<38} {'Type':<22} {'p-value':<14} {'PSI':<10} {'Severity'}")
            print(f"  {'-'*38} {'-'*22} {'-'*14} {'-'*10} {'-'*10}")
            for col, info in other.items():
                print(f"  {col:<38} {info['type']:<22} {info['p_value']:<14.6f} {info['psi']:<10.6f} {self._psi_severity(info['psi'])}")

    # ── Temporal table (per-feature, per-month breakdown) ────────────────────

    def _print_temporal_table(self, full_report: dict, drifted: dict):
        print(f"\n  📅 Full Timeline Drift  ({len(drifted)} / {len(full_report)} features drifted)")
        print(f"     Each month compared against the first month as a fixed baseline")

        if not full_report:
            print("     (no data)")
            return
        if not drifted:
            print("     ✅ No drift detected across any month.")
            return

        for col, info in drifted.items():
            is_numerical = "wasserstein" in info
            test_type    = info["type"]
            monthly      = info.get("monthly", {})
            drifted_months = {m: v for m, v in monthly.items() if v["drift"]}
            total_months   = len(monthly)

            print(f"\n  ┌─ {col}  [{test_type}]  — {len(drifted_months)}/{total_months} months drifted")

            if not drifted_months:
                print(f"  │   (flagged overall but no individual month crossed threshold)")
                print(f"  └{'─'*91}")
                continue

            if is_numerical:
                print(f"  │  {'Month':<10} {'p-value (BH)':<16} {'PSI':<12} {'Wasserstein':<16} {'Severity'}")
                print(f"  │  {'-'*10} {'-'*16} {'-'*12} {'-'*16} {'-'*10}")
                for month, mv in drifted_months.items():
                    print(
                        f"  │  {month:<10} {mv['p_value']:<16.6f} {mv['psi']:<12.6f}"
                        f" {mv.get('wasserstein', 0):<16.6f} {self._psi_severity(mv['psi'], mv['type'])}"
                    )
            else:
                print(f"  │  {'Month':<10} {'p-value (BH)':<16} {'PSI':<12} {'New Cat Ratio':<16} {'Severity'}")
                print(f"  │  {'-'*10} {'-'*16} {'-'*12} {'-'*16} {'-'*10}")
                for month, mv in drifted_months.items():
                    print(
                        f"  │  {month:<10} {mv['p_value']:<16.6f} {mv['psi']:<12.6f}"
                        f" {mv.get('new_category_ratio', 0):<16.6f} {self._psi_severity(mv['psi'], mv['type'])}"
                    )

            print(f"  └{'─'*91}")
