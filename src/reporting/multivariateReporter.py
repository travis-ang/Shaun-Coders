"""
multivariateReporter.py — Extends RobustReporter with multivariate drift sections.

Adds print_multivariate_summary(mv_report) to display all six sections produced
by MultivariateDriftDetector / DriftDetectorV2:

  1. Joint distribution   — CBDT, MMD, PCA, Covariance (train vs test)
  2. Temporal multivariate — same four tests across training months
  3. Drift impact          — PSI × LightGBM gain = AUPRC damage ranking
  4. Concept drift         — leave-one-month-out AUPRC per training month
  5. Target drift          — churn rate stability across months
  6. Missing value drift   — null-rate changes across months / train vs test

All existing RobustReporter methods (print_drift_summary, print_mitigation_summary,
print_runtime, print_performance, save_predictions) are inherited unchanged.
"""

import sys
import os
import math

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from reporting.RobustReporter import RobustReporter

DIVIDER = "=" * 95


class MultivariateReporter(RobustReporter):

    def print_multivariate_summary(self, mv_report: dict):
        if not mv_report:
            return

        print(f"\n{DIVIDER}")
        print("                    MULTIVARIATE DRIFT ANALYSIS (V2)")
        print(DIVIDER)

        self._print_joint(mv_report.get("joint", {}))
        self._print_temporal_mv(mv_report.get("temporal_mv", {}))
        self._print_impact(mv_report.get("impact", {}))
        self._print_concept(mv_report.get("concept", {}))
        self._print_target(mv_report.get("target", {}))
        self._print_missing(mv_report.get("missing", {}))

        print(f"\n{DIVIDER}")

    # ── Section 1: Joint distribution ────────────────────────────────────────

    def _print_joint(self, joint: dict):
        if not joint or "error" in joint:
            msg = joint.get("error", "no data") if joint else "no data"
            print(f"\n  🔬 Joint Distribution: {msg}")
            return

        drift_flag = "DRIFT DETECTED" if joint.get("overall_drift") else "OK"
        votes      = joint.get("drift_vote_count", 0)
        print(f"\n  🔬 Joint Distribution (Train vs Test) — {drift_flag}  [{votes}/4 tests flagged]")
        print(f"     {joint.get('n_ref', '?')} train rows  |  "
              f"{joint.get('n_cur', '?')} test rows  |  "
              f"{joint.get('n_features', '?')} numeric features")

        cbdt = joint.get("cbdt", {})
        mmd  = joint.get("mmd",  {})
        pca  = joint.get("pca",  {})
        cov  = joint.get("covariance", {})

        print(f"\n  {'Test':<20} {'Key Metric':<26} {'Score':<20} {'Drift?'}")
        print(f"  {'-'*20} {'-'*26} {'-'*20} {'-'*8}")

        auroc  = cbdt.get("auroc", float("nan"))
        hdiv   = cbdt.get("h_divergence", float("nan"))
        print(f"  {'CBDT (RF)':<20} {'AUROC / H-divergence':<26} "
              f"{auroc:<10.4f} {hdiv:<10.4f} {'YES ⚠' if cbdt.get('drift') else 'no'}")

        mmd2  = mmd.get("score", float("nan"))
        sigma = mmd.get("sigma", float("nan"))
        print(f"  {'MMD (RBF kernel)':<20} {'MMD² / σ':<26} "
              f"{mmd2:<10.6f} {sigma:<10.4f} {'YES ⚠' if mmd.get('drift') else 'no'}")

        n_dpc = pca.get("n_drifted_pcs", 0)
        n_tot = pca.get("n_components_tested", 0)
        dvar  = pca.get("drifted_explained_variance", float("nan"))
        print(f"  {'PCA KS':<20} {f'{n_dpc}/{n_tot} PCs, var={dvar:.3f}':<26} "
              f"{'':20} {'YES ⚠' if pca.get('drift') else 'no'}")

        frob     = cov.get("frobenius_norm", float("nan"))
        frob_n   = cov.get("frobenius_normalized", float("nan"))
        print(f"  {'Covariance':<20} {'Frobenius / normalized':<26} "
              f"{frob:<10.4f} {frob_n:<10.4f} {'YES ⚠' if cov.get('drift') else 'no'}")

        top = cbdt.get("top_drift_drivers", [])
        if top:
            print(f"\n     Top CBDT drift drivers (feature importance in domain classifier):")
            print(f"     {'Feature':<42} {'Importance'}")
            print(f"     {'-'*42} {'-'*12}")
            for feat, imp in top[:10]:
                bar = "█" * max(1, round(imp * 150))
                print(f"     {feat:<42} {imp:.4f}  {bar}")

    # ── Section 2: Temporal multivariate ────────────────────────────────────

    def _print_temporal_mv(self, temporal_mv: dict):
        if not temporal_mv:
            print(f"\n  📆 Temporal Multivariate: (no data)")
            return

        drifted = {m: r for m, r in temporal_mv.items() if r.get("overall_drift")}
        print(f"\n  📆 Temporal Multivariate (each month vs first month)  "
              f"— {len(drifted)}/{len(temporal_mv)} months drifted")

        print(f"\n  {'Month':<14} {'CBDT AUROC':<14} {'MMD²':<14} {'PCA drifted PCs':<18} "
              f"{'Cov Frob':<12} {'Votes':<8} {'Overall'}")
        print(f"  {'-'*14} {'-'*14} {'-'*14} {'-'*18} {'-'*12} {'-'*8} {'-'*8}")

        for month, r in sorted(temporal_mv.items()):
            cbdt  = r.get("cbdt", {})
            mmd   = r.get("mmd",  {})
            pca   = r.get("pca",  {})
            cov   = r.get("covariance", {})
            votes = r.get("drift_vote_count", 0)
            flag  = "DRIFT ⚠" if r.get("overall_drift") else "ok"
            pca_s = f"{pca.get('n_drifted_pcs','?')}/{pca.get('n_components_tested','?')}"
            auroc = cbdt.get("auroc", float("nan"))
            mmd2  = mmd.get("score", float("nan"))
            frob  = cov.get("frobenius_norm", float("nan"))
            print(f"  {month:<14} {auroc:<14.4f} {mmd2:<14.6f} {pca_s:<18} {frob:<12.4f} {votes:<8} {flag}")

    # ── Section 3: Drift impact ──────────────────────────────────────────────

    def _print_impact(self, impact: dict):
        if not impact:
            print(f"\n  💥 Drift Impact Scores: (no data)")
            return

        drifted_impact = {c: v for c, v in impact.items() if v.get("drifted")}
        print(f"\n  💥 Drift Impact Scores  "
              f"({len(drifted_impact)}/{len(impact)} features drifted, ranked by AUPRC damage)")

        if not drifted_impact:
            print("     ✅ No drifted features found in impact ranking.")
            return

        ranked = sorted(drifted_impact.items(), key=lambda x: x[1]["impact_score"], reverse=True)
        print(f"\n  {'Column':<40} {'PSI':<10} {'Gain Imp':<12} {'Impact Score':<16} {'Risk'}")
        print(f"  {'-'*40} {'-'*10} {'-'*12} {'-'*16} {'-'*6}")
        for col, v in ranked[:20]:
            score = v["impact_score"]
            risk  = "HIGH ⚠" if score > 1.0 else ("mod" if score > 0.2 else "low")
            print(f"  {col:<40} {v['psi']:<10.4f} {v['gain_importance']:<12.6f} {score:<16.4f} {risk}")

    # ── Section 4: Concept drift ─────────────────────────────────────────────

    def _print_concept(self, concept: dict):
        if not concept:
            print(f"\n  🧠 Concept Drift: (no data)")
            return
        if "error" in concept:
            print(f"\n  🧠 Concept Drift: {concept['error']}")
            return

        flag = "DETECTED ⚠" if concept.get("concept_drift_detected") else "not detected"
        print(f"\n  🧠 Concept Drift (Leave-One-Month-Out AUPRC) — {flag}")
        avg   = concept.get("avg_auprc", float("nan"))
        thr   = concept.get("threshold_used", float("nan"))
        dtype = concept.get("drift_type", "unknown")
        print(f"     Avg AUPRC: {avg:.4f}  |  Threshold (avg−0.10): {thr:.4f}  |  Type: {dtype}")

        month_auprc   = concept.get("month_auprc",   {})
        drifted_months = concept.get("drifted_months", {})
        if month_auprc:
            print(f"\n  {'Month':<14} {'AUPRC':<12} {'vs Avg':<12} {'Status'}")
            print(f"  {'-'*14} {'-'*12} {'-'*12} {'-'*12}")
            for month, auprc in sorted(month_auprc.items()):
                delta  = auprc - avg if not math.isnan(auprc) and not math.isnan(avg) else float("nan")
                status = "CONCEPT DRIFT ⚠" if month in drifted_months else "ok"
                delta_s = f"{delta:+.4f}" if not math.isnan(delta) else "nan"
                print(f"  {month:<14} {auprc:<12.4f} {delta_s:<12} {status}")

    # ── Section 5: Target drift ──────────────────────────────────────────────

    def _print_target(self, target: dict):
        if not target:
            print(f"\n  🎯 Target Drift: (no data)")
            return
        if "error" in target:
            print(f"\n  🎯 Target Drift: {target['error']}")
            return

        flag    = "DETECTED ⚠" if target.get("target_drift_detected") else "stable"
        overall = target.get("overall_churn_rate", float("nan"))
        max_dev = target.get("max_deviation", float("nan"))
        print(f"\n  🎯 Target Distribution (Churn Rate Stability) — {flag}")
        print(f"     Overall churn rate: {overall:.4f}  |  Max monthly deviation: {max_dev:.4f}")

        month_rates = target.get("month_rates",  {})
        deviations  = target.get("deviations",   {})
        flagged     = target.get("flagged_months", {})
        if month_rates:
            print(f"\n  {'Month':<14} {'Churn Rate':<14} {'Deviation':<12} {'Flagged?'}")
            print(f"  {'-'*14} {'-'*14} {'-'*12} {'-'*10}")
            for month, rate in sorted(month_rates.items()):
                dev      = deviations.get(month, 0.0)
                flag_str = "FLAG ⚠" if month in flagged else ""
                print(f"  {month:<14} {rate:<14.4f} {dev:<12.4f} {flag_str}")

    # ── Section 6: Missing value drift ──────────────────────────────────────

    def _print_missing(self, missing: dict):
        if not missing:
            print(f"\n  ❓ Missing Value Drift: (no data)")
            return

        flagged = missing.get("flagged_features", {})
        n_flag  = missing.get("n_flagged", 0)
        thresh  = missing.get("threshold", 0.05)
        print(f"\n  ❓ Missing Value Drift  ({n_flag} features flagged,  threshold={thresh})")

        if not flagged:
            print("     ✅ No significant missing-rate drift detected.")
            return

        print(f"\n  {'Column':<40} {'Train Null%':<14} {'Test Null%':<12} {'Max Δ':<10} {'Flags'}")
        print(f"  {'-'*40} {'-'*14} {'-'*12} {'-'*10} {'-'*16}")
        for col, v in sorted(flagged.items(), key=lambda x: x[1]["max_consecutive_delta"], reverse=True):
            flags = []
            if v.get("temporal_flag"):
                flags.append("temporal")
            if v.get("test_flag"):
                flags.append("train-test")
            print(f"  {col:<40} {v['train_avg_null_rate']:<14.4f} {v['test_null_rate']:<12.4f} "
                  f"{v['max_consecutive_delta']:<10.4f} {', '.join(flags)}")
