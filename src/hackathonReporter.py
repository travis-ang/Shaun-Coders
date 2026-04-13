"""
hackathonReporter.py — Monolithic Reporter Class
Combines BaseReporter, RobustReporter, MultivariateReporter, and HackathonReporter
into a single file.
"""

import math
import pandas as pd
import numpy as np

DIVIDER = "=" * 95


# ─────────────────────────────────────────────────────────────────────────────
# 1. BASE REPORTER
# ─────────────────────────────────────────────────────────────────────────────

class BaseReporter:

    def print_drift_summary(self, drift_report, temporal_report, train_month_similarity=None):
        pass  # Overridden by RobustReporter

    def print_mitigation_summary(self, mitigation_log):
        pass  # Overridden by RobustReporter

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
        pass  # Overridden by HackathonReporter


# ─────────────────────────────────────────────────────────────────────────────
# 2. ROBUST REPORTER
# ─────────────────────────────────────────────────────────────────────────────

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
                signal  = score.get("signal", "insufficient data") if isinstance(score, dict) else "insufficient data"
                p_str   = f"{p_val:.6f}" if p_val == p_val else "nan"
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

    def _print_drift_table(self, label: str, full_report: dict, drifted: dict):
        print(f"\n  📊 {label}  ({len(drifted)} / {len(full_report)} features drifted)")

        if not full_report:
            print("     (no data)")
            return
        if not drifted:
            print("     ✅ No drift detected.")
            return

        numerical    = {c: i for c, i in drifted.items() if "wasserstein"        in i}
        low_card_cat = {c: i for c, i in drifted.items() if "tvd"                in i}
        hi_card_cat  = {c: i for c, i in drifted.items() if "new_category_ratio" in i}
        other        = {c: i for c, i in drifted.items()
                        if c not in numerical and c not in low_card_cat and c not in hi_card_cat}

        if numerical:
            print(f"\n  [Numerical — KS test]")
            print(f"  {'Column':<38} {'p-value':<14} {'PSI':<10} {'Wasserstein':<14} {'Severity'}")
            print(f"  {'-'*38} {'-'*14} {'-'*10} {'-'*14} {'-'*10}")
            for col, info in numerical.items():
                print(f"  {col:<38} {info['p_value']:<14.6f} {info['psi']:<10.6f} "
                      f"{info['wasserstein']:<14.6f} {info['severity']}")

        if low_card_cat:
            print(f"\n  [Categorical low-cardinality — TVD]")
            print(f"  {'Column':<38} {'p-value':<14} {'TVD':<10} {'Majority Switch':<18} {'Severity'}")
            print(f"  {'-'*38} {'-'*14} {'-'*10} {'-'*18} {'-'*10}")
            for col, info in low_card_cat.items():
                switch = "YES ⚠" if info.get("majority_class_switch") else "no"
                print(f"  {col:<38} {info['p_value']:<14.6f} {info['tvd']:<10.6f} "
                      f"{switch:<18} {info['severity']}")

        if hi_card_cat:
            print(f"\n  [Categorical high-cardinality — Chi² test]")
            print(f"  {'Column':<38} {'p-value':<14} {'PSI':<10} {'New Cat Ratio':<16} {'Severity'}")
            print(f"  {'-'*38} {'-'*14} {'-'*10} {'-'*16} {'-'*10}")
            for col, info in hi_card_cat.items():
                print(f"  {col:<38} {info['p_value']:<14.6f} {info['psi']:<10.6f} "
                      f"{info['new_category_ratio']:<16.6f} {info['severity']}")

        if other:
            print(f"\n  [Other]")
            print(f"  {'Column':<38} {'Type':<22} {'p-value':<14} {'PSI':<10} {'Severity'}")
            print(f"  {'-'*38} {'-'*22} {'-'*14} {'-'*10} {'-'*10}")
            for col, info in other.items():
                print(f"  {col:<38} {info['type']:<22} {info['p_value']:<14.6f} "
                      f"{info['psi']:<10.6f} {info['severity']}")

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
            is_numerical   = "wasserstein" in info
            test_type      = info["type"]
            monthly        = info.get("monthly", {})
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
                    print(f"  │  {month:<10} {mv['p_value']:<16.6f} {mv['psi']:<12.6f}"
                          f" {mv.get('wasserstein', 0):<16.6f} {mv['severity']}")
            else:
                print(f"  │  {'Month':<10} {'p-value (BH)':<16} {'PSI':<12} {'New Cat Ratio':<16} {'Severity'}")
                print(f"  │  {'-'*10} {'-'*16} {'-'*12} {'-'*16} {'-'*10}")
                for month, mv in drifted_months.items():
                    print(f"  │  {month:<10} {mv['p_value']:<16.6f} {mv['psi']:<12.6f}"
                          f" {mv.get('new_category_ratio', 0):<16.6f} {mv['severity']}")

            print(f"  └{'─'*91}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. MULTIVARIATE REPORTER
# ─────────────────────────────────────────────────────────────────────────────

class MultivariateReporter(RobustReporter):

    def print_multivariate_summary(self, mv_report: dict):
        if not mv_report:
            return

        print(f"\n{DIVIDER}")
        print("                    MULTIVARIATE DRIFT ANALYSIS (V2)")
        print(DIVIDER)

        self._print_joint(mv_report.get("joint", {}))
        self._print_temporal_mv(mv_report.get("temporal_mv", {}))
        self._print_feature_tests(mv_report.get("feature_tests", {}))
        self._print_impact(mv_report.get("impact", {}))
        self._print_concept(mv_report.get("concept", {}))
        self._print_correlation_drift(mv_report.get("correlation_drift", {}))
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

        auroc = cbdt.get("auroc", float("nan"))
        hdiv  = cbdt.get("h_divergence", float("nan"))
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

        frob   = cov.get("frobenius_norm", float("nan"))
        frob_n = cov.get("frobenius_normalized", float("nan"))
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
        print(f"\n  📆 Temporal Multivariate (first-month reference: each month vs month 1)  "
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

    # ── Section 2b: Per-feature type-aware tests ────────────────────────────

    def _print_feature_tests(self, feature_tests: dict):
        if not feature_tests:
            print(f"\n  🧪 Per-Feature Tests: (no data)")
            return

        drifted = {c: v for c, v in feature_tests.items() if v.get("overall_drift")}
        numeric = {c: v for c, v in feature_tests.items() if v.get("col_type") == "numeric"}
        categ   = {c: v for c, v in feature_tests.items() if v.get("col_type") == "categorical"}

        print(f"\n  🧪 Per-Feature Statistical Tests  "
              f"({len(drifted)}/{len(feature_tests)} features drifted  |  "
              f"{len(numeric)} numeric, {len(categ)} categorical)")
        print(f"     Drift flag = ≥2 statistical tests with p < α  (numeric)  "
              f"or  chi-square / JS flagged  (categorical)")
        print(f"     Recommended test auto-selected by distribution shape — see 'Rec' column")

        if not drifted:
            print("     ✅ No features flagged by per-feature multi-test.")
            return

        ranked = sorted(drifted.items(), key=lambda x: x[1].get("drift_votes", 0), reverse=True)

        print(f"\n  {'Feature':<38} {'Type':<12} {'Dist':<20} {'Rec Test':<16} "
              f"{'Votes':<8} {'Rec Drifted?'}")
        print(f"  {'-'*38} {'-'*12} {'-'*20} {'-'*16} {'-'*8} {'-'*12}")
        for col, v in ranked:
            dist  = v.get("distribution_type", "?")[:19]
            rec   = v.get("recommended_test", "?")[:15]
            votes = v.get("drift_votes", 0)
            rec_d = "YES ⚠" if v.get("rec_drifted") else "no"
            print(f"  {col:<38} {v['col_type']:<12} {dist:<20} {rec:<16} {votes:<8} {rec_d}")

        print(f"\n  Detailed test results for top drifted features:")
        for col, v in ranked[:10]:
            print(f"\n  ▸ {col}  [{v['col_type']}]  dist={v.get('distribution_type','?')}  "
                  f"recommended={v.get('recommended_test','?')}")
            print(f"    Rationale: {v.get('rec_rationale','')}")

            tests = v.get("tests", {})

            pval_tests = {k: t for k, t in tests.items() if "p_value" in t}
            if pval_tests:
                print(f"    {'Test':<20} {'Statistic':>12} {'p-value':>12} {'α=0.05':>8} {'Note'}")
                print(f"    {'-'*20} {'-'*12} {'-'*12} {'-'*8} {'-'*35}")
                for tname, t in pval_tests.items():
                    flag   = "DRIFT ⚠" if t["drifted"] else "ok"
                    marker = " ◄ RECOMMENDED" if tname == v.get("recommended_test") else ""
                    print(f"    {tname:<20} {t['statistic']:>12.4f} {t['p_value']:>12.6f} "
                          f"{flag:>8}  {t.get('note','')[:35]}{marker}")

            dist_tests = {k: t for k, t in tests.items() if "score" in t}
            if dist_tests:
                print(f"    {'Metric':<20} {'Score':>12} {'Drifted?':>12}")
                print(f"    {'-'*20} {'-'*12} {'-'*12}")
                for tname, t in dist_tests.items():
                    flag = "DRIFT ⚠" if t["drifted"] else "ok"
                    print(f"    {tname:<20} {t['score']:>12.4f} {flag:>12}  {t.get('note','')[:45]}")

            if "new_categories" in tests:
                nc = tests["new_categories"]
                if nc["count"] > 0:
                    print(f"    New categories ({nc['count']}): {nc['categories']}")

            summ = v.get("summary", {})
            if summ:
                print(f"    Summary: mean_shift={summ.get('mean_shift_norm','?'):.3f}σ  "
                      f"median_shift={summ.get('median_shift_norm','?'):.3f}σ  "
                      f"std_ratio={summ.get('std_ratio','?'):.3f}  "
                      f"range_expanded={summ.get('range_expanded','?')}")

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

        month_auprc    = concept.get("month_auprc",   {})
        drifted_months = concept.get("drifted_months", {})
        if month_auprc:
            print(f"\n  {'Month':<14} {'AUPRC':<12} {'vs Avg':<12} {'Status'}")
            print(f"  {'-'*14} {'-'*12} {'-'*12} {'-'*12}")
            for month, auprc in sorted(month_auprc.items()):
                delta   = auprc - avg if not math.isnan(auprc) and not math.isnan(avg) else float("nan")
                status  = "CONCEPT DRIFT ⚠" if month in drifted_months else "ok"
                delta_s = f"{delta:+.4f}" if not math.isnan(delta) else "nan"
                print(f"  {month:<14} {auprc:<12.4f} {delta_s:<12} {status}")

    # ── Section: Correlation drift ───────────────────────────────────────────

    def _print_correlation_drift(self, correlation_drift: dict):
        if not correlation_drift:
            print(f"\n  🔗 Correlation Drift: (no data)")
            return
        if "error" in correlation_drift:
            print(f"\n  🔗 Correlation Drift: {correlation_drift['error']}")
            return

        n_tested  = correlation_drift.get("n_pairs_tested", 0)
        n_drifted = correlation_drift.get("n_pairs_drifted", 0)
        mean_d    = correlation_drift.get("mean_delta", 0.0)
        stable    = correlation_drift.get("overall_stable", True)
        flag      = "STABLE" if stable else f"DRIFT DETECTED ⚠  ({n_drifted} pairs changed)"

        print(f"\n  🔗 Correlation Drift (Pairwise Feature Relationships) — {flag}")
        print(f"     {n_tested} pairs tested  |  mean |Δr| = {mean_d:.4f}  "
              f"|  flagged: delta > 0.15 AND Fisher z-test p < α")
        print(f"     A drifted pair means the MODEL's learned interaction between")
        print(f"     two features is no longer valid at inference time.")

        top_pairs = correlation_drift.get("top_drifted_pairs", [])
        drifted   = [p for p in top_pairs if p["drifted"]]

        if not drifted:
            print(f"     ✅ No significant pairwise correlation changes detected.")
        else:
            print(f"\n  {'Feature 1':<32} {'Feature 2':<32} {'r_train':>8} {'r_test':>8} "
                  f"{'|Δr|':>8} {'p-value':>10} {'Direction'}")
            print(f"  {'-'*32} {'-'*32} {'-'*8} {'-'*8} {'-'*8} {'-'*10} {'-'*12}")
            for p in drifted[:15]:
                print(f"  {p['feature_1']:<32} {p['feature_2']:<32} "
                      f"{p['r_train']:>8.4f} {p['r_test']:>8.4f} "
                      f"{p['delta']:>8.4f} {p['p_value']:>10.6f} {p['direction']}")

        unstable = correlation_drift.get("unstable_features", [])
        if unstable:
            print(f"\n     Most structurally unstable features "
                  f"(appear in most drifted pairs):")
            for feat, cnt in unstable[:5]:
                bar = "█" * cnt
                print(f"     {feat:<40} {cnt} drifted pairs  {bar}")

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

    # ── Mitigation analysis ──────────────────────────────────────────────────

    def print_mitigation_report(self, train_weights, mv_report: dict, drift_report: dict):
        print(f"\n{DIVIDER}")
        print("                    MITIGATION ANALYSIS (V2)")
        print(DIVIDER)
        self._print_weight_distribution(np.asarray(train_weights))
        self._print_concept_timeline(mv_report)
        self._print_drift_feature_interaction(drift_report, mv_report)
        print(f"\n{DIVIDER}")

    def _print_weight_distribution(self, w):
        n    = len(w)
        up   = int((w > 1.05).sum())
        down = int((w < 0.95).sum())
        neut = n - up - down

        print(f"\n  ⚖️   Sample Weight Distribution  ({n} training rows)")
        print(f"      Min  : {w.min():.4f}   Max  : {w.max():.4f}   "
              f"Mean : {w.mean():.4f}   Std  : {w.std():.4f}")
        print(f"      Upweighted   (> 1.05) : {up:>7} rows  ({100*up/n:.1f}%)"
              f"  — rows pulled closer to test distribution")
        print(f"      Neutral (0.95 – 1.05) : {neut:>7} rows  ({100*neut/n:.1f}%)")
        print(f"      Downweighted (< 0.95) : {down:>7} rows  ({100*down/n:.1f}%)"
              f"  — rows far from test distribution de-emphasised")

        pcts = [1, 5, 25, 50, 75, 95, 99]
        vals = [float(np.percentile(w, p)) for p in pcts]
        header = "   ".join(f"P{p:<4}" for p in pcts)
        values = "   ".join(f"{v:<6.4f}" for v in vals)
        print(f"\n      Percentiles:  {header}")
        print(f"                    {values}")

    def _print_concept_timeline(self, mv_report: dict):
        if not mv_report:
            print(f"\n  📈 Concept Drift Timeline: (no mv_report passed)")
            return
        concept = mv_report.get("concept", {})
        if not concept or "error" in concept:
            print(f"\n  📈 Concept Drift Timeline: (no data)")
            return

        month_auprc    = concept.get("month_auprc", {})
        avg_auprc      = concept.get("avg_auprc")
        drifted_months = concept.get("drifted_months", {})

        if not month_auprc or not avg_auprc or avg_auprc <= 0:
            print(f"\n  📈 Concept Drift Timeline: (insufficient data)")
            return

        print(f"\n  📈 Concept Drift Timeline  "
              f"(Month AUPRC → continuous sample weight applied)")
        print(f"      Avg AUPRC : {avg_auprc:.4f}   "
              f"Weight formula : clip(AUPRC_month / avg, 0.10, 2.00)")
        print(f"      Months with weight < 1.0 are downweighted.\n")

        print(f"  {'Month':<14} {'AUPRC':<12} {'Raw Ratio':<14} "
              f"{'Weight Applied':<18} {'Effect':<16} {'Concept Drift?'}")
        print(f"  {'-'*14} {'-'*12} {'-'*14} {'-'*18} {'-'*16} {'-'*14}")

        for month, auprc in sorted(month_auprc.items()):
            if math.isnan(auprc):
                print(f"  {month:<14} {'nan':<12} {'nan':<14} {'nan':<18}")
                continue
            ratio  = auprc / avg_auprc
            weight = float(np.clip(ratio, 0.1, 2.0))
            if weight > 1.05:
                effect = "upweighted ↑"
            elif weight < 0.95:
                effect = "downweighted ↓"
            else:
                effect = "neutral"
            flag = "DRIFT ⚠" if month in drifted_months else "ok"
            print(f"  {month:<14} {auprc:<12.4f} {ratio:<14.4f} "
                  f"{weight:<18.4f} {effect:<16} {flag}")

    def _print_drift_feature_interaction(self, drift_report: dict, mv_report: dict):
        if not drift_report or not mv_report:
            print(f"\n  🔀 Drift-Feature Interaction: (no data)")
            return

        top_drivers = mv_report.get("joint", {}).get("cbdt", {}).get("top_drift_drivers", [])

        if not top_drivers:
            print(f"\n  🔀 Drift-Feature Interaction: (no CBDT drivers available)")
            return

        print(f"\n  🔀 Drift-Feature Interaction  "
              f"(CBDT domain-classifier importance  ×  univariate PSI)")
        print(f"      Features that score high on BOTH axes are the most dangerous.\n")

        rows = []
        for feat, cbdt_imp in top_drivers:
            dr          = drift_report.get(feat, {})
            psi         = dr.get("psi", 0.0) or 0.0
            if math.isnan(psi):
                psi = 0.0
            interaction = cbdt_imp * (1.0 + psi)
            drifted     = dr.get("drift", False)
            severity    = dr.get("severity", "—")
            rows.append((feat, cbdt_imp, psi, interaction, drifted, severity))

        rows.sort(key=lambda x: x[3], reverse=True)

        print(f"  {'Feature':<42} {'CBDT Imp':<12} {'PSI':<10} "
              f"{'Interaction':<14} {'Drifted?':<10} {'Severity'}")
        print(f"  {'-'*42} {'-'*12} {'-'*10} {'-'*14} {'-'*10} {'-'*10}")

        for feat, cbdt_imp, psi, interaction, drifted, severity in rows[:15]:
            flag   = "YES ⚠" if drifted else "no"
            marker = " ★ HIGH RISK" if drifted and cbdt_imp > 0.05 else ""
            print(f"  {feat:<42} {cbdt_imp:<12.4f} {psi:<10.4f} "
                  f"{interaction:<14.4f} {flag:<10} {severity}{marker}")

        both = [(f, c, p, i) for f, c, p, i, d, _ in rows if d]
        print()
        if both:
            print(f"      ⚠  {len(both)} CBDT-important feature(s) also have univariate drift.")
        else:
            print(f"      ✅ No CBDT-important features overlap with univariate drift.")


# ─────────────────────────────────────────────────────────────────────────────
# 4. HACKATHON REPORTER
# ─────────────────────────────────────────────────────────────────────────────

class HackathonReporter(MultivariateReporter):
    """
    Produces clean, judge-readable console output matching the NAISC Singtel 2026 rubric.
    """

    # Column widths (inner content, excluding border spaces)
    _W_COL   = 20   # "Columns with Drift"
    _W_TYPE  = 13   # "Column Type"
    _W_DTYPE = 15   # "Drift Type"
    _W_DESC  = 48   # "Drift Description"
    _W_MIT   = 22   # "Drift Mitigation"

    def save_predictions(self, ids, probs, filepath="prediction.csv"):
        """Saves predictions with the exact column names required by the rules."""
        pd.DataFrame({
            "CustomerID":        ids,
            "probability_score": probs,
        }).to_csv(f"../{filepath}", index=False)
        print(f"📄 Predictions saved to: {filepath}")

    def print_final_hackathon_summary(self, drift_report, time_taken, auprc_train, auprc_test,
                                       mv_report=None):
        """
        Prints the three required sections in clean ASCII table format:
          1. Data Drift Detection & Mitigation Summary
          2. Runtime (in seconds)
          3. Model Performance Metrics
        """
        W, T, DT, D, M = self._W_COL, self._W_TYPE, self._W_DTYPE, self._W_DESC, self._W_MIT
        SEP = f"+{'-'*(W+2)}+{'-'*(T+2)}+{'-'*(DT+2)}+{'-'*(D+2)}+{'-'*(M+2)}+"

        # Pre-compute which features are CBDT top drivers (multivariate) and
        # which months have concept drift so we can label each row accurately
        cbdt_drivers = set()
        concept_drifted_flag = False
        if mv_report:
            top = mv_report.get("joint", {}).get("cbdt", {}).get("top_drift_drivers", [])
            cbdt_drivers = {feat for feat, _ in top}
            concept_drifted_flag = bool(mv_report.get("concept", {}).get("concept_drift_detected"))

        # ── 1. Drift table ────────────────────────────────────────────────────
        print("\n1. Data Drift Detection & Mitigation Summary")
        print(SEP)
        print(f"| {'Columns with Drift':<{W}} | {'Column Type':<{T}} | {'Drift Type':<{DT}} | "
              f"{'Drift Description':<{D}} | {'Drift Mitigation':<{M}} |")
        print(SEP)

        drifted = {c: v for c, v in drift_report.items() if v.get("drift")}

        if not drifted:
            print(f"| {'None':<{W}} | {'N/A':<{T}} | {'N/A':<{DT}} | "
                  f"{'No drift detected between train and test sets':<{D}} | {'None':<{M}} |")
        else:
            for col, info in drifted.items():
                col_name  = str(col)[:W].ljust(W)
                col_type  = self._get_col_type(info)[:T].ljust(T)
                drift_type = self._classify_drift_type(col, cbdt_drivers, concept_drifted_flag)
                drift_type = drift_type[:DT].ljust(DT)
                desc      = self._drift_description(info)[:D].ljust(D)
                mit       = self._mitigation_method(info)[:M].ljust(M)
                print(f"| {col_name} | {col_type} | {drift_type} | {desc} | {mit} |")

        print(SEP)

        # ── 1b. Monthly label & volume drift table ────────────────────────────
        if mv_report:
            self._print_monthly_drift_table(mv_report.get("target", {}))

        # ── 1c. Monthly feature importance drift ──────────────────────────────
        if mv_report:
            self._print_monthly_feature_importance_drift(mv_report)

        # ── 2. Runtime table ──────────────────────────────────────────────────
        print("\n2. Runtime (in seconds)")
        print("+----------------+")
        print("| Time Taken (s) |")
        print("+----------------+")
        print(f"| {time_taken:<14.1f} |")
        print("+----------------+")

        # ── 3. Performance table ──────────────────────────────────────────────
        print("\n3. Model Performance Metrics")
        print("+-----------+---------+")
        print("|           | AU-PRC  |")
        print("+-----------+---------+")
        print(f"| Train Set | {auprc_train:<7.3f} |")
        print("+-----------+---------+")
        print(f"| Test Set  | {auprc_test:<7.3f} |")
        print("+-----------+---------+\n")

    def _print_monthly_drift_table(self, target: dict):
        if not target or "error" in target:
            return

        month_rates   = target.get("month_rates",   {})
        month_counts  = target.get("month_counts",  {})
        deviations    = target.get("deviations",    {})
        count_devs    = target.get("count_deviations", {})
        flagged_label = target.get("flagged_months",        {})
        flagged_vol   = target.get("flagged_volume_months", {})
        overall       = target.get("overall_churn_rate",    float("nan"))
        avg_records   = target.get("avg_records_per_month", float("nan"))

        print(f"\n4. Monthly Label & Volume Drift")
        print(f"   Overall churn rate: {overall:.4f}  |  Avg records/month: {avg_records:.0f}")

        SEP = f"+{'-'*14}+{'-'*12}+{'-'*12}+{'-'*10}+{'-'*10}+{'-'*18}+"
        print(SEP)
        print(f"| {'Month':<12} | {'Churn Rate':<10} | {'Records':<10} | "
              f"{'Lbl Dev':<8} | {'Vol Dev':<8} | {'Flags':<16} |")
        print(SEP)

        for month in sorted(month_rates.keys()):
            rate      = month_rates.get(month, float("nan"))
            count     = month_counts.get(month, 0)
            lbl_dev   = deviations.get(month, 0.0)
            vol_dev   = count_devs.get(month, 0.0)
            flags     = []
            if month in flagged_label:
                flags.append("label ⚠")
            if month in flagged_vol:
                flags.append("volume ⚠")
            flag_str  = ", ".join(flags)
            print(f"| {month:<12} | {rate:<10.4f} | {count:<10} | "
                  f"{lbl_dev:<8.4f} | {vol_dev:<8.4f} | {flag_str:<16} |")

        print(SEP)

    def _print_monthly_feature_importance_drift(self, mv_report: dict):
        fi = (mv_report or {}).get("monthly_feature_importance", {})
        if not fi or "error" in fi:
            return

        monthly      = fi.get("monthly_importances", {})
        top_features = fi.get("top_features", [])
        if not monthly or not top_features:
            return

        months  = fi.get("ordered_months") or sorted(monthly.keys())
        FEAT_W  = 26
        MON_W   = 7

        header = f"\n5. Monthly Feature Importance Drift — Top {len(top_features)} Features"
        print(header)
        print("   (Normalised gain per month; 1.00 = highest-importance feature that month)\n")

        # Header row
        row = f"  {'Feature':<{FEAT_W}}"
        sep = f"  {'-' * FEAT_W}"
        for m in months:
            label = str(m)[:MON_W]
            row  += f" | {label:^{MON_W}}"
            sep  += f"-+-{'-' * MON_W}"
        print(row)
        print(sep)

        for feat in top_features:
            row = f"  {feat[:FEAT_W]:<{FEAT_W}}"
            for m in months:
                val = monthly.get(m, {}).get(feat, float("nan"))
                if val != val:
                    cell = f"{'nan':^{MON_W}}"
                else:
                    cell = f"{val:^{MON_W}.2f}"
                row += f" | {cell}"
            print(row)
        print()

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _classify_drift_type(self, col: str, cbdt_drivers: set, concept_drifted: bool) -> str:
        """
        Classifies what kind of drift a feature is experiencing:
          Covariate   — individual feature distribution shifted  (P(X) changed)
          Multivariate — feature is a key driver of joint distribution shift
          Concept     — feature drifted AND global concept drift detected (P(Y|X) changed)
        """
        if col in cbdt_drivers and concept_drifted:
            return "Concept+MV"
        if col in cbdt_drivers:
            return "Multivariate"
        if concept_drifted:
            return "Concept"
        return "Covariate"

    def _get_col_type(self, info: dict) -> str:
        if "wasserstein" in info:
            return "Numeric"
        if "tvd" in info or "new_category_ratio" in info:
            return "Categorical"
        return "Numeric" if "numeric" in str(info.get("type", "")).lower() else "Categorical"

    def _drift_description(self, info: dict) -> str:
        psi = float(info.get("psi", 0.0) or 0.0)

        if "wasserstein" in info:
            if psi >= 0.25:
                return f"Severely shifted in test set (PSI={psi:.3f})"
            if psi >= 0.10:
                return f"Moderately shifted in test set (PSI={psi:.3f})"
            return f"Mildly shifted in test set (PSI={psi:.3f})"

        if "tvd" in info:
            if info.get("majority_class_switch"):
                return "Dominant category changed (train vs test)"
            tvd = info.get("tvd", 0.0)
            return f"Category proportions shifted (TVD={tvd:.3f})"

        if "new_category_ratio" in info:
            ratio = info.get("new_category_ratio", 0.0)
            return f"New categories in test set (ratio={ratio:.3f})"

        severity = info.get("severity", "detected")
        return f"Distribution shifted in test set ({severity})"

    def _mitigation_method(self, info: dict) -> str:
        if "wasserstein" in info:
            return "Proximity Reweighting"
        return "Frequency Reweighting"
