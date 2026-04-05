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
        self._print_feature_tests(mv_report.get("feature_tests", {}))
        self._print_impact(mv_report.get("impact", {}))
        self._print_concept(mv_report.get("concept", {}))
        self._print_correlation_drift(mv_report.get("correlation_drift", {}))
        self._print_ood(mv_report.get("ood", {}))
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
        print(f"\n  📆 Temporal Multivariate (leave-one-out: each month vs all other train months)  "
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
        print(f"     Recommended test auto-selected by distribution shape — "
              f"see 'Rec' column")

        if not drifted:
            print("     ✅ No features flagged by per-feature multi-test.")
            return

        # ── Summary table: drifted features ──────────────────────────────────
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

        # ── Detailed breakdown: top 10 drifted ───────────────────────────────
        print(f"\n  Detailed test results for top drifted features:")
        for col, v in ranked[:10]:
            print(f"\n  ▸ {col}  [{v['col_type']}]  dist={v.get('distribution_type','?')}  "
                  f"recommended={v.get('recommended_test','?')}")
            print(f"    Rationale: {v.get('rec_rationale','')}")

            tests = v.get("tests", {})

            # p-value tests
            pval_tests = {k: t for k, t in tests.items() if "p_value" in t}
            if pval_tests:
                print(f"    {'Test':<20} {'Statistic':>12} {'p-value':>12} {'α=0.05':>8} {'Note'}")
                print(f"    {'-'*20} {'-'*12} {'-'*12} {'-'*8} {'-'*35}")
                for tname, t in pval_tests.items():
                    flag = "DRIFT ⚠" if t["drifted"] else "ok"
                    marker = " ◄ RECOMMENDED" if tname == v.get("recommended_test") else ""
                    print(f"    {tname:<20} {t['statistic']:>12.4f} {t['p_value']:>12.6f} "
                          f"{flag:>8}  {t.get('note','')[:35]}{marker}")

            # distance metrics
            dist_tests = {k: t for k, t in tests.items() if "score" in t}
            if dist_tests:
                print(f"    {'Metric':<20} {'Score':>12} {'Drifted?':>12}")
                print(f"    {'-'*20} {'-'*12} {'-'*12}")
                for tname, t in dist_tests.items():
                    flag = "DRIFT ⚠" if t["drifted"] else "ok"
                    print(f"    {tname:<20} {t['score']:>12.4f} {flag:>12}  {t.get('note','')[:45]}")

            # new categories (categorical only)
            if "new_categories" in tests:
                nc = tests["new_categories"]
                if nc["count"] > 0:
                    print(f"    New categories ({nc['count']}): {nc['categories']}")

            # summary stats (numeric only)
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

    # ── Section: OOD Detection ───────────────────────────────────────────────

    def _print_ood(self, ood: dict):
        if not ood:
            print(f"\n  🚨 OOD Detection: (no data)")
            return
        if "error" in ood:
            print(f"\n  🚨 OOD Detection: {ood['error']}")
            return

        iso      = ood.get("isolation_forest", {})
        mahal    = ood.get("mahalanobis", {})
        severity = iso.get("severity", "unknown")
        detected = iso.get("ood_detected", False)
        flag     = f"OOD DETECTED ⚠  [{severity.upper()} severity]" if detected else "within normal range"

        print(f"\n  🚨 Out-of-Distribution Detection — {flag}")
        print(f"     {ood.get('n_train','?')} train rows  |  {ood.get('n_test','?')} test rows  "
              f"|  {ood.get('n_features','?')} numeric features")
        print(f"     OOD = test row whose feature values fall outside the training distribution.")
        print(f"     High OOD rate → model is extrapolating, not interpolating.\n")

        # Isolation Forest
        print(f"  {'Method':<22} {'OOD Rate (test)':<18} {'Train baseline':<18} {'Severity'}")
        print(f"  {'-'*22} {'-'*18} {'-'*18} {'-'*10}")
        print(f"  {'Isolation Forest':<22} {iso.get('ood_rate_test', 0):<18.1%} "
              f"{iso.get('ood_rate_train', 0):<18.1%} {severity}")

        if "ood_rate" in mahal:
            print(f"  {'Mahalanobis':<22} {mahal.get('ood_rate', 0):<18.1%} "
                  f"{'(p95 threshold)':<18} {'—'}")
        elif "error" in mahal:
            print(f"  {'Mahalanobis':<22} {mahal['error']}")

        # Top OOD-driving features
        top_feats = ood.get("top_ood_features", [])
        if top_feats:
            print(f"\n     Top features driving OOD scores "
                  f"(permutation importance on Isolation Forest):")
            print(f"     {'Feature':<42} {'OOD Contribution'}")
            print(f"     {'-'*42} {'-'*18}")
            for feat, imp in top_feats[:8]:
                bar  = "█" * max(1, round(imp * 200))
                sign = "+" if imp >= 0 else ""
                print(f"     {feat:<42} {sign}{imp:.4f}  {bar}")

        # Per-month OOD rates
        month_ood = ood.get("month_ood_rates", {})
        if month_ood:
            print(f"\n     OOD rate per test month:")
            print(f"     {'Month':<14} {'OOD Rate':<12} {'Bar'}")
            print(f"     {'-'*14} {'-'*12} {'-'*20}")
            for month, rate in sorted(month_ood.items()):
                bar  = "█" * max(1, round(rate * 40))
                flag = " ⚠" if rate > 0.15 else ""
                print(f"     {month:<14} {rate:<12.1%} {bar}{flag}")

    # ── Section: Drift trajectory ────────────────────────────────────────────

    def _print_drift_trajectory(self, drift_trajectory: dict):
        if not drift_trajectory:
            print(f"\n  📉 Drift Trajectory: (no data)")
            return
        if "error" in drift_trajectory:
            print(f"\n  📉 Drift Trajectory: {drift_trajectory['error']}")
            return

        counts  = drift_trajectory.get("trajectory_counts", {})
        n_total = drift_trajectory.get("n_features_analysed", 0)
        features = drift_trajectory.get("features", {})

        print(f"\n  📉 Drift Trajectory — HOW each feature drifted over time")
        print(f"     {n_total} features analysed  |  PSI computed per month vs test distribution")
        print(f"     Trajectory type explains the PATTERN of drift — changes what mitigation works best:\n")
        print(f"     monotonic_increase → model going stale (recency weighting helps)")
        print(f"     sudden_jump        → event-driven shift in one month (consider dropping that month)")
        print(f"     oscillating        → seasonal pattern (month_sin/cos features handle this)")
        print(f"     stable             → safe feature, no mitigation needed")
        print(f"     gradual_mixed      → irregular drift, general reweighting applies\n")

        # Summary counts
        traj_order = ["monotonic_increase", "sudden_jump", "oscillating",
                      "gradual_mixed", "monotonic_decrease", "stable"]
        print(f"  {'Trajectory':<22} {'Count':>8} {'Bar'}")
        print(f"  {'-'*22} {'-'*8} {'-'*25}")
        for t in traj_order:
            cnt = counts.get(t, 0)
            if cnt == 0:
                continue
            bar = "█" * cnt
            print(f"  {t:<22} {cnt:>8}  {bar}")

        # Detail table — non-stable features ranked by max PSI
        drifted = {
            c: v for c, v in features.items()
            if v["trajectory"] != "stable" and v["max_psi"] > 0.05
        }
        if not drifted:
            print(f"\n     ✅ All features show stable PSI trajectories.")
            return

        ranked = sorted(drifted.items(), key=lambda x: x[1]["max_psi"], reverse=True)

        print(f"\n  {'Feature':<38} {'Trajectory':<22} {'Max PSI':<10} "
              f"{'Mean PSI':<10} {'Slope':<10} {'Trend p'}")
        print(f"  {'-'*38} {'-'*22} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
        for col, v in ranked[:20]:
            slope_s = f"{v['trend_slope']:+.5f}"
            print(f"  {col:<38} {v['trajectory']:<22} {v['max_psi']:<10.4f} "
                  f"{v['mean_psi']:<10.4f} {slope_s:<10} {v['trend_p_value']:<10.6f}")

        # PSI timeline for top 5 most drifted features
        print(f"\n  PSI timeline (top 5 by max PSI):")
        for col, v in ranked[:5]:
            series = v["psi_series"]
            vals   = "  ".join(f"{m}:{p:.3f}" for m, p in series.items())
            print(f"  ▸ {col[:35]:<35} [{v['trajectory']}]")
            print(f"    {vals}")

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

    # ── New public method: mitigation analysis (sections #2, #3, #4) ────────

    def print_mitigation_report(
        self,
        train_weights,
        mv_report: dict,
        drift_report: dict,
    ):
        """
        Print the three mitigation-focused report sections:
          #2  Sample weight distribution — proves mitigation changed something
          #3  Concept drift timeline     — month AUPRC + weight actually applied
          #4  Drift-feature interaction  — CBDT importance × univariate PSI
        """
        import numpy as np  # local import keeps module-level clean

        print(f"\n{DIVIDER}")
        print("                    MITIGATION ANALYSIS (V2)")
        print(DIVIDER)
        self._print_weight_distribution(np.asarray(train_weights))
        self._print_concept_timeline(mv_report)
        self._print_drift_feature_interaction(drift_report, mv_report)
        print(f"\n{DIVIDER}")

    # ── Section #2: Sample weight distribution ───────────────────────────────

    def _print_weight_distribution(self, w):
        import numpy as np

        n    = len(w)
        up   = int((w > 1.05).sum())
        down = int((w < 0.95).sum())
        neut = n - up - down

        print(f"\n  ⚖️   Sample Weight Distribution  ({n} training rows)")
        print(f"      Min  : {w.min():.4f}   Max  : {w.max():.4f}   "
              f"Mean : {w.mean():.4f}   Std  : {w.std():.4f}")
        print(f"      Upweighted   (> 1.05) : {up:>7} rows  ({100*up/n:.1f}%)"
              f"  — ZenMitigator pulled these closer to test distribution")
        print(f"      Neutral (0.95 – 1.05) : {neut:>7} rows  ({100*neut/n:.1f}%)")
        print(f"      Downweighted (< 0.95) : {down:>7} rows  ({100*down/n:.1f}%)"
              f"  — rows far from test distribution de-emphasised")

        pcts = [1, 5, 25, 50, 75, 95, 99]
        vals = [float(v) for v in (w * 1.0).flatten().__class__
                ] if False else [float(np.percentile(w, p)) for p in pcts]
        header = "   ".join(f"P{p:<4}" for p in pcts)
        values = "   ".join(f"{v:<6.4f}" for v in vals)
        print(f"\n      Percentiles:  {header}")
        print(f"                    {values}")

    # ── Section #3: Concept drift timeline ───────────────────────────────────

    def _print_concept_timeline(self, mv_report: dict):
        import numpy as np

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
        print(f"      Months with weight < 1.0 are downweighted — model saw them "
              f"as less reliable signal for P(Y|X).\n")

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

    # ── Section #4: Drift-feature interaction ────────────────────────────────

    def _print_drift_feature_interaction(
        self, drift_report: dict, mv_report: dict
    ):
        if not drift_report or not mv_report:
            print(f"\n  🔀 Drift-Feature Interaction: (no data)")
            return

        joint       = mv_report.get("joint", {})
        cbdt        = joint.get("cbdt", {})
        top_drivers = cbdt.get("top_drift_drivers", [])

        if not top_drivers:
            print(f"\n  🔀 Drift-Feature Interaction: (no CBDT drivers available)")
            return

        print(f"\n  🔀 Drift-Feature Interaction  "
              f"(CBDT domain-classifier importance  ×  univariate PSI)")
        print(f"      Features that score high on BOTH axes are the most dangerous:")
        print(f"      high PSI  = the feature distribution shifted between train and test")
        print(f"      high CBDT = the model relies on this feature to separate domains")
        print(f"      Together  = model trained on a feature that looks different at inference.\n")

        rows = []
        for feat, cbdt_imp in top_drivers:
            dr       = drift_report.get(feat, {})
            psi      = dr.get("psi", 0.0) or 0.0
            if math.isnan(psi):
                psi = 0.0
            # Interaction score: CBDT importance scaled by (1 + PSI)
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
            print(f"         V2 mitigates these via within-month z-scores and PSI-anchor ratio features.")
        else:
            print(f"      ✅ No CBDT-important features overlap with univariate drift — "
                  f"joint distribution shifts are structural, not feature-level.")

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
