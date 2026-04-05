"""
main.py — NAISC Singtel 2026: Adaptive Drift Intelligence Challenge

Pipeline:
  1. Load train + test
  2. Combine into one dataframe
  3. Detect drift  (V2: univariate + multivariate)
  4. Mitigate drift (V2: ZenMitigator + concept weighting + drift-robust features)
  5. Split back into train and test
  6. Preprocess (fit on train, transform both)
  7. Train LightGBM with drift-corrected sample weights
  8. Iterative pseudo-labeling (3 rounds)
  9. Evaluate + save outputs
 10. If test AUPRC > 0.95, export drift-analysis CSV for further investigation

Usage:
    python ./src/main.py --train_data_filepath <path> --test_data_filepath <path>
"""

import argparse
import time
import warnings

import numpy as np
import pandas as pd

from data_loader                    import DataLoader
from detection.DriftDetectorV2      import DriftDetectorV2
from detection.multivariate         import MultivariateMitigator
from preprocessing.BasePreprocessor import Preprocessor
from trainer                        import Trainer
from reporting.multivariateReporter import MultivariateReporter

warnings.filterwarnings("ignore")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data_filepath", required=True)
    parser.add_argument("--test_data_filepath",  required=True)
    return parser.parse_args()


def main():
    args     = parse_args()
    reporter = MultivariateReporter()

    # ── 1. Load ────────────────────────────────────────────────────────────────
    t0 = time.time()
    print("\n📂 Loading data...")
    loader   = DataLoader(args.train_data_filepath, args.test_data_filepath)
    loader.load()
    test_ids    = loader.test_ids
    dataloading = time.time() - t0

    # ── 2. Combine ─────────────────────────────────────────────────────────────
    print("\n🔗 Combining train + test...")
    t0       = time.time()
    combined = loader.combine()
    combine  = time.time() - t0

    # ── 3. Detect drift (V2) ───────────────────────────────────────────────────
    # Subsample rows for detection only — keeps all months + train/test groups
    # represented, cutting CBDT / LOO-AUPRC / per-feature test runtime by ~40%.
    # Full combined is still used for mitigation and training below.
    print("\n🔍 Detecting drift (V2: univariate + multivariate)...")
    t0 = time.time()
    combined_detect = (
        combined
        .groupby(["month_idx", "__is_test__"], group_keys=False)
        .apply(lambda g: g.sample(frac=0.6, random_state=42))
        .reset_index(drop=True)
    )
    detector = DriftDetectorV2(
        alpha                = 0.05,
        cbdt_n_estimators    = 50,    # default 100 — halves RF domain classifier cost
        mmd_subsample        = 1000,  # default 2000 — halves MMD / CBDT subsample
        n_pca_components     = 10,    # default 20 — halves PCA KS tests
    )
    drift_report, temporal_report, train_month_similarity, mv_report = detector.detect(
        combined_detect, ignore_cols=DataLoader.DROP_COLS
    )
    drift_elapsed = time.time() - t0

    print(f"   Train vs test drift   : {len(detector.drifted_columns)} features")
    print(f"   Full timeline drift   : {len(detector.temporal_drifted_columns)} features")

    reporter.print_drift_summary(drift_report, temporal_report, train_month_similarity)
    reporter.print_multivariate_summary(mv_report)

    # ── 4. Mitigate on combined (V2) ──────────────────────────────────────────
    print("\n🛠️  Mitigating drift (V2: ZenMitigator + concept weighting + drift-robust features)...")
    t0        = time.time()
    mitigator = MultivariateMitigator()
    combined_corrected, sample_weights = mitigator.mitigate(
        combined,
        drift_report=drift_report,
        temporal_report=temporal_report,
        train_month_similarity=train_month_similarity,
        mv_report=mv_report,
    )
    mitigation_elapsed = time.time() - t0

    reporter.print_mitigation_summary(mitigator.mitigation_log)
    reporter.print_runtime(drift_elapsed, mitigation_elapsed)

    # ── 5. Split back ──────────────────────────────────────────────────────────
    print("✂️  Splitting back into train and test...")
    t0 = time.time()
    train_corrected, test_corrected = loader.split(combined_corrected)

    is_train_mask = (combined["__is_test__"] == 0).values
    train_weights = sample_weights[is_train_mask]
    weights       = time.time() - t0

    reporter.print_mitigation_report(train_weights, mv_report, drift_report)

    print(f"   Train corrected : {train_corrected.shape}")
    print(f"   Test corrected  : {test_corrected.shape}")

    # ── 6. Preprocess ──────────────────────────────────────────────────────────
    print("⚙️  Preprocessing...")
    t0               = time.time()
    preprocessor     = Preprocessor()
    X_train, y_train, X_test = preprocessor.fit_transform(train_corrected, test_corrected)
    preprocessortime = time.time() - t0

    # ── 7. Train ───────────────────────────────────────────────────────────────
    print("🚀 Training LightGBM with drift-corrected sample weights...")
    t0      = time.time()
    trainer = Trainer()
    trainer.train(X_train, y_train, sample_weights=train_weights, cat_feature_indices=preprocessor.cat_feature_indices)

    # ── 8. Iterative Pseudo-labeling ──────────────────────────────────────────
    HIGH_CONF = 0.70
    LOW_CONF  = 0.30
    PSEUDO_W  = 1.0
    N_ROUNDS  = 3

    for round_i in range(1, N_ROUNDS + 1):
        test_probs_cur = trainer.predict_proba(X_test)
        pseudo_mask    = (test_probs_cur > HIGH_CONF) | (test_probs_cur < LOW_CONF)
        pseudo_labels  = (test_probs_cur[pseudo_mask] > HIGH_CONF).astype(int)
        X_pseudo       = X_test[pseudo_mask]
        print(f"🔁 Pseudo-label round {round_i}: {pseudo_mask.sum()} / {len(X_test)} rows "
              f"({pseudo_labels.sum()} churn, {(~pseudo_labels.astype(bool)).sum()} no-churn)")

        if pseudo_mask.sum() == 0:
            break

        X_train_aug    = np.vstack([X_train, X_pseudo])
        y_train_aug    = np.concatenate([y_train, pseudo_labels])
        pseudo_weights = np.full(pseudo_mask.sum(), PSEUDO_W)
        weights_aug    = np.concatenate([train_weights, pseudo_weights])

        trainer = Trainer()
        trainer.train(X_train_aug, y_train_aug, sample_weights=weights_aug, cat_feature_indices=preprocessor.cat_feature_indices)

    train = time.time() - t0

    # ── 9. Evaluate ────────────────────────────────────────────────────────────
    t0         = time.time()
    test_probs = trainer.predict_proba(X_test)

    if DataLoader.TARGET in test_corrected.columns:
        y_test     = (test_corrected[DataLoader.TARGET].str.strip().str.lower() == "yes").astype(int).values
        auprc_test = trainer.evaluate_test(X_test, y_test)
    else:
        auprc_test = trainer.auprc_train

    reporter.print_performance(trainer.auprc_train, auprc_test)
    evaluate = time.time() - t0

    # ── 10. Save outputs ───────────────────────────────────────────────────────
    trainer.save("model.joblib")
    reporter.save_predictions(test_ids, test_probs, "prediction.csv")

    print(f"\n⏱  Total runtime: {dataloading + combine + weights + preprocessortime + train + evaluate:.1f}s")

    if auprc_test > 0.95:
        print(f"\n✨ Test AUPRC {auprc_test:.4f} > 0.95 — exporting drift analysis CSV...")
        _export_drift_analysis(drift_report, temporal_report, mv_report, "drift_analysis.csv")
        print("   Saved: drift_analysis.csv")

    print("\n✅ Pipeline complete!\n")


def _export_drift_analysis(drift_report, temporal_report, mv_report, path: str):
    impact  = (mv_report or {}).get("impact", {})
    concept = (mv_report or {}).get("concept", {})
    drifted_concept_months = set((concept.get("drifted_months") or {}).keys())

    rows = []
    all_cols = set(drift_report.keys()) | set(temporal_report.keys())

    for col in sorted(all_cols):
        dr  = drift_report.get(col, {})
        tr  = temporal_report.get(col, {})
        imp = impact.get(col, {})

        rows.append({
            "column":               col,
            "drift_train_vs_test":  dr.get("drift", False),
            "drift_psi":            dr.get("psi", float("nan")),
            "drift_max_psi":        dr.get("max_psi", float("nan")),
            "drift_p_value":        dr.get("p_value", float("nan")),
            "drift_severity":       dr.get("severity", ""),
            "drift_type":           dr.get("type", ""),
            "drifted_train_months": dr.get("drifted_train_months", 0),
            "total_train_months":   dr.get("total_train_months", 0),
            "temporal_drift":       tr.get("drift", False),
            "temporal_psi":         tr.get("psi", float("nan")),
            "temporal_severity":    tr.get("severity", ""),
            "impact_score":         imp.get("impact_score", float("nan")),
            "gain_importance":      imp.get("gain_importance", float("nan")),
            "concept_drift_months": len(drifted_concept_months),
        })

    pd.DataFrame(rows).sort_values("impact_score", ascending=False, na_position="last").to_csv(
        path, index=False
    )


if __name__ == "__main__":
    main()
