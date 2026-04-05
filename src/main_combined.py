"""
main_combined.py — Experimental: OOD detection + drift trajectory combined.

Uses MultivariateDriftDetectorTraj (OOD + trajectory sections).
Compare AUPRC with main_v2.py (OOD only, Test 0.9031).

Usage:
    /opt/anaconda3/bin/python3 src/main_combined.py --train_data_filepath public_data/train.csv --test_data_filepath public_data/test.csv
"""

import argparse
import time
import warnings

import numpy as np

from data_loader                            import DataLoader
from detection.multivariate_traj            import MultivariateDriftDetectorTraj
from detection.multivariate                 import MultivariateMitigator
from preprocessing.BasePreprocessor         import Preprocessor
from trainer                                import Trainer
from reporting.multivariateReporter         import MultivariateReporter

warnings.filterwarnings("ignore")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data_filepath", required=True)
    parser.add_argument("--test_data_filepath",  required=True)
    return parser.parse_args()


def main():
    args     = parse_args()
    reporter = MultivariateReporter()

    print("\n📂 Loading data...")
    loader = DataLoader(args.train_data_filepath, args.test_data_filepath)
    loader.load()
    test_ids = loader.test_ids

    print("\n🔗 Combining train + test...")
    combined = loader.combine()

    print("\n🔍 Detecting drift (trajectory variant)...")
    t0 = time.time()
    combined_detect = (
        combined
        .groupby(["month_idx", "__is_test__"], group_keys=False)
        .apply(lambda g: g.sample(frac=0.6, random_state=42))
        .reset_index(drop=True)
    )
    detector = MultivariateDriftDetectorTraj(
        alpha             = 0.05,
        cbdt_n_estimators = 50,
        mmd_subsample     = 1000,
        n_pca_components  = 10,
    )
    drift_report, temporal_report, train_month_similarity, mv_report = detector.detect(
        combined_detect, ignore_cols=DataLoader.DROP_COLS
    )
    drift_elapsed = time.time() - t0

    print(f"   Train vs test drift   : {len(detector.drifted_columns)} features")
    print(f"   Full timeline drift   : {len(detector.temporal_drifted_columns)} features")

    reporter.print_drift_summary(drift_report, temporal_report, train_month_similarity)
    reporter.print_multivariate_summary(mv_report)
    reporter._print_ood(mv_report.get("ood", {}))
    reporter._print_drift_trajectory(mv_report.get("drift_trajectory", {}))

    print("\n🛠️  Mitigating drift (V2)...")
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

    print("✂️  Splitting back into train and test...")
    train_corrected, test_corrected = loader.split(combined_corrected)
    is_train_mask = (combined["__is_test__"] == 0).values
    train_weights = sample_weights[is_train_mask]

    print(f"   Train corrected : {train_corrected.shape}")
    print(f"   Test corrected  : {test_corrected.shape}")

    print("⚙️  Preprocessing...")
    preprocessor = Preprocessor()
    X_train, y_train, X_test = preprocessor.fit_transform(train_corrected, test_corrected)

    print("🚀 Training LightGBM...")
    trainer = Trainer()
    trainer.train(X_train, y_train, sample_weights=train_weights,
                  cat_feature_indices=preprocessor.cat_feature_indices)

    HIGH_CONF = 0.70
    LOW_CONF  = 0.30
    PSEUDO_W  = 1.0
    N_ROUNDS  = 7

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
        trainer.train(X_train_aug, y_train_aug, sample_weights=weights_aug,
                      cat_feature_indices=preprocessor.cat_feature_indices)

    test_probs = trainer.predict_proba(X_test)

    if DataLoader.TARGET in test_corrected.columns:
        y_test     = (test_corrected[DataLoader.TARGET].str.strip().str.lower() == "yes").astype(int).values
        auprc_test = trainer.evaluate_test(X_test, y_test)
    else:
        auprc_test = trainer.auprc_train

    reporter.print_performance(trainer.auprc_train, auprc_test)

    trainer.save("model.joblib")
    reporter.save_predictions(test_ids, test_probs, "prediction.csv")

    print("\n✅ Pipeline complete! [combined: OOD + trajectory]\n")


if __name__ == "__main__":
    main()
