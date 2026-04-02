"""
main.py — NAISC Singtel 2026: Adaptive Drift Intelligence Challenge

Pipeline:
  1. Load train + test
  2. Combine into one dataframe
  3. Detect drift (train vs test + temporal within train)
  4. Mitigate drift on the combined dataframe
  5. Split back into train and test
  6. Preprocess (fit on train, transform both)
  7. Train LightGBM with sample weights
  8. Evaluate + save outputs

Usage:
    python ./src/main.py --train_data_filepath <path> --test_data_filepath <path>
"""

import argparse
import time
import warnings

from data_loader     import DataLoader
from detection.DriftDetectorV1    import DriftDetectorV1
from mitigation.ZenMitigator2000 import ZenMitigator2000 as BaseDriftMitigator
from preprocessing.BasePreprocessor    import BasePreprocessor
from preprocessing.BasePreprocessor import Preprocessor
from trainer         import Trainer
from reporting.RobustReporter import RobustReporter

warnings.filterwarnings("ignore")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data_filepath", required=True)
    parser.add_argument("--test_data_filepath",  required=True)
    return parser.parse_args()


def main():
    args     = parse_args()
    reporter = RobustReporter()

    # ── 1. Load ────────────────────────────────────────────────────────────────
    t0 = time.time()
    print("\n📂 Loading data...")
    loader            = DataLoader(args.train_data_filepath, args.test_data_filepath)
    loader.load()
    test_ids          = loader.test_ids
    dataloading = time.time() - t0
    # ── 2. Combine ─────────────────────────────────────────────────────────────
    print("\n🔗 Combining train + test...")
    t0 = time.time()
    combined = loader.combine()
    combine = time.time() - t0
    # ── 3. Detect drift ────────────────────────────────────────────────────────
    print("\n🔍 Detecting drift...")
    t0       = time.time()
    detector = DriftDetectorV1(alpha=0.05)

    drift_report, temporal_report, train_month_similarity = detector.detect(combined, ignore_cols=DataLoader.DROP_COLS)
    drift_elapsed = time.time() - t0

    print(f"   Train vs test drift   : {len(detector.drifted_columns)} features")
    print(f"   Full timeline drift   : {len(detector.temporal_drifted_columns)} features")

    reporter.print_drift_summary(drift_report, temporal_report, train_month_similarity)

    # ── 4. Mitigate on combined ────────────────────────────────────────────────
    print("\n🛠️  Mitigating drift...")
    t0        = time.time()
    mitigator = BaseDriftMitigator()
    combined_corrected, sample_weights = mitigator.mitigate(
        combined,
        drift_report=drift_report,
        temporal_report=temporal_report,
        train_month_similarity=train_month_similarity,
    )
    mitigation_elapsed = time.time() - t0

    reporter.print_mitigation_summary(mitigator.mitigation_log)
    reporter.print_runtime(drift_elapsed, mitigation_elapsed)

    # ── 5. Split back ──────────────────────────────────────────────────────────
    print("✂️  Splitting back into train and test...")
    t0 = time.time()
    train_corrected, test_corrected = loader.split(combined_corrected)

    # Extract only the train sample weights (test rows not used in training)
    is_train_mask = (combined["__is_test__"] == 0).values
    train_weights = sample_weights[is_train_mask]
    weights = time.time() - t0
    print(f"   Train corrected : {train_corrected.shape}")
    print(f"   Test corrected  : {test_corrected.shape}")

    # ── 6. Preprocess ──────────────────────────────────────────────────────────
    print("⚙️  Preprocessing...")
    t0 = time.time()
    preprocessor             = Preprocessor()
    X_train, y_train, X_test = preprocessor.fit_transform(train_corrected, test_corrected)
    preprocessortime = time.time() - t0
    # ── 7. Train ───────────────────────────────────────────────────────────────
    print("🚀 Training LightGBM with drift-corrected sample weights...")

    t0 = time.time() 
    trainer = Trainer()
    trainer.train(X_train, y_train, sample_weights=train_weights, cat_feature_indices=preprocessor.cat_feature_indices)
    train = time.time() - t0
    # ── 7b. Iterative Pseudo-labeling ─────────────────────────────────────────
    HIGH_CONF    = 0.70
    LOW_CONF     = 0.30
    PSEUDO_W     = 1.0
    N_ROUNDS     = 3
    t0 = time.time()
    for round_i in range(1, N_ROUNDS + 1):
        test_probs_cur = trainer.predict_proba(X_test)
        pseudo_mask    = (test_probs_cur > HIGH_CONF) | (test_probs_cur < LOW_CONF)
        pseudo_labels  = (test_probs_cur[pseudo_mask] > HIGH_CONF).astype(int)
        X_pseudo       = X_test[pseudo_mask]
        print(f"🔁 Pseudo-label round {round_i}: {pseudo_mask.sum()} / {len(X_test)} rows "
              f"({pseudo_labels.sum()} churn, {(~pseudo_labels.astype(bool)).sum()} no-churn)")

        if pseudo_mask.sum() == 0:
            break

        import numpy as np
        X_train_aug    = np.vstack([X_train, X_pseudo])
        y_train_aug    = np.concatenate([y_train, pseudo_labels])
        pseudo_weights = np.full(pseudo_mask.sum(), PSEUDO_W)
        weights_aug    = np.concatenate([train_weights, pseudo_weights])

        trainer = Trainer()
        trainer.train(X_train_aug, y_train_aug, sample_weights=weights_aug, cat_feature_indices=preprocessor.cat_feature_indices)
    train = time.time() - t0
    # ── 8. Evaluate ────────────────────────────────────────────────────────────
    t0 = time.time()
    test_probs = trainer.predict_proba(X_test)

    if DataLoader.TARGET in test_corrected.columns:
        y_test     = (test_corrected[DataLoader.TARGET].str.strip().str.lower() == "yes").astype(int).values
        auprc_test = trainer.evaluate_test(X_test, y_test)
    else:
        auprc_test = trainer.auprc_train

    reporter.print_performance(trainer.auprc_train, auprc_test)
    evaluate = time.time() - t0
    # ── 9. Save outputs ────────────────────────────────────────────────────────
    trainer.save("model.joblib")
    reporter.save_predictions(test_ids, test_probs, "prediction.csv")
    print(dataloading+combine+ weights+ preprocessortime+ train+ evaluate)

    print("\n✅ Pipeline complete!\n")

    

if __name__ == "__main__":
    main()
