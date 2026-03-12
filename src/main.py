"""
main.py — NAISC Singtel 2026: Adaptive Drift Intelligence Challenge
Entry point that orchestrates the full pipeline.

Usage:
    python ./src/main.py --train_data_filepath <path> --test_data_filepath <path>
"""

import argparse
import time
import warnings

from data_loader     import DataLoader
from drift_detector  import DriftDetector
from drift_mitigator import DriftMitigator
from preprocessor    import Preprocessor
from trainer         import Trainer
from reporter        import Reporter

warnings.filterwarnings("ignore")


def parse_args():
    parser = argparse.ArgumentParser(description="NAISC 2026 Drift Pipeline")
    parser.add_argument("--train_data_filepath", required=True, help="Path to training CSV")
    parser.add_argument("--test_data_filepath",  required=True, help="Path to test CSV")
    return parser.parse_args()


def main():
    args     = parse_args()
    reporter = Reporter()

    # ── 1. Load data ───────────────────────────────────────────────────────────
    print("\n📂 Loading data...")
    loader            = DataLoader(args.train_data_filepath, args.test_data_filepath)
    train_df, test_df = loader.load()
    test_ids          = loader.test_ids

    # ── 2. Drift detection + mitigation ───────────────────────────────────────
    print("\n🔍 Detecting drift...")
    drift_start = time.time()

    detector     = DriftDetector(alpha=0.05)
    drift_report = detector.detect(train_df, test_df, ignore_cols=DataLoader.DROP_COLS)

    print("🛠️  Mitigating drift...")
    mitigator                         = DriftMitigator()
    train_df_mitigated, sample_weights = mitigator.mitigate(train_df, test_df, drift_report)

    drift_elapsed = time.time() - drift_start

    # ── 3. Print drift summary + runtime ──────────────────────────────────────
    reporter.print_drift_summary(drift_report, mitigator.mitigation_log)
    reporter.print_runtime(drift_elapsed)

    # ── 4. Preprocess ─────────────────────────────────────────────────────────
    print("⚙️  Preprocessing...")
    preprocessor          = Preprocessor()
    X_train, y_train, X_test = preprocessor.fit_transform(train_df_mitigated, test_df)

    # ── 5. Train ───────────────────────────────────────────────────────────────
    print("🚀 Training LightGBM...")
    trainer = Trainer()
    trainer.train(X_train, y_train, sample_weights=sample_weights)

    # ── 6. Predict + evaluate ─────────────────────────────────────────────────
    test_probs = trainer.predict_proba(X_test)

    # Evaluate on test set if labels are available
    if DataLoader.TARGET in test_df.columns:
        import numpy as np
        y_test = (test_df[DataLoader.TARGET].str.strip().str.lower() == "yes").astype(int).values
        trainer.evaluate_test(X_test, y_test)
        auprc_test = trainer.auprc_test
    else:
        auprc_test = trainer.auprc_train  # fallback

    reporter.print_performance(trainer.auprc_train, auprc_test)

    # ── 7. Save outputs ───────────────────────────────────────────────────────
    trainer.save("model.joblib")
    reporter.save_predictions(test_ids, test_probs, "prediction.csv")

    print("\n✅ Pipeline complete!\n")


if __name__ == "__main__":
    main()
