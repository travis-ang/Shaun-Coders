"""
main.py — NAISC Singtel 2026: Adaptive Drift Intelligence Challenge

Pipeline:
  1. Load train + test
  2. Combine into one dataframe
  3. Detect drift  (V2: univariate + multivariate — KS / Chi-Square / CBDT / MMD / PCA)
  4. Mitigate drift (MultivariateMitigator: CBDT density-ratio + proximity + temporal reweighting)
  5. Split back into train and test
  6. Preprocess (fit on train, transform both)
  7. Train LightGBM with drift-corrected sample weights
  8. Iterative pseudo-labeling (configurable strategy)
  9. Evaluate + save outputs

Pseudo-labeling strategies (--strategy):
  baseline     — HIGH=0.70, LOW=0.30, flat weight 1.0, 7 rounds
  asymmetric   — lower churn threshold (minority class gets more pseudo labels)
  conf_weight  — pseudo sample weight = predicted probability
  curriculum   — thresholds tighten → loosen across rounds
  more_rounds  — 10 rounds, same thresholds as baseline

Usage:
    python ./src/main.py --train_data_filepath <path> --test_data_filepath <path>
    python ./src/main.py --train_data_filepath <path> --test_data_filepath <path> --strategy asymmetric
"""

import argparse
import time
import warnings

import numpy as np

from data_loader                        import DataLoader
from detection.DriftDetectorV2          import DriftDetectorV2
from mitigation.MultivariateMitigatorV2  import MultivariateMitigatorV2
from preprocessing.BasePreprocessor     import Preprocessor
from trainer                            import Trainer
from reporting.multivariateReporter     import MultivariateReporter

warnings.filterwarnings("ignore")

# ── Pseudo-labeling strategy definitions ──────────────────────────────────────

STRATEGIES = {
    "baseline": {
        "description": "HIGH=0.70, LOW=0.30, flat weight 1.0, 7 rounds (tuned default)",
        "high_conf":   0.70,
        "low_conf":    0.30,
        "pseudo_w":    1.0,
        "n_rounds":    7,
        "mode":        "standard",
    },
    "asymmetric": {
        "description": "Lower churn threshold (minority class gets more pseudo labels)",
        "churn_conf":    0.60,
        "no_churn_conf": 0.15,
        "pseudo_w":      1.0,
        "n_rounds":      7,
        "mode":          "asymmetric",
    },
    "conf_weight": {
        "description": "Pseudo sample weight = predicted probability (not flat 1.0)",
        "high_conf":   0.70,
        "low_conf":    0.30,
        "n_rounds":    7,
        "mode":        "conf_weight",
    },
    "curriculum": {
        "description": "Start strict (0.85/0.15), relax each round to (0.70/0.30)",
        "round_thresholds": [
            (0.85, 0.15),
            (0.78, 0.22),
            (0.70, 0.30),
            (0.70, 0.30),
            (0.70, 0.30),
            (0.70, 0.30),
            (0.70, 0.30),
        ],
        "pseudo_w":    1.0,
        "n_rounds":    7,
        "mode":        "curriculum",
    },
    "more_rounds": {
        "description": "10 rounds, same thresholds as baseline",
        "high_conf":   0.70,
        "low_conf":    0.30,
        "pseudo_w":    1.0,
        "n_rounds":    10,
        "mode":        "standard",
    },
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data_filepath", required=True)
    parser.add_argument("--test_data_filepath",  required=True)
    parser.add_argument(
        "--strategy",
        choices=list(STRATEGIES.keys()),
        default="baseline",
        help="Pseudo-labeling strategy (default: baseline)",
    )
    return parser.parse_args()


def pseudo_label_round(trainer, X_train, y_train, X_test, train_weights, cfg, round_i):
    """Run one pseudo-labeling round. Returns (X_aug, y_aug, w_aug, n) or None."""
    probs = trainer.predict_proba(X_test)
    mode  = cfg["mode"]

    if mode == "asymmetric":
        churn_mask    = probs > cfg["churn_conf"]
        no_churn_mask = probs < cfg["no_churn_conf"]
        pseudo_mask   = churn_mask | no_churn_mask
        pseudo_labels = churn_mask[pseudo_mask].astype(int)
        pseudo_w      = np.full(pseudo_mask.sum(), cfg["pseudo_w"])

    elif mode == "conf_weight":
        pseudo_mask   = (probs > cfg["high_conf"]) | (probs < cfg["low_conf"])
        pseudo_labels = (probs[pseudo_mask] > cfg["high_conf"]).astype(int)
        pseudo_w      = np.abs(probs[pseudo_mask] - 0.5) * 2.0

    elif mode == "curriculum":
        high_conf, low_conf = cfg["round_thresholds"][round_i - 1]
        pseudo_mask   = (probs > high_conf) | (probs < low_conf)
        pseudo_labels = (probs[pseudo_mask] > high_conf).astype(int)
        pseudo_w      = np.full(pseudo_mask.sum(), cfg["pseudo_w"])

    else:  # standard
        pseudo_mask   = (probs > cfg["high_conf"]) | (probs < cfg["low_conf"])
        pseudo_labels = (probs[pseudo_mask] > cfg["high_conf"]).astype(int)
        pseudo_w      = np.full(pseudo_mask.sum(), cfg["pseudo_w"])

    n = int(pseudo_mask.sum())
    print(f"🔁 Round {round_i}: {n} / {len(X_test)} pseudo rows "
          f"({int(pseudo_labels.sum())} churn, {int((pseudo_labels == 0).sum())} no-churn)")

    if n == 0:
        return None

    return (
        np.vstack([X_train, X_test[pseudo_mask]]),
        np.concatenate([y_train, pseudo_labels]),
        np.concatenate([train_weights, pseudo_w]),
        n,
    )


def main():
    args     = parse_args()
    cfg      = STRATEGIES[args.strategy]
    reporter = MultivariateReporter()

    print(f"\n🧪 Strategy: {args.strategy} — {cfg['description']}")

    # ── 1. Load ────────────────────────────────────────────────────────────────
    print("\n📂 Loading data...")
    t0          = time.time()
    loader      = DataLoader(args.train_data_filepath, args.test_data_filepath)
    loader.load()
    test_ids    = loader.test_ids
    t_load      = time.time() - t0

    # ── 2. Combine ─────────────────────────────────────────────────────────────
    print("\n🔗 Combining train + test...")
    combined = loader.combine()

    # ── 3. Detect drift (V2) ───────────────────────────────────────────────────
    print("\n🔍 Detecting drift (V2: univariate + multivariate)...")
    t0 = time.time()
    combined_detect = combined.sample(frac=0.6, random_state=42).reset_index(drop=True)
    detector = DriftDetectorV2(alpha=0.05)
    drift_report, temporal_report, train_month_similarity, mv_report = detector.detect(
        combined_detect, ignore_cols=DataLoader.DROP_COLS
    )
    t_drift = time.time() - t0

    print(f"   Train vs test drift   : {len(detector.drifted_columns)} features")
    print(f"   Full timeline drift   : {len(detector.temporal_drifted_columns)} features")

    reporter.print_drift_summary(drift_report, temporal_report, train_month_similarity)
    reporter.print_multivariate_summary(mv_report)

    # ── 4. Mitigate ────────────────────────────────────────────────────────────
    print("\n🛠️  Mitigating drift (MultivariateMitigator)...")
    t0        = time.time()
    mitigator = MultivariateMitigatorV2()
    combined_corrected, sample_weights = mitigator.mitigate(
        combined,
        drift_report=drift_report,
        temporal_report=temporal_report,
        train_month_similarity=train_month_similarity,
        mv_report=mv_report,
    )
    t_mitigate = time.time() - t0

    reporter.print_mitigation_summary(mitigator.mitigation_log)
    reporter.print_runtime(t_drift, t_mitigate)

    # ── 5. Split back ──────────────────────────────────────────────────────────
    print("✂️  Splitting back into train and test...")
    train_corrected, test_corrected = loader.split(combined_corrected)
    is_train_mask = (combined["__is_test__"] == 0).values
    train_weights = sample_weights[is_train_mask]

    print(f"   Train corrected : {train_corrected.shape}")
    print(f"   Test corrected  : {test_corrected.shape}")

    # ── 6. Preprocess ──────────────────────────────────────────────────────────
    print("⚙️  Preprocessing...")
    t0               = time.time()
    preprocessor     = Preprocessor()
    X_train, y_train, X_test = preprocessor.fit_transform(train_corrected, test_corrected)
    t_preprocess     = time.time() - t0

    # ── 7. Train ───────────────────────────────────────────────────────────────
    print("🚀 Training LightGBM with drift-corrected sample weights...")
    t0      = time.time()
    trainer = Trainer()
    trainer.train(X_train, y_train, sample_weights=train_weights, cat_feature_indices=preprocessor.cat_feature_indices)

    # ── 8. Pseudo-labeling ─────────────────────────────────────────────────────
    print(f"\n🔁 Pseudo-labeling ({cfg['n_rounds']} rounds, strategy={args.strategy})...")
    for round_i in range(1, cfg["n_rounds"] + 1):
        result = pseudo_label_round(trainer, X_train, y_train, X_test, train_weights, cfg, round_i)
        if result is None:
            print("   No pseudo labels selected — stopping early.")
            break
        X_aug, y_aug, w_aug, _ = result
        trainer = Trainer()
        trainer.train(X_aug, y_aug, sample_weights=w_aug, cat_feature_indices=preprocessor.cat_feature_indices)
    t_train = time.time() - t0

    # ── 9. Evaluate ────────────────────────────────────────────────────────────
    t0         = time.time()
    test_probs = trainer.predict_proba(X_test)

    if DataLoader.TARGET in test_corrected.columns:
        y_test     = (test_corrected[DataLoader.TARGET].str.strip().str.lower() == "yes").astype(int).values
        auprc_test = trainer.evaluate_test(X_test, y_test)
    else:
        auprc_test = trainer.auprc_train

    reporter.print_performance(trainer.auprc_train, auprc_test)
    t_eval = time.time() - t0

    # ── 10. Save ───────────────────────────────────────────────────────────────
    trainer.save("model.joblib")
    reporter.save_predictions(test_ids, test_probs, "prediction.csv")

    print(f"\n⏱  Total runtime: {t_load + t_drift + t_mitigate + t_preprocess + t_train + t_eval:.1f}s")
    print("\n✅ Pipeline complete!\n")


if __name__ == "__main__":
    main()
