"""
main_pseudo.py — Pseudo-labeling tuning experiment.

Uses the same V2 detection + mitigation pipeline as main_v2.py but experiments
with alternative pseudo-labeling strategies. Current best (main_v2.py):
  HIGH_CONF=0.70, LOW_CONF=0.30, PSEUDO_W=1.0, N_ROUNDS=3

Strategies tested here (set STRATEGY below):
  "baseline"    — same as main_v2.py (control)
  "asymmetric"  — lower churn threshold (minority class), higher no-churn threshold
  "conf_weight" — pseudo sample weight = predicted probability instead of flat 1.0
  "curriculum"  — thresholds tighten → loosen across rounds (start strict, relax)
  "more_rounds" — same thresholds but 5 rounds instead of 3

Usage:
    /opt/anaconda3/bin/python3 src/main_pseudo.py --train_data_filepath public_data/train.csv --test_data_filepath public_data/test.csv --strategy asymmetric
"""

import argparse
import time
import warnings

import numpy as np

from data_loader                        import DataLoader
from detection.DriftDetectorV2          import DriftDetectorV2
from detection.multivariate             import MultivariateMitigator
from preprocessing.BasePreprocessor     import Preprocessor
from trainer                            import Trainer
from reporting.multivariateReporter     import MultivariateReporter

warnings.filterwarnings("ignore")

# ── Pseudo-labeling strategy definitions ─────────────────────────────────────

STRATEGIES = {
    "baseline": {
        "description": "Control — identical to main_v2.py",
        "high_conf":   0.70,
        "low_conf":    0.30,
        "pseudo_w":    1.0,
        "n_rounds":    3,
        "mode":        "standard",
    },
    "asymmetric": {
        "description": "Lower churn threshold (minority class gets more pseudo labels)",
        "churn_conf":    0.60,   # label as churn if prob > 0.60  (vs 0.70 baseline)
        "no_churn_conf": 0.15,   # label as no-churn if prob < 0.15 (vs 0.30 baseline)
        "pseudo_w":    1.0,
        "n_rounds":    3,
        "mode":        "asymmetric",
    },
    "conf_weight": {
        "description": "Pseudo sample weight = predicted probability (not flat 1.0)",
        "high_conf":   0.70,
        "low_conf":    0.30,
        "n_rounds":    3,
        "mode":        "conf_weight",
    },
    "curriculum": {
        "description": "Start strict (0.85/0.15), relax each round to (0.70/0.30)",
        # thresholds per round — (high_conf, low_conf)
        "round_thresholds": [
            (0.85, 0.15),
            (0.78, 0.22),
            (0.70, 0.30),
            (0.70, 0.30),
            (0.70, 0.30),
        ],
        "pseudo_w":    1.0,
        "n_rounds":    5,
        "mode":        "curriculum",
    },
    "more_rounds": {
        "description": "5 rounds instead of 3 (same thresholds as baseline)",
        "high_conf":   0.70,
        "low_conf":    0.30,
        "pseudo_w":    1.0,
        "n_rounds":    5,
        "mode":        "standard",
    },
    "more_rounds_7": {
        "description": "7 rounds — test if gain plateaus beyond 5",
        "high_conf":   0.70,
        "low_conf":    0.30,
        "pseudo_w":    1.0,
        "n_rounds":    7,
        "mode":        "standard",
    },
    "more_rounds_10": {
        "description": "10 rounds — test if gain continues beyond 7",
        "high_conf":   0.70,
        "low_conf":    0.30,
        "pseudo_w":    1.0,
        "n_rounds":    10,
        "mode":        "standard",
    },
    "consistent": {
        "description": "7 rounds — only keep pseudo-labels that never flip across rounds",
        "high_conf":   0.70,
        "low_conf":    0.30,
        "pseudo_w":    1.0,
        "n_rounds":    7,
        "mode":        "consistent",
    },
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data_filepath", required=True)
    parser.add_argument("--test_data_filepath",  required=True)
    parser.add_argument(
        "--strategy",
        choices=list(STRATEGIES.keys()),
        default="asymmetric",
        help="Pseudo-labeling strategy to use (default: asymmetric)",
    )
    return parser.parse_args()


def pseudo_label_round_consistent(trainer, X_train, y_train, X_test, train_weights, cfg, round_i, label_history):
    """
    Consistent pseudo-labeling: only include test rows whose predicted label
    has never flipped across any previous round it was confident enough to select.

    label_history: dict {test_row_idx -> label assigned in first confident round}
    Updates label_history in-place.
    """
    probs       = trainer.predict_proba(X_test)
    high_conf   = cfg["high_conf"]
    low_conf    = cfg["low_conf"]
    pseudo_mask = (probs > high_conf) | (probs < low_conf)
    cur_labels  = (probs > high_conf).astype(int)

    consistent_indices = []
    for i in np.where(pseudo_mask)[0]:
        label = int(cur_labels[i])
        if i not in label_history:
            label_history[i] = label          # first time seen — register
            consistent_indices.append(i)
        elif label_history[i] == label:
            consistent_indices.append(i)      # same label as before — keep
        # else: label flipped — silently drop this row

    n_total    = int(pseudo_mask.sum())
    n_flipped  = n_total - len(consistent_indices)
    n          = len(consistent_indices)
    pseudo_labels = cur_labels[consistent_indices]

    print(f"   Round {round_i}: {n_total} confident rows → {n_flipped} flipped (dropped) "
          f"→ {n} consistent  ({int(pseudo_labels.sum())} churn, {int((pseudo_labels==0).sum())} no-churn)")

    if n == 0:
        return None

    X_pseudo  = X_test[consistent_indices]
    X_aug     = np.vstack([X_train, X_pseudo])
    y_aug     = np.concatenate([y_train, pseudo_labels])
    w_aug     = np.concatenate([train_weights, np.full(n, cfg["pseudo_w"])])
    return X_aug, y_aug, w_aug, n


def pseudo_label_round(trainer, X_train, y_train, X_test, train_weights, cfg, round_i):
    """
    Run one pseudo-labeling round and return augmented arrays.
    Returns (X_aug, y_aug, w_aug, n_pseudo) or None if no pseudo labels selected.
    """
    probs = trainer.predict_proba(X_test)
    mode  = cfg["mode"]

    if mode == "asymmetric":
        churn_mask    = probs > cfg["churn_conf"]
        no_churn_mask = probs < cfg["no_churn_conf"]
        pseudo_mask   = churn_mask | no_churn_mask
        pseudo_labels = churn_mask[pseudo_mask].astype(int)
        pseudo_w      = np.full(pseudo_mask.sum(), cfg["pseudo_w"])

    elif mode == "conf_weight":
        high_conf = cfg["high_conf"]
        low_conf  = cfg["low_conf"]
        pseudo_mask   = (probs > high_conf) | (probs < low_conf)
        pseudo_labels = (probs[pseudo_mask] > high_conf).astype(int)
        # Weight = distance from 0.5 (i.e. confidence), scaled to [0.5, 1.0]
        pseudo_w      = np.abs(probs[pseudo_mask] - 0.5) * 2.0

    elif mode == "curriculum":
        high_conf, low_conf = cfg["round_thresholds"][round_i - 1]
        pseudo_mask   = (probs > high_conf) | (probs < low_conf)
        pseudo_labels = (probs[pseudo_mask] > high_conf).astype(int)
        pseudo_w      = np.full(pseudo_mask.sum(), cfg["pseudo_w"])

    else:  # standard / baseline / more_rounds
        high_conf = cfg["high_conf"]
        low_conf  = cfg["low_conf"]
        pseudo_mask   = (probs > high_conf) | (probs < low_conf)
        pseudo_labels = (probs[pseudo_mask] > high_conf).astype(int)
        pseudo_w      = np.full(pseudo_mask.sum(), cfg["pseudo_w"])

    n = int(pseudo_mask.sum())
    print(f"   Round {round_i}: {n} / {len(X_test)} pseudo rows  "
          f"({int(pseudo_labels.sum())} churn, {int((pseudo_labels == 0).sum())} no-churn)")

    if n == 0:
        return None

    X_pseudo  = X_test[pseudo_mask]
    X_aug     = np.vstack([X_train, X_pseudo])
    y_aug     = np.concatenate([y_train, pseudo_labels])
    w_aug     = np.concatenate([train_weights, pseudo_w])
    return X_aug, y_aug, w_aug, n


def main():
    args     = parse_args()
    cfg      = STRATEGIES[args.strategy]
    reporter = MultivariateReporter()

    print(f"\n🧪 Pseudo-labeling strategy : {args.strategy}")
    print(f"   {cfg['description']}\n")

    # ── Load ──────────────────────────────────────────────────────────────────
    print("📂 Loading data...")
    loader = DataLoader(args.train_data_filepath, args.test_data_filepath)
    loader.load()
    test_ids = loader.test_ids

    print("🔗 Combining train + test...")
    combined = loader.combine()

    # ── Detect ────────────────────────────────────────────────────────────────
    print("\n🔍 Detecting drift (V2)...")
    t0 = time.time()
    combined_detect = (
        combined
        .groupby(["month_idx", "__is_test__"], group_keys=False)
        .apply(lambda g: g.sample(frac=0.6, random_state=42))
        .reset_index(drop=True)
    )
    detector = DriftDetectorV2(
        alpha             = 0.05,
        cbdt_n_estimators = 50,
        mmd_subsample     = 1000,
        n_pca_components  = 10,
    )
    drift_report, temporal_report, train_month_similarity, mv_report = detector.detect(
        combined_detect, ignore_cols=DataLoader.DROP_COLS
    )
    drift_elapsed = time.time() - t0
    print(f"   Drift detection: {drift_elapsed:.1f}s")

    # ── Mitigate ──────────────────────────────────────────────────────────────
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

    # ── Split ─────────────────────────────────────────────────────────────────
    train_corrected, test_corrected = loader.split(combined_corrected)
    is_train_mask = (combined["__is_test__"] == 0).values
    train_weights = sample_weights[is_train_mask]

    # ── Preprocess ────────────────────────────────────────────────────────────
    print("⚙️  Preprocessing...")
    preprocessor = Preprocessor()
    X_train, y_train, X_test = preprocessor.fit_transform(train_corrected, test_corrected)

    # ── Initial train ─────────────────────────────────────────────────────────
    print("🚀 Initial LightGBM training...")
    trainer = Trainer()
    trainer.train(
        X_train, y_train,
        sample_weights=train_weights,
        cat_feature_indices=preprocessor.cat_feature_indices,
    )

    # ── Pseudo-labeling rounds ─────────────────────────────────────────────────
    print(f"\n🔁 Pseudo-labeling ({cfg['n_rounds']} rounds, strategy={args.strategy})...")
    label_history = {}  # used only by consistent mode
    for round_i in range(1, cfg["n_rounds"] + 1):
        if cfg["mode"] == "consistent":
            result = pseudo_label_round_consistent(
                trainer, X_train, y_train, X_test, train_weights, cfg, round_i, label_history
            )
        else:
            result = pseudo_label_round(
                trainer, X_train, y_train, X_test, train_weights, cfg, round_i
            )
        if result is None:
            print(f"   No pseudo labels selected — stopping early.")
            break
        X_aug, y_aug, w_aug, _ = result
        trainer = Trainer()
        trainer.train(
            X_aug, y_aug,
            sample_weights=w_aug,
            cat_feature_indices=preprocessor.cat_feature_indices,
        )

    # ── Evaluate ──────────────────────────────────────────────────────────────
    test_probs = trainer.predict_proba(X_test)

    if DataLoader.TARGET in test_corrected.columns:
        y_test     = (test_corrected[DataLoader.TARGET].str.strip().str.lower() == "yes").astype(int).values
        auprc_test = trainer.evaluate_test(X_test, y_test)
    else:
        auprc_test = trainer.auprc_train

    reporter.print_performance(trainer.auprc_train, auprc_test)

    # ── Save ──────────────────────────────────────────────────────────────────
    trainer.save("model.joblib")
    reporter.save_predictions(test_ids, test_probs, "prediction.csv")

    print(f"\n✅ Done  [strategy={args.strategy}]\n")


if __name__ == "__main__":
    main()
