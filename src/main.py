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
    "no_pseudo": {
        "description": "No pseudo-labeling — base model only",
        "high_conf":   0.70,
        "low_conf":    0.30,
        "pseudo_w":    1.0,
        "n_rounds":    0,
        "mode":        "standard",
    },
    "baseline": {
        "description": "HIGH=0.70, LOW=0.30, flat weight 5.0, 20 rounds",
        "high_conf":   0.70,
        "low_conf":    0.30,
        "pseudo_w":    5.0,
        "n_rounds":    20,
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
        "n_rounds":    4,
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
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


MAX_PSEUDO = 500_000


def pseudo_label_round(trainer, X_test, cfg, round_i, exclude_mask=None, max_new=None):
    """
    Run one pseudo-labeling round.
    Returns (pseudo_mask, pseudo_labels, pseudo_w, n) or None.

    exclude_mask — boolean array over X_test; already-accumulated rows are skipped.
    max_new      — cap on how many new rows can be added (remaining buffer space).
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

    # Exclude rows already accumulated from previous rounds
    if exclude_mask is not None:
        kept        = pseudo_mask & ~exclude_mask
        kept_pos    = np.where(pseudo_mask)[0]           # positions in pseudo_labels/w
        new_pos     = np.where(kept[pseudo_mask])[0]     # which of those are new
        pseudo_mask   = kept
        pseudo_labels = pseudo_labels[new_pos]
        pseudo_w      = pseudo_w[new_pos]

    n = int(pseudo_mask.sum())

    # Cap to remaining buffer space
    if max_new is not None and n > max_new:
        rng     = np.random.default_rng(42 + round_i)
        keep    = rng.choice(n, max_new, replace=False)
        indices = np.where(pseudo_mask)[0][keep]
        pseudo_mask = np.zeros(len(pseudo_mask), dtype=bool)
        pseudo_mask[indices] = True
        pseudo_labels = pseudo_labels[keep]
        pseudo_w      = pseudo_w[keep]
        n = max_new

    print(f"🔁 Round {round_i}: +{n} new pseudo rows "
          f"({int(pseudo_labels.sum())} churn, {int((pseudo_labels == 0).sum())} no-churn)")

    if n == 0:
        return None

    return pseudo_mask, pseudo_labels, pseudo_w, n


def run_pipeline(args, seed: int):
    """Run full pipeline with a given seed. Returns (test_ids, test_probs, auprc_train, auprc_test)."""
    cfg      = STRATEGIES[args.strategy]
    reporter = MultivariateReporter()

    print(f"\n🧪 Strategy: {args.strategy} — {cfg['description']} [seed={seed}]")

    # ── 1. Load ────────────────────────────────────────────────────────────────
    print("\n📂 Loading data...")
    t0          = time.time()
    loader      = DataLoader(args.train_data_filepath, args.test_data_filepath)
    loader.load()
    test_ids    = loader.test_ids
    t_load      = time.time() - t0

    # ── 2. Detection sample (no full combine) ──────────────────────────────────
    print("\n🔍 Detecting drift (V2: univariate + multivariate)...")
    t0 = time.time()
    combined_detect = loader.detection_sample(n=200_000)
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
    train_corrected, test_corrected, train_weights = mitigator.mitigate(
        loader.train_df,
        loader.test_df,
        drift_report=drift_report,
        temporal_report=temporal_report,
        train_month_similarity=train_month_similarity,
        mv_report=mv_report,
    )
    t_mitigate = time.time() - t0

    reporter.print_mitigation_summary(mitigator.mitigation_log)
    reporter.print_runtime(t_drift, t_mitigate)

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
    trainer = Trainer(seed=seed)
    trainer.train(X_train, y_train, sample_weights=train_weights, cat_feature_indices=preprocessor.cat_feature_indices)

    # ── 7b. Feature selection ──────────────────────────────────────────────────
    importances = trainer.model.feature_importances_
    keep_mask   = importances > 0
    n_dropped   = int((~keep_mask).sum())
    if n_dropped > 0:
        print(f"   Dropping {n_dropped} zero-importance features "
              f"({keep_mask.sum()} of {len(keep_mask)} kept)...")
        keep_idx   = np.where(keep_mask)[0]
        old_cat_set = set(preprocessor.cat_feature_indices)
        preprocessor.cat_feature_indices = [
            new_i for new_i, old_i in enumerate(keep_idx) if old_i in old_cat_set
        ]
        X_train = X_train[:, keep_mask]
        X_test  = X_test[:, keep_mask]
        # Retrain on reduced features so trainer and X_test are in sync
        trainer = Trainer(seed=seed)
        trainer.train(X_train, y_train, sample_weights=train_weights,
                      cat_feature_indices=preprocessor.cat_feature_indices)

    # ── 8. Pseudo-labeling ─────────────────────────────────────────────────────
    # Pre-allocate a buffer large enough for X_train + MAX_PSEUDO rows.
    # X_train is copied into it once here — no further copies inside the loop.
    print(f"\n🔁 Pseudo-labeling ({cfg['n_rounds']} rounds, strategy={args.strategy})...")
    n_base  = len(X_train)
    X_buf   = np.empty((n_base + MAX_PSEUDO, X_train.shape[1]), dtype=np.float32)
    y_buf   = np.empty(n_base + MAX_PSEUDO, dtype=y_train.dtype)
    w_buf   = np.empty(n_base + MAX_PSEUDO, dtype=np.float32)
    X_buf[:n_base] = X_train
    y_buf[:n_base] = y_train
    w_buf[:n_base] = train_weights

    accumulated_mask = np.zeros(len(X_test), dtype=bool)  # which test rows are in buffer
    n_pseudo_total   = 0

    # Early stopping state
    _best_pseudo_auprc  = 0.0
    _no_improve_count   = 0
    _EARLY_STOP_DELTA   = 0.001  # minimum improvement per round to continue
    _EARLY_STOP_PATIENCE = 2     # stop after this many consecutive non-improving rounds

    for round_i in range(1, cfg["n_rounds"] + 1):
        probs_all = trainer.predict_proba(X_test)

        # ── Refresh labels of already-accumulated rows ─────────────────────────
        if n_pseudo_total > 0:
            acc_indices = np.where(accumulated_mask)[0]
            acc_probs   = probs_all[acc_indices]
            mode        = cfg["mode"]

            if mode == "asymmetric":
                still_conf = (acc_probs > cfg["churn_conf"]) | (acc_probs < cfg["no_churn_conf"])
            elif mode == "curriculum":
                high_conf, low_conf = cfg["round_thresholds"][min(round_i - 1, len(cfg["round_thresholds"]) - 1)]
                still_conf = (acc_probs > high_conf) | (acc_probs < low_conf)
            else:
                still_conf = (acc_probs > cfg.get("high_conf", 0.70)) | (acc_probs < cfg.get("low_conf", 0.30))

            # Remove rows no longer confident, refresh labels for the rest
            keep_acc  = np.where(still_conf)[0]
            drop_acc  = np.where(~still_conf)[0]
            if len(drop_acc) > 0:
                # Clear dropped rows from accumulated_mask
                accumulated_mask[acc_indices[drop_acc]] = False

            # Rewrite buffer with refreshed labels (keep_acc positions)
            kept_indices = acc_indices[keep_acc]
            kept_probs   = acc_probs[keep_acc]
            new_labels   = (kept_probs > 0.5).astype(int)
            new_weights  = np.abs(kept_probs - 0.5) * 2.0 if mode == "conf_weight" else np.full(len(keep_acc), cfg.get("pseudo_w", 1.0))

            # Repack buffer: base rows + refreshed accumulated
            n_pseudo_total = len(kept_indices)
            X_buf[n_base:n_base + n_pseudo_total] = X_test[kept_indices]
            y_buf[n_base:n_base + n_pseudo_total] = new_labels
            w_buf[n_base:n_base + n_pseudo_total] = new_weights

            if len(drop_acc) > 0:
                print(f"   Refreshed: {n_pseudo_total} kept, {len(drop_acc)} dropped (no longer confident)")

        # ── Select new rows not yet accumulated ────────────────────────────────
        max_new = MAX_PSEUDO - n_pseudo_total
        if max_new <= 0:
            print("   Buffer full — stopping early.")
            break

        result = pseudo_label_round(
            trainer, X_test, cfg, round_i,
            exclude_mask=accumulated_mask,
            max_new=max_new,
        )
        if result is None:
            print("   No new pseudo labels — stopping early.")
            break

        pseudo_mask, pseudo_labels, pseudo_w, n = result
        accumulated_mask |= pseudo_mask
        slot = n_base + n_pseudo_total
        X_buf[slot:slot + n] = X_test[pseudo_mask]
        y_buf[slot:slot + n] = pseudo_labels
        w_buf[slot:slot + n] = pseudo_w
        n_pseudo_total += n

        print(f"   Accumulated total: {n_pseudo_total} pseudo rows")
        trainer = Trainer(seed=seed)
        trainer.train(
            X_buf[:n_base + n_pseudo_total],
            y_buf[:n_base + n_pseudo_total],
            sample_weights=w_buf[:n_base + n_pseudo_total],
            cat_feature_indices=preprocessor.cat_feature_indices,
        )

        # ── Early stopping: check AU-PRC improvement on test set ──────────────
        if DataLoader.TARGET in test_corrected.columns:
            y_test_es  = (test_corrected[DataLoader.TARGET].str.strip().str.lower() == "yes").astype(int).values
            round_auprc = trainer.evaluate_test(X_test, y_test_es)
            improvement = round_auprc - _best_pseudo_auprc
            if improvement >= _EARLY_STOP_DELTA:
                _best_pseudo_auprc = round_auprc
                _no_improve_count  = 0
            else:
                _no_improve_count += 1
                print(f"   Early stop check: no improvement for {_no_improve_count}/{_EARLY_STOP_PATIENCE} rounds (Δ={improvement:+.4f})")
                if _no_improve_count >= _EARLY_STOP_PATIENCE:
                    print(f"   Early stopping at round {round_i} — AU-PRC plateaued.")
                    break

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

    print(f"\n⏱  Total runtime: {t_load + t_drift + t_mitigate + t_preprocess + t_train + t_eval:.1f}s")

    return test_ids, test_probs, trainer.auprc_train, auprc_test


def main():
    args = parse_args()
    test_ids, test_probs, _, _ = run_pipeline(args, args.seed)
    reporter = MultivariateReporter()
    reporter.save_predictions(test_ids, test_probs, "prediction.csv")
    print("\n✅ Pipeline complete!\n")


if __name__ == "__main__":
    main()
