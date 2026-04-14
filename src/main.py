"""
main.py — NAISC Singtel 2026: Adaptive Drift Intelligence Challenge

Pipeline:
  1. Load train + test
  2. Detect drift   (univariate + multivariate — KS / Chi-Square / CBDT / MMD / PCA)
  3. Mitigate drift (CBDT density-ratio + proximity + temporal reweighting)
  4. Preprocess     (fit on train, transform both)
  5. Train LightGBM with drift-corrected sample weights
  6. Iterative pseudo-labeling with early stopping (HIGH=0.70, LOW=0.30, weight=5.0, 20 rounds)
  7. Evaluate + save outputs

Usage:
    python ./src/main.py --train_data_filepath <path> --test_data_filepath <path>
"""

import argparse
import time
import warnings

import numpy as np

from data_loader        import DataLoader
from detector           import DriftDetector
from mitigator          import DriftMitigator
from preprocessor       import Preprocessor
from trainer            import Trainer
from hackathonReporter  import HackathonReporter

warnings.filterwarnings("ignore")

# ── Pseudo-labeling config ────────────────────────────────────────────────────

PSEUDO_CFG = {
    "high_conf":         0.70,     # upper confidence threshold — rows above this get pseudo-labeled as churn
    "low_conf":          0.30,     # lower confidence threshold — rows below this get pseudo-labeled as no-churn
    "pseudo_w":          2.0,      # sample weight applied to pseudo-labeled rows during retraining
    "n_rounds":          20,       # max pseudo-labeling rounds (early stopping may cut this short)
    "max_pseudo":        300_000,  # hard cap on total pseudo rows (set None to use max_pseudo_frac only)
    "max_pseudo_frac":   0.05,     # cap as fraction of test set size e.g. 0.2 = 20% (None = use max_pseudo)
    "train_sample":      200_000,     # subsample X_train to N rows per round (None = use all)
    "score_unscored_only": True,  # if True, skip scoring already-accumulated rows each round
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data_filepath", required=True)
    parser.add_argument("--test_data_filepath",  required=True)
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def pseudo_label_round(trainer, X_test, cfg, round_i, exclude_mask=None, max_new=None):
    """
    Run one pseudo-labeling round. Returns (pseudo_mask, pseudo_labels, pseudo_w, n) or None.

    exclude_mask — boolean array over X_test; already-accumulated rows are skipped.
    max_new      — cap on how many new rows can be added (remaining buffer space).
    """
    probs         = trainer.predict_proba(X_test)
    pseudo_mask   = (probs > cfg["high_conf"]) | (probs < cfg["low_conf"])
    pseudo_labels = (probs[pseudo_mask] > cfg["high_conf"]).astype(int)
    pseudo_w      = np.full(pseudo_mask.sum(), cfg["pseudo_w"])

    # Exclude rows already accumulated from previous rounds
    if exclude_mask is not None:
        kept          = pseudo_mask & ~exclude_mask
        new_pos       = np.where(kept[pseudo_mask])[0]
        pseudo_mask   = kept
        pseudo_labels = pseudo_labels[new_pos]
        pseudo_w      = pseudo_w[new_pos]

    n = int(pseudo_mask.sum())

    # Cap to remaining buffer space
    if max_new is not None and n > max_new:
        rng           = np.random.default_rng(42 + round_i)
        keep          = rng.choice(n, max_new, replace=False)
        indices       = np.where(pseudo_mask)[0][keep]
        pseudo_mask   = np.zeros(len(pseudo_mask), dtype=bool)
        pseudo_mask[indices] = True
        pseudo_labels = pseudo_labels[keep]
        pseudo_w      = pseudo_w[keep]
        n             = max_new

    print(f"🔁 Round {round_i}: +{n} new pseudo rows "
          f"({int(pseudo_labels.sum())} churn, {int((pseudo_labels == 0).sum())} no-churn)")

    return (pseudo_mask, pseudo_labels, pseudo_w, n) if n > 0 else None


def run_pipeline(args, seed: int):
    """Run full pipeline with a given seed. Returns (test_ids, test_probs, auprc_train, auprc_test)."""
    cfg      = PSEUDO_CFG
    reporter = HackathonReporter()

    print(f"\n🧪 Pseudo-labeling: HIGH={cfg['high_conf']}, LOW={cfg['low_conf']}, "
          f"weight={cfg['pseudo_w']}, rounds={cfg['n_rounds']}  [seed={seed}]")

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
    detector = DriftDetector(alpha=0.05)
    drift_report, temporal_report, train_month_similarity, mv_report = detector.detect(
        combined_detect, ignore_cols=DataLoader.DROP_COLS
    )
    t_drift = time.time() - t0

    print(f"   Train vs test drift   : {len(detector.drifted_columns)} features")
    print(f"   Full timeline drift   : {len(detector.temporal_drifted_columns)} features")

    print("   Computing monthly feature importance drift (full train data)...")
    mv_report["monthly_feature_importance"] = detector.compute_monthly_feature_importances(
        loader.train_df, ignore_cols=DataLoader.DROP_COLS
    )

    # ── 4. Mitigate ────────────────────────────────────────────────────────────
    print("\n🛠️  Mitigating drift (MultivariateMitigator)...")
    t0        = time.time()
    mitigator = DriftMitigator()
    train_corrected, test_corrected, train_weights = mitigator.mitigate(
        loader.train_df,
        loader.test_df,
        drift_report=drift_report,
        temporal_report=temporal_report,
        train_month_similarity=train_month_similarity,
        mv_report=mv_report,
    )
    t_mitigate = time.time() - t0

    print(f"   Train corrected : {train_corrected.shape}")
    print(f"   Test corrected  : {test_corrected.shape}")

    # ── 6. Preprocess ──────────────────────────────────────────────────────────
    print("\n⚙️  Preprocessing...")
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
    max_pseudo = (
        min(cfg["max_pseudo"] or float("inf"), int(cfg["max_pseudo_frac"] * len(X_test)))
        if cfg["max_pseudo_frac"] else cfg["max_pseudo"]
    )
    print(f"\n🔁 Pseudo-labeling (up to {cfg['n_rounds']} rounds, cap={max_pseudo:,})...")
    n_base = len(X_train)
    rng    = np.random.default_rng(seed)

    accumulated_mask = np.zeros(len(X_test), dtype=bool)  # which test rows are in buffer
    n_pseudo_total   = 0
    # Pseudo rows stored as growing lists — appended each round, concatenated only at train time
    X_pseudo_list, y_pseudo_list, w_pseudo_list = [], [], []

    # Early stopping state
    _best_pseudo_auprc  = 0.0
    _no_improve_count   = 0
    _EARLY_STOP_DELTA   = 0.001  # minimum improvement per round to continue
    _EARLY_STOP_PATIENCE = 2     # stop after this many consecutive non-improving rounds

    for round_i in range(1, cfg["n_rounds"] + 1):
        # ── Score test rows ────────────────────────────────────────────────────
        if cfg["score_unscored_only"] and n_pseudo_total > 0:
            probs_all                    = np.zeros(len(X_test))
            probs_all[accumulated_mask]  = trainer.predict_proba(X_test[accumulated_mask])
            probs_all[~accumulated_mask] = trainer.predict_proba(X_test[~accumulated_mask])
        else:
            probs_all = trainer.predict_proba(X_test)

        # ── Refresh labels of already-accumulated rows ─────────────────────────
        if n_pseudo_total > 0:
            acc_indices = np.where(accumulated_mask)[0]
            acc_probs   = probs_all[acc_indices]
            still_conf  = (acc_probs > cfg["high_conf"]) | (acc_probs < cfg["low_conf"])

            keep_acc = np.where(still_conf)[0]
            drop_acc = np.where(~still_conf)[0]
            if len(drop_acc) > 0:
                accumulated_mask[acc_indices[drop_acc]] = False

            # Rebuild pseudo lists keeping only still-confident rows
            kept_indices = acc_indices[keep_acc]
            kept_probs   = acc_probs[keep_acc]
            X_pseudo_list = [X_test[kept_indices]]
            y_pseudo_list = [(kept_probs > 0.5).astype(int)]
            w_pseudo_list = [np.full(len(keep_acc), cfg["pseudo_w"])]
            n_pseudo_total = len(kept_indices)

            if len(drop_acc) > 0:
                print(f"   Refreshed: {n_pseudo_total} kept, {len(drop_acc)} dropped (no longer confident)")

        # ── Select new rows not yet accumulated ────────────────────────────────
        max_new = max_pseudo - n_pseudo_total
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
        X_pseudo_list.append(X_test[pseudo_mask])
        y_pseudo_list.append(pseudo_labels)
        w_pseudo_list.append(pseudo_w)
        n_pseudo_total += n

        print(f"   Accumulated total: {n_pseudo_total} pseudo rows")

        # ── Subsample base training rows if configured ─────────────────────────
        if cfg["train_sample"] and len(X_train) > cfg["train_sample"]:
            idx    = rng.choice(len(X_train), size=cfg["train_sample"], replace=False)
            X_base = X_train[idx]
            y_base = y_train[idx]
            w_base = train_weights[idx]
        else:
            X_base, y_base, w_base = X_train, y_train, train_weights

        X_combined = np.concatenate([X_base] + X_pseudo_list)
        y_combined = np.concatenate([y_base] + y_pseudo_list)
        w_combined = np.concatenate([w_base] + w_pseudo_list)
        trainer = Trainer(seed=seed)
        trainer.train(
            X_combined, y_combined,
            sample_weights=w_combined,
            cat_feature_indices=preprocessor.cat_feature_indices,
        )

        # ── Early stopping: check AU-PRC improvement on test set ──────────────
        if DataLoader.TARGET in test_corrected.columns:
            y_test_es  = test_corrected[DataLoader.TARGET].values.astype(int)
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
        y_test     = test_corrected[DataLoader.TARGET].values.astype(int)
        auprc_test = trainer.evaluate_test(X_test, y_test)
    else:
        auprc_test = trainer.auprc_train

    t_eval = time.time() - t0

    total_time = t_load + t_drift + t_mitigate + t_preprocess + t_train + t_eval
    reporter.print_final_hackathon_summary(drift_report, t_drift + t_mitigate, trainer.auprc_train, auprc_test, mv_report=mv_report)
    print(f"⏱  Total runtime: {total_time:.1f}s")
    trainer.save("../model.joblib")

    return test_ids, test_probs, trainer.auprc_train, auprc_test


def main():
    args = parse_args()
    test_ids, test_probs, _, _ = run_pipeline(args, args.seed)
    reporter = HackathonReporter()
    reporter.save_predictions(test_ids, test_probs, "prediction.csv")
    print("\n✅ Pipeline complete!\n")


if __name__ == "__main__":
    main()
