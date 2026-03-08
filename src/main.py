import argparse
import time
import pandas as pd
import joblib
from sklearn.metrics import average_precision_score

from drift_detector import detect_drift
from mitigator import mitigate
from train import train_model
from evaluate import evaluate_model

def main():
    # ── 1. Parse Arguments ──────────────────────────────────────────
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_data_filepath', type=str, required=True)
    parser.add_argument('--test_data_filepath',  type=str, required=True)
    args = parser.parse_args()

    # ── 2. Load Data ─────────────────────────────────────────────────
    train = pd.read_csv(args.train_data_filepath)
    test  = pd.read_csv(args.test_data_filepath)

    print("=" * 60)
    print("         NAISC 2026 — Drift Detection Pipeline")
    print("=" * 60)

    # ── 3. Detect Drift ──────────────────────────────────────────────
    drift_start = time.time()

    drift_report = detect_drift(train, test)

    print("\n📊 DRIFT DETECTION SUMMARY")
    print("-" * 60)
    print(f"{'Column':<35} {'Drift Type':<20} {'PSI':>6}")
    print("-" * 60)
    for col, info in drift_report.items():
        print(f"{col:<35} {info['drift_type']:<20} {info['psi']:>6.3f}")

    # ── 4. Mitigate Drift ────────────────────────────────────────────
    train_mitigated, test_mitigated, weights, mitigation_summary = mitigate(
        train, test, drift_report
    )

    print("\n🛠️  MITIGATION SUMMARY")
    print("-" * 60)
    for col, method in mitigation_summary.items():
        print(f"{col:<35} Method: {method}")

    drift_end = time.time()
    runtime = drift_end - drift_start

    print("\n⏱️  RUNTIME")
    print("-" * 60)
    print(f"Drift Detection & Mitigation Runtime: {runtime:.2f} seconds")

    # ── 5. Prepare Features & Labels ────────────────────────────────
    DROP_COLS = ['CustomerID', 'ChurnStatus', 'Month']

    X_train = train_mitigated.drop(columns=DROP_COLS)
    y_train = (train_mitigated['ChurnStatus'] == 'Yes').astype(int)

    X_test  = test_mitigated.drop(columns=DROP_COLS)
    y_test  = (test_mitigated['ChurnStatus'] == 'Yes').astype(int)

    # ── 6. Train Model ───────────────────────────────────────────────
    model = train_model(X_train, y_train, sample_weight=weights)

    # ── 7. Evaluate ──────────────────────────────────────────────────
    train_prob = model.predict_proba(X_train)[:, 1]
    test_prob  = model.predict_proba(X_test)[:, 1]

    auprc_train = average_precision_score(y_train, train_prob)
    auprc_test  = average_precision_score(y_test,  test_prob)

    print("\n📈 MODEL PERFORMANCE")
    print("-" * 60)
    print(f"AU-PRC (Train): {auprc_train:.4f}")
    print(f"AU-PRC (Test) : {auprc_test:.4f}")
    print("=" * 60)

    # ── 8. Save Outputs ──────────────────────────────────────────────
    joblib.dump(model, 'model.joblib')
    print("\n✅ model.joblib saved")

    prediction = pd.DataFrame({
        'CustomerID':        test['CustomerID'],
        'probability_score': test_prob
    })
    prediction.to_csv('prediction.csv', index=False)
    print("✅ prediction.csv saved")
    print("=" * 60)


if __name__ == '__main__':
    main()