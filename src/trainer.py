"""
trainer.py — Handles model training and probability prediction.
Fixed hyperparameters as per NAISC 2026 challenge rules.
"""

import numpy as np
import joblib
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score


class Trainer:
    FIXED_PARAMS = {
        "verbosity":       -1,
        "objective":       "binary",
        "is_unbalance":    True,
        "random_state":    42,
        "importance_type": "gain",
    }

    def __init__(self):
        self.model       = LGBMClassifier(**self.FIXED_PARAMS)
        self.auprc_train = None
        self.auprc_test  = None

    def train(self, X_train, y_train, sample_weights=None):
        self.model.fit(X_train, y_train, sample_weight=sample_weights)
        train_probs      = self.predict_proba(X_train)
        self.auprc_train = average_precision_score(y_train, train_probs)
        return self

    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def evaluate_test(self, X_test, y_test):
        test_probs      = self.predict_proba(X_test)
        self.auprc_test = average_precision_score(y_test, test_probs)
        return self.auprc_test

    def save(self, path: str = "model.joblib"):
        joblib.dump(self.model, path)
        print(f"💾 Model saved to {path}")

    @classmethod
    def load(cls, path: str = "model.joblib"):
        instance       = cls()
        instance.model = joblib.load(path)
        return instance
