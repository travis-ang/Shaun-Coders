"""
preprocessor.py — Fits on train, transforms both train and test.
month_idx is kept as a feature so LightGBM learns temporal patterns.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


class BasePreprocessor:
    TARGET    = "ChurnStatus"
    ID_COL    = "CustomerID"
    DROP_COLS = ["CustomerID", "ChurnStatus", "Month", "__is_test__"]

    def __init__(self):
        self.encoders     = {}
        self.fill_values  = {}
        self.feature_cols = []

    def fit_transform(self, train_df: pd.DataFrame, test_df: pd.DataFrame):
        self.feature_cols = [c for c in train_df.columns if c not in self.DROP_COLS]

        X_train = train_df[self.feature_cols].copy()
        X_test  = test_df[[c for c in self.feature_cols if c in test_df.columns]].copy()

        y_train = (train_df[self.TARGET].str.strip().str.lower() == "yes").astype(int).values

        # Fit on train only, transform both
        X_train = self._impute(X_train, fit=True)
        X_test  = self._impute(X_test,  fit=False)
        X_train = self._encode(X_train, fit=True)
        X_test  = self._encode(X_test,  fit=False)

        return X_train.values, y_train, X_test.values

    def _impute(self, df: pd.DataFrame, fit: bool):
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                if fit:
                    self.fill_values[col] = df[col].median()
                df[col] = df[col].fillna(self.fill_values.get(col, 0))
            else:
                if fit:
                    mode = df[col].mode()
                    self.fill_values[col] = mode[0] if not mode.empty else "Unknown"
                df[col] = df[col].fillna(self.fill_values.get(col, "Unknown"))
        return df

    def _encode(self, df: pd.DataFrame, fit: bool):
        cat_cols = df.select_dtypes(include=["object", "category"]).columns
        for col in cat_cols:
            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.encoders[col] = le
            else:
                if col in self.encoders:
                    le = self.encoders[col]
                    df[col] = df[col].astype(str).apply(
                        lambda x: x if x in le.classes_ else le.classes_[0]
                    )
                    df[col] = le.transform(df[col])
        return df