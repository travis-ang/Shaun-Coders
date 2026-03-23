import pandas as pd
from sklearn.preprocessing import LabelEncoder

TARGET_COL = "churnstatus"
DROP_COLS  = {"customerid", "month", "month_idx"}  # non-feature columns to exclude


class BaseDriftPreprocessor:

    def __init__(self):
        self.train_columns = None
        self._label_encoders = {}

    def fit_transform(self, train_df: pd.DataFrame, test_df: pd.DataFrame):
        """Returns: X_train, y_train, X_test"""
        train = train_df.copy()
        test  = test_df.copy()

        train.columns = train.columns.str.lower().str.strip()
        test.columns  = test.columns.str.lower().str.strip()

        if TARGET_COL not in train.columns:
            raise ValueError(f"Target '{TARGET_COL}' not found. Columns: {list(train.columns)}")

        y_train = (
            train[TARGET_COL]
            .astype(str).str.strip().str.lower()
            .map({"yes": 1, "1": 1, "true": 1})
            .fillna(0)
            .astype(int)
            .values
        )

        # Drop target and non-feature columns
        cols_to_drop = [TARGET_COL] + [c for c in DROP_COLS if c in train.columns]
        train.drop(columns=cols_to_drop, inplace=True)

        test_drop = [c for c in [TARGET_COL] + list(DROP_COLS) if c in test.columns]
        test.drop(columns=test_drop, inplace=True)

        self.train_columns = train.columns.tolist()
        for col in self.train_columns:
            if col not in test.columns:
                test[col] = 0
        test = test[self.train_columns]

        # Label-encode any non-numeric column (handles object, StringDtype, etc.)
        for col in self.train_columns:
            if not pd.api.types.is_numeric_dtype(train[col]) and not pd.api.types.is_bool_dtype(train[col]):
                le = LabelEncoder()
                train_vals = train[col].astype(str).fillna("__NA__")
                test_vals  = test[col].astype(str).fillna("__NA__")
                # Fit on union of train+test values so test unseen values don't error
                le.fit(pd.concat([train_vals, test_vals]).unique())
                train[col] = le.transform(train_vals)
                test[col]  = le.transform(test_vals)
                self._label_encoders[col] = le

        return train, y_train, test
