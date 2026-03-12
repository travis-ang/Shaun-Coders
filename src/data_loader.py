"""
data_loader.py — Handles loading and basic validation of train/test datasets.
"""

import pandas as pd


class DataLoader:
    TARGET  = "ChurnStatus"
    ID_COL  = "CustomerID"
    DROP_COLS = ["CustomerID", "ChurnStatus", "Month"]

    def __init__(self, train_path: str, test_path: str):
        self.train_path = train_path
        self.test_path  = test_path
        self.train_df   = None
        self.test_df    = None

    def load(self):
        self.train_df = pd.read_csv(self.train_path)
        self.test_df  = pd.read_csv(self.test_path)
        self._validate()
        print(f"   Train : {self.train_df.shape}")
        print(f"   Test  : {self.test_df.shape}")
        return self.train_df, self.test_df

    def _validate(self):
        assert self.TARGET in self.train_df.columns, f"Missing target column '{self.TARGET}' in train data"
        assert self.ID_COL in self.test_df.columns,  f"Missing ID column '{self.ID_COL}' in test data"

    @property
    def feature_columns(self):
        return [c for c in self.train_df.columns if c not in self.DROP_COLS]

    @property
    def test_ids(self):
        return self.test_df[self.ID_COL].values
