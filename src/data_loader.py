"""
data_loader.py — Loads train and test CSVs, adds temporal index,
and provides a combined dataframe with a split marker for later separation.
"""

import pandas as pd


class DataLoader:
    TARGET    = "ChurnStatus"
    ID_COL    = "CustomerID"
    DROP_COLS = ["CustomerID", "ChurnStatus", "Month"]

    MONTH_ORDER = [
        "25-Jan", "25-Feb", "25-Mar", "25-Apr", "25-May", "25-Jun",
        "25-Jul", "25-Aug", "25-Sep", "25-Oct", "25-Nov", "25-Dec",
    ]
    MONTH_INDEX = {m: i for i, m in enumerate(MONTH_ORDER)}

    # Internal marker to track origin after combining
    _SPLIT_COL = "__is_test__"

    def __init__(self, train_path: str, test_path: str):
        self.train_path = train_path
        self.test_path  = test_path
        self.train_df   = None
        self.test_df    = None
        self.combined   = None

    def load(self):
        self.train_df = pd.read_csv(self.train_path)
        self.test_df  = pd.read_csv(self.test_path)
        self._validate()
        self._add_month_index()

        print(f"   Train : {self.train_df.shape}  |  months: {self._month_range(self.train_df)}")
        print(f"   Test  : {self.test_df.shape}  |  months: {self._month_range(self.test_df)}")

        return self.train_df, self.test_df

    def combine(self):
        """Merge train and test into one dataframe with an origin marker."""
        train = self.train_df.copy()
        test  = self.test_df.copy()

        train[self._SPLIT_COL] = 0  # 0 = train
        test[self._SPLIT_COL]  = 1  # 1 = test

        self.combined = (
            pd.concat([train, test], ignore_index=True)
            .sort_values("month_idx")
            .reset_index(drop=True)
        )
        print(f"   Combined : {self.combined.shape}")
        return self.combined

    def split(self, combined: pd.DataFrame):
        """Split combined dataframe back into train and test using origin marker."""
        train = combined[combined[self._SPLIT_COL] == 0].drop(columns=[self._SPLIT_COL]).reset_index(drop=True)
        test  = combined[combined[self._SPLIT_COL] == 1].drop(columns=[self._SPLIT_COL]).reset_index(drop=True)
        return train, test

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _validate(self):
        assert self.TARGET in self.train_df.columns, f"Missing '{self.TARGET}' in train"
        assert self.ID_COL in self.test_df.columns,  f"Missing '{self.ID_COL}' in test"

    def _add_month_index(self):
        for df in [self.train_df, self.test_df]:
            df["month_idx"] = df["Month"].map(self.MONTH_INDEX).fillna(-1).astype(int)

    def _month_range(self, df):
        return ", ".join(sorted(df["Month"].unique(), key=lambda m: self.MONTH_INDEX.get(m, 99)))

    @property
    def test_ids(self):
        return self.test_df[self.ID_COL].values
