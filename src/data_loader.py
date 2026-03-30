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

    def __init__(self, train_path: str, test_path: str, max_categorical_cardinality: int = 10):
        self.train_path = train_path
        self.test_path  = test_path
        self.max_categorical_cardinality = max_categorical_cardinality
        self.train_df   = None
        self.test_df    = None
        self.combined   = None
        self.dropped_cols: list[str] = []

    def load(self):
        self.train_df = pd.read_csv(self.train_path)
        self.test_df  = pd.read_csv(self.test_path)
        self._validate()
        self._normalise_categoricals()
        self._add_month_index()
        self._drop_low_quality_cols()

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

    def _normalise_categoricals(self):
        """Strip whitespace and title-case all string columns so variants like
        'One Year' and 'one year' are treated as the same category."""
        for df in [self.train_df, self.test_df]:
            str_cols = [c for c in df.select_dtypes(include="object").columns if c != "Month"]
            for col in str_cols:
                df[col] = (df[col]
    .str.replace('\xa0', ' ', regex=False)  # non-breaking spaces
    .str.strip()
    .str.lower()
    .str.replace(r'[-_]', ' ', regex=True)  # hyphens and underscores → space
    .str.replace(r'\s+', ' ', regex=True)   # collapse multiple spaces
    .str.strip()                             # strip again after replacements
)

    def _drop_low_quality_cols(self):
        """Drop columns that are useless for drift detection based on train cardinality:
        - Cardinality == 1: constant columns, no distribution to compare.
        - Categorical with cardinality > max_categorical_cardinality: high-cardinality
          categoricals (IDs, free text) where Chi-square is unreliable.
        Numeric columns are never dropped on cardinality alone.
        """
        feature_cols = [
            c for c in self.train_df.columns
            if c not in (self.DROP_COLS + ["month_idx", self._SPLIT_COL])
        ]

        to_drop = []
        for col in feature_cols:
            cardinality = self.train_df[col].nunique()
            if cardinality <= 1:
                to_drop.append((col, f"constant (cardinality={cardinality})"))
            elif not pd.api.types.is_numeric_dtype(self.train_df[col]) and cardinality > self.max_categorical_cardinality:
                to_drop.append((col, f"high-cardinality categorical (cardinality={cardinality})"))

        if to_drop:
            drop_names = [c for c, _ in to_drop]
            self.dropped_cols = drop_names
            self.train_df.drop(columns=drop_names, inplace=True)
            self.test_df.drop(columns=[c for c in drop_names if c in self.test_df.columns], inplace=True)
            for col, reason in to_drop:
                print(f"   Dropped '{col}': {reason}")
        else:
            print("   No columns dropped by cardinality filter.")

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
