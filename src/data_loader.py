"""
data_loader.py — Loads train and test CSVs, adds temporal index,
and provides a combined dataframe with a split marker for later separation.
"""

import pandas as pd


class DataLoader:
    TARGET    = "ChurnStatus"
    ID_COL    = "CustomerID"
    DROP_COLS = ["CustomerID", "ChurnStatus", "Month"]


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
        self._normalise_categoricals()
        self._drop_constant_columns()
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

    def _drop_constant_columns(self):
        """Drop columns where train has only one unique value — they carry no signal."""
        constant_cols = [
            c for c in self.train_df.columns
            if c not in (self.TARGET, self.ID_COL, "Month")
            and self.train_df[c].nunique() <= 1
        ]
        if constant_cols:
            print(f"   Dropping constant columns: {constant_cols}")
            self.train_df.drop(columns=constant_cols, inplace=True)
            self.test_df.drop(columns=[c for c in constant_cols if c in self.test_df.columns], inplace=True)

    def _validate(self):
        assert self.TARGET in self.train_df.columns, f"Missing '{self.TARGET}' in train"
        assert self.ID_COL in self.test_df.columns,  f"Missing '{self.ID_COL}' in test"

    def _add_month_index(self):
        for df in [self.train_df, self.test_df]:
            parsed = pd.to_datetime(df["Month"], format="%y-%b", errors="coerce")
            if parsed.isna().any():
                import warnings
                bad = df.loc[parsed.isna(), "Month"].unique().tolist()
                warnings.warn(f"[DataLoader] Could not parse Month values: {bad}. These rows get month_idx=-1.", RuntimeWarning)
            df["month_idx"] = (parsed.dt.year * 12 + parsed.dt.month).fillna(-1).astype(int)

    def _month_range(self, df):
        return ", ".join(
            df.drop_duplicates("month_idx")
            .sort_values("month_idx")["Month"]
            .tolist()
        )

    @property
    def test_ids(self):
        return self.test_df[self.ID_COL].values
