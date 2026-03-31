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
        self.encoders            = {}
        self.fill_values         = {}
        self.eng_params          = {}
        self.feature_cols        = []
        self.cat_feature_indices = []  # indices into X_train/X_test for LightGBM

    def fit_transform(self, train_df: pd.DataFrame, test_df: pd.DataFrame):
        self.feature_cols = [c for c in train_df.columns if c not in self.DROP_COLS]

        X_train = train_df[self.feature_cols].copy()
        X_test  = test_df[[c for c in self.feature_cols if c in test_df.columns]].copy()

        y_train = (train_df[self.TARGET].str.strip().str.lower() == "yes").astype(int).values

        # Fit on train only, transform both
        X_train = self._impute(X_train, fit=True)
        X_test  = self._impute(X_test,  fit=False)

        X_train = self._engineer_features(X_train, fit=True)
        X_test  = self._engineer_features(X_test,  fit=False)

        X_train = self._encode(X_train, fit=True)
        X_test  = self._encode(X_test,  fit=False)

        self.cat_feature_indices = [
            i for i, col in enumerate(X_train.columns) if col in self.encoders
        ]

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

    def _engineer_features(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        """
        Adds derived features using name-pattern detection.
        All column lookups are guarded — missing columns are silently skipped.
        fit=True learns and stores any needed params; fit=False reuses them.
        """
        cols = set(df.columns)

        def find(col_name, *keywords):
            """Return col_name if it's in df, else find first col matching any keyword."""
            if col_name and col_name in cols:
                return col_name
            for kw in keywords:
                for c in cols:
                    if kw.lower() in c.lower() and pd.api.types.is_numeric_dtype(df[c]):
                        return c
            return None

        def is_numeric(col):
            return col and col in cols and pd.api.types.is_numeric_dtype(df[col])

        # ── Discover key columns by name pattern ─────────────────────────────
        tenure_col   = find(None, "tenure")
        monthly_col  = find(None, "monthlycharg", "monthly_charg")
        t_charges    = find(None, "totalcharges", "total_charges")
        t_revenue    = find(None, "totalrevenue", "total_revenue")
        t_refunds    = find(None, "totalrefund",  "total_refund", "refund")
        clv_col      = find(None, "lifetimevalue", "lifetime_value", "clv")
        referral_col = find(None, "numberofreferral", "referrals", "referral")

        eps = 1e-9  # avoid division by zero

        # ── 1. Tenure-normalised totals ───────────────────────────────────────
        if is_numeric(tenure_col):
            tenure = df[tenure_col].clip(lower=1)
            total_cols = [c for c in cols if "total" in c.lower()
                          and pd.api.types.is_numeric_dtype(df[c])]
            for col in total_cols:
                feat = f"fe_{col}_per_month"
                df[feat] = (df[col] / tenure).astype(np.float32)

        # ── 2. Monthly charge deviation from historical avg ───────────────────
        if is_numeric(monthly_col) and is_numeric(t_charges) and is_numeric(tenure_col):
            hist_avg = df[t_charges] / df[tenure_col].clip(lower=1)
            df["fe_charge_deviation"] = (df[monthly_col] - hist_avg).astype(np.float32)

        # ── 3. Refund rate ────────────────────────────────────────────────────
        if is_numeric(t_refunds) and is_numeric(t_revenue):
            df["fe_refund_rate"] = (df[t_refunds] / (df[t_revenue].abs() + eps)).astype(np.float32)

        # ── 4. Extra / long-distance charges as fraction of revenue ──────────
        if is_numeric(t_revenue):
            for col in cols:
                if ("extra" in col.lower() or "longdistance" in col.lower() or "long_distance" in col.lower()) \
                        and is_numeric(col) and col != t_revenue:
                    feat = f"fe_{col}_pct_rev"
                    df[feat] = (df[col] / (df[t_revenue].abs() + eps)).astype(np.float32)

        # ── 5. CLV-to-revenue ratio ───────────────────────────────────────────
        if is_numeric(clv_col) and is_numeric(t_revenue):
            df["fe_clv_revenue_ratio"] = (df[clv_col] / (df[t_revenue].abs() + eps)).astype(np.float32)

        # ── 6. Referral rate (referrals per month of tenure) ──────────────────
        if is_numeric(referral_col) and is_numeric(tenure_col):
            df["fe_referral_rate"] = (df[referral_col] / df[tenure_col].clip(lower=1)).astype(np.float32)

        # ── 7. Service count (binary yes/no columns) ──────────────────────────
        # Detected AFTER imputation so there are no NaNs; values are already lowercased
        # by DataLoader._normalise_categoricals.
        if fit:
            self.eng_params["binary_cols"] = [
                c for c in cols
                if df[c].dtype == object
                and set(df[c].str.strip().dropna().unique()).issubset({"yes", "no"})
            ]
        binary_cols = [c for c in self.eng_params.get("binary_cols", []) if c in cols]
        if binary_cols:
            svc_matrix = df[binary_cols].apply(
                lambda s: (s.str.strip() == "yes").astype(np.int8)
            )
            df["fe_service_count"] = svc_matrix.sum(axis=1).astype(np.int16)

        # ── 8. Cyclical month encoding ────────────────────────────────────────
        if "month_idx" in cols:
            df["fe_month_sin"] = np.sin(2 * np.pi * df["month_idx"] / 12).astype(np.float32)
            df["fe_month_cos"] = np.cos(2 * np.pi * df["month_idx"] / 12).astype(np.float32)

        return df

    def _encode(self, df: pd.DataFrame, fit: bool):
        cat_cols = df.select_dtypes(include=["object", "category"]).columns
        for col in cat_cols:
            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.encoders[col] = le
            else:
                if col not in self.encoders:
                    continue
                le = self.encoders[col]
                known = set(le.classes_)
                values = df[col].astype(str)
                unseen = set(values.unique()) - known
                if unseen:
                    import warnings
                    warnings.warn(
                        f"[BasePreprocessor] Column '{col}' has unseen categories: {unseen}. "
                        f"Encoding as -1.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                df[col] = values.apply(lambda x: le.transform([x])[0] if x in known else -1)
        return df
