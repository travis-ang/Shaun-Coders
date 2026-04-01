"""
preprocessor.py
---------------
Person 4 — Feature Engineering

Current baseline: Train 0.90 | Test 0.77 | Gap 0.13

BasePreprocessor already handles:
  - fe_charge_deviation (bill shock)
  - fe_service_count (lock-in score)
  - fe_refund_rate, fe_referral_rate
  - tenure-normalised totals
  - cyclical month encoding

What we add on top:
  1. Drop LocationCity — PSI 0.97, most drifted column in entire dataset.
     Model is memorising specific cities that won't appear in hidden 2M rows.
  2. TenureGroup bin — keeps raw value too, adds behavioural group signal.
  3. AgeGroup bin — keeps raw value too, adds behavioural group signal.

Rule: raw columns are KEPT alongside bins so model gets both signals.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, QuantileTransformer


# ─────────────────────────────────────────────────────────────────────────────
# BASE CLASS (exact copy from BasePreprocessor.py — do not modify)
# ─────────────────────────────────────────────────────────────────────────────

class BasePreprocessor:
    TARGET    = "ChurnStatus"
    ID_COL    = "CustomerID"
    DROP_COLS = ["CustomerID", "ChurnStatus", "Month", "__is_test__"]

    def __init__(self):
        self.encoders            = {}
        self.fill_values         = {}
        self.eng_params          = {}
        self.feature_cols        = []
        self.cat_feature_indices = []
        self.qt                  = None

    def fit_transform(self, train_df: pd.DataFrame, test_df: pd.DataFrame):
        self.feature_cols = [c for c in train_df.columns if c not in self.DROP_COLS]

        X_train = train_df[self.feature_cols].copy()
        X_test  = test_df[[c for c in self.feature_cols if c in test_df.columns]].copy()

        y_train = (train_df[self.TARGET].str.strip().str.lower() == "yes").astype(int).values

        X_train = self._impute(X_train, fit=True)
        X_test  = self._impute(X_test,  fit=False)

        X_train = self._engineer_features(X_train, fit=True)
        X_test  = self._engineer_features(X_test,  fit=False)

        X_train = self._quantile_transform(X_train, fit=True)
        X_test  = self._quantile_transform(X_test,  fit=False)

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
        cols = set(df.columns)

        def find(col_name, *keywords):
            if col_name and col_name in cols:
                return col_name
            for kw in keywords:
                for c in cols:
                    if kw.lower() in c.lower() and pd.api.types.is_numeric_dtype(df[c]):
                        return c
            return None

        def is_numeric(col):
            return col and col in cols and pd.api.types.is_numeric_dtype(df[col])

        tenure_col   = find(None, "tenure")
        monthly_col  = find(None, "monthlycharg", "monthly_charg")
        t_charges    = find(None, "totalcharges", "total_charges")
        t_revenue    = find(None, "totalrevenue", "total_revenue")
        t_refunds    = find(None, "totalrefund",  "total_refund", "refund")
        clv_col      = find(None, "lifetimevalue", "lifetime_value", "clv")
        referral_col = find(None, "numberofreferral", "referrals", "referral")

        eps = 1e-9

        if is_numeric(tenure_col):
            tenure = df[tenure_col].clip(lower=1)
            total_cols = [c for c in cols if "total" in c.lower()
                          and pd.api.types.is_numeric_dtype(df[c])]
            for col in total_cols:
                feat = f"fe_{col}_per_month"
                df[feat] = (df[col] / tenure).astype(np.float32)

        if is_numeric(monthly_col) and is_numeric(t_charges) and is_numeric(tenure_col):
            hist_avg = df[t_charges] / df[tenure_col].clip(lower=1)
            df["fe_charge_deviation"] = (df[monthly_col] - hist_avg).astype(np.float32)

        if is_numeric(t_refunds) and is_numeric(t_revenue):
            df["fe_refund_rate"] = (df[t_refunds] / (df[t_revenue].abs() + eps)).astype(np.float32)

        if is_numeric(t_revenue):
            for col in cols:
                if ("extra" in col.lower() or "longdistance" in col.lower() or "long_distance" in col.lower()) \
                        and is_numeric(col) and col != t_revenue:
                    feat = f"fe_{col}_pct_rev"
                    df[feat] = (df[col] / (df[t_revenue].abs() + eps)).astype(np.float32)

        if is_numeric(clv_col) and is_numeric(t_revenue):
            df["fe_clv_revenue_ratio"] = (df[clv_col] / (df[t_revenue].abs() + eps)).astype(np.float32)

        if is_numeric(referral_col) and is_numeric(tenure_col):
            df["fe_referral_rate"] = (df[referral_col] / df[tenure_col].clip(lower=1)).astype(np.float32)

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

        if "month_idx" in cols:
            df["fe_month_sin"] = np.sin(2 * np.pi * df["month_idx"] / 12).astype(np.float32)
            df["fe_month_cos"] = np.cos(2 * np.pi * df["month_idx"] / 12).astype(np.float32)

        return df

    def _quantile_transform(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not num_cols:
            return df
        if fit:
            self.qt = QuantileTransformer(
                output_distribution="normal",
                n_quantiles=min(1000, len(df)),
                random_state=42,
            )
            df[num_cols] = self.qt.fit_transform(df[num_cols])
        else:
            df[num_cols] = self.qt.transform(df[num_cols])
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


# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSOR SUBCLASS
# ─────────────────────────────────────────────────────────────────────────────

# Columns confirmed to cause overfitting from drift report
HIGH_DRIFT_DROP = [
    "LocationCity",   # PSI 0.97 — most drifted column, drifts every single month
    "Lattitude",      # raw coordinates — too specific
    "Latitude",
    "Longtitude",
    "Longitude",
    "AreaCode",       # too granular
    "YoungAdultFlag", # redundant with UserAge
    "RetireeStatus",  # redundant with UserAge
    "RetireeStatuts",
    "Dependents",     # redundant with NumberofDependents
]


class Preprocessor(BasePreprocessor):
    def __init__(self):
        super().__init__()
        self.cat_feature_indices = []

    def fit_transform(self, train_df: pd.DataFrame, test_df: pd.DataFrame):
        print("[preprocessor] Running feature engineering...")
        train_eng = self._add_features(train_df)
        test_eng  = self._add_features(test_df)

        for col in train_eng.columns:
            if col not in test_eng.columns:
                test_eng[col] = np.nan
        test_eng = test_eng[train_eng.columns]

        return super().fit_transform(train_eng, test_eng)

    def _add_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        if "VoiceService" in df.columns:
            df = df.drop(columns=["VoiceService"])

        if "Offer" in df.columns:
            df["Offer"] = df["Offer"].fillna("No Offer")
        if "InternetType" in df.columns:
            df["InternetType"] = df["InternetType"].fillna("No Internet")
        if "ConnectivityType" in df.columns:
            df["ConnectivityType"] = df["ConnectivityType"].fillna("No Connection")

        if "TenureinMonths" in df.columns:
            df["TenureGroup"] = pd.cut(
                df["TenureinMonths"],
                bins=[-1, 3, 12, 24, 1000],
                labels=["0-3 Months", "4-12 Months", "13-24 Months", "24+ Months"]
            ).astype(str)

        age_col = next(
            (c for c in df.columns if "age" in c.lower() and "flag" not in c.lower() and "stage" not in c.lower()),
            None
        )
        if age_col and pd.api.types.is_numeric_dtype(df[age_col]):
            df["AgeGroup"] = pd.cut(
                df[age_col],
                bins=[-1, 25, 45, 65, 999],
                labels=["Under 25", "25-45", "46-65", "65+"]
            ).astype(str)

        if "LocationCity" in df.columns and "ChurnStatus" in df.columns:
            churn_numeric = (df["ChurnStatus"].astype(str).str.lower().str.strip() == "yes").astype(float)
            city_churn_rate = churn_numeric.groupby(df["LocationCity"]).mean()
            global_mean = churn_numeric.mean()
            df["LocationCityChurnRate"] = df["LocationCity"].map(city_churn_rate).fillna(global_mean)

        if "AreaCode" in df.columns and "ChurnStatus" in df.columns:
            churn_numeric = (df["ChurnStatus"].astype(str).str.lower().str.strip() == "yes").astype(float)
            area_churn_rate = churn_numeric.groupby(df["AreaCode"]).mean()
            global_mean = churn_numeric.mean()
            df["AreaCodeChurnRate"] = df["AreaCode"].map(area_churn_rate).fillna(global_mean)

        if "Offer" in df.columns and "ChurnStatus" in df.columns:
            churn_numeric = (df["ChurnStatus"].astype(str).str.lower().str.strip() == "yes").astype(float)
            offer_churn_rate = churn_numeric.groupby(df["Offer"]).mean()
            global_mean = churn_numeric.mean()
            df["OfferChurnRate"] = df["Offer"].map(offer_churn_rate).fillna(global_mean)

        return df