"""
preprocessor.py
---------------
Person 4 — Feature Engineering & Preprocessing

Built on the proven baseline (0.7064) with targeted improvements:

  ADDED vs baseline:
    1. Drop demographic noise: married, usergender, numberofdependents,
       country, state — these describe WHO someone is, not WHAT they do.
       Patterns like "married people churn less" appear in 70k rows but
       won't hold on 2M hidden rows from different time periods.

    2. geo_region — lat/long binned into 6 broad US regions.
       Exact coordinates memorise addresses. Broad regions carry real
       signal (urban competition, network coverage) and generalise.

    3. monthly_charge_tier — monthlycharge binned into 4 price tiers.
       Exact dollar amounts memorise pricing. Tiers generalise.

  UNCHANGED from baseline:
    - bill_spike_amount, overage_pain_index, total_services_subscribed
    - tenure_group, age_group, population_group bins
    - .astype('category') for LightGBM native handler
    - combine train+test before engineering

Rule: WHO someone is = demographic noise = drop.
      WHAT they do    = behavioural signal = keep.
"""

import pandas as pd
import numpy as np

TARGET_COL = "churnstatus"

# ── Columns to drop ───────────────────────────────────────────────────────────

BASELINE_DROP = [
    "customerid",       # confirmed identifier
    "lattitude",        # raw coordinate — replaced by geo_region
    "longtitude",       # raw coordinate — replaced by geo_region (typo in dataset)
    "areacode",         # too granular
    "locationcity",     # too granular
    "youngadultflag",   # redundant with userage
    "retireestauts",    # redundant with userage (typo in dataset)
    "dependents",       # redundant with numberofdependents
    "month",            # confirmed temporal trap
]

DEMOGRAPHIC_DROP = [
    "usergender",           # WHO someone is — doesn't drive churn
    "married",              # WHO someone is — weak signal, won't generalise
    "numberofdependents",   # model memorises exact numbers 0,1,2,3
    "country",              # near-zero variance
    "state",                # model memorises specific states
]

ALL_DROP = BASELINE_DROP + DEMOGRAPHIC_DROP

# ── Service columns for lock-in score ────────────────────────────────────────

SERVICE_COLS = [
    "voiceservice", "cybersecuritysvc", "cloudstoragesvc",
    "hardwareinsurance", "prioritysupport",
    "videosvc_a", "videosvc_b", "audiosvc",
]


# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSOR CLASS
# ─────────────────────────────────────────────────────────────────────────────

class Preprocessor:

    def __init__(self):
        self.train_columns = None

    def fit_transform(self, train_df: pd.DataFrame, test_df: pd.DataFrame):
        """
        Combine → engineer → split back.
        Combining before engineering guarantees categories are
        always consistent between train and test.

        Returns: X_train, y_train, X_test
        """
        print("[preprocessor] Combining train + test...")
        train_tagged              = train_df.copy()
        test_tagged               = test_df.copy()
        train_tagged["__split__"] = "train"
        test_tagged["__split__"]  = "test"

        combined = pd.concat([train_tagged, test_tagged], axis=0, ignore_index=True)
        print(f"[preprocessor] Combined shape: {combined.shape}")

        combined = self._engineer(combined)

        # Split back
        train_eng = (
            combined[combined["__split__"] == "train"]
            .drop(columns=["__split__"])
            .reset_index(drop=True)
        )
        test_eng = (
            combined[combined["__split__"] == "test"]
            .drop(columns=["__split__"])
            .reset_index(drop=True)
        )

        # Extract target
        if TARGET_COL not in train_eng.columns:
            raise ValueError(
                f"Target '{TARGET_COL}' not found. "
                f"Columns available: {list(train_eng.columns)}"
            )

        y_train = (
            train_eng[TARGET_COL]
            .astype(str).str.strip().str.lower()
            .map({"yes": 1, "1": 1, "true": 1})
            .fillna(0)
            .astype(int)
            .values
        )
        train_eng.drop(columns=[TARGET_COL], inplace=True)
        if TARGET_COL in test_eng.columns:
            test_eng.drop(columns=[TARGET_COL], inplace=True)

        # Align columns — train is source of truth
        self.train_columns = train_eng.columns.tolist()
        for col in self.train_columns:
            if col not in test_eng.columns:
                test_eng[col] = 0
        test_eng = test_eng[self.train_columns]

        # Fill numeric nulls
        num_cols = train_eng.select_dtypes(include=[np.number]).columns
        train_eng[num_cols] = train_eng[num_cols].fillna(0)
        test_eng[num_cols]  = test_eng[num_cols].fillna(0)

        print(
            f"[preprocessor] ✓ "
            f"X_train: {train_eng.shape} | "
            f"y_train: {y_train.shape} | "
            f"X_test: {test_eng.shape}"
        )
        return train_eng, y_train, test_eng

    # ─────────────────────────────────────────────────────────────────────────

    def _engineer(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # Normalise column names — drift mitigator may output any casing
        df.columns = df.columns.str.lower().str.strip()

        # ── IMPROVEMENT 1: Geo binning (before dropping lat/long) ─────────
        #
        # Raw coordinates memorise specific addresses = overfitting
        # 6 broad regions carry real signal (competition, coverage)
        # and generalise to the 2M hidden rows
        lat_col = next((c for c in ["lattitude", "latitude"]   if c in df.columns), None)
        lon_col = next((c for c in ["longtitude", "longitude"] if c in df.columns), None)

        if lat_col and lon_col:
            df["geo_region"] = df.apply(
                lambda row: _assign_region(row[lat_col], row[lon_col]), axis=1
            ).astype("category")
            print("[preprocessor] Created geo_region")

        # ── Drop all noise ────────────────────────────────────────────────
        cols_to_drop = [c for c in ALL_DROP if c in df.columns]
        df = df.drop(columns=cols_to_drop)
        print(f"[preprocessor] Dropped {len(cols_to_drop)} columns")

        # ── BASELINE: 3 proven engineered features ────────────────────────
        #
        # These are the only 3 features confirmed to improve AUPRC.
        # Do not add more ratio features — they share source columns
        # and add noise, not signal.

        # Bill Shock — relative to their OWN history, survives price changes
        safe_tenure               = df["tenureinmonths"].replace(0, 1)
        hist_avg                  = df["totalcharges"] / safe_tenure
        df["bill_spike_amount"]   = df["monthlycharge"] - hist_avg

        # Overage Pain — % of lifetime spend on penalty fees
        safe_charges              = df["totalcharges"].replace(0, 1)
        df["overage_pain_index"]  = df["totalextradatacharges"] / safe_charges

        # Ecosystem Lock-in — bundled services = too painful to leave
        svc_present = [c for c in SERVICE_COLS if c in df.columns]
        df["total_services_subscribed"] = (
            df[svc_present]
            .map(lambda x: 1 if str(x).strip().lower() == "yes" else 0)
            .sum(axis=1)
        )

        # ── BASELINE: Bin continuous features ────────────────────────────
        #
        # Forces model to learn ranges, not exact values.
        # Exact values = memorisation. Ranges = generalisation.

        df["tenure_group"] = pd.cut(
            df["tenureinmonths"],
            bins=[-1, 3, 12, 24, 1000],
            labels=["0-3 Months", "4-12 Months", "13-24 Months", "24+ Months"]
        )
        df["age_group"] = pd.cut(
            df["userage"],
            bins=[0, 24, 45, 65, 120],
            labels=["Under 25", "25-45", "46-65", "65+"]
        )
        df["population_group"] = pd.cut(
            df["population"],
            bins=[0, 50000, 250000, np.inf],
            labels=["Rural", "Suburban", "Urban"]
        )
        df = df.drop(columns=["tenureinmonths", "userage", "population"])

        # ── IMPROVEMENT 2: Bin monthly charge ────────────────────────────
        #
        # Exact dollar amount = memorises specific price points
        # Price tier = generalises across price changes
        df["monthly_charge_tier"] = pd.cut(
            df["monthlycharge"],
            bins=[0, 35, 65, 90, np.inf],
            labels=["Budget", "Mid", "Premium", "Ultra"]
        )
        df = df.drop(columns=["monthlycharge"])

        # ── Cast all string/object cols to category ───────────────────────
        # LightGBM handles category dtype natively and finds optimal splits
        # This is better than label encoding for every categorical column
        object_cols = df.select_dtypes(include=["object", "string"]).columns
        for col in object_cols:
            df[col] = df[col].astype("category")

        return df


# ─────────────────────────────────────────────────────────────────────────────
# HELPER
# ─────────────────────────────────────────────────────────────────────────────

def _assign_region(lat, lon):
    """
    Bins lat/long into 6 broad US regions.
    Broad enough to generalise, specific enough to carry
    real signal (urban competition, network coverage).
    """
    try:
        lat, lon = float(lat), float(lon)
    except (ValueError, TypeError):
        return "Unknown"

    if lat >= 45:
        return "Northwest" if lon < -100 else "Northeast"
    elif lat >= 35:
        if lon < -100:
            return "Southwest"
        elif lon < -85:
            return "Midwest"
        else:
            return "Southeast"
    else:
        return "South"