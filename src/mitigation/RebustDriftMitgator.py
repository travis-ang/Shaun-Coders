import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

class RobustDriftMitigator:
    def __init__(self, split_col="__is_test__", max_months_old=12, psi_drop_threshold=0.25):
        """
        Args:
            split_col: The column indicating train (0) vs test (1).
            max_months_old: Hard cutoff for training data age.
            psi_drop_threshold: If a feature's PSI exceeds this AND it drives domain separation, drop it.
        """
        self.split_col = split_col
        self.max_months_old = max_months_old
        self.psi_drop_threshold = psi_drop_threshold
        self.mitigation_log = {}
        self.dropped_features = []

    def mitigate(self, combined_df: pd.DataFrame, drift_report: dict):
        """
        Returns:
            clean_df: Dataframe with obsolete rows and toxic features removed.
            sample_weights: 1D numpy array of row-level weights for the training algorithm.
        """
        df = combined_df.copy()
        print("🚀 Starting Robust Drift Mitigation Pipeline...")

        # ── 1. Temporal Hard-Cutoff ──────────────────────────────────────────────
        # Instead of giving old data a tiny weight, we physically remove it to reduce noise.
        if "month_idx" in df.columns:
            is_train = df[self.split_col] == 0
            max_train_month = df.loc[is_train, "month_idx"].max()
            
            # Keep all Test rows, AND Train rows within the age limit
            is_recent_enough = (df[self.split_col] == 1) | ((max_train_month - df["month_idx"]) <= self.max_months_old)
            
            rows_before = len(df)
            df = df[is_recent_enough].copy()
            rows_dropped = rows_before - len(df)
            
            self.mitigation_log['temporal_cutoff'] = f"Dropped {rows_dropped} obsolete training rows."
            print(f" ✂️ Temporal Cutoff: Dropped {rows_dropped} rows older than {self.max_months_old} months.")

        # ── 2. Feature Amputation (Trimming Toxic Columns) ───────────────────────
        # We train a quick "scout" domain classifier to see which features are causing the drift
        cols_to_exclude = [self.split_col, 'ChurnStatus', 'CustomerID', 'Month', 'month_idx', 'split']
        features_only = df.drop(columns=[c for c in cols_to_exclude if c in df.columns])
        
        X_scout = pd.get_dummies(features_only, drop_first=True)
        y_scout = df[self.split_col]
        
        scout_model = RandomForestClassifier(n_estimators=30, max_depth=3, random_state=42, n_jobs=-1)
        scout_model.fit(X_scout, y_scout)

        # Map dummy feature importances back to base columns
        importance_dict = dict(zip(X_scout.columns, scout_model.feature_importances_))
        
        for col, stats in drift_report.items():
            if col not in df.columns:
                continue
                
            psi = stats.get("psi", 0.0)
            
            # Check if any dummy variant of this column has high importance (> 0.02)
            is_domain_driver = any(imp > 0.02 for feat, imp in importance_dict.items() if feat.startswith(col))
            
            if psi >= self.psi_drop_threshold and is_domain_driver:
                self.dropped_features.append(col)
                self.mitigation_log[col] = f"Dropped (PSI: {psi:.2f}, High Domain Shift)"

        if self.dropped_features:
            df = df.drop(columns=self.dropped_features)
            print(f" 🗑️ Feature Amputation: Dropped {len(self.dropped_features)} irrecoverable features: {self.dropped_features}")

        # ── 3. Corrected Density Ratio Weighting ─────────────────────────────────
        # Now we train the FINAL domain classifier on the healthy features
        print(" ⚖️ Calculating corrected multivariate domain weights...")
        features_only = df.drop(columns=[c for c in cols_to_exclude if c in df.columns])
        X_domain = pd.get_dummies(features_only, drop_first=True)
        y_domain = df[self.split_col]

        domain_model = RandomForestClassifier(n_estimators=50, max_depth=4, random_state=42, n_jobs=-1)
        domain_model.fit(X_domain, y_domain)

        is_train_mask = df[self.split_col] == 0
        is_test_mask = df[self.split_col] == 1

        # MATHEMATICAL CORRECTION: Calculate Priors
        prior_train = is_train_mask.sum() / len(df)
        prior_test = is_test_mask.sum() / len(df)

        # Get probabilities for Train rows only
        X_train_domain = X_domain[is_train_mask]
        probabilities = domain_model.predict_proba(X_train_domain)[:, 1]

        # MATHEMATICAL CORRECTION: The True Density Ratio Formula
        raw_weights = (probabilities / prior_test) / ((1.0 - probabilities + 1e-5) / prior_train)

        # Clip extreme weights to prevent variance explosion (a few rows dominating the model)
        clipped_weights = np.clip(raw_weights, a_min=0.1, a_max=5.0)
        
        # Normalize so the mean weight of training data remains exactly 1.0
        final_train_weights = clipped_weights / np.mean(clipped_weights)

        # Assemble the final sample_weights array (Test rows get weight 1.0)
        sample_weights = np.ones(len(df))
        sample_weights[is_train_mask] = final_train_weights

        self.mitigation_log['weighting'] = "Applied prior-corrected density ratio weights."
        print("✅ Mitigation Complete.")

        return df, sample_weights
