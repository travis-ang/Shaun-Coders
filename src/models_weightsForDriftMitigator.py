#specific rows rather than just the months 
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

def calculate_domain_weights(combined_df, split_col="__is_test__"):
    """
    Calculates row-level importance weights using a Domain Classifier.
    
    Args:
        combined_df: DataFrame containing both train and test rows.
        split_col: The column indicating if a row is test (1) or train (0).
        
    Returns:
        An array of weights specifically for the TRAINING rows.
    """
    print("🚀 Training Domain Classifier to calculate drift weights...")
    
    # --- PHASE 1: Prepare Data for the Dummy Model ---
    # We drop the split column, target, and IDs so the dummy model doesn't cheat
    cols_to_drop = [split_col, 'ChurnStatus', 'CustomerID', 'Month']
    features_only = combined_df.drop(columns=[c for c in cols_to_drop if c in combined_df.columns])
    
    # Hard-encode text to math just for the Random Forest to read it
    X_domain = pd.get_dummies(features_only, drop_first=True)
    
    # Our target: 1 if the row is from the Test set (Current Reality), 0 if Train
    y_domain = combined_df[split_col] 
    
    # --- PHASE 2: Train the Estimator ---
    # We use max_depth=5 to capture broad shifts (like the $10 price jump) 
    # without overfitting to tiny, irrelevant noise.
    domain_model = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42, n_jobs=-1)
    domain_model.fit(X_domain, y_domain)
    
    # --- PHASE 3: Calculate Weights for Training Rows ---
    is_train = combined_df[split_col] == 0
    X_train_domain = X_domain[is_train]
    
    # Get the probability (0.0 to 1.0) that each training row "looks like" a test row
    probabilities = domain_model.predict_proba(X_train_domain)[:, 1]
    
    # Convert probability to a Density Ratio Weight 
    # Formula: Prob(Test) / Prob(Train) -> prob / (1 - prob)
    # We add 1e-5 to the denominator to mathematically prevent dividing by zero
    raw_weights = probabilities / (1.0 - probabilities + 1e-5)
    
    # --- PHASE 4: Clip and Normalize (Crucial for LightGBM) ---
    # Cap extreme weights so a single row doesn't break the model
    clipped_weights = np.clip(raw_weights, a_min=0.1, a_max=5.0)
    
    # Normalize so the average weight remains 1.0
    final_train_weights = clipped_weights / np.mean(clipped_weights)
    
    print("✅ Weights successfully calculated, clipped, and normalized.")
    return final_train_weights