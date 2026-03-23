import numpy as np
import pandas as pd

def calculate_median_marginal_weights(combined_df, critical_drift_columns, split_col="__is_test__"):
    """
    Calculates weights for multiple columns using purely statistical frequencies,
    combining them safely via the median to prevent weight explosion.
    """
    print("📊 Calculating Median Marginal Weights...")
    calc_df = combined_df.copy()
    
    is_train = calc_df[split_col] == 0
    is_test = calc_df[split_col] == 1
    
    # We will store the independent weights for each column here
    column_weight_arrays = []
    
    for col in critical_drift_columns:
        # 1. Coarse Binning (Max 3 bins for numerics)
        if pd.api.types.is_numeric_dtype(calc_df[col]):
            # Use 3 bins (Low, Medium, High)
            binned_series = pd.qcut(calc_df[col], q=3, labels=['Low', 'Med', 'High'], duplicates='drop')
        else:
            binned_series = calc_df[col]
            
        # 2. Calculate Frequencies independently for this specific column
        train_freq = binned_series[is_train].value_counts(normalize=True)
        test_freq = binned_series[is_test].value_counts(normalize=True)
        
        # 3. Calculate Density Ratio (Weight) for this column
        ratio_map = {}
        all_categories = set(train_freq.index) | set(test_freq.index)
        
        for cat in all_categories:
            # Test Freq / Train Freq (Add 1e-5 to prevent divide by zero)
            ratio_map[cat] = test_freq.get(cat, 0) / (train_freq.get(cat, 0) + 1e-5)
            
        # 4. Map the weights back to the training rows
        col_weights = binned_series[is_train].map(ratio_map).fillna(1.0).values
        column_weight_arrays.append(col_weights)

    # --- PHASE 5: The Safe Combination (Median) ---
    # Stack all the independent column weights into a 2D array
    # Shape: (Number of training rows, Number of drifted columns)
    stacked_weights = np.column_stack(column_weight_arrays)
    
    # Take the median across the columns for each row
    # This prevents the exponential explosion caused by multiplying correlated columns
    median_row_weights = np.median(stacked_weights, axis=1)
    
    # --- PHASE 6: Clip and Normalize ---
    clipped_weights = np.clip(median_row_weights, a_min=0.1, a_max=5.0)
    final_weights = clipped_weights / np.mean(clipped_weights)
    
    print("✅ Median Marginal Weights calculated successfully.")
    return final_weights

# === HOW TO USE IT ===
# critical_cols = ['MonthlyCharge', 'InternetType', 'DataUsageAvg']
# my_weights = calculate_median_marginal_weights(combined, critical_cols)
# 
# trainer = Trainer()
# trainer.train(X_train, y_train, sample_weights=my_weights)