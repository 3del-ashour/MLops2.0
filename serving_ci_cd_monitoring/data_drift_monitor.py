import pandas as pd
import numpy as np
from scipy.stats import ks_2samp
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Configuration ---
BASELINE_DATA_PATH = "../data/processed/train.csv"
DRIFT_THRESHOLD_P_VALUE = 0.05

def load_data(path: str) -> pd.DataFrame:
    """Loads data from a CSV file."""
    if not os.path.exists(path):
        logger.error(f"Data file not found at: {path}")
        raise FileNotFoundError(f"Required data file not found: {path}")
    return pd.read_csv(path)

def check_data_drift(baseline_df: pd.DataFrame, production_df: pd.DataFrame):
    """
    Performs a two-sample Kolmogorov-Smirnov test for data drift
    on numerical features.
    """
    logger.info("Starting data drift check...")
    
    numerical_cols = baseline_df.select_dtypes(include=np.number).columns.tolist()
    
    drift_results = {}
    drift_detected = False

    for col in numerical_cols:
        if col not in production_df.columns:
            logger.warning(f"Column '{col}' not found in production data. Skipping.")
            continue
            
        baseline_feature = baseline_df[col].dropna()
        production_feature = production_df[col].dropna()
        
        if baseline_feature.empty or production_feature.empty:
            logger.warning(f"Feature '{col}' is empty in one or both datasets. Skipping.")
            continue

        # Perform the KS-test
        statistic, p_value = ks_2samp(baseline_feature, production_feature)
        
        is_drift = p_value < DRIFT_THRESHOLD_P_VALUE
        
        drift_results[col] = {
            "statistic": statistic,
            "p_value": p_value,
            "drift_detected": is_drift
        }
        
        if is_drift:
            drift_detected = True
            logger.warning(f"🚨 DRIFT DETECTED for feature '{col}' (p-value: {p_value:.4f})")
        else:
            logger.info(f"✅ No significant drift for feature '{col}' (p-value: {p_value:.4f})")

    if drift_detected:
        logger.error("Data drift detected in one or more features. ALERT TRIGGERED.")
    else:
        logger.info("No significant data drift detected.")
        
    return drift_results

if __name__ == '__main__':
    try:
        # Mock production data for demonstration
        mock_prod_data = {
            'day_of_week': np.random.randint(0, 7, 100),
            'month': np.random.randint(1, 13, 100),
            'is_weekend': np.random.randint(0, 2, 100),
            'item_code_hash': np.random.randint(0, 10, 100)
        }
        production_df = pd.DataFrame(mock_prod_data)
        
        # Create a mock baseline data file for the script to read
        baseline_data = {
            'day_of_week': np.random.randint(0, 7, 100),
            'month': np.random.randint(1, 13, 100),
            'is_weekend': np.random.randint(0, 2, 100),
            'item_code_hash': np.random.randint(0, 10, 100)
        }
        baseline_df = pd.DataFrame(baseline_data)
        
        # Save mock baseline data to the expected path
        os.makedirs("../data/processed", exist_ok=True)
        baseline_df.to_csv(BASELINE_DATA_PATH, index=False)
        
        logger.info(f"Mock baseline data saved to {BASELINE_DATA_PATH}")
        
        # Run the drift check
        results = check_data_drift(baseline_df, production_df)
        
        # Clean up mock file
        os.remove(BASELINE_DATA_PATH)
        os.rmdir("../data/processed")
        os.rmdir("../data")
        
    except Exception as e:
        logger.error(f"An error occurred during monitoring script execution: {e}")
