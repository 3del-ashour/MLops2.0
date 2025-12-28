import pandas as pd
from typing import Dict, Any

# This module defines the feature transformation contract for the Serving API.
# The logic here MUST be identical to the feature engineering logic used during training
# to prevent training-serving skew.

# Global thresholds for multi-class classification.
# These values must be defined ONCE by the Data & Feature Engineer and imported across the project.
QUANTITY_THRESHOLDS = {
    "MEDIUM_MIN": 5,
    "HIGH_MIN": 15
}

def transform_raw_input(raw_data: Dict[str, Any]) -> pd.DataFrame:
    """
    Transforms a single raw transaction input (from the API) into a feature vector
    ready for model prediction.

    Args:
        raw_data: A dictionary representing the raw JSON input from the API.

    Returns:
        A pandas DataFrame with a single row of features.
    """
    # Convert raw dict to DataFrame
    df = pd.DataFrame([raw_data])

    # Apply feature engineering logic (Placeholder for Data & Feature Engineer's implementation)
    # Required logic includes:
    # - Hashing high-cardinality features (ItemCode, InvoiceNumber, BranchID)
    # - Extracting date features (day_of_week, month, is_weekend)

    # Placeholder implementation for demonstration:
    df['day_of_week'] = pd.to_datetime(df['Date']).dt.dayofweek
    df['month'] = pd.to_datetime(df['Date']).dt.month
    df['is_weekend'] = df['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
    df['item_code_hash'] = df['ItemCode'].apply(lambda x: len(str(x)) % 10)

    # Define the final set of feature columns
    feature_cols = [
        'day_of_week',
        'month',
        'is_weekend',
        'item_code_hash',
        # ... other features
    ]

    # Select and return only the feature columns
    return df[feature_cols]

def get_quantity_class(quantity: int) -> str:
    """
    Applies the global threshold logic to determine the quantity class.
    """
    if quantity < QUANTITY_THRESHOLDS["MEDIUM_MIN"]:
        return "LOW"
    elif quantity < QUANTITY_THRESHOLDS["HIGH_MIN"]:
        return "MEDIUM"
    else:
        return "HIGH"

if __name__ == '__main__':
    # Example usage for testing the transformation contract
    sample_input = {
        "Date": "2025-12-23",
        "BranchID": "B001",
        "BranchName": "Main Store",
        "InvoiceNumber": "INV-12345",
        "ItemCode": "ITM-987",
        "ItemName": "Product X",
        "QuantitySold": 10
    }
    features = transform_raw_input(sample_input)
    print("Transformed Features:")
    print(features)
    print(f"Quantity Class for 10: {get_quantity_class(10)}")
