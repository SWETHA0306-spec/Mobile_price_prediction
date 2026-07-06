"""
preprocess.py - Data Preprocessing for Mobile Price Prediction
Handles scaling, feature engineering, and data validation.
"""

import pandas as pd
import numpy as np
import os


BINARY_COLS = ['Bluetooth', 'Dual_SIM', 'Four_G', 'Three_G', 'Touch_Screen', 'WiFi']
TARGET_COL  = 'Price_Range'
PRICE_LABELS = {0: 'Low', 1: 'Medium', 2: 'High', 3: 'Very High'}

def manual_scale(train_series: pd.Series, test_series: pd.Series):
    """Z-score normalise using train statistics only (prevents data leakage)."""
    mean = train_series.mean()
    std  = train_series.std()
    if std == 0:
        return train_series, test_series
    return (train_series - mean) / std, (test_series - mean) / std


def validate_dataframe(df: pd.DataFrame, name: str) -> None:
    """Basic sanity checks; prints warnings but does not raise."""
    n_missing = df.isnull().sum().sum()
    if n_missing:
        print(f"  [WARN] {name}: {n_missing} missing values detected.")
    duplicates = df.duplicated().sum()
    if duplicates:
        print(f"  [WARN] {name}: {duplicates} duplicate rows detected.")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features that may improve model performance."""
    df = df.copy()
    if 'Screen_H' in df.columns and 'Screen_W' in df.columns:
        df['Screen_Area'] = df['Screen_H'] * df['Screen_W']

    if 'Pixel_H' in df.columns and 'Pixel_W' in df.columns:
        df['Total_Pixels'] = df['Pixel_H'] * df['Pixel_W']

    if 'Ram' in df.columns and 'Cores' in df.columns:
        df['RAM_Per_Core'] = df['Ram'] / df['Cores'].replace(0, 1)

    connectivity_cols = [c for c in ['Bluetooth', 'WiFi', 'Three_G', 'Four_G'] if c in df.columns]
    if connectivity_cols:
        df['Connectivity_Score'] = df[connectivity_cols].sum(axis=1)

    return df

def preprocess_data(train_path: str, test_path: str, output_dir: str,
                    add_features: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """
    Full preprocessing pipeline.

    Returns
    -------
    X_train_scaled, X_test_scaled, y_train
    """
    print("=" * 60)
    print("  Mobile Price Prediction – Preprocessing Pipeline")
    print("=" * 60)

    print(f"\n[1/5] Loading data …")
    train_df = pd.read_csv(train_path)
    test_df  = pd.read_csv(test_path)
    print(f"  Train : {train_df.shape}  |  Test : {test_df.shape}")

    validate_dataframe(train_df, "train")
    validate_dataframe(test_df,  "test")

    print(f"\n[2/5] Separating target column ({TARGET_COL}) …")
    y_train  = train_df[TARGET_COL]
    X_train  = train_df.drop(columns=[TARGET_COL])

    X_test = test_df.drop(columns=['id'], errors='ignore')

    common_cols = [c for c in X_train.columns if c in X_test.columns]
    X_train = X_train[common_cols]
    X_test  = X_test[common_cols]
    print(f"  Common feature columns : {len(common_cols)}")
    print(f"  Class distribution     :\n{y_train.value_counts().sort_index().rename(PRICE_LABELS).to_string()}")

    if add_features:
        print(f"\n[3/5] Engineering new features …")
        X_train = engineer_features(X_train)
        X_test  = engineer_features(X_test)
        new_feats = [c for c in X_train.columns if c not in common_cols]
        print(f"  Added : {new_feats}")
    else:
        print(f"\n[3/5] Skipping feature engineering.")

    print(f"\n[4/5] Scaling numerical features …")
    binary_cols_present = [c for c in BINARY_COLS if c in X_train.columns]
    num_cols = [c for c in X_train.columns if c not in binary_cols_present]

    X_train_scaled = X_train.copy()
    X_test_scaled  = X_test.copy()

    for col in num_cols:
        X_train_scaled[col], X_test_scaled[col] = manual_scale(X_train[col], X_test[col])

    print(f"  Scaled {len(num_cols)} numerical columns.")
    print(f"  Left untouched: {binary_cols_present}")

    print(f"\n[5/5] Saving processed files to '{output_dir}' …")
    os.makedirs(output_dir, exist_ok=True)

    train_out = pd.concat([X_train_scaled, y_train], axis=1)
    train_out.to_csv(os.path.join(output_dir, 'train_preprocessed.csv'), index=False)
    X_test_scaled.to_csv(os.path.join(output_dir, 'test_preprocessed.csv'), index=False)

    print(f"  ✓  train_preprocessed.csv  ({train_out.shape})")
    print(f"  ✓  test_preprocessed.csv   ({X_test_scaled.shape})")
    print("\nPreprocessing complete!\n")

    return X_train_scaled, X_test_scaled, y_train


if __name__ == "__main__":
    BASE  = os.path.dirname(os.path.abspath(__file__))
    preprocess_data(
        train_path  = os.path.join(BASE, 'data', 'train.csv'),
        test_path   = os.path.join(BASE, 'data', 'test.csv'),
        output_dir  = os.path.join(BASE, 'data'),
    )
