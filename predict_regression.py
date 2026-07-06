"""
predict_regression.py - Generate Actual Price Predictions
Loads the regression model and predicts mobile phone prices
"""

import os
import json
import pickle
import pandas as pd
import numpy as np
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')


def predict():
    print("=" * 60)
    print("  Mobile Price Prediction – Price Estimation (Regression)")
    print("=" * 60)

    # ── Load model ────────────────────────────────────────────────
    model_path = os.path.join(MODELS_DIR, 'best_model_regression.pkl')
    if not os.path.exists(model_path):
        print("  [ERROR] No regression model found. Run train_regression.py first.")
        return

    with open(model_path, 'rb') as f:
        bundle = pickle.load(f)

    model = bundle['model']
    name = bundle['name']
    features = bundle['features']
    mean_price = bundle.get('mean', 0)
    std_price = bundle.get('std', 1)
    
    print(f"\n  Loaded model : {name}")

    # ── Load test data ────────────────────────────────────────────
    test_path = os.path.join(DATA_DIR, 'test_preprocessed.csv')
    X_test = pd.read_csv(test_path)

    # Align features
    missing = [f for f in features if f not in X_test.columns]
    if missing:
        print(f"  [WARN] Missing features in test set: {missing}")
        for col in missing:
            X_test[col] = 0
    X_test = X_test[features]

    print(f"  Test samples : {len(X_test)}")

    # ── Predict prices ────────────────────────────────────────────
    predictions = model.predict(X_test)
    
    # Ensure prices are positive
    predictions = np.maximum(predictions, 5000)

    # ── Save predictions ──────────────────────────────────────────
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    submission = pd.DataFrame({
        'id': range(len(predictions)),
        'Predicted_Price': predictions.round(2),
        'Price_Category': pd.cut(predictions, 
                                 bins=[0, 15000, 35000, 60000, float('inf')],
                                 labels=['Low', 'Medium', 'High', 'Very High']),
    })
    
    out_path = os.path.join(OUTPUT_DIR, 'price_predictions.csv')
    submission.to_csv(out_path, index=False)
    print(f"  [OK] Price predictions saved -> outputs/price_predictions.csv")

    # ── Export feature importance ──────────────────────────────────
    if hasattr(model, 'feature_importances_'):
        importances_df = pd.DataFrame({
            'Feature': features,
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=False).reset_index(drop=True)
        
        importance_path = os.path.join(OUTPUT_DIR, 'feature_importance_regression.csv')
        importances_df.to_csv(importance_path, index=False)
        print(f"  [OK] Feature importance saved -> outputs/feature_importance_regression.csv")

    # ── Save model metadata ────────────────────────────────────────
    metadata = {
        'model_name': name,
        'task': 'Regression (Actual Price Prediction)',
        'num_features': len(features),
        'num_predictions': len(predictions),
        'timestamp': datetime.now().isoformat(),
        'price_statistics': {
            'mean': float(predictions.mean().round(2)),
            'median': float(np.median(predictions).round(2)),
            'std': float(predictions.std().round(2)),
            'min': float(predictions.min().round(2)),
            'max': float(predictions.max().round(2)),
        },
        'features_used': features
    }
    
    metadata_path = os.path.join(OUTPUT_DIR, 'model_metadata_regression.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"  [OK] Model metadata saved -> outputs/model_metadata_regression.json")

    # ── Print summary ──────────────────────────────────────────────
    print(f"\n  Price Statistics:")
    print(f"    Mean          : Rs.{predictions.mean():.2f}")
    print(f"    Median        : Rs.{np.median(predictions):.2f}")
    print(f"    Std Dev       : Rs.{predictions.std():.2f}")
    print(f"    Min/Max       : Rs.{predictions.min():.2f} / Rs.{predictions.max():.2f}")
    
    print(f"\n  Price Category Distribution:")
    for category, count in submission['Price_Category'].value_counts().items():
        print(f"    {category:<12}  {count:>4}  ({count/len(submission)*100:.1f}%)")
    
    # ── Save prediction summary ────────────────────────────────────
    summary_path = os.path.join(OUTPUT_DIR, 'price_prediction_summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("  MOBILE PRICE PREDICTION - PRICE ESTIMATION SUMMARY\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Model                : {name}\n")
        f.write(f"Task                 : Regression (Actual Price Prediction)\n")
        f.write(f"Timestamp            : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total Predictions    : {len(predictions)}\n")
        f.write(f"Features Used        : {len(features)}\n\n")
        
        f.write("Price Statistics (INR):\n")
        f.write(f"  Mean          : ₹{predictions.mean():.2f}\n")
        f.write(f"  Median        : ₹{np.median(predictions):.2f}\n")
        f.write(f"  Std Dev       : ₹{predictions.std():.2f}\n")
        f.write(f"  Min           : ₹{predictions.min():.2f}\n")
        f.write(f"  Max           : ₹{predictions.max():.2f}\n\n")
        
        f.write("Price Category Distribution:\n")
        for category, count in submission['Price_Category'].value_counts().items():
            pct = (count/len(submission)*100)
            f.write(f"  {category:<12}  {count:>5}  ({pct:>5.1f}%)\n")
        
        f.write(f"\nOutput Files:\n")
        f.write(f"  - price_predictions.csv (with actual prices)\n")
        f.write(f"  - model_metadata_regression.json (model info)\n")
        f.write(f"  - feature_importance_regression.csv (feature rankings)\n")
        f.write(f"  - price_prediction_summary.txt (this file)\n")
    
    print(f"  [OK] Summary saved -> outputs/price_prediction_summary.txt")
    print("\n" + "=" * 60)
    print("  Price prediction complete! All outputs ready.")
    print("=" * 60)


if __name__ == '__main__':
    predict()
