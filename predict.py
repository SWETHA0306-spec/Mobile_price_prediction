"""
predict.py - Generate Predictions on Test Data
Loads the saved best model and produces submission-ready outputs:
  - predictions.csv (with confidence & probabilities)
  - model_metadata.json (model info & config)
  - feature_importance.csv (feature rankings)
  - prediction_summary.txt (statistics & report)
"""

import os
import json
import pickle
import pandas as pd
import numpy as np
from datetime import datetime

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')

PRICE_LABELS = {0: 'Low', 1: 'Medium', 2: 'High', 3: 'Very High'}


def predict():
    print("=" * 60)
    print("  Mobile Price Prediction – Inference")
    print("=" * 60)

    # ── Load model ────────────────────────────────────────────────
    model_path = os.path.join(MODELS_DIR, 'best_model.pkl')
    if not os.path.exists(model_path):
        print("  [ERROR] No saved model found. Run train.py first.")
        return

    with open(model_path, 'rb') as f:
        bundle = pickle.load(f)

    model    = bundle['model']
    name     = bundle['name']
    features = bundle['features']
    print(f"\n  Loaded model : {name}")

    # ── Load test data ────────────────────────────────────────────
    test_path = os.path.join(
        DATA_DIR, 'test_preprocessed.csv')
    X_test    = pd.read_csv(test_path)

    # Align features
    missing = [f for f in features if f not in X_test.columns]
    if missing:
        print(f"  [WARN] Missing features in test set: {missing}")
        for col in missing:
            X_test[col] = 0
    X_test = X_test[features]

    print(f"  Test samples : {len(X_test)}")

    # ── Predict ───────────────────────────────────────────────────
    preds       = model.predict(X_test)
    pred_labels = [PRICE_LABELS[p] for p in preds]
    
    # Get prediction probabilities (confidence)
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(X_test)
        confidence = np.max(probabilities, axis=1)
    else:
        confidence = np.ones(len(preds))  # Default confidence for models without proba

    # ── Save submission with confidence ───────────────────────────
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    submission = pd.DataFrame({
        'id':                    range(len(preds)),
        'Predicted_Price_Range': preds,
        'Price_Category':        pred_labels,
        'Confidence':            confidence.round(4),
    })
    
    # Add class probabilities if available
    if hasattr(model, 'predict_proba'):
        for idx, label in PRICE_LABELS.items():
            submission[f'Prob_{label}'] = probabilities[:, idx].round(4)
    
    out_path = os.path.join(OUTPUT_DIR, 'predictions.csv')
    submission.to_csv(out_path, index=False)
    print(f"  ✓ Predictions saved → outputs/predictions.csv")

    # ── Export feature importance ──────────────────────────────────
    if hasattr(model, 'feature_importances_'):
        importances_df = pd.DataFrame({
            'Feature': features,
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=False).reset_index(drop=True)
        
        importance_path = os.path.join(OUTPUT_DIR, 'feature_importance.csv')
        importances_df.to_csv(importance_path, index=False)
        print(f"  ✓ Feature importance saved → outputs/feature_importance.csv")

    # ── Save model metadata ────────────────────────────────────────
    metadata = {
        'model_name': name,
        'num_features': len(features),
        'num_predictions': len(preds),
        'timestamp': datetime.now().isoformat(),
        'prediction_distribution': {k: int(v) for k, v in 
                                    submission['Price_Category'].value_counts().items()},
        'avg_confidence': float(confidence.mean().round(4)),
        'features_used': features
    }
    
    metadata_path = os.path.join(OUTPUT_DIR, 'model_metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"  ✓ Model metadata saved → outputs/model_metadata.json")

    # ── Print summary ──────────────────────────────────────────────
    print(f"\n  Prediction distribution:")
    for label, count in submission['Price_Category'].value_counts().items():
        print(f"    {label:<12}  {count:>4}  ({count/len(submission)*100:.1f}%)")
    
    print(f"\n  Confidence statistics:")
    print(f"    Mean      : {confidence.mean():.4f}")
    print(f"    Std Dev   : {confidence.std():.4f}")
    print(f"    Min/Max   : {confidence.min():.4f} / {confidence.max():.4f}")
    
    # ── Save prediction summary ────────────────────────────────────
    summary_path = os.path.join(OUTPUT_DIR, 'prediction_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("  MOBILE PRICE PREDICTION – INFERENCE SUMMARY\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Model                : {name}\n")
        f.write(f"Timestamp            : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total Predictions    : {len(preds)}\n")
        f.write(f"Features Used        : {len(features)}\n\n")
        
        f.write("Prediction Distribution:\n")
        for label, count in submission['Price_Category'].value_counts().items():
            pct = (count/len(submission)*100)
            f.write(f"  {label:<12}  {count:>5}  ({pct:>5.1f}%)\n")
        
        f.write(f"\nConfidence Statistics:\n")
        f.write(f"  Mean      : {confidence.mean():.4f}\n")
        f.write(f"  Std Dev   : {confidence.std():.4f}\n")
        f.write(f"  Min       : {confidence.min():.4f}\n")
        f.write(f"  Max       : {confidence.max():.4f}\n")
        
        f.write(f"\nOutput Files:\n")
        f.write(f"  - predictions.csv (predictions with confidence)\n")
        f.write(f"  - model_metadata.json (model info & config)\n")
        f.write(f"  - feature_importance.csv (feature rankings)\n")
        f.write(f"  - prediction_summary.txt (this file)\n")
    
    print(f"  ✓ Summary saved → outputs/prediction_summary.txt")
    print("\n" + "=" * 60)
    print("  Inference complete! All outputs ready.")
    print("=" * 60)


if __name__ == '__main__':
    predict()
