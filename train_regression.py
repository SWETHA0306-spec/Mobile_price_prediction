"""
train_regression.py - Regression Model for Actual Price Prediction
Trains regression models to predict mobile phone prices (not categories)
"""

import os
import pickle
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings('ignore')

TARGET = 'Price_Range'
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
CV_FOLDS = 5
RANDOM_SEED = 42

# Map price ranges to actual prices (in currency units)
PRICE_MAP = {
    0: 10000,   # Low price range
    1: 25000,   # Medium price range
    2: 45000,   # High price range
    3: 80000    # Very High price range
}


def get_models() -> dict:
    return {
        'Linear Regression':      LinearRegression(),
        'Ridge Regression':       Ridge(alpha=1.0, random_state=RANDOM_SEED),
        'Lasso Regression':       Lasso(alpha=0.1, random_state=RANDOM_SEED),
        'K-Nearest Neighbors':    KNeighborsRegressor(n_neighbors=7),
        'Random Forest':          RandomForestRegressor(n_estimators=200, random_state=RANDOM_SEED, n_jobs=-1),
        'Gradient Boosting':      GradientBoostingRegressor(n_estimators=200, random_state=RANDOM_SEED),
        'Support Vector Machine': SVR(kernel='rbf', C=100, gamma='scale'),
    }


def cross_validate_models(X: pd.DataFrame, y: pd.Series, models: dict) -> pd.DataFrame:
    """Run k-fold CV on every model; return a summary DataFrame."""
    print(f"\n{'─'*60}")
    print(f"  Cross-Validation  ({CV_FOLDS}-Fold)")
    print(f"{'─'*60}")

    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    rows = []

    for name, model in models.items():
        scores = cross_val_score(model, X, y, cv=cv, scoring='r2', n_jobs=-1)
        mae_scores = -cross_val_score(model, X, y, cv=cv, scoring='neg_mean_absolute_error', n_jobs=-1)
        
        rows.append({
            'Model':       name,
            'R² Mean':     round(scores.mean(), 4),
            'R² Std':      round(scores.std(), 4),
            'MAE Mean':    round(mae_scores.mean(), 2),
            'MAE Std':     round(mae_scores.std(), 2),
        })
        print(f"  {name:<28}  R²: {scores.mean():.4f}  MAE: ₹{mae_scores.mean():.2f}")

    return pd.DataFrame(rows).sort_values('R² Mean', ascending=False).reset_index(drop=True)


def plot_cv_comparison(cv_results: pd.DataFrame, save_path: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    cv_results_sorted = cv_results.sort_values('R² Mean', ascending=True)
    
    ax.barh(cv_results_sorted['Model'], cv_results_sorted['R² Mean'], color='#4CAF50', edgecolor='white')
    ax.set_xlabel('R² Score (Higher is Better)', fontsize=12, fontweight='bold')
    ax.set_title('Model Comparison - Cross-Validation Results (Regression)', fontsize=13, fontweight='bold')
    ax.set_xlim(0, 1)
    
    for i, v in enumerate(cv_results_sorted['R² Mean']):
        ax.text(v - 0.05, i, f'{v:.4f}', va='center', ha='right', fontweight='bold', color='white')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Plot saved: {save_path}")


def plot_prediction_vs_actual(y_true, y_pred, save_path: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(y_true, y_pred, alpha=0.5, s=20, color='#2196F3', edgecolor='white')
    
    # Add perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    
    ax.set_xlabel('Actual Price (₹)', fontweight='bold')
    ax.set_ylabel('Predicted Price (₹)', fontweight='bold')
    ax.set_title('Predicted vs Actual Prices', fontsize=13, fontweight='bold')
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Plot saved: {save_path}")


def plot_feature_importance(model, feature_names: list, save_path: str) -> None:
    if not hasattr(model, 'feature_importances_'):
        return
    
    importances = pd.Series(model.feature_importances_, index=feature_names)
    importances = importances.sort_values(ascending=False).head(15)

    fig, ax = plt.subplots(figsize=(10, 6))
    importances.plot(kind='bar', ax=ax, color='#2196F3', edgecolor='white')
    ax.set_title('Top 15 Feature Importances (Best Model)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Importance Score')
    ax.set_xlabel('Feature')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Plot saved: {save_path}")


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("  Mobile Price Prediction – Regression Model Training")
    print("=" * 60)

    print(f"\n[1/5] Loading preprocessed data from '{DATA_DIR}' …")
    train_df = pd.read_csv(os.path.join(DATA_DIR, 'train_preprocessed.csv'))
    
    # Convert price categories to actual prices
    train_df['Price'] = train_df[TARGET].map(PRICE_MAP)
    
    X = train_df.drop(columns=[TARGET, 'Price'])
    y = train_df['Price']
    
    print(f"  Features : {X.shape[1]}  |  Samples : {X.shape[0]}")
    print(f"  Price range: ₹{y.min():.0f} - ₹{y.max():.0f}")

    print("\n[2/5] Running cross-validation on all models …")
    models = get_models()
    cv_results = cross_validate_models(X, y, models)

    cv_results.to_csv(os.path.join(OUTPUT_DIR, 'cv_results_regression.csv'), index=False)
    print(f"\n  Full CV results saved → outputs/cv_results_regression.csv")

    best_name = cv_results.iloc[0]['Model']
    best_r2 = cv_results.iloc[0]['R² Mean']
    best_model = models[best_name]
    print(f"\n  🏆  Best model : {best_name}  (R² score = {best_r2:.4f})")

    print(f"\n[3/5] Training {best_name} on full training set …")
    best_model.fit(X, y)
    train_preds = best_model.predict(X)
    train_r2 = r2_score(y, train_preds)
    train_mae = mean_absolute_error(y, train_preds)
    train_rmse = np.sqrt(mean_squared_error(y, train_preds))
    
    print(f"  Train R² Score : {train_r2:.4f}")
    print(f"  Train MAE      : ₹{train_mae:.2f}")
    print(f"  Train RMSE     : ₹{train_rmse:.2f}")

    print(f"\n[4/5] Saving best model …")
    model_path = os.path.join(MODELS_DIR, 'best_model_regression.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump({
            'model': best_model,
            'name': best_name,
            'features': list(X.columns),
            'price_map': PRICE_MAP,
            'mean': y.mean(),
            'std': y.std(),
        }, f)
    print(f"  Model saved → models/best_model_regression.pkl")

    print(f"\n[5/5] Generating plots …")
    plot_cv_comparison(cv_results, os.path.join(OUTPUT_DIR, 'model_comparison_regression.png'))
    plot_prediction_vs_actual(y, train_preds, os.path.join(OUTPUT_DIR, 'prediction_vs_actual.png'))
    plot_feature_importance(best_model, list(X.columns), os.path.join(OUTPUT_DIR, 'feature_importance_regression.png'))

    print("\n" + "=" * 60)
    print(f"  Regression training complete!")
    print(f"  Best model   : {best_name}")
    print(f"  R² Score     : {best_r2:.4f}")
    print(f"  Train MAE    : ₹{train_mae:.2f}")
    print("=" * 60)


if __name__ == '__main__':
    main()
