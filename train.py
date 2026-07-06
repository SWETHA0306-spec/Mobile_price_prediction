"""
train.py - Model Training for Mobile Price Prediction
Trains multiple classifiers, compares them, and saves the best model.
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

from sklearn.linear_model    import LogisticRegression
from sklearn.tree            import DecisionTreeClassifier
from sklearn.ensemble        import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm             import SVC
from sklearn.neighbors       import KNeighborsClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics         import (accuracy_score, classification_report,
                                     confusion_matrix, ConfusionMatrixDisplay)

warnings.filterwarnings('ignore')

TARGET      = 'Price_Range'
PRICE_NAMES = ['Low (0)', 'Medium (1)', 'High (2)', 'Very High (3)']
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, 'data')
MODELS_DIR  = os.path.join(BASE_DIR, 'models')
OUTPUT_DIR  = os.path.join(BASE_DIR, 'outputs')
CV_FOLDS    = 5
RANDOM_SEED = 42


def get_models() -> dict:
    return {
        'Logistic Regression':    LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
        'K-Nearest Neighbors':    KNeighborsClassifier(n_neighbors=7),
        'Decision Tree':          DecisionTreeClassifier(random_state=RANDOM_SEED),
        'Random Forest':          RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED, n_jobs=-1),
        'Gradient Boosting':      GradientBoostingClassifier(n_estimators=200, random_state=RANDOM_SEED),
        'Support Vector Machine': SVC(kernel='rbf', C=10, gamma='scale', random_state=RANDOM_SEED),
    }

def cross_validate_models(X: pd.DataFrame, y: pd.Series, models: dict) -> pd.DataFrame:
    """Run stratified k-fold CV on every model; return a summary DataFrame."""
    print(f"\n{'─'*60}")
    print(f"  Cross-Validation  ({CV_FOLDS}-Fold Stratified)")
    print(f"{'─'*60}")

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    rows = []

    for name, model in models.items():
        scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy', n_jobs=-1)
        rows.append({
            'Model':    name,
            'CV Mean':  round(scores.mean(), 4),
            'CV Std':   round(scores.std(),  4),
            'CV Min':   round(scores.min(),  4),
            'CV Max':   round(scores.max(),  4),
        })
        print(f"  {name:<28}  {scores.mean():.4f} ± {scores.std():.4f}")

    return pd.DataFrame(rows).sort_values('CV Mean', ascending=False).reset_index(drop=True)


def evaluate_on_train(model, X: pd.DataFrame, y: pd.Series, name: str) -> dict:
    """Fit on full training set and return metrics."""
    model.fit(X, y)
    preds = model.predict(X)
    return {
        'Model':          name,
        'Train Accuracy': round(accuracy_score(y, preds), 4),
    }


def plot_cv_comparison(cv_results: pd.DataFrame, save_path: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    colors  = ['#2196F3' if i > 0 else '#4CAF50' for i in range(len(cv_results))]
    bars    = ax.barh(cv_results['Model'], cv_results['CV Mean'], xerr=cv_results['CV Std'],
                      color=colors, capsize=4, edgecolor='white')

    for bar, val in zip(bars, cv_results['CV Mean']):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                f'{val:.4f}', va='center', fontsize=9)

    ax.set_xlabel('CV Accuracy', fontsize=11)
    ax.set_title('Model Comparison – Cross-Validation Accuracy', fontsize=13, fontweight='bold')
    ax.set_xlim(0, 1.05)
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Plot saved: {save_path}")


def plot_confusion_matrix(model, X: pd.DataFrame, y: pd.Series,
                          model_name: str, save_path: str) -> None:
    preds = model.predict(X)
    cm    = confusion_matrix(y, preds)
    disp  = ConfusionMatrixDisplay(confusion_matrix=cm,
                                   display_labels=['Low', 'Medium', 'High', 'Very High'])
    fig, ax = plt.subplots(figsize=(7, 6))
    disp.plot(ax=ax, colorbar=True, cmap='Blues')
    ax.set_title(f'Confusion Matrix – {model_name}', fontsize=13, fontweight='bold')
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
    print("  Mobile Price Prediction – Model Training")
    print("=" * 60)

    print(f"\n[1/5] Loading preprocessed data from '{DATA_DIR}' …")
    train_df = pd.read_csv(os.path.join(DATA_DIR, 'train_preprocessed.csv'))
    X = train_df.drop(columns=[TARGET])
    y = train_df[TARGET]
    print(f"  Features : {X.shape[1]}  |  Samples : {X.shape[0]}")

    print("\n[2/5] Running cross-validation on all models …")
    models     = get_models()
    cv_results = cross_validate_models(X, y, models)

    cv_results.to_csv(os.path.join(OUTPUT_DIR, 'cv_results.csv'), index=False)
    print(f"\n  Full CV results saved → outputs/cv_results.csv")

    best_name  = cv_results.iloc[0]['Model']
    best_score = cv_results.iloc[0]['CV Mean']
    best_model = models[best_name]
    print(f"\n  🏆  Best model : {best_name}  (CV accuracy = {best_score:.4f})")

    print(f"\n[3/5] Training {best_name} on full training set …")
    best_model.fit(X, y)
    train_preds   = best_model.predict(X)
    train_accuracy = accuracy_score(y, train_preds)
    print(f"  Train accuracy : {train_accuracy:.4f}")
    print("\n  Classification Report (train):")
    print(classification_report(y, train_preds, target_names=['Low', 'Medium', 'High', 'Very High']))

    print(f"\n[4/5] Saving best model …")
    model_path = os.path.join(MODELS_DIR, 'best_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump({'model': best_model, 'name': best_name, 'features': list(X.columns)}, f)
    print(f"  Model saved → models/best_model.pkl")

    print(f"\n[5/5] Generating plots …")
    plot_cv_comparison(cv_results,  os.path.join(OUTPUT_DIR, 'model_comparison.png'))
    plot_confusion_matrix(best_model, X, y, best_name,
                          os.path.join(OUTPUT_DIR, 'confusion_matrix.png'))
    plot_feature_importance(best_model, list(X.columns),
                            os.path.join(OUTPUT_DIR, 'feature_importance.png'))

    print("\n" + "=" * 60)
    print(f"  Training complete!")
    print(f"  Best model   : {best_name}")
    print(f"  CV accuracy  : {best_score:.4f}")
    print(f"  Train acc    : {train_accuracy:.4f}")
    print("=" * 60)


if __name__ == '__main__':
    main()
