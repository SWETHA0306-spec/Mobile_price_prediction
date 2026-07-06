"""
eda.py - Exploratory Data Analysis for Mobile Price Dataset
Generates plots to understand feature distributions and correlations.
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, 'data')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')

PRICE_LABELS = {0: 'Low', 1: 'Medium', 2: 'High', 3: 'Very High'}
PALETTE      = ['#4CAF50', '#2196F3', '#FF9800', '#F44336']


def run_eda():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'))
    df['Price_Label'] = df['Price_Range'].map(PRICE_LABELS)

    print("=" * 60)
    print("  Mobile Price Prediction – EDA")
    print("=" * 60)
    print(f"\nDataset: {df.shape[0]} rows × {df.shape[1]} cols")
    print(f"\nBasic stats:\n{df.describe().round(2).to_string()}")

    # ── 1. Class distribution ─────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 4))
    counts = df['Price_Range'].value_counts().sort_index()
    bars   = ax.bar([PRICE_LABELS[i] for i in counts.index], counts.values,
                    color=PALETTE, edgecolor='white', width=0.6)
    for bar, v in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                str(v), ha='center', fontsize=10)
    ax.set_title('Price Range Class Distribution', fontsize=13, fontweight='bold')
    ax.set_ylabel('Count')
    ax.set_ylim(0, counts.max() * 1.15)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'eda_class_distribution.png'), dpi=150)
    plt.close()

    # ── 2. Correlation heatmap ────────────────────────────────────
    num_cols = df.select_dtypes(include='number').columns.tolist()
    corr     = df[num_cols].corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    mask    = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdYlGn',
                center=0, linewidths=0.5, ax=ax, annot_kws={'size': 7})
    ax.set_title('Feature Correlation Heatmap', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'eda_correlation_heatmap.png'), dpi=150)
    plt.close()

    # ── 3. Top numerical features vs price range ──────────────────
    key_features = ['Ram', 'Battery_Power', 'Pixel_W', 'Pixel_H', 'Int_Memory', 'Clock_Speed']
    fig, axes    = plt.subplots(2, 3, figsize=(14, 8))
    axes         = axes.flatten()

    for i, feat in enumerate(key_features):
        for j, (price, label) in enumerate(PRICE_LABELS.items()):
            vals = df[df['Price_Range'] == price][feat]
            axes[i].hist(vals, bins=25, alpha=0.6, label=label, color=PALETTE[j])
        axes[i].set_title(feat, fontsize=11, fontweight='bold')
        axes[i].set_xlabel('Value')
        axes[i].set_ylabel('Count')
        axes[i].legend(fontsize=7)

    plt.suptitle('Key Feature Distributions by Price Range', fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'eda_feature_distributions.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # ── 4. Binary features vs price range ────────────────────────
    binary_cols = ['Bluetooth', 'Dual_SIM', 'Four_G', 'Three_G', 'Touch_Screen', 'WiFi']
    fig, axes   = plt.subplots(2, 3, figsize=(14, 7))
    axes        = axes.flatten()

    for i, col in enumerate(binary_cols):
        pivot = df.groupby([col, 'Price_Range']).size().unstack(fill_value=0)
        pivot.plot(kind='bar', ax=axes[i], color=PALETTE, edgecolor='white', width=0.6)
        axes[i].set_title(col, fontsize=11, fontweight='bold')
        axes[i].set_xlabel('')
        axes[i].set_xticklabels(['No', 'Yes'], rotation=0)
        axes[i].legend([PRICE_LABELS[j] for j in range(4)], fontsize=7, title='Price Range')

    plt.suptitle('Binary Feature Counts by Price Range', fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'eda_binary_features.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # ── 5. RAM vs Battery Power scatter ──────────────────────────
    fig, ax = plt.subplots(figsize=(8, 6))
    for j, (price, label) in enumerate(PRICE_LABELS.items()):
        subset = df[df['Price_Range'] == price]
        ax.scatter(subset['Ram'], subset['Battery_Power'],
                   alpha=0.4, s=15, label=label, color=PALETTE[j])
    ax.set_xlabel('RAM (MB)')
    ax.set_ylabel('Battery Power (mAh)')
    ax.set_title('RAM vs Battery Power by Price Range', fontsize=13, fontweight='bold')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'eda_ram_vs_battery.png'), dpi=150)
    plt.close()

    print(f"\n  All EDA plots saved to '{OUTPUT_DIR}'")
    print("  Files:")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        if f.startswith('eda_'):
            print(f"    {f}")


if __name__ == '__main__':
    run_eda()
