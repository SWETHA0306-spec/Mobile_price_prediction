"""
run_pipeline.py - End-to-end pipeline runner
Runs: EDA → Preprocessing → Training → Prediction
"""

import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from preprocess import preprocess_data
from eda        import run_eda


def main():
    print("\n" + "=" * 60)
    print("   MOBILE PRICE PREDICTION — FULL PIPELINE")
    print("=" * 60 + "\n")

    DATA_DIR = os.path.join(BASE_DIR, 'data')

    print(">>> STEP 1: Exploratory Data Analysis")
    run_eda()

    print("\n>>> STEP 2: Preprocessing")
    preprocess_data(
        train_path = os.path.join(DATA_DIR, 'train.csv'),
        test_path  = os.path.join(DATA_DIR, 'test.csv'),
        output_dir = DATA_DIR,
        add_features = True,
    )

    print(">>> STEP 3: Model Training")
    import train as train_module
    train_module.main()

    print("\n>>> STEP 4: Generating Predictions")
    import predict as predict_module
    predict_module.predict()

    print("\n" + "=" * 60)
    print("   PIPELINE COMPLETE  ✓")
    print("   Check the 'outputs/' folder for all results.")
    print("=" * 60 + "\n")


if __name__ == '__main__':
    main()
