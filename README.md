# 📱 Mobile Price Prediction

A machine learning project that predicts a mobile phone's **price range** (Low / Medium / High / Very High) based on its hardware specifications.

---

## 📁 Project Structure

```
mobile_price_prediction/
│
├── data/
│   ├── train.csv                  # Raw training data (2000 samples)
│   ├── test.csv                   # Raw test data (1000 samples)
│   ├── train_preprocessed.csv     # Preprocessed training data
│   └── test_preprocessed.csv      # Preprocessed test data
│
├── models/
│   └── best_model.pkl             # Saved best model
│
├── outputs/
│   ├── predictions.csv            # Final predictions
│   ├── cv_results.csv             # Cross-validation scores
│   ├── model_comparison.png       # Bar chart of model accuracies
│   ├── confusion_matrix.png       # Best model confusion matrix
│   ├── eda_class_distribution.png
│   ├── eda_correlation_heatmap.png
│   ├── eda_feature_distributions.png
│   ├── eda_binary_features.png
│   └── eda_ram_vs_battery.png
│
├── preprocess.py     # Data cleaning, feature engineering, scaling
├── eda.py            # Exploratory data analysis & visualisations
├── train.py          # Multi-model training & evaluation
├── predict.py        # Inference on test data
└── run_pipeline.py   # One-command end-to-end runner
```

---

## 🚀 Quick Start

### Run the full pipeline
```bash
python run_pipeline.py
```

### Or run each step independently
```bash
python eda.py          # Generates EDA plots
python preprocess.py   # Preprocesses raw CSVs
python train.py        # Trains & evaluates all models
python predict.py      # Generates predictions on test set
python api.py          # Starts local HTTP prediction API on port 8000
```

### HTTP API Usage
```bash
python api.py
```
- `GET  http://127.0.0.1:8000/health`
- `GET  http://127.0.0.1:8000/schema`
- `POST http://127.0.0.1:8000/predict`

Sample JSON body for `/predict`:
```json
{
  "Battery_Power": 842,
  "Clock_Speed": 2.2,
  "FC": 1,
  "Int_Memory": 7,
  "Mobile_D": 0.6,
  "Mobile_W": 188,
  "Cores": 2,
  "PC": 2,
  "Pixel_H": 20,
  "Pixel_W": 756,
  "Ram": 2549,
  "Screen_H": 9,
  "Screen_W": 7,
  "Talk_Time": 19,
  "Four_G": 0,
  "Three_G": 0,
  "Touch_Screen": 0,
  "Dual_SIM": 0,
  "Bluetooth": 0,
  "WiFi": 1
}
```

---

## 🏷️ Target Variable

| Class | Label     | Meaning           |
|-------|-----------|-------------------|
| 0     | Low       | Budget phones     |
| 1     | Medium    | Mid-range phones  |
| 2     | High      | Premium phones    |
| 3     | Very High | Flagship phones   |

The dataset is **perfectly balanced** — 500 samples per class.

---

## 🔢 Features

| Feature        | Type    | Description                    |
|----------------|---------|--------------------------------|
| Battery_Power  | Numeric | Battery capacity (mAh)         |
| Clock_Speed    | Numeric | Processor clock speed (GHz)    |
| FC             | Numeric | Front camera megapixels        |
| Int_Memory     | Numeric | Internal memory (GB)           |
| Mobile_D       | Numeric | Mobile depth (cm)              |
| Mobile_W       | Numeric | Mobile weight (g)              |
| Cores          | Numeric | Number of CPU cores            |
| PC             | Numeric | Primary camera megapixels      |
| Pixel_H        | Numeric | Pixel height resolution        |
| Pixel_W        | Numeric | Pixel width resolution         |
| Ram            | Numeric | RAM (MB) ← strongest predictor |
| Screen_H       | Numeric | Screen height (cm)             |
| Screen_W       | Numeric | Screen width (cm)              |
| Talk_Time      | Numeric | Max talk time (hours)          |
| Four_G         | Binary  | 4G capable?                    |
| Three_G        | Binary  | 3G capable?                    |
| Touch_Screen   | Binary  | Touch screen?                  |
| Dual_SIM       | Binary  | Dual SIM?                      |
| Bluetooth      | Binary  | Bluetooth?                     |
| WiFi           | Binary  | WiFi?                          |

### Engineered Features (added automatically)
| Feature             | Formula                          |
|---------------------|----------------------------------|
| Screen_Area         | Screen_H × Screen_W              |
| Total_Pixels        | Pixel_H × Pixel_W                |
| RAM_Per_Core        | Ram / Cores                      |
| Connectivity_Score  | Sum of 4G + 3G + WiFi + BT       |

---

## 🤖 Models Evaluated

| Model                 | CV Accuracy |
|-----------------------|-------------|
| **Logistic Regression** | **95.4%** ✅ |
| Gradient Boosting     | 91.1%       |
| Support Vector Machine| 89.4%       |
| Random Forest         | 88.0%       |
| Decision Tree         | 85.1%       |
| K-Nearest Neighbors   | 58.9%       |

5-fold stratified cross-validation. Best model saved automatically.

---

## ⚙️ Preprocessing Details

- **Scaling**: Z-score normalisation (using train statistics only — no data leakage)
- **Binary columns**: Left unscaled (already 0/1)
- **Feature engineering**: 4 new derived features added

---

## 📦 Requirements

```
pandas
numpy
scikit-learn
matplotlib
seaborn
```

Install with:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```
