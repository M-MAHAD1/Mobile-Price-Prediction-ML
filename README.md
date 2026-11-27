# 📱 Mobile Price Prediction

> An end-to-end machine learning project that predicts mobile phone prices — from raw, messy data to a saved, ready-to-use model.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikit-learn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Project Workflow](#-project-workflow)
- [Data Cleaning](#-data-cleaning)
- [Exploratory Data Analysis](#-exploratory-data-analysis)
- [Preprocessing](#-preprocessing)
- [Models and Results](#-models-and-results)
- [Key Insights](#-key-insights)
- [Limitations](#-limitations)
- [Getting Started](#-getting-started)
- [Using the Saved Model](#-using-the-saved-model)
- [Tech Stack](#-tech-stack)
- [Future Improvements](#-future-improvements)
- [Author](#-author)

---

## 🎯 Overview

This project predicts the **price of a mobile phone** from its specifications (RAM, storage, screen size, cameras, battery, rating and brand).

It follows a professional, step-by-step machine learning workflow:

1. Data loading and inspection
2. Data cleaning
3. Exploratory data analysis (EDA)
4. Outlier handling and feature engineering
5. Leakage-free preprocessing
6. Training and comparing **10 supervised regression algorithms**
7. Cross-validation, hyperparameter tuning and saving the best model

---

## 📊 Dataset

| Property | Value |
|---|---|
| File | `Mobile_Price_Prediction_Datatset.csv` |
| Rows (raw) | 836 |
| Columns | 10 |
| Target | `Price` |
| Task | Regression |

| Column | Description |
|---|---|
| `Brand me` | Phone name (brand, model, color and storage in one text) |
| `Ratings` | Customer rating |
| `RAM` | RAM in GB |
| `ROM` | Internal storage in GB |
| `Mobile_Size` | Screen size in inches |
| `Primary_Cam` | Rear camera (MP) |
| `Selfi_Cam` | Front camera (MP) |
| `Battery_Power` | Battery capacity (mAh) |
| `Price` | Phone price (target) |

---

## 🔄 Project Workflow

```
Raw Data → Cleaning → EDA → Outlier Handling → Feature Engineering
        → Train/Test Split → Preprocessing Pipeline → 10 Models
        → Comparison → Cross-Validation → Tuning → Save Best Model
```

---

## 🧹 Data Cleaning

The raw data had several quality problems, handled step by step:

| Problem | Fix |
|---|---|
| Leftover index column (`Unnamed: 0`) | Dropped |
| **206 duplicate rows** | Removed (836 → 630 rows) |
| Brand, model and color in one text column | Extracted a clean `brand` feature (427 names → 68 brands) |
| Screen size typos (e.g. `44.0`) | Corrected to `4.4` |
| Impossible RAM (`0`, `25`, `30`, `34`) | Set to missing |
| ROM = `0` | Set to missing |
| **Price typos** (extra zero, e.g. `573000`) | Detected as more than 4× the brand median and ≥ 100,000, then removed (8 rows) |
| Missing `Selfi_Cam` (32%) | Added a `selfie_missing` flag, filled by median later |

**Final dataset: 622 rows.**

---

## 🔍 Exploratory Data Analysis

The notebook includes the following visualizations, each in its own cell:

- Histograms and boxplots of all numeric features
- Skewness and kurtosis table
- Top brands by number of listings
- Median price and `log(price)` by brand
- Price vs RAM and price vs ROM
- Scatter plots of every feature against price
- Correlation heatmap
- Missing selfie camera vs price
- Pairplot of the main features

**Main finding:** `Price` is heavily right-skewed (skew = 8.3), so the model is trained on `log(price)`, which brings the skew down to about 0.6.

---

## ⚙️ Preprocessing

Preprocessing is built with a scikit-learn `Pipeline` and `ColumnTransformer`, applied **after** the train/test split to avoid data leakage:

| Feature type | Steps |
|---|---|
| Numeric | Median imputation → Standard scaling (Z-score) |
| Categorical (`brand`) | One-hot encoding (rare brands grouped as *infrequent*) |

- **Target:** `log1p(price)`
- **Split:** 80% train / 20% test (`random_state=42`)

---

## 🤖 Models and Results

Ten supervised regression algorithms were trained and compared:

> Linear Regression · Polynomial Regression · Ridge · Lasso · Elastic Net · KNN · SVR · Decision Tree · Random Forest · Gradient Boosting

| Model | Test R² | CV R² (5-fold) | MAE (price) |
|---|---|---|---|
| 🥇 **Random Forest** | **0.936** | 0.947 | ~1,923 |
| 🥈 Gradient Boosting | 0.933 | **0.949** | **~1,740** |
| SVR | 0.928 | 0.925 | ~2,185 |
| Polynomial Regression (Ridge) | 0.918 | 0.911 | ~2,646 |
| KNN | 0.914 | 0.921 | ~2,418 |
| Ridge | 0.881 | 0.873 | ~3,428 |
| Linear Regression | 0.881 | 0.872 | ~3,517 |
| Decision Tree | 0.881 | 0.915 | ~2,831 |
| Elastic Net | 0.864 | 0.866 | ~3,310 |
| Lasso | 0.852 | 0.857 | ~3,253 |

**Evaluation metrics:** R², MAE, MSE and RMSE (on log scale), plus MAE and R² on the original price scale.

**Extra analysis in the notebook:** train vs test R² (overfitting check), actual vs predicted plots for every model, residual plots, feature importance, 5-fold cross-validation and GridSearchCV tuning of Gradient Boosting.

🏆 **Best model: Random Forest**, closely followed by Gradient Boosting.

---

## 💡 Key Insights

- **Brand is the strongest signal.** Apple phones have a median price of ~106,600, while budget feature-phone brands sit below 1,000.
- **Ensemble models win.** Random Forest and Gradient Boosting clearly beat linear models, because the relationship between specs and price is not linear.
- **Regularization needs care.** Lasso with a large `alpha` shrinks everything to zero, so a small `alpha=0.01` was used.
- **Polynomial features overfit on small data.** Plain polynomial regression dropped to R² ≈ 0.79, so Ridge was added on top.
- **Missing data can carry information.** Whether the selfie camera value is missing helps separate feature phones from smartphones.

---

## ⚠️ Limitations

- The dataset is small (622 rows after cleaning) and noisy (for example, ROM does not always match the storage in the phone name).
- Different color variants of the same phone appear as near-identical rows, so some of them can land in both train and test sets. This can make the scores slightly optimistic.
- A grouped split (for example `GroupShuffleSplit` by model name) would give a more realistic estimate.

---

## 🚀 Getting Started

**1. Clone the repository**
```bash
git clone https://github.com/<your-username>/Mobile-Price-Prediction-ML.git
cd Mobile-Price-Prediction-ML
```

**2. Install dependencies**
```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter
```

**3. Run the notebook**
```bash
jupyter notebook
```
Open the project notebook and run the cells from top to bottom. Update `DATA_PATH` in the data-loading cell to point to the CSV file.

---

## 💾 Using the Saved Model

The best model is saved as a complete pipeline (preprocessing and model together), so you can predict directly from raw feature values:

```python
import joblib
import numpy as np
import pandas as pd

model = joblib.load("best_mobile_price_model.pkl")

phone = pd.DataFrame({
    "ratings": [4.4], "ram": [8.0], "rom": [128.0], "screen_size": [6.5],
    "primary_cam": [48], "selfie_cam": [13.0], "battery": [4500],
    "selfie_missing": [0], "brand": ["samsung"],
})

# The model predicts log(price), so convert it back
predicted_price = np.expm1(model.predict(phone)[0])
print(f"Predicted price: {predicted_price:,.0f}")
```

> The model should be loaded with the same scikit-learn version it was saved with.

---

## 🛠️ Tech Stack

| Purpose | Tools |
|---|---|
| Language | Python |
| Data handling | pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine learning | scikit-learn |
| Model saving | joblib |
| Environment | Jupyter Notebook |

---

## 🔮 Future Improvements

- Use a grouped train/test split to remove near-duplicate leakage
- Try XGBoost, LightGBM, and CatBoost
- Extract the storage size from the phone name to fix noisy ROM values
- Collect a larger and cleaner dataset
- Build a small web app (Streamlit or Flask) for live price prediction

---

## 👤 Author

**[Muhammad Mahad]**

- GitHub: [https://github.com/M-MAHAD1](https://github.com/M-MAHAD1)
- LinkedIn: [https://www.linkedin.com/in/muhammadmahad-cs/](https://www.linkedin.com/in/muhammadmahad-cs/)

---

⭐ If you found this project useful, please consider giving it a star!
