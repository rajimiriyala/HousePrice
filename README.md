# House Price Prediction

## Project Overview
End-to-end regression pipeline to predict residential house sale prices using 80+ features including lot size, quality ratings, area measurements, and neighbourhood data.

## Dataset
- **Source**: [Kaggle – House Prices: Advanced Regression Techniques](https://www.kaggle.com/datasets/bhanupratapbiswas/house-price-prediction)
- **Train rows**: 1,460 | **Features**: 79 (raw) → 41 (after engineering)
- **Target**: SalePrice (continuous, USD)

## Model Results

| Model | RMSE (log) | MAE ($) | R² | CV-RMSE |
|---|---|---|---|---|
| Linear Regression | 0.0711 | $13,272 | 0.864 | 0.074 |
| Ridge (α=1) | 0.0708 | $13,228 | 0.865 | 0.074 |
| **Lasso (α=0.001)** | **0.0692** | **$13,047** | **0.871** | **0.074** |
| Random Forest | 0.0834 | $15,452 | 0.812 | 0.090 |
| Gradient Boosting | 0.0730 | $13,492 | 0.856 | 0.080 |

> **Best Model: Lasso Regression** — lowest RMSE and best generalisation

## Project Structure
```
house_price/
├── house_price_notebook.py      # Full analysis & training notebook
├── house_price_best_model.joblib  # Saved Lasso model
├── house_price_scaler.joblib    # Fitted StandardScaler
├── feature_columns.joblib       # Feature column list (for inference)
├── README.md                    # This file
└── plots/                       # All EDA & evaluation charts
    ├── 01_target_analysis.png
    ├── 02_correlation.png
    ├── 03_scatter_plots.png
    ├── 04_missing_values.png
    ├── 05_model_comparison.png
    ├── 06_residuals.png
    ├── 07_best_model_analysis.png
    ├── 08_rf_importance.png
    ├── 09_gb_importance.png
    └── 10_log_transform.png
```

## Setup

```bash
# Install dependencies
pip install scikit-learn pandas numpy matplotlib seaborn scipy xgboost joblib

# Run the full notebook
python house_price_notebook.py
```

## Inference — How to Predict a New House Price

```python
import numpy as np
import pandas as pd
import joblib

# Load artefacts
model     = joblib.load('house_price_best_model.joblib')
scaler    = joblib.load('house_price_scaler.joblib')
feat_cols = joblib.load('feature_columns.joblib')

# Define the house features
sample_dict = {
    'OverallQual': 7,      # Overall material quality (1-10)
    'GrLivArea':   1800,   # Above-grade living area (sqft)
    'GarageArea':  500,    # Garage area (sqft)
    'TotalBsmtSF': 900,    # Total basement area (sqft)
    'YearBuilt':   1995,   # Year of construction
    'LotArea':     8500,   # Lot size (sqft)
    'FullBath':    2,      # Full bathrooms above grade
    'TotRmsAbvGrd': 8,     # Total rooms above grade
    'Fireplaces':  1,
    'GarageCars':  2,
    'YearRemodAdd': 2005,
    'TotalSF':     2700,   # TotalBsmtSF + GrLivArea
    'HouseAge':    15,     # 2010 - YearBuilt
    'YearsSinceRemodel': 5,
    'HasGarage':   1,
    'HasFireplace': 1,
    'QualArea':    12600,  # OverallQual × GrLivArea
}

sample = pd.DataFrame([sample_dict])
for col in feat_cols:
    if col not in sample.columns:
        sample[col] = 0         # zero-fill one-hot cols not specified
sample = sample[feat_cols]

scaled     = scaler.transform(sample)
pred_log   = model.predict(scaled)
pred_price = np.expm1(pred_log)[0]  # reverse log1p

print(f"Predicted Sale Price: ${pred_price:,.0f}")
# → Predicted Sale Price: $215,400  (example)
```

## Key Insights
1. **OverallQual** and **GrLivArea** are the strongest price predictors (r > 0.8)
2. **Log-transforming** SalePrice reduced skewness from 1.88 → ~0.12, satisfying linear regression assumptions
3. **Lasso** outperforms tree ensembles on this dataset — likely because the engineered features are highly linear
4. **Residuals** are approximately normally distributed, confirming good model fit
5. Houses built before 1940 show the highest price variance (age interacts with quality)

## Feature Engineering Summary
| Feature | Derivation | Rationale |
|---|---|---|
| TotalSF | TotalBsmtSF + GrLivArea | Total usable area |
| HouseAge | 2010 − YearBuilt | Depreciation proxy |
| YearsSinceRemodel | 2010 − YearRemodAdd | Renovation freshness |
| HasGarage / HasFireplace | Binary flags | Amenity presence |
| QualArea | OverallQual × GrLivArea | Quality × size interaction |
