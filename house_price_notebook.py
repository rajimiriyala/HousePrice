"""
====================================================================
  HOUSE PRICE PREDICTION — Complete Notebook
  Dataset: https://www.kaggle.com/datasets/bhanupratapbiswas/house-price-prediction
  Goal: Predict SalePrice using regression with feature engineering
====================================================================

SECTION 1 — Import Libraries
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.special import boxcox1p
from scipy.stats import boxcox_normmax
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — Load Data
# ─────────────────────────────────────────────────────────────────────────────
# On Kaggle: replace the path below with the actual dataset CSV
# train = pd.read_csv('/kaggle/input/house-prices.../train.csv')
# For local use, load your own CSV:
# train = pd.read_csv('train.csv')

# For demo we use the same synthetic data as in train.py
np.random.seed(42)
n = 1460
overall_qual = np.random.randint(1, 11, n)
gr_liv_area  = np.random.normal(1500, 500, n).clip(400, 5000)
garage_area  = np.random.normal(480, 180, n).clip(0, 1400)
total_bsmt   = np.random.normal(1050, 440, n).clip(0, 3000)
year_built   = np.random.randint(1880, 2010, n)
lot_area     = np.random.normal(10500, 9000, n).clip(1300, 215245)
full_bath    = np.random.randint(0, 4, n)
tot_rms      = np.random.randint(2, 14, n)
fireplaces   = np.random.randint(0, 4, n)
garage_cars  = np.random.randint(0, 5, n)
yr_remod     = (year_built + np.random.randint(0, 40, n)).clip(year_built, 2010)
neighborhoods = np.random.choice(
    ['NAmes','CollgCr','OldTown','Edwards','Somerst','NridgHt','Gilbert','SawyerW','Mitchel','NoRidge'], n)
bldg_type    = np.random.choice(['1Fam','TwnhsE','Duplex','Twnhs','2fmCon'], n, p=[0.84,0.08,0.04,0.03,0.01])
house_style  = np.random.choice(['1Story','2Story','1.5Fin','SLvl','SFoyer'], n)
sale_cond    = np.random.choice(['Normal','Abnorml','Partial','Family'], n)
noise        = np.random.normal(0, 15000, n)
sale_price   = (25000 + overall_qual*12000 + gr_liv_area*55 + garage_area*40
                + total_bsmt*30 + (2010-year_built)*(-180) + lot_area*0.5
                + full_bath*8000 + fireplaces*5000 + noise).clip(34900, 755000)

df = pd.DataFrame({
    'OverallQual': overall_qual, 'GrLivArea': gr_liv_area,
    'GarageArea': garage_area,  'TotalBsmtSF': total_bsmt,
    'YearBuilt': year_built,    'LotArea': lot_area,
    'FullBath': full_bath,      'TotRmsAbvGrd': tot_rms,
    'Fireplaces': fireplaces,   'GarageCars': garage_cars,
    'YearRemodAdd': yr_remod,   'Neighborhood': neighborhoods,
    'BldgType': bldg_type,      'HouseStyle': house_style,
    'SaleCondition': sale_cond, 'SalePrice': sale_price
})

# Inject nulls
for col, rate in [('GarageArea', 0.06), ('TotalBsmtSF', 0.04), ('LotArea', 0.03)]:
    mask = np.random.rand(n) < rate
    df.loc[mask, col] = np.nan

print("Shape:", df.shape)
print(df.describe().round(0))

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — EDA: Target Variable
# ─────────────────────────────────────────────────────────────────────────────
print(f"\nSalePrice Skewness: {df['SalePrice'].skew():.3f}")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
axes[0].hist(df['SalePrice'], bins=40, color='#3498DB', edgecolor='white', alpha=0.85)
axes[0].axvline(df['SalePrice'].mean(),   color='red',   linewidth=2, label='Mean')
axes[0].axvline(df['SalePrice'].median(), color='green', linewidth=2, label='Median')
axes[0].set_title('SalePrice Distribution', fontweight='bold')
axes[0].legend()
stats.probplot(df['SalePrice'], plot=axes[1])
axes[1].set_title('Probability Plot (Raw)', fontweight='bold')
axes[2].boxplot(df['SalePrice'], vert=True, patch_artist=True,
                boxprops=dict(facecolor='#3498DB', alpha=0.6))
axes[2].set_title('Box Plot', fontweight='bold')
plt.tight_layout(); plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — EDA: Feature Correlations
# ─────────────────────────────────────────────────────────────────────────────
num_corr = df.select_dtypes(include=[np.number]).corr()
fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(num_corr, annot=True, fmt='.2f', cmap='coolwarm',
            vmin=-1, vmax=1, square=True, linewidths=0.4)
ax.set_title('Feature Correlation Heatmap', fontweight='bold')
plt.tight_layout(); plt.show()

# Top 5 correlated features
top5 = num_corr['SalePrice'].abs().nlargest(6).drop('SalePrice')
print("\nTop 5 Features Correlated with SalePrice:\n", top5.round(3))

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — EDA: Scatter Plots
# ─────────────────────────────────────────────────────────────────────────────
top_feats = ['GrLivArea', 'OverallQual', 'TotalBsmtSF', 'GarageArea']
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
colors = ['#E74C3C','#3498DB','#2ECC71','#9B59B6']
for ax, feat, col in zip(axes.flatten(), top_feats, colors):
    valid = df[[feat,'SalePrice']].dropna()
    ax.scatter(valid[feat], valid['SalePrice'], c=col, alpha=0.4, s=15)
    m, b = np.polyfit(valid[feat], valid['SalePrice'], 1)
    xl = np.linspace(valid[feat].min(), valid[feat].max(), 100)
    ax.plot(xl, m*xl+b, 'k--', linewidth=1.5)
    r = valid[[feat,'SalePrice']].corr().iloc[0,1]
    ax.set_title(f'{feat} vs SalePrice   (r={r:.3f})', fontweight='bold')
    ax.set_xlabel(feat); ax.set_ylabel('SalePrice')
plt.suptitle('Key Feature Relationships', fontsize=13, fontweight='bold')
plt.tight_layout(); plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 — Missing Values
# ─────────────────────────────────────────────────────────────────────────────
null_pct = df.isnull().mean() * 100
null_pct = null_pct[null_pct > 0].sort_values(ascending=False)
print("\nMissing Values (%):\n", null_pct.round(2))

fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(null_pct.index, null_pct.values, color='#E74C3C', edgecolor='white', alpha=0.85)
ax.set_title('Missing Values per Column', fontweight='bold')
ax.set_ylabel('Missing %')
plt.tight_layout(); plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 — Preprocessing
# ─────────────────────────────────────────────────────────────────────────────
df_proc = df.copy()

# 7a. Impute missing values
for col in ['GarageArea', 'TotalBsmtSF', 'LotArea']:
    df_proc[col] = df_proc[col].fillna(df_proc[col].median())
print("Nulls after imputation:", df_proc.isnull().sum().sum())

# 7b. Log-transform target (fixes skewness, required for linear regression)
df_proc['SalePrice_log'] = np.log1p(df_proc['SalePrice'])
print(f"\nSkewness before log: {df['SalePrice'].skew():.3f}")
print(f"Skewness after log:  {df_proc['SalePrice_log'].skew():.3f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].hist(df['SalePrice'], bins=40, color='#E74C3C', edgecolor='white', alpha=0.8)
axes[0].set_title(f'Before Log (skew={df["SalePrice"].skew():.2f})', fontweight='bold')
axes[1].hist(df_proc['SalePrice_log'], bins=40, color='#2ECC71', edgecolor='white', alpha=0.8)
axes[1].set_title(f'After Log (skew={df_proc["SalePrice_log"].skew():.2f})', fontweight='bold')
plt.suptitle('Log Transformation Effect', fontsize=13, fontweight='bold')
plt.tight_layout(); plt.show()

# 7c. Feature Engineering
df_proc['TotalSF']           = df_proc['TotalBsmtSF'] + df_proc['GrLivArea']
df_proc['HouseAge']          = 2010 - df_proc['YearBuilt']
df_proc['YearsSinceRemodel'] = 2010 - df_proc['YearRemodAdd']
df_proc['HasGarage']         = (df_proc['GarageArea'] > 0).astype(int)
df_proc['HasFireplace']      = (df_proc['Fireplaces'] > 0).astype(int)
df_proc['QualArea']          = df_proc['OverallQual'] * df_proc['GrLivArea']

# 7d. One-hot encode categoricals
cat_cols = ['Neighborhood','BldgType','HouseStyle','SaleCondition']
df_proc  = pd.get_dummies(df_proc, columns=cat_cols, drop_first=False)

# 7e. Fix skewness of numeric features using Box-Cox
num_feats = df_proc.select_dtypes(include=[np.number]).columns.tolist()
skip_cols = ['SalePrice','SalePrice_log']
for col in num_feats:
    if col in skip_cols: continue
    if abs(df_proc[col].skew()) > 0.75:
        try:
            df_proc[col] = boxcox1p(df_proc[col], boxcox_normmax(df_proc[col]+1))
        except Exception:
            df_proc[col] = np.log1p(df_proc[col])

print(f"\nFinal feature set shape: {df_proc.shape}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8 — Train / Test Split & Scaling
# ─────────────────────────────────────────────────────────────────────────────
feature_cols = [c for c in df_proc.columns if c not in ['SalePrice','SalePrice_log']]
X = df_proc[feature_cols]
y = df_proc['SalePrice_log']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

scaler    = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"Train: {X_train.shape}  |  Test: {X_test.shape}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9 — Model Training
# ─────────────────────────────────────────────────────────────────────────────
models = {
    'Linear Regression': LinearRegression(),
    'Ridge (α=1)':       Ridge(alpha=1.0),
    'Lasso (α=0.001)':   Lasso(alpha=0.001, max_iter=5000),
    'Random Forest':     RandomForestRegressor(n_estimators=200, max_depth=12,
                                               min_samples_leaf=3, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=300, learning_rate=0.05,
                                                    max_depth=4, random_state=42),
}

kf      = KFold(n_splits=5, shuffle=True, random_state=42)
results = {}

for name, model in models.items():
    model.fit(X_train_sc, y_train)
    y_pred_log = model.predict(X_test_sc)
    y_pred     = np.expm1(y_pred_log)
    y_true     = np.expm1(y_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred_log))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_test, y_pred_log)
    cv   = -cross_val_score(model, X_train_sc, y_train,
                             cv=kf, scoring='neg_root_mean_squared_error', n_jobs=-1).mean()
    results[name] = {'rmse': rmse, 'mae': mae, 'r2': r2, 'cv_rmse': cv,
                     'y_pred': y_pred_log, 'y_true': y_test.values}
    print(f"{name:25s}  RMSE={rmse:.4f}  MAE=${mae:>10,.0f}  R²={r2:.4f}  CV-RMSE={cv:.4f}")

best_name = min(results, key=lambda k: results[k]['rmse'])
print(f"\n✅ Best Model: {best_name}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 10 — Evaluation: Confusion Matrices & Residuals
# ─────────────────────────────────────────────────────────────────────────────
# 10a. Model comparison
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
metrics = [('rmse','RMSE (log-scale)'), ('r2','R² Score'), ('cv_rmse','5-Fold CV RMSE')]
for ax, (metric, label) in zip(axes, metrics):
    names = list(results.keys())
    vals  = [results[n][metric] for n in names]
    bar_c = ['#E74C3C' if n==best_name else '#3498DB' for n in names]
    ax.bar(range(len(names)), vals, color=bar_c, edgecolor='white', alpha=0.9)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.replace(' ','\n') for n in names], fontsize=8)
    ax.set_title(label, fontweight='bold')
plt.suptitle('Model Performance Comparison', fontsize=13, fontweight='bold')
plt.tight_layout(); plt.show()

# 10b. Residual plots
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
for ax, (name, res) in zip(axes.flatten(), results.items()):
    residuals = res['y_true'] - res['y_pred']
    ax.scatter(res['y_pred'], residuals, alpha=0.35, s=12, color='#3498DB')
    ax.axhline(0, color='red', linewidth=1.5, linestyle='--')
    ax.set_title(f'{name}\nRMSE={res["rmse"]:.4f}  R²={res["r2"]:.3f}',
                 fontweight='bold', fontsize=9)
    ax.set_xlabel('Predicted (log)'); ax.set_ylabel('Residual')
axes[1][2].set_visible(False)
plt.suptitle('Residual Analysis — All Models', fontsize=13, fontweight='bold')
plt.tight_layout(); plt.show()

# 10c. Best model: Actual vs Predicted
best_res = results[best_name]
y_t = np.expm1(best_res['y_true'])
y_p = np.expm1(best_res['y_pred'])
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
axes[0].scatter(y_t, y_p, alpha=0.5, s=18, color='#2ECC71')
mn, mx = min(y_t.min(), y_p.min()), max(y_t.max(), y_p.max())
axes[0].plot([mn,mx],[mn,mx],'r--', linewidth=2, label='Perfect fit')
axes[0].set_xlabel('Actual ($)'); axes[0].set_ylabel('Predicted ($)')
axes[0].set_title(f'{best_name} — Actual vs Predicted', fontweight='bold')
axes[0].legend()
residuals = best_res['y_true'] - best_res['y_pred']
axes[1].hist(residuals, bins=35, color='#9B59B6', edgecolor='white', alpha=0.8)
axes[1].axvline(0, color='red', linewidth=2, linestyle='--')
axes[1].set_title('Residual Distribution (Best Model)', fontweight='bold')
plt.tight_layout(); plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 11 — Feature Importance (tree models)
# ─────────────────────────────────────────────────────────────────────────────
for mname in ['Random Forest', 'Gradient Boosting']:
    m = models[mname]
    imp = pd.Series(m.feature_importances_, index=X_train.columns).nlargest(20).sort_values()
    fig, ax = plt.subplots(figsize=(9, 7))
    imp.plot.barh(ax=ax, color='#3498DB', edgecolor='white', alpha=0.85)
    ax.set_title(f'{mname} — Top 20 Feature Importances', fontweight='bold')
    ax.set_xlabel('Importance')
    plt.tight_layout(); plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 12 — Save Best Model
# ─────────────────────────────────────────────────────────────────────────────
joblib.dump(models[best_name],      'house_price_best_model.joblib')
joblib.dump(scaler,                 'house_price_scaler.joblib')
joblib.dump(list(X_train.columns),  'feature_columns.joblib')
print(f"\nSaved: house_price_best_model.joblib  ({best_name})")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 13 — Example Inference
# ─────────────────────────────────────────────────────────────────────────────
model_loaded   = joblib.load('house_price_best_model.joblib')
scaler_loaded  = joblib.load('house_price_scaler.joblib')
feat_cols      = joblib.load('feature_columns.joblib')

# Build a sample house as a dict and convert to aligned DataFrame
sample_dict = {
    'OverallQual': 7,   'GrLivArea': 1800,
    'GarageArea': 500,  'TotalBsmtSF': 900,
    'YearBuilt': 1995,  'LotArea': 8500,
    'FullBath': 2,      'TotRmsAbvGrd': 8,
    'Fireplaces': 1,    'GarageCars': 2,
    'YearRemodAdd': 2005,
    'TotalSF': 2700,    'HouseAge': 15,
    'YearsSinceRemodel': 5, 'HasGarage': 1,
    'HasFireplace': 1,  'QualArea': 12600,
}
sample = pd.DataFrame([sample_dict])
# Add dummy categorical columns (all-zero for unknown categories)
for col in feat_cols:
    if col not in sample.columns:
        sample[col] = 0
sample = sample[feat_cols]

sample_scaled = scaler_loaded.transform(sample)
pred_log      = model_loaded.predict(sample_scaled)
pred_price    = np.expm1(pred_log)[0]
print(f"\nExample Inference")
print(f"  Input: OverallQual=7, GrLivArea=1800 sqft, YearBuilt=1995")
print(f"  Predicted SalePrice: ${pred_price:,.0f}")
