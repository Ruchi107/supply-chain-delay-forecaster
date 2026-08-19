"""
Supply Chain Delay & Inventory Risk Forecaster
Trains and compares a heuristic baseline, Ridge Regression, and Random Forest
to predict actual shipping days from order features.

Dataset: DataCo Smart Supply Chain for Big Data Analysis (Kaggle)
https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis
Download "DataCoSupplyChainDataset.csv" and place it in this folder as supply_chain.csv
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

# -----------------------------------------------------------------
# 1. Load dataset
# -----------------------------------------------------------------
df = pd.read_csv("supply_chain.csv", encoding="latin-1")

cols = [
    "Days for shipment (scheduled)",
    "Order Item Quantity",
    "Order Item Discount",
    "Order Item Product Price",
    "Late_delivery_risk",
    "Days for shipping (real)",  # target
]
df = df[cols].dropna()

X = df.drop(columns=["Days for shipping (real)"])
y = df["Days for shipping (real)"]

# -----------------------------------------------------------------
# 2. Train/test split (70/30)
# -----------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------------------------------------------
# 3. Heuristic baseline (predict mean training delay for everyone)
# -----------------------------------------------------------------
baseline_pred = np.full_like(y_test, y_train.mean(), dtype=float)

# -----------------------------------------------------------------
# 4. Ridge Regression + GridSearchCV
# -----------------------------------------------------------------
ridge_grid = GridSearchCV(
    Ridge(),
    param_grid={"alpha": [0.1, 1.0, 10.0, 50.0]},
    cv=5,
    scoring="neg_mean_squared_error",
)
ridge_grid.fit(X_train_scaled, y_train)
ridge_best = ridge_grid.best_estimator_

# -----------------------------------------------------------------
# 5. Random Forest + GridSearchCV
# -----------------------------------------------------------------
rf_grid = GridSearchCV(
    RandomForestRegressor(random_state=42),
    param_grid={"n_estimators": [50, 100], "max_depth": [3, 5, None]},
    cv=5,
    scoring="neg_mean_squared_error",
)
rf_grid.fit(X_train_scaled, y_train)
rf_best = rf_grid.best_estimator_

# -----------------------------------------------------------------
# 6. Evaluate all three and track metrics
# -----------------------------------------------------------------
def evaluate(name, y_true, y_pred):
    return {
        "Model": name,
        "MSE": round(mean_squared_error(y_true, y_pred), 3),
        "MAE": round(mean_absolute_error(y_true, y_pred), 3),
        "R2": round(r2_score(y_true, y_pred), 3),
    }


results = [
    evaluate("Heuristic Baseline", y_test, baseline_pred),
    evaluate(
        f"Ridge (alpha={ridge_grid.best_params_['alpha']})",
        y_test,
        ridge_best.predict(X_test_scaled),
    ),
    evaluate(
        f"Random Forest {rf_grid.best_params_}",
        y_test,
        rf_best.predict(X_test_scaled),
    ),
]

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))
results_df.to_csv("validation_tracking.csv", index=False)

# -----------------------------------------------------------------
# 7. Pick the best model (lowest MSE) and save it for deployment
# -----------------------------------------------------------------
best_row = results_df.loc[results_df["MSE"].idxmin()]
best_model = rf_best if "Random Forest" in best_row["Model"] else ridge_best
joblib.dump(best_model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")
print(f"\nBest model saved: {best_row['Model']}")

# -----------------------------------------------------------------
# 8. Feature importance chart (only meaningful for Random Forest)
# -----------------------------------------------------------------
if hasattr(best_model, "feature_importances_"):
    importances = pd.Series(best_model.feature_importances_, index=X.columns)
    importances = importances.sort_values(ascending=True)

    plt.figure(figsize=(7, 4))
    importances.plot(kind="barh")
    plt.title("Feature Importance (Random Forest)")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    print("Saved feature_importance.png")
else:
    # Ridge: use absolute coefficient size as a rough importance proxy
    coefs = pd.Series(best_model.coef_, index=X.columns).sort_values(
        key=abs, ascending=True
    )
    plt.figure(figsize=(7, 4))
    coefs.plot(kind="barh")
    plt.title("Feature Coefficients (Ridge)")
    plt.xlabel("Coefficient value")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    print("Saved feature_importance.png")
    