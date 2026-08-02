"""
Random Forest Regression — walkthrough on the diabetes dataset.

Goal: predict a quantitative measure of disease progression one year
after baseline, from 10 features (age, BMI, blood pressure, blood serum
measurements, etc.). Ships with scikit-learn, so no download needed.
"""

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# 1. Load data ---------------------------------------------------------------
data = load_diabetes()
X, y = data.data, data.target          # X: features, y: disease progression score
feature_names = data.feature_names

# 2. Split into train / test -------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Build and train the model -----------------------------------------------
# Key hyperparameters:
#   n_estimators   -> number of trees (more = better/slower, diminishing returns)
#   max_depth      -> cap tree depth to limit overfitting (None = grow fully)
#   max_features   -> features considered per split (drives tree decorrelation)
#   min_samples_leaf -> min samples in a leaf (larger = smoother, less overfit)
#   n_jobs=-1      -> use all CPU cores
model = RandomForestRegressor(
    n_estimators=300,
    max_depth=None,
    max_features="sqrt",
    min_samples_leaf=1,
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train, y_train)

# 4. Predict and evaluate ----------------------------------------------------
preds = model.predict(X_test)

mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
r2 = r2_score(y_test, preds)

print("=== Test set performance ===")
print(f"MAE  : {mae:.3f}  (avg error in progression-score units)")
print(f"RMSE : {rmse:.3f}")
print(f"R^2  : {r2:.3f}  (1.0 = perfect, 0 = predicts the mean)")

# 5. Cross-validation (more robust than a single split) ----------------------
cv_r2 = cross_val_score(model, X, y, cv=5, scoring="r2", n_jobs=-1)
print(f"\n5-fold CV R^2: {cv_r2.mean():.3f} +/- {cv_r2.std():.3f}")

# 6. Feature importance ------------------------------------------------------
print("\n=== Feature importance ===")
importances = sorted(
    zip(feature_names, model.feature_importances_),
    key=lambda t: t[1],
    reverse=True,
)
for name, imp in importances:
    print(f"{name:12s} {imp:.3f}")