import kagglehub
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor
import os

# =========================``
# 1. LOAD DATA
# =========================
file_path = kagglehub.dataset_download("mexwell/gym-check-ins-and-user-metadata")  # change if needed

df = pd.read_csv(file_path)

print("Columns in dataset:", df.columns.tolist())
print(df.head())

# =========================
# 2. CLEAN / PREPARE
# =========================
# CHANGE THESE if your dataset uses different column names
DATE_COL = "date"
TARGET_COL = "customer_count"

# Convert date
df[DATE_COL] = pd.to_datetime(df[DATE_COL])

# Sort by date
df = df.sort_values(DATE_COL).reset_index(drop=True)

# Keep only needed columns for now
df = df[[DATE_COL, TARGET_COL]].copy()

# Drop missing target values
df = df.dropna(subset=[TARGET_COL])

# =========================
# 3. FEATURE ENGINEERING
# =========================
# Calendar features
df["day_of_week"] = df[DATE_COL].dt.dayofweek
df["month"] = df[DATE_COL].dt.month
df["day_of_month"] = df[DATE_COL].dt.day
df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

# Lag features
df["lag_1"] = df[TARGET_COL].shift(1)
df["lag_7"] = df[TARGET_COL].shift(7)
df["lag_14"] = df[TARGET_COL].shift(14)

# Rolling features
df["rolling_mean_7"] = df[TARGET_COL].shift(1).rolling(window=7).mean()
df["rolling_mean_14"] = df[TARGET_COL].shift(1).rolling(window=14).mean()
df["rolling_std_7"] = df[TARGET_COL].shift(1).rolling(window=7).std()

# Drop rows with NaNs created by lag/rolling features
df = df.dropna().reset_index(drop=True)

print("\nPrepared data sample:")
print(df.head())

# =========================
# 4. BASELINE MODEL
# Predict = same day last week
# =========================
df["baseline_pred"] = df["lag_7"]

# =========================
# 5. TRAIN / TEST SPLIT (TIME-BASED)
# =========================
feature_cols = [
    "day_of_week",
    "month",
    "day_of_month",
    "is_weekend",
    "lag_1",
    "lag_7",
    "lag_14",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_std_7"
]

split_index = int(len(df) * 0.8)

train_df = df.iloc[:split_index]
test_df = df.iloc[split_index:]

X_train = train_df[feature_cols]
y_train = train_df[TARGET_COL]

X_test = test_df[feature_cols]
y_test = test_df[TARGET_COL]

# =========================
# 6. TRAIN XGBOOST
# =========================
model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
test_df = test_df.copy()
test_df["xgb_pred"] = model.predict(X_test)

# =========================
# 7. EVALUATE
# =========================
baseline_mae = mean_absolute_error(test_df[TARGET_COL], test_df["baseline_pred"])
xgb_mae = mean_absolute_error(test_df[TARGET_COL], test_df["xgb_pred"])

baseline_rmse = np.sqrt(mean_squared_error(test_df[TARGET_COL], test_df["baseline_pred"]))
xgb_rmse = np.sqrt(mean_squared_error(test_df[TARGET_COL], test_df["xgb_pred"]))

print("\n===== RESULTS =====")
print(f"Baseline MAE (same day last week): {baseline_mae:.2f}")
print(f"XGBoost MAE: {xgb_mae:.2f}")
print(f"Baseline RMSE: {baseline_rmse:.2f}")
print(f"XGBoost RMSE: {xgb_rmse:.2f}")

if xgb_mae < baseline_mae:
    print("\n✅ XGBoost beats baseline. Good sign.")
else:
    print("\n⚠️ XGBoost did NOT beat baseline. Check data quality / features.")

# =========================
# 8. FEATURE IMPORTANCE
# =========================
importance_df = pd.DataFrame({
    "feature": feature_cols,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=False)

print("\nFeature Importances:")
print(importance_df)

# =========================
# 9. PLOT RESULTS
# =========================
plt.figure(figsize=(12, 6))
plt.plot(test_df[DATE_COL], test_df[TARGET_COL], label="Actual")
plt.plot(test_df[DATE_COL], test_df["baseline_pred"], label="Baseline (lag_7)")
plt.plot(test_df[DATE_COL], test_df["xgb_pred"], label="XGBoost")
plt.title("Gym Customer Count Forecast")
plt.xlabel("Date")
plt.ylabel("Customer Count")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

# Save plot
os.makedirs("outputs", exist_ok=True)
plot_path = "outputs/forecast_plot.png"
plt.savefig(plot_path)
print(f"\n📊 Plot saved to: {plot_path}")

plt.show()