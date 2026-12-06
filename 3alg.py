
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor


file_path = Path(__file__).parent / "coffee_clean_data_4.csv"
if not file_path.exists():
    raise SystemExit("حط ملف البيانات")

df = pd.read_csv(file_path, sep=";")
df.columns = df.columns.str.strip()

features = [
    "Aroma", "Flavor", "Aftertaste", "Acidity",
    "Body", "Balance", "Moisture", "altitude_mean_meters"
]
target = "Total.Cup.Points"
columns = features + [target]

missing_columns = [column for column in columns if column not in df.columns]
if missing_columns:
    raise SystemExit(f"Missing required columns: {missing_columns}")

clean = df[columns].copy()

for column in columns:
    clean[column] = pd.to_numeric(clean[column], errors="coerce")

clean = clean.replace([np.inf, -np.inf], np.nan)

rows_before = len(clean)
clean = clean.dropna()
removed_missing = rows_before - len(clean)

rows_before = len(clean)
clean = clean.drop_duplicates()
removed_duplicates = rows_before - len(clean)

taste_features = ["Aroma", "Flavor", "Aftertaste", "Acidity", "Body", "Balance"]

valid = (
    clean[taste_features].ge(0).all(axis=1)
    & clean[taste_features].le(10).all(axis=1)
    & clean["Moisture"].between(0, 1)
    & clean["altitude_mean_meters"].between(100, 5000)
    & clean[target].between(60, 100, inclusive="right")
)

rows_before = len(clean)
clean = clean.loc[valid].copy()
removed_out_of_range = rows_before - len(clean)

if len(clean) < 10:
    raise SystemExit("Not enough valid rows remain after cleaning.")

X = clean[features]
y = clean[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save StandardScaler
joblib.dump(scaler, file_path.parent / "scaler.pkl")

selected_features = []
values = []

for feature in features:
    minimum = 0
    maximum = 10

    if feature == "Moisture":
        maximum = 1
    elif feature == "altitude_mean_meters":
        minimum = 100
        maximum = 5000

    prompt = f"{feature} ({minimum} to {maximum}, Enter to skip): "

    while True:
        value = input(prompt).strip()

        if value == "":
            break

        try:
            value = float(value)
        except ValueError:
            prompt = f"Please enter a valid number for {feature}, or Enter to skip: "
            continue

        if not minimum <= value <= maximum:
            prompt = (
                f"{feature}: Please enter a value between "
                f"{minimum} and {maximum}, or Enter to skip: "
            )
            continue

        selected_features.append(feature)
        values.append(value)
        break

if not selected_features:
    raise SystemExit("You have to enter at least one value.")

input_scaler = StandardScaler()
input_train = input_scaler.fit_transform(X_train[selected_features])
input_test = input_scaler.transform(X_test[selected_features])

new_coffee = pd.DataFrame([values], columns=selected_features)
new_coffee_scaled = input_scaler.transform(new_coffee)



knn = KNeighborsRegressor(n_neighbors=7, weights="distance")
knn.fit(X_train_scaled, y_train)

# Save KNN Model
joblib.dump(knn, file_path.parent / "knn_model.pkl")

knn_predictions = knn.predict(X_test_scaled)

knn_r2 = r2_score(y_test, knn_predictions)
knn_mse = mean_squared_error(y_test, knn_predictions)
knn_rmse = np.sqrt(knn_mse)
knn_mae = mean_absolute_error(y_test, knn_predictions)

knn_results = pd.DataFrame({
    "Actual Score": y_test.to_numpy(),
    "Predicted Score": knn_predictions,
    "Absolute Error": np.abs(y_test.to_numpy() - knn_predictions),
})

knn.fit(input_train, y_train)
knn_test_predictions = knn.predict(input_test)
knn_score = knn.predict(new_coffee_scaled)[0]
knn_input_mae = mean_absolute_error(y_test, knn_test_predictions)



linear = LinearRegression()
linear.fit(X_train_scaled, y_train)

# Save Linear Regression Model
joblib.dump(linear, file_path.parent / "linear_model.pkl")

linear_predictions = linear.predict(X_test_scaled)

linear_r2 = r2_score(y_test, linear_predictions)
linear_mse = mean_squared_error(y_test, linear_predictions)
linear_rmse = np.sqrt(linear_mse)
linear_mae = mean_absolute_error(y_test, linear_predictions)

linear_results = pd.DataFrame({
    "Actual Score": y_test.to_numpy(),
    "Predicted Score": linear_predictions,
    "Absolute Error": np.abs(y_test.to_numpy() - linear_predictions),
})

linear.fit(input_train, y_train)
linear_test_predictions = linear.predict(input_test)
linear_score = linear.predict(new_coffee_scaled)[0]
linear_input_mae = mean_absolute_error(y_test, linear_test_predictions)



mlp = MLPRegressor(
    hidden_layer_sizes=(32, 16),
    solver="lbfgs",
    max_iter=10000,
    random_state=42
)

mlp.fit(X_train_scaled, y_train)

# Save MLP Model
joblib.dump(mlp, file_path.parent / "mlp_model.pkl")

mlp_predictions = mlp.predict(X_test_scaled)

mlp_r2 = r2_score(y_test, mlp_predictions)
mlp_mse = mean_squared_error(y_test, mlp_predictions)
mlp_rmse = np.sqrt(mlp_mse)
mlp_mae = mean_absolute_error(y_test, mlp_predictions)

mlp_results = pd.DataFrame({
    "Actual Score": y_test.to_numpy(),
    "Predicted Score": mlp_predictions,
    "Absolute Error": np.abs(y_test.to_numpy() - mlp_predictions),
})

mlp.fit(input_train, y_train)
mlp_test_predictions = mlp.predict(input_test)
mlp_score = mlp.predict(new_coffee_scaled)[0]
mlp_input_mae = mean_absolute_error(y_test, mlp_test_predictions)

combined_score = (knn_score + linear_score + mlp_score) / 3

combined_predictions = (
    knn_test_predictions + linear_test_predictions + mlp_test_predictions
) / 3

combined_mae = mean_absolute_error(y_test, combined_predictions)


print("\n=== BEFORE CLEANING ===")
print(f"Original rows: {len(df)}")
print(f"Missing values in selected columns:\n{df[columns].isna().sum()}")

print("\n=== AFTER CLEANING ===")
print(f"Missing rows removed:         {removed_missing}")
print(f"Duplicate rows removed:       {removed_duplicates}")
print(f"Out-of-range rows removed:    {removed_out_of_range}")
print(f"Clean rows:                   {len(clean)}")
print(f"Total removed:                {len(df) - len(clean)}")

print("\nFirst 5 cleaned rows:")
print(clean.head().to_string(index=False))

print(f"\nTraining rows (80%): {len(X_train)}")
print(f"Testing rows  (20%): {len(X_test)}")

print("\n=== KNN RESULTS ===")
print("Algorithm: KNN Regression (K=7)")
print(f"R2 Score: {knn_r2:.4f}")
print(f"MSE:      {knn_mse:.4f}")
print(f"RMSE:     {knn_rmse:.4f}")
print(f"MAE:      {knn_mae:.4f}")
print("\nSome of test predictions:")
print(knn_results.head(5).round(2).to_string(index=False))

print("\n=== LINEAR REGRESSION RESULTS ===")
print(f"R2 Score: {linear_r2:.4f}")
print(f"MSE:      {linear_mse:.4f}")
print(f"RMSE:     {linear_rmse:.4f}")
print(f"MAE:      {linear_mae:.4f}")
print("\nSome of test predictions:")
print(linear_results.head(5).round(2).to_string(index=False))

print("\n=== MLP RESULTS ===")
print(f"R2 Score: {mlp_r2:.4f}")
print(f"MSE:      {mlp_mse:.4f}")
print(f"RMSE:     {mlp_rmse:.4f}")
print(f"MAE:      {mlp_mae:.4f}")
print("\nSome of test predictions:")
print(mlp_results.head(5).round(2).to_string(index=False))

print("\n=== RESULTS USING ENTERED FEATURES ===")
print("Features:", ", ".join(selected_features))

print("\nKNN")
print(f"Predicted Score: {knn_score:.2f}")
print(f"Test MAE:        {knn_input_mae:.2f}")

print("\nLinear Regression")
print(f"Predicted Score: {linear_score:.2f}")
print(f"Test MAE:        {linear_input_mae:.2f}")

print("\nMLP")
print(f"Predicted Score: {mlp_score:.2f}")
print(f"Test MAE:        {mlp_input_mae:.2f}")

print("\nCombined Models")
print(f"Predicted Score: {combined_score:.2f}")
print(f"Test MAE:        {combined_mae:.2f}")
