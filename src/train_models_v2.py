
import pandas as pd
import json
import joblib

from xgboost import XGBRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load the prepared dataset
df = pd.read_csv("data/processed/prepared_dataset.csv")

print("Dataset loaded:", df.shape)

# 2. Use only original pre-execution features
features = [
    "Data_Source",
    "Number_of_Active_Users"
]

targets = [
    "CPU_Utilization (%)",
    "Memory_Consumption (MB)"
]

# Keep only the required columns
df = df[features + targets].copy()

# Remove rows with missing values in these columns
df.dropna(inplace=True)

# 3. Split data into training and testing
# First 80% for training, last 20% for testing
split_index = int(len(df) * 0.8)

train_data = df.iloc[:split_index]
test_data = df.iloc[split_index:]

X_train = train_data[features]
X_test = test_data[features]

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

# 4. Convert Data_Source into numerical format
preprocessor = ColumnTransformer(
    transformers=[
        (
            "category",
            OneHotEncoder(handle_unknown="ignore"),
            ["Data_Source"]
        )
    ],
    remainder="passthrough"
)

# 5. Store evaluation results
results = {}

# 6. Train separate models for CPU and memory
for target in targets:

    print("\nTraining model for:", target)

    y_train = train_data[target]
    y_test = test_data[target]

    # Baseline: predict the average training value
    baseline = DummyRegressor(strategy="mean")
    baseline.fit(X_train, y_train)

    baseline_predictions = baseline.predict(X_test)

    baseline_mae = mean_absolute_error(
        y_test, baseline_predictions
    )

    # XGBoost model
    model = Pipeline([
        ("preprocessor", preprocessor),
        (
            "regressor",
            XGBRegressor(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.05,
                random_state=42,
                objective="reg:squarederror"
            )
        )
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    print("Model MAE:", round(mae, 4))
    print("Baseline MAE:", round(baseline_mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2:", round(r2, 4))

    # Save the model
    if target == "CPU_Utilization (%)":
        model_path = "models/cpu_model_v2.joblib"
    else:
        model_path = "models/memory_model_v2.joblib"

    joblib.dump(model, model_path)
    print("Saved:", model_path)

    # Store metrics
    results[target] = {
        "MAE": float(mae),
        "Baseline_MAE": float(baseline_mae),
        "RMSE": float(rmse),
        "R2": float(r2)
    }

# 7. Save evaluation results
with open("outputs/model_metrics_v2.json", "w") as file:
    json.dump(results, file, indent=4)

print("\nEvaluation saved to outputs/model_metrics_v2.json")
print("Second model training completed.")
