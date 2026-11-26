
from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from xgboost import XGBRegressor


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "prepared_dataset.csv"
)

MODEL_DIR = PROJECT_DIR / "models"
OUTPUT_DIR = PROJECT_DIR / "outputs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Define input and output columns
# --------------------------------------------------

feature_columns = [
    "Data_Source",
    "Task_Type",
    "Number_of_Active_Users",
    "Process_Count"
]

target_columns = [
    "CPU_Utilization (%)",
    "Memory_Consumption (MB)"
]


# --------------------------------------------------
# 3. Load the prepared dataset
# --------------------------------------------------

if not DATA_FILE.exists():
    raise FileNotFoundError(
        "Prepared dataset not found. "
        "Run prepare_dataset.py first."
    )

df = pd.read_csv(DATA_FILE)

print("Dataset loaded:", df.shape)


# --------------------------------------------------
# 4. Check required columns
# --------------------------------------------------

required_columns = feature_columns + target_columns

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in dataset: {missing_columns}"
    )


# --------------------------------------------------
# 5. Prepare selected columns
# --------------------------------------------------

df = df[required_columns + ["Task_Start_Time"]].copy()

# Convert numeric columns into numeric values
numeric_columns = [
    "Number_of_Active_Users",
    "Process_Count",
    "CPU_Utilization (%)",
    "Memory_Consumption (MB)"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

# Remove rows with missing selected values
df = df.dropna(subset=required_columns)

# Remove invalid negative target values
df = df[
    (df["CPU_Utilization (%)"] >= 0)
    & (df["Memory_Consumption (MB)"] >= 0)
]

# Convert categorical columns to strings
for column in ["Data_Source", "Task_Type"]:
    df[column] = df[column].astype(str).str.strip()

# Sort by workload start time
df["Task_Start_Time"] = pd.to_datetime(
    df["Task_Start_Time"],
    errors="coerce"
)

if df["Task_Start_Time"].notna().any():
    df = df.sort_values(
        "Task_Start_Time",
        na_position="last"
    )

print("Rows available for training:", len(df))


# --------------------------------------------------
# 6. Split into training and testing data
# --------------------------------------------------

# First 80% = training data
# Last 20% = testing data

split_index = int(len(df) * 0.80)

if split_index == 0 or split_index == len(df):
    raise ValueError("Not enough rows to split the dataset.")

train_data = df.iloc[:split_index]
test_data = df.iloc[split_index:]

X_train = train_data[feature_columns]
X_test = test_data[feature_columns]

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))


# --------------------------------------------------
# 7. Preprocess input columns
# --------------------------------------------------

categorical_columns = [
    "Data_Source",
    "Task_Type"
]

numeric_feature_columns = [
    "Number_of_Active_Users",
    "Process_Count"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_columns
        ),
        (
            "numeric",
            "passthrough",
            numeric_feature_columns
        )
    ]
)


# --------------------------------------------------
# 8. Train and evaluate both models
# --------------------------------------------------

metrics = {}

for target in target_columns:

    print("\nTraining model for:", target)

    y_train = train_data[target]
    y_test = test_data[target]

    # Create XGBoost regression model
    xgb_model = XGBRegressor(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    )

    # Combine preprocessing and ML model
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", xgb_model)
        ]
    )

    # Train the model
    model.fit(X_train, y_train)

    # Predict test data
    predictions = model.predict(X_test)

    # Evaluate model
    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = mean_squared_error(
        y_test,
        predictions
    ) ** 0.5

    r2 = r2_score(
        y_test,
        predictions
    )

    # Compare with a simple mean prediction baseline
    baseline_predictions = [
        y_train.mean()
    ] * len(y_test)

    baseline_mae = mean_absolute_error(
        y_test,
        baseline_predictions
    )

    # Save trained model
    if target == "CPU_Utilization (%)":
        model_file = MODEL_DIR / "cpu_model.joblib"
    else:
        model_file = MODEL_DIR / "memory_model.joblib"

    joblib.dump(model, model_file)

    # Store evaluation results
    metrics[target] = {
        "MAE": round(float(mae), 4),
        "RMSE": round(float(rmse), 4),
        "R2": round(float(r2), 4),
        "Baseline_MAE": round(float(baseline_mae), 4)
    }

    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2:", round(r2, 4))
    print("Baseline MAE:", round(baseline_mae, 4))

    print("Model saved:", model_file)


# --------------------------------------------------
# 9. Save evaluation results
# --------------------------------------------------

metrics_file = OUTPUT_DIR / "model_metrics.json"

with open(metrics_file, "w") as file:
    json.dump(metrics, file, indent=4)

print("\nAll models trained successfully!")
print("Evaluation results saved:", metrics_file)
