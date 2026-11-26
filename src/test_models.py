
import pandas as pd
import joblib

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load the prepared dataset
df = pd.read_csv("data/processed/prepared_dataset.csv")

print("Dataset loaded:", df.shape)

# --------------------------------------------------
# MODEL V1: First model
# Features: Data_Source, Task_Type,
#          Number_of_Active_Users, Process_Count
# --------------------------------------------------

features_v1 = [
    "Data_Source",
    "Task_Type",
    "Number_of_Active_Users",
    "Process_Count"
]

# Recreate the first model's data split
df_v1 = df.copy()

# Sort by time if the column exists
if "Task_Start_Time" in df_v1.columns:
    df_v1 = df_v1.sort_values("Task_Start_Time")
elif "Task_Start_time" in df_v1.columns:
    df_v1 = df_v1.sort_values("Task_Start_time")

split_v1 = int(len(df_v1) * 0.8)

test_v1 = df_v1.iloc[split_v1:]

X_test_v1 = test_v1[features_v1]

# Load saved V1 models
cpu_model_v1 = joblib.load("models/cpu_model.joblib")
memory_model_v1 = joblib.load("models/memory_model.joblib")

# Make predictions
cpu_predictions_v1 = cpu_model_v1.predict(X_test_v1)
memory_predictions_v1 = memory_model_v1.predict(X_test_v1)

# --------------------------------------------------
# MODEL V2: Second model
# Features: Data_Source, Number_of_Active_Users
# --------------------------------------------------

features_v2 = [
    "Data_Source",
    "Number_of_Active_Users"
]

# V2 used the original dataset order
split_v2 = int(len(df) * 0.8)

test_v2 = df.iloc[split_v2:]

X_test_v2 = test_v2[features_v2]

# Load saved V2 models
cpu_model_v2 = joblib.load("models/cpu_model_v2.joblib")
memory_model_v2 = joblib.load("models/memory_model_v2.joblib")

# Make predictions
cpu_predictions_v2 = cpu_model_v2.predict(X_test_v2)
memory_predictions_v2 = memory_model_v2.predict(X_test_v2)

# --------------------------------------------------
# EVALUATE BOTH MODELS
# --------------------------------------------------

def evaluate_model(name, actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = mean_squared_error(
        actual, predicted
    ) ** 0.5

    r2 = r2_score(actual, predicted)

    print("\n", name)
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2:", round(r2, 4))


# V1 evaluation
evaluate_model(
    "V1 CPU Model",
    test_v1["CPU_Utilization (%)"],
    cpu_predictions_v1
)

evaluate_model(
    "V1 Memory Model",
    test_v1["Memory_Consumption (MB)"],
    memory_predictions_v1
)

# V2 evaluation
evaluate_model(
    "V2 CPU Model",
    test_v2["CPU_Utilization (%)"],
    cpu_predictions_v2
)

evaluate_model(
    "V2 Memory Model",
    test_v2["Memory_Consumption (MB)"],
    memory_predictions_v2
)

# --------------------------------------------------
# SAVE SAMPLE PREDICTIONS
# --------------------------------------------------

# Save V1 predictions
results_v1 = pd.DataFrame({
    "Actual_CPU": test_v1["CPU_Utilization (%)"].values,
    "Predicted_CPU": cpu_predictions_v1,
    "Actual_Memory": test_v1["Memory_Consumption (MB)"].values,
    "Predicted_Memory": memory_predictions_v1
})

results_v1.to_csv(
    "outputs/test_predictions_v1.csv",
    index=False
)

# Save V2 predictions
results_v2 = pd.DataFrame({
    "Actual_CPU": test_v2["CPU_Utilization (%)"].values,
    "Predicted_CPU": cpu_predictions_v2,
    "Actual_Memory": test_v2["Memory_Consumption (MB)"].values,
    "Predicted_Memory": memory_predictions_v2
})

results_v2.to_csv(
    "outputs/test_predictions_v2.csv",
    index=False
)

print("\nPrediction files saved in outputs/")
print("Model testing completed.")
