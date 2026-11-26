
from pathlib import Path
import pandas as pd

# Project folder
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Dataset path
DATA_FILE = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "prepared_dataset.csv"
)

# Load dataset
df = pd.read_csv(DATA_FILE)

print("Dataset shape:", df.shape)

# --------------------------------------------------
# 1. Check numeric feature relationships
# --------------------------------------------------

numeric_columns = [
    "Number_of_Active_Users",
    "Process_Count",
    "VM_CPU_Cores",
    "CPU_Speed_GHz",
    "VM_Memory_Capacity_MB",
    "Memory_Requested_MB",
    "Memory_Consumption (MB)",
    "CPU_Utilization (%)",
    "Disk_Usage_MBps",
    "GPU_Usage (%)",
    "Network_Usage_MBps",
    "Network_Latency_ms"
]

numeric_df = df[numeric_columns].apply(
    pd.to_numeric,
    errors="coerce"
)

correlation = numeric_df.corr()

print("\nCorrelation with CPU utilization:")
print(
    correlation["CPU_Utilization (%)"]
    .sort_values(ascending=False)
)

print("\nCorrelation with memory consumption:")
print(
    correlation["Memory_Consumption (MB)"]
    .sort_values(ascending=False)
)


# --------------------------------------------------
# 2. Check categorical feature relationships
# --------------------------------------------------

print("\nAverage CPU utilization by task type:")
print(
    df.groupby("Task_Type")["CPU_Utilization (%)"]
    .mean()
    .sort_values(ascending=False)
)

print("\nAverage memory consumption by task type:")
print(
    df.groupby("Task_Type")["Memory_Consumption (MB)"]
    .mean()
    .sort_values(ascending=False)
)


# --------------------------------------------------
# 3. Check memory request relationship
# --------------------------------------------------

print("\nMemory requested vs actual memory:")
print(
    df[
        [
            "Memory_Requested_MB",
            "Memory_Consumption (MB)"
        ]
    ].describe()
)

print("\nCorrelation between requested and consumed memory:")
print(
    df[
        [
            "Memory_Requested_MB",
            "Memory_Consumption (MB)"
        ]
    ].corr()
)


# --------------------------------------------------
# 4. Check target variation
# --------------------------------------------------

print("\nCPU utilization statistics:")
print(df["CPU_Utilization (%)"].describe())

print("\nMemory consumption statistics:")
print(df["Memory_Consumption (MB)"].describe())
