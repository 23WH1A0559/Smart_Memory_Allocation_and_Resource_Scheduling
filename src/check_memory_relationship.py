
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "prepared_dataset.csv"
)

df = pd.read_csv(DATA_FILE)

# Compare requested memory and actual memory
print("\nFirst 15 memory values:")
print(
    df[
        [
            "Memory_Requested_MB",
            "Memory_Consumption (MB)"
        ]
    ].head(15)
)

# Calculate the difference
df["Memory_Difference"] = (
    df["Memory_Requested_MB"]
    - df["Memory_Consumption (MB)"]
)

print("\nMemory difference statistics:")
print(df["Memory_Difference"].describe())

# Calculate the ratio
df["Memory_Ratio"] = (
    df["Memory_Requested_MB"]
    / df["Memory_Consumption (MB)"]
)

print("\nMemory request / consumption ratio:")
print(df["Memory_Ratio"].describe())

# Check correlation
print("\nCorrelation:")
print(
    df[
        [
            "Memory_Requested_MB",
            "Memory_Consumption (MB)"
        ]
    ].corr()
)
