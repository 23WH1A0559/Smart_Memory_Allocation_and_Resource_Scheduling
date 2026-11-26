
from pathlib import Path
import pandas as pd

# Find the main project folder automatically
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Location of the original CSV file
INPUT_FILE = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "Majorproject_dataset_modified_v1.csv"
)

# Folder where prepared datasets will be saved
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Check whether the CSV exists
if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found at: {INPUT_FILE}\n"
        "Check that the CSV is inside data/raw."
    )

# Load the CSV
df = pd.read_csv(INPUT_FILE)

print("Dataset loaded successfully!")
print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst five rows:")
print(df.head())

print("\nMissing values in each column:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

# Remove exact duplicate rows, if any
df = df.drop_duplicates().copy()

# Remove extra spaces from column names
df.columns = df.columns.str.strip()

# Save a copy for the next stage
output_file = OUTPUT_DIR / "prepared_dataset.csv"
df.to_csv(output_file, index=False)

print("\nPrepared dataset saved to:")
print(output_file)

print("\nFinal dataset shape:", df.shape)
