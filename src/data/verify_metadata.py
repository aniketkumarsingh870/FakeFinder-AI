
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CSV_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "metadata"
    / "asvspoof2019_la_metadata.csv"
)

df = pd.read_csv(CSV_FILE)

print("\n================================")
print(" FAKEFINDER AI")
print(" METADATA VERIFICATION")
print("================================")

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nLabel distribution:")
print(df["label"].value_counts())

print("\nLabel distribution by split:")
print(
    pd.crosstab(
        df["split"],
        df["label"]
    )
)

print("\nMissing values:")
print(df.isnull().sum())

print("\nFirst five records:")
print(df.head())

print("\nMetadata verification completed!")
