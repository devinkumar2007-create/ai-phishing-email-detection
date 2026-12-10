from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = (
    PROJECT_ROOT / "data" / "raw" / "phishing" / "meajor_phishing.parquet"
)

df = pd.read_parquet(DATA_FILE)

print("\n" + "=" * 55)
print("PHISHING DATASET INSPECTION")
print("=" * 55)

print("\nDataset shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nLabel distribution:")
if "label" in df.columns:
    print(df["label"].value_counts(dropna=False))
else:
    print("Column 'label' not found.")

print("\nSource distribution:")
if "source" in df.columns:
    print(df["source"].value_counts(dropna=False))
else:
    print("Column 'source' not found.")

print("\nMissing values:")
cols_to_check = [c for c in ["subject", "body", "label"] if c in df.columns]
if cols_to_check:
    print(df[cols_to_check].isnull().sum())
else:
    print(df.isnull().sum())

print("\nSample records:")
preview_cols = [c for c in ["subject", "label", "source"] if c in df.columns]
if preview_cols:
    print(df[preview_cols].head(5).to_string())
else:
    print(df.head(5).to_string())

