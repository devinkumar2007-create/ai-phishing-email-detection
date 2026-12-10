from pathlib import Path
from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "raw" / "phishing"
OUTPUT_FILE = OUTPUT_DIR / "meajor_phishing.parquet"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 55)
print("MEAJOR PHISHING DATASET DOWNLOAD")
print("=" * 55)

print("\nConnecting to Hugging Face...")
dataset = load_dataset(
    "simlab-vs/meajor_cleaned_preprocessed",
    split="train",
)

print("\nDataset downloaded successfully!")
print("\nAvailable columns:")
print(dataset.column_names)

print("\nNumber of records:", len(dataset))

print("\nSaving dataset locally...")
dataset.to_parquet(str(OUTPUT_FILE))

print("\nDOWNLOAD COMPLETED")
print("Saved to:", OUTPUT_FILE)
print("=" * 55)

