import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = ROOT / "data" / "processed" / "phishing" / "phishing_cleaned.parquet"
OUTPUT_DIR = ROOT / "data" / "processed" / "phishing" / "splits"
REPORT_FILE = OUTPUT_DIR / "split_report.json"

RANDOM_STATE = 42

# Source-disjoint chronological split:
# TREC 2005 -> train, TREC 2006 -> validation, TREC 2007 -> test
SOURCE_ASSIGNMENT = {
    "trec5": "train",
    "trec6": "validation",
    "trec7": "test",
}


def summarize_partition(name, df_part, total_rows):
    label_counts = {
        str(k): int(v)
        for k, v in df_part["label"].value_counts().sort_index().items()
    }
    return {
        "rows": int(len(df_part)),
        "percentage": round((len(df_part) / total_rows) * 100.0, 2),
        "sources": sorted(df_part["source"].unique().tolist()),
        "label_distribution": label_counts,
    }


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {INPUT_FILE}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(INPUT_FILE)

    required = {"subject", "body", "label", "source", "content_hash"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    # Normalize source names for reliable matching.
    df["source"] = df["source"].astype(str).str.strip().str.lower()

    unexpected_sources = set(df["source"].unique()) - set(SOURCE_ASSIGNMENT)
    if unexpected_sources:
        raise ValueError(
            f"Unexpected source names: {sorted(unexpected_sources)}"
        )

    df["partition"] = df["source"].map(SOURCE_ASSIGNMENT)
    if df["partition"].isna().any():
        raise ValueError("Some rows were not assigned to a partition.")

    # Shuffle deterministically within the dataset.
    df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    train = df[df["partition"] == "train"].drop(columns="partition")
    validation = df[df["partition"] == "validation"].drop(columns="partition")
    test = df[df["partition"] == "test"].drop(columns="partition")

    # Check that all partitions contain data.
    if any(part.empty for part in [train, validation, test]):
        raise ValueError("One or more partitions are empty.")

    # Verify that sources never overlap.
    source_sets = {
        "train": set(train["source"]),
        "validation": set(validation["source"]),
        "test": set(test["source"]),
    }
    assert source_sets["train"].isdisjoint(source_sets["validation"])
    assert source_sets["train"].isdisjoint(source_sets["test"])
    assert source_sets["validation"].isdisjoint(source_sets["test"])

    # Verify exact-content hashes never cross partitions.
    train_hashes = set(train["content_hash"].dropna())
    validation_hashes = set(validation["content_hash"].dropna())
    test_hashes = set(test["content_hash"].dropna())
    assert train_hashes.isdisjoint(validation_hashes)
    assert train_hashes.isdisjoint(test_hashes)
    assert validation_hashes.isdisjoint(test_hashes)

    # Save the three partitions.
    train.to_parquet(OUTPUT_DIR / "train.parquet", index=False)
    validation.to_parquet(OUTPUT_DIR / "validation.parquet", index=False)
    test.to_parquet(OUTPUT_DIR / "test.parquet", index=False)

    total_rows = len(df)
    report = {
        "input_file": str(INPUT_FILE),
        "output_dir": str(OUTPUT_DIR),
        "random_state": RANDOM_STATE,
        "total_rows": int(total_rows),
        "source_assignment": SOURCE_ASSIGNMENT,
        "leakage_checks": {
            "source_disjoint": True,
            "content_hash_disjoint": True,
        },
        "partitions": {
            "train": summarize_partition("train", train, total_rows),
            "validation": summarize_partition("validation", validation, total_rows),
            "test": summarize_partition("test", test, total_rows),
        },
    }

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=" * 60)
    print("LEAKAGE-RESISTANT PHISHING DATASET SPLIT COMPLETED")
    print("=" * 60)
    print(f"Total rows: {total_rows}")
    for part_name, info in report["partitions"].items():
        print(
            f"\n{part_name.upper():10s}: {info['rows']:6d} rows "
            f"({info['percentage']:5.2f}%) | sources={info['sources']}"
        )
        print(f"            labels={info['label_distribution']}")

    print("\nLeakage Verification:")
    print("  Source disjoint       : PASSED")
    print("  Content-hash disjoint : PASSED")
    print(f"\nSaved splits to : {OUTPUT_DIR}")
    print(f"Saved report to : {REPORT_FILE}")
    print("=" * 60)


if __name__ == "__main__":
    main()

