import hashlib
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = ROOT / "data" / "raw" / "phishing" / "meajor_phishing.parquet"
OUTPUT_DIR = ROOT / "data" / "processed" / "phishing"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLEAN_FILE = OUTPUT_DIR / "phishing_cleaned.parquet"
AUDIT_FILE = OUTPUT_DIR / "dataset_audit.json"
CONFLICT_FILE = OUTPUT_DIR / "conflicting_duplicates.csv"


def normalize_text(value):
    """Normalize text for duplicate comparison."""
    if pd.isna(value):
        return ""
    value = str(value).lower()
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def make_content_hash(row):
    """Hash normalized subject and body together."""
    content = (
        normalize_text(row["subject"])
        + "\n||\n"
        + normalize_text(row["body"])
    )
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def run_audit():
    print("=" * 60)
    print("PHISHING DATASET AUDIT & CLEANING")
    print("=" * 60)

    df = pd.read_parquet(INPUT_FILE)
    original_shape = list(df.shape)
    original_columns = df.columns.tolist()

    orig_label_dist = {
        str(k): int(v)
        for k, v in df["label"].value_counts(dropna=False).items()
    }
    orig_source_dist = {
        str(k): int(v)
        for k, v in df["source"].value_counts(dropna=False).items()
    }
    missing_values = {
        col: int(df[col].isnull().sum())
        for col in ["subject", "body", "label", "source"]
        if col in df.columns
    }

    print(f"\nOriginal shape: {tuple(original_shape)}")
    print(f"Original columns ({len(original_columns)}): {original_columns}")
    print("\nOriginal label distribution:")
    for k, v in orig_label_dist.items():
        print(f"  {k}: {v}")
    print("\nOriginal source distribution:")
    for k, v in orig_source_dist.items():
        print(f"  {k}: {v}")
    print("\nMissing values:")
    for k, v in missing_values.items():
        print(f"  {k}: {v}")

    # Step 1: Remove rows with missing or non-binary labels
    valid_mask = df["label"].isin([0, 1, 0.0, 1.0])
    invalid_label_rows = int((~valid_mask).sum())
    df_clean = df[valid_mask].copy()
    df_clean["label"] = df_clean["label"].astype(int)
    df_clean["subject"] = df_clean["subject"].fillna("")
    df_clean["body"] = df_clean["body"].fillna("")
    df_clean["source"] = df_clean["source"].fillna("unknown")

    # Step 2: Remove rows with both empty subject and empty body
    non_empty_mask = (
        df_clean["subject"].map(normalize_text).str.len() > 0
    ) | (
        df_clean["body"].map(normalize_text).str.len() > 0
    )
    empty_text_rows = int((~non_empty_mask).sum())
    df_clean = df_clean[non_empty_mask].copy()

    # Step 3: Compute content hashes for exact duplicate detection
    print("\nComputing content hashes for duplicate detection...")
    df_clean["content_hash"] = df_clean.apply(make_content_hash, axis=1)

    # Identify conflicting duplicate groups (same content_hash, >1 distinct label)
    label_nunique_per_hash = df_clean.groupby("content_hash")["label"].nunique()
    conflicting_hashes = set(
        label_nunique_per_hash[label_nunique_per_hash > 1].index
    )

    conflict_df = df_clean[df_clean["content_hash"].isin(conflicting_hashes)].copy()
    conflicting_rows_removed = int(len(conflict_df))
    conflicting_groups_count = int(len(conflicting_hashes))

    # Save conflicting duplicates for inspection
    conflict_export_cols = [
        c for c in ["content_hash", "label", "source", "subject", "body"]
        if c in conflict_df.columns
    ]
    conflict_df[conflict_export_cols].sort_values(
        by=["content_hash", "label"]
    ).to_csv(CONFLICT_FILE, index=False)

    # Exclude all conflicting duplicate rows
    df_no_conflicts = df_clean[
        ~df_clean["content_hash"].isin(conflicting_hashes)
    ].copy()

    # Step 4: Drop consistent exact duplicates (keep first)
    before_dedup = len(df_no_conflicts)
    df_final = df_no_conflicts.drop_duplicates(
        subset=["content_hash"], keep="first"
    ).copy()
    exact_duplicates_removed = int(before_dedup - len(df_final))

    final_shape = list(df_final.shape)
    final_label_dist = {
        str(k): int(v)
        for k, v in df_final["label"].value_counts().sort_index().items()
    }
    final_source_dist = {
        str(k): int(v)
        for k, v in df_final["source"].value_counts().items()
    }
    source_by_label = (
        pd.crosstab(df_final["source"], df_final["label"])
        .to_dict(orient="index")
    )
    source_by_label_json = {
        str(src): {str(lbl): int(cnt) for lbl, cnt in counts.items()}
        for src, counts in source_by_label.items()
    }

    # Save cleaned parquet
    df_final.to_parquet(CLEAN_FILE, index=False)

    # Save JSON audit report
    audit_report = {
        "input_file": str(INPUT_FILE),
        "output_clean_file": str(CLEAN_FILE),
        "output_conflicts_file": str(CONFLICT_FILE),
        "original_shape": original_shape,
        "original_columns": original_columns,
        "original_label_distribution": orig_label_dist,
        "original_source_distribution": orig_source_dist,
        "missing_values": missing_values,
        "removed_counts": {
            "invalid_or_missing_label": invalid_label_rows,
            "empty_subject_and_body": empty_text_rows,
            "conflicting_duplicate_groups": conflicting_groups_count,
            "conflicting_duplicate_rows": conflicting_rows_removed,
            "consistent_exact_duplicate_rows": exact_duplicates_removed,
        },
        "final_shape": final_shape,
        "final_label_distribution": final_label_dist,
        "final_source_distribution": final_source_dist,
        "final_source_by_label": source_by_label_json,
    }

    with open(AUDIT_FILE, "w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2)

    print("\n" + "=" * 60)
    print("CLEANING & DEDUPLICATION SUMMARY")
    print("=" * 60)
    print(f"Invalid / missing label rows removed  : {invalid_label_rows}")
    print(f"Empty subject & body rows removed     : {empty_text_rows}")
    print(f"Conflicting duplicate groups          : {conflicting_groups_count}")
    print(f"Conflicting duplicate rows removed    : {conflicting_rows_removed}")
    print(f"Consistent exact duplicates removed   : {exact_duplicates_removed}")
    print(f"\nFinal cleaned dataset shape           : {tuple(final_shape)}")
    print("\nFinal label distribution:")
    for k, v in final_label_dist.items():
        pct = (v / len(df_final)) * 100.0
        print(f"  {k}: {v} ({pct:.2f}%)")
    print("\nFinal source distribution:")
    for k, v in final_source_dist.items():
        print(f"  {k}: {v}")
    print("\nFinal source x label breakdown:")
    print(pd.crosstab(df_final["source"], df_final["label"]))

    print("\nSaved artifacts:")
    print(f"  Cleaned dataset : {CLEAN_FILE}")
    print(f"  Audit report    : {AUDIT_FILE}")
    print(f"  Conflicts CSV   : {CONFLICT_FILE}")
    print("=" * 60)


if __name__ == "__main__":
    run_audit()

