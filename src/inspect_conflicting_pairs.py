from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SPLIT_DIR = ROOT / "data" / "processed" / "phishing" / "splits"
FLAGGED_FILE = (
    ROOT / "data" / "processed" / "phishing"
    / "near_duplicate_audit" / "flagged_near_duplicates.csv"
)

_SPLIT_CACHE = {}


def load_email(partition, row_index):
    if partition not in _SPLIT_CACHE:
        path = SPLIT_DIR / f"{partition}.parquet"
        _SPLIT_CACHE[partition] = pd.read_parquet(path)
    df = _SPLIT_CACHE[partition]
    index = int(str(row_index).split("_")[-1])
    if index >= len(df):
        raise IndexError(f"Invalid row index {row_index} for {partition}")
    return df.iloc[index]


def format_text(value, limit=600):
    if pd.isna(value) or str(value).strip() == "":
        return "(empty)"
    text = str(value).strip()
    if len(text) > limit:
        return text[:limit] + f"\n... [truncated, total {len(text)} chars]"
    return text


def main():
    flagged = pd.read_csv(FLAGGED_FILE)

    ref_part_col = (
        "matched_partition" if "matched_partition" in flagged.columns else "ref_partition"
    )
    ref_label_col = (
        "matched_label" if "matched_label" in flagged.columns else "ref_label"
    )
    ref_idx_col = (
        "matched_id" if "matched_id" in flagged.columns else "ref_index"
    )
    query_idx_col = (
        "query_id" if "query_id" in flagged.columns else "query_index"
    )

    conflicts = flagged[
        flagged["query_label"] != flagged[ref_label_col]
    ].sort_values(by="similarity", ascending=False).copy()

    print("=" * 70)
    print(f"CONFLICTING NEAR-DUPLICATE PAIRS FOUND: {len(conflicts)}")
    print("=" * 70)

    if conflicts.empty:
        print("No conflicting pairs to inspect.")
        return

    for pair_num, (_, row) in enumerate(conflicts.iterrows(), start=1):
        q_part = row["query_partition"]
        q_idx = row[query_idx_col]
        r_part = row[ref_part_col]
        r_idx = row[ref_idx_col]
        sim = row["similarity"]

        q_email = load_email(q_part, q_idx)
        r_email = load_email(r_part, r_idx)

        print(f"\n{'#' * 70}")
        print(
            f"PAIR #{pair_num} | {q_part}[{q_idx}] vs {r_part}[{r_idx}] "
            f"| similarity={sim:.4f}"
        )
        print(f"{'#' * 70}")

        print(f"\n--- QUERY EMAIL ({q_part}, index={q_idx}) ---")
        print(f"Source  : {q_email.get('source', '')}")
        print(f"Label   : {q_email.get('label', '')}")
        print(f"Sender  : {format_text(q_email.get('sender', ''), 120)}")
        print(f"Subject : {format_text(q_email.get('subject', ''), 200)}")
        print(f"Body    :\n{format_text(q_email.get('body', ''), 600)}")

        print(f"\n--- MATCHED EMAIL ({r_part}, index={r_idx}) ---")
        print(f"Source  : {r_email.get('source', '')}")
        print(f"Label   : {r_email.get('label', '')}")
        print(f"Sender  : {format_text(r_email.get('sender', ''), 120)}")
        print(f"Subject : {format_text(r_email.get('subject', ''), 200)}")
        print(f"Body    :\n{format_text(r_email.get('body', ''), 600)}")


if __name__ == "__main__":
    main()

