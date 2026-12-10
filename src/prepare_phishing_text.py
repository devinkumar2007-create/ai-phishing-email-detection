import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "processed" / "phishing" / "splits"
OUTPUT_DIR = ROOT / "data" / "processed" / "phishing" / "training_ready"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PARTITIONS = ["train", "validation", "test"]

# PII and dataset-redaction bracket placeholders found in MeAJOR.
PII_BRACKET_NAMES = (
    "NAME",
    "PERSON",
    "ORGANIZATION",
    "INITIALS",
    "PRODUCT",
    "FINANCIAL_INFO",
    "DATE",
    "TIME",
    "ADDRESS",
    "LOCATION",
    "REFERENCE_NUMBER",
    "PHONE_NUMBER",
    "PHONE",
    "USERNAME",
    "FILE_NAME",
    "FILE_PATH",
    "IP_ADDRESS",
    "NUMBER",
    "IMAGE",
    "PASSWORD",
)

PII_BRACKET_RE = re.compile(
    r"\[+\s*(?:" + "|".join(PII_BRACKET_NAMES) + r")\s*\]+",
    flags=re.IGNORECASE,
)

# Standardizable structural placeholders
URL_PLACEHOLDER_RE = re.compile(
    r"<\|\s*\[*\s*URL\s*\]*\s*\|>|\[+\s*URL\s*\]+",
    flags=re.IGNORECASE,
)
EMAIL_SEP_RE = re.compile(
    r"<\|\s*\[*\s*EMAIL_SEPARATOR\s*\]*\s*\|>|\[+\s*EMAIL_SEPARATOR\s*\]+",
    flags=re.IGNORECASE,
)
EMAIL_PLACEHOLDER_RE = re.compile(
    r"<\|\s*\[*\s*EMAIL(?:_ADDRESS)?\s*\]*\s*\|>|\[+\s*EMAIL(?:_ADDRESS)?\s*\]+",
    flags=re.IGNORECASE,
)

# Live URLs and email addresses (so real user emails match training preprocessing)
LIVE_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
LIVE_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

# Remaining MeAJOR <|...|> redaction/symbol/emoji tokens (including corrupted nested ones)
PIPE_TAG_RE = re.compile(r"<\|[^|<>]{1,80}\|>")
EMPTY_BRACKETS_RE = re.compile(r"\[[\s\[\]]*\]")
WHITESPACE_RE = re.compile(r"\s+")


def normalize_email_text(subject, body):
    """Apply consistent placeholder-aware normalization to training and inference text."""
    subject = "" if pd.isna(subject) else str(subject)
    body = "" if pd.isna(body) else str(body)
    text = f"{subject} {body}"

    # 1. Standardize URL placeholders and live URLs to URLTOKEN.
    text = URL_PLACEHOLDER_RE.sub(" URLTOKEN ", text)
    text = LIVE_URL_RE.sub(" URLTOKEN ", text)

    # 2. Standardize email separator placeholders.
    text = EMAIL_SEP_RE.sub(" EMAIL_SEPARATOR ", text)

    # 3. Standardize email address placeholders and live email addresses.
    text = EMAIL_PLACEHOLDER_RE.sub(" EMAILTOKEN ", text)
    text = LIVE_EMAIL_RE.sub(" EMAILTOKEN ", text)

    # 4. Remove PII placeholders, including recursively bracketed variants.
    for _ in range(5):
        updated = PII_BRACKET_RE.sub(" ", text)
        if updated == text:
            break
        text = updated

    # 5. Remove MeAJOR <|EMOJI|>, <|SYMBOL|>, <|SIMBOL|>, <|PHONE|>, <|FILE|>, etc.
    text = PIPE_TAG_RE.sub(" ", text)

    # 6. Clean up empty residual brackets and collapse whitespace.
    for _ in range(3):
        updated = EMPTY_BRACKETS_RE.sub(" ", text)
        if updated == text:
            break
        text = updated

    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def process_partition(name):
    input_path = INPUT_DIR / f"{name}.parquet"
    output_path = OUTPUT_DIR / f"{name}.parquet"

    if not input_path.exists():
        raise FileNotFoundError(f"Partition file not found: {input_path}")

    df = pd.read_parquet(input_path)
    raw_lengths = (
        df["subject"].fillna("").astype(str).str.len()
        + df["body"].fillna("").astype(str).str.len()
    )

    clean_texts = [
        normalize_email_text(s, b)
        for s, b in zip(df["subject"], df["body"])
    ]

    df_out = df.copy()
    df_out["clean_text"] = clean_texts
    df_out.to_parquet(output_path, index=False)

    clean_series = pd.Series(clean_texts)
    clean_lengths = clean_series.str.len()

    empty_count = int((clean_lengths == 0).sum())
    short_count = int((clean_lengths < 10).sum())
    has_urltoken = int(clean_series.str.contains("URLTOKEN", regex=False).sum())
    has_email_sep = int(
        clean_series.str.contains("EMAIL_SEPARATOR", regex=False).sum()
    )
    residual_pipe = int(clean_series.str.contains(r"<\|[^|<>]+\|>", regex=True).sum())
    residual_pii = int(clean_series.str.contains(PII_BRACKET_RE).sum())

    stats = {
        "rows": int(len(df_out)),
        "label_distribution": {
            str(k): int(v)
            for k, v in df_out["label"].value_counts().sort_index().items()
        },
        "avg_raw_chars": round(float(raw_lengths.mean()), 2),
        "avg_clean_chars": round(float(clean_lengths.mean()), 2),
        "median_clean_chars": round(float(clean_lengths.median()), 2),
        "empty_clean_text_rows": empty_count,
        "short_clean_text_lt10_rows": short_count,
        "rows_with_urltoken": has_urltoken,
        "rows_with_email_separator": has_email_sep,
        "residual_pipe_tag_rows": residual_pipe,
        "residual_pii_bracket_rows": residual_pii,
        "output_file": str(output_path),
    }

    print(f"\n[{name.upper()}] Processed {len(df_out)} rows -> {output_path.name}")
    print(
        f"  Avg chars: {stats['avg_raw_chars']} -> {stats['avg_clean_chars']} "
        f"(median: {stats['median_clean_chars']})"
    )
    print(
        f"  Empty clean_text: {empty_count} | <10 chars: {short_count} | "
        f"URLTOKEN rows: {has_urltoken} | EMAIL_SEPARATOR rows: {has_email_sep}"
    )
    print(
        f"  Residual <|...|> tags: {residual_pipe} | "
        f"Residual [PII] tokens: {residual_pii}"
    )

    return stats


def main():
    print("=" * 65)
    print("PLACEHOLDER-AWARE PHISHING TEXT PREPROCESSING")
    print("=" * 65)

    partition_reports = {}
    for part in PARTITIONS:
        partition_reports[part] = process_partition(part)

    report = {
        "input_dir": str(INPUT_DIR),
        "output_dir": str(OUTPUT_DIR),
        "standardized_tokens": ["URLTOKEN", "EMAILTOKEN", "EMAIL_SEPARATOR"],
        "removed_pii_bracket_tokens": list(PII_BRACKET_NAMES),
        "partitions": partition_reports,
    }

    report_path = OUTPUT_DIR / "preprocessing_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 65)
    print("PREPROCESSING COMPLETED")
    print(f"Saved report to: {report_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()

