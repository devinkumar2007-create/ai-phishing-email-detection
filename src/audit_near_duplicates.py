import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parent.parent
SPLIT_DIR = ROOT / "data" / "processed" / "phishing" / "splits"
OUTPUT_DIR = ROOT / "data" / "processed" / "phishing" / "near_duplicate_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLD = 0.85
MAX_CHARS = 4000
BATCH_SIZE = 2000


def normalize_email(subject, body):
    """Normalize variable email details before similarity comparison."""
    subject = "" if pd.isna(subject) else str(subject)
    body = "" if pd.isna(body) else str(body)
    text = f"{subject} {body}".lower()

    # Replace variable information that can hide similar templates.
    text = re.sub(r"https?://\S+|www\.\S+", " URLTOKEN ", text)
    text = re.sub(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        " EMAILTOKEN ",
        text,
    )
    text = re.sub(r"\d+", " NUMTOKEN ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:MAX_CHARS]


def compare_partitions(
    query_name,
    query_df,
    X_query,
    ref_name,
    ref_df,
    X_ref,
):
    """Find nearest cosine-similarity match in ref for every row in query."""
    comparison_name = f"{query_name}_vs_{ref_name}"
    print(
        f"\nComparing {query_name} ({len(query_df)}) against "
        f"{ref_name} ({len(ref_df)})..."
    )

    nn = NearestNeighbors(
        n_neighbors=1,
        metric="cosine",
        algorithm="brute",
        n_jobs=-1,
    )
    nn.fit(X_ref)

    n_query = X_query.shape[0]
    best_sims = np.empty(n_query, dtype=np.float32)
    best_indices = np.empty(n_query, dtype=np.int64)

    for start in range(0, n_query, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n_query)
        distances, indices = nn.kneighbors(X_query[start:end])
        best_sims[start:end] = np.clip(1.0 - distances[:, 0], 0.0, 1.0)
        best_indices[start:end] = indices[:, 0]

    ref_labels = ref_df["label"].to_numpy()
    ref_sources = ref_df["source"].to_numpy()
    ref_subjects = ref_df["subject"].fillna("").astype(str).str.slice(0, 120).to_numpy()

    query_labels = query_df["label"].to_numpy()
    query_sources = query_df["source"].to_numpy()
    query_subjects = query_df["subject"].fillna("").astype(str).str.slice(0, 120).to_numpy()

    matched_ref_labels = ref_labels[best_indices]
    matched_ref_sources = ref_sources[best_indices]
    matched_ref_subjects = ref_subjects[best_indices]

    same_label = query_labels == matched_ref_labels
    flagged = best_sims >= THRESHOLD

    matches_df = pd.DataFrame({
        "comparison": comparison_name,
        "query_partition": query_name,
        "query_index": np.arange(n_query),
        "query_label": query_labels,
        "query_source": query_sources,
        "query_subject": query_subjects,
        "ref_partition": ref_name,
        "ref_index": best_indices,
        "ref_label": matched_ref_labels,
        "ref_source": matched_ref_sources,
        "ref_subject": matched_ref_subjects,
        "similarity": np.round(best_sims, 4),
        "same_label": same_label,
        "flagged": flagged,
    })

    flagged_count = int(flagged.sum())
    flagged_pct = round((flagged_count / n_query) * 100.0, 2)
    same_label_flagged = int((flagged & same_label).sum())
    diff_label_flagged = int((flagged & (~same_label)).sum())

    summary = {
        "comparison": comparison_name,
        "query_partition": query_name,
        "ref_partition": ref_name,
        "total_compared": int(n_query),
        "flagged_count": flagged_count,
        "flagged_percentage": flagged_pct,
        "same_label_flagged": same_label_flagged,
        "different_label_flagged": diff_label_flagged,
        "max_similarity": round(float(best_sims.max()), 4),
        "mean_similarity": round(float(best_sims.mean()), 4),
        "p95_similarity": round(float(np.percentile(best_sims, 95)), 4),
        "p99_similarity": round(float(np.percentile(best_sims, 99)), 4),
    }

    print(
        f"  Flagged (>= {THRESHOLD}): {flagged_count} / {n_query} "
        f"({flagged_pct:.2f}%) | same_label={same_label_flagged}, "
        f"diff_label={diff_label_flagged} | max_sim={summary['max_similarity']:.4f}"
    )

    return matches_df, summary


def main():
    print("=" * 60)
    print("NEAR-DUPLICATE CROSS-PARTITION AUDIT")
    print("=" * 60)

    train_df = pd.read_parquet(SPLIT_DIR / "train.parquet")
    val_df = pd.read_parquet(SPLIT_DIR / "validation.parquet")
    test_df = pd.read_parquet(SPLIT_DIR / "test.parquet")

    print(
        f"Loaded splits -> train: {len(train_df)}, "
        f"validation: {len(val_df)}, test: {len(test_df)}"
    )

    print("\nNormalizing email texts...")
    train_texts = [
        normalize_email(s, b)
        for s, b in zip(train_df["subject"], train_df["body"])
    ]
    val_texts = [
        normalize_email(s, b)
        for s, b in zip(val_df["subject"], val_df["body"])
    ]
    test_texts = [
        normalize_email(s, b)
        for s, b in zip(test_df["subject"], test_df["body"])
    ]

    print("Building TF-IDF character n-gram matrix (char_wb, 3-5)...")
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=50000,
        min_df=2,
        sublinear_tf=True,
        dtype=np.float32,
    )

    all_texts = train_texts + val_texts + test_texts
    X_all = vectorizer.fit_transform(all_texts)

    n_train = len(train_texts)
    n_val = len(val_texts)

    X_train = X_all[:n_train]
    X_val = X_all[n_train : n_train + n_val]
    X_test = X_all[n_train + n_val :]

    print(f"TF-IDF vocabulary size: {len(vectorizer.vocabulary_)}")

    comparisons = [
        ("validation", val_df, X_val, "train", train_df, X_train),
        ("test", test_df, X_test, "train", train_df, X_train),
        ("test", test_df, X_test, "validation", val_df, X_val),
    ]

    all_matches = []
    summaries = {}

    for q_name, q_df, X_q, r_name, r_df, X_r in comparisons:
        matches_df, summary = compare_partitions(
            q_name, q_df, X_q, r_name, r_df, X_r
        )
        all_matches.append(matches_df)
        summaries[summary["comparison"]] = summary

    nearest_df = pd.concat(all_matches, ignore_index=True)
    flagged_df = (
        nearest_df[nearest_df["flagged"]]
        .sort_values(by="similarity", ascending=False)
        .reset_index(drop=True)
    )

    nearest_path = OUTPUT_DIR / "nearest_matches.csv"
    flagged_path = OUTPUT_DIR / "flagged_near_duplicates.csv"
    report_path = OUTPUT_DIR / "near_duplicate_report.json"

    nearest_df.to_csv(nearest_path, index=False)
    flagged_df.to_csv(flagged_path, index=False)

    report = {
        "threshold": THRESHOLD,
        "max_chars": MAX_CHARS,
        "vectorizer": {
            "analyzer": "char_wb",
            "ngram_range": [3, 5],
            "max_features": 50000,
            "vocabulary_size": int(len(vectorizer.vocabulary_)),
        },
        "total_comparisons": int(len(nearest_df)),
        "total_flagged": int(len(flagged_df)),
        "comparisons": summaries,
    }

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 60)
    print("NEAR-DUPLICATE AUDIT SUMMARY")
    print("=" * 60)
    print(f"Similarity threshold : {THRESHOLD}")
    print(f"Total comparisons    : {len(nearest_df)}")
    print(f"Total flagged (>= {THRESHOLD}): {len(flagged_df)}")
    for comp_name, s in summaries.items():
        print(
            f"  - {comp_name:22s}: {s['flagged_count']:5d} / {s['total_compared']:5d} "
            f"({s['flagged_percentage']:5.2f}%) | "
            f"same_label={s['same_label_flagged']}, diff_label={s['different_label_flagged']}"
        )

    print("\nSaved files:")
    print(f"  Nearest matches : {nearest_path}")
    print(f"  Flagged matches : {flagged_path}")
    print(f"  Audit report    : {report_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()

