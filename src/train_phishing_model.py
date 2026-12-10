import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed" / "phishing" / "training_ready"
FLAGGED_FILE = (
    ROOT / "data" / "processed" / "phishing"
    / "near_duplicate_audit" / "flagged_near_duplicates.csv"
)
MODEL_DIR = ROOT / "models" / "phishing"
REPORT_DIR = ROOT / "reports" / "phishing"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "phishing_tfidf_logistic.joblib"
METRICS_PATH = REPORT_DIR / "phishing_model_metrics.json"
CM_PLOT_PATH = REPORT_DIR / "phishing_test_confusion_matrix.png"

RANDOM_STATE = 42


def evaluate_predictions(y_true, probs, threshold):
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds)
    return {
        "threshold": round(float(threshold), 4),
        "samples": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "confusion_matrix": cm.tolist(),
        "true_negatives": int(cm[0][0]),
        "false_positives": int(cm[0][1]),
        "false_negatives": int(cm[1][0]),
        "true_positives": int(cm[1][1]),
    }, preds, cm


def select_validation_threshold(y_val, val_probs):
    """Select threshold maximizing F1-score strictly on validation (TREC6)."""
    precisions, recalls, thresholds = precision_recall_curve(y_val, val_probs)
    # precision_recall_curve returns len(thresholds) == len(precisions) - 1
    p = precisions[:-1]
    r = recalls[:-1]
    denom = p + r
    f1s = np.where(denom > 0, 2.0 * p * r / denom, 0.0)
    best_idx = int(np.argmax(f1s))
    return float(thresholds[best_idx]), float(f1s[best_idx])


def main():
    print("=" * 65)
    print("PHISHING MODEL TRAINING PIPELINE (TF-IDF + LOGISTIC REGRESSION)")
    print("=" * 65)

    # 1. Load prepared partitions
    train_df = pd.read_parquet(DATA_DIR / "train.parquet")
    val_df = pd.read_parquet(DATA_DIR / "validation.parquet")
    test_df = pd.read_parquet(DATA_DIR / "test.parquet")

    X_train_text = train_df["clean_text"].fillna("").astype(str)
    y_train = train_df["label"].astype(int).to_numpy()

    X_val_text = val_df["clean_text"].fillna("").astype(str)
    y_val = val_df["label"].astype(int).to_numpy()

    X_test_text = test_df["clean_text"].fillna("").astype(str)
    y_test = test_df["label"].astype(int).to_numpy()

    print(
        f"Loaded partitions -> train (TREC5): {len(train_df)}, "
        f"validation (TREC6): {len(val_df)}, test (TREC7): {len(test_df)}"
    )

    # 2. Fit TF-IDF strictly on TREC5 (train)
    print("\nFitting TF-IDF vectorizer on TREC5 training set...")
    vectorizer = TfidfVectorizer(
        lowercase=True,
        max_features=50000,
        ngram_range=(1, 2),
        min_df=3,
        sublinear_tf=True,
        dtype=np.float32,
    )
    X_train = vectorizer.fit_transform(X_train_text)
    X_val = vectorizer.transform(X_val_text)
    X_test = vectorizer.transform(X_test_text)

    print(f"TF-IDF vocabulary size: {len(vectorizer.vocabulary_)}")

    # 3. Train Logistic Regression on TREC5
    print("\nTraining Logistic Regression classifier on TREC5...")
    classifier = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        C=1.0,
        random_state=RANDOM_STATE,
    )
    classifier.fit(X_train, y_train)

    # 4. Evaluate on Validation (TREC6) and select threshold
    print("\n" + "=" * 65)
    print("VALIDATION EVALUATION (TREC6)")
    print("=" * 65)
    val_probs = classifier.predict_proba(X_val)[:, 1]
    val_default_metrics, _, _ = evaluate_predictions(y_val, val_probs, 0.5)
    best_threshold, best_val_f1 = select_validation_threshold(y_val, val_probs)
    val_selected_metrics, val_preds, _ = evaluate_predictions(
        y_val, val_probs, best_threshold
    )

    print(
        f"Default threshold (0.5000) -> "
        f"Acc: {val_default_metrics['accuracy']:.4f} | "
        f"Prec: {val_default_metrics['precision']:.4f} | "
        f"Rec: {val_default_metrics['recall']:.4f} | "
        f"F1: {val_default_metrics['f1_score']:.4f} | "
        f"PR-AUC: {val_default_metrics['pr_auc']:.4f} | "
        f"ROC-AUC: {val_default_metrics['roc_auc']:.4f}"
    )
    print(
        f"Selected threshold ({best_threshold:.4f}) -> "
        f"Acc: {val_selected_metrics['accuracy']:.4f} | "
        f"Prec: {val_selected_metrics['precision']:.4f} | "
        f"Rec: {val_selected_metrics['recall']:.4f} | "
        f"F1: {val_selected_metrics['f1_score']:.4f} | "
        f"PR-AUC: {val_selected_metrics['pr_auc']:.4f} | "
        f"ROC-AUC: {val_selected_metrics['roc_auc']:.4f}"
    )
    print("\nValidation Classification Report (Selected Threshold):")
    print(
        classification_report(
            y_val,
            val_preds,
            target_names=["Benign (0)", "Phishing/Malicious (1)"],
            zero_division=0,
        )
    )

    # 5. Final Unseen-Source Evaluation on Test (TREC7) using locked threshold
    print("=" * 65)
    print("FINAL UNSEEN-SOURCE TEST EVALUATION (TREC7)")
    print("=" * 65)
    test_probs = classifier.predict_proba(X_test)[:, 1]
    test_default_metrics, _, _ = evaluate_predictions(y_test, test_probs, 0.5)
    test_selected_metrics, test_preds, test_cm = evaluate_predictions(
        y_test, test_probs, best_threshold
    )

    print(
        f"Locked Validation Threshold ({best_threshold:.4f}):\n"
        f"  Accuracy : {test_selected_metrics['accuracy']:.4f}\n"
        f"  Precision: {test_selected_metrics['precision']:.4f}\n"
        f"  Recall   : {test_selected_metrics['recall']:.4f}\n"
        f"  F1-score : {test_selected_metrics['f1_score']:.4f}\n"
        f"  PR-AUC   : {test_selected_metrics['pr_auc']:.4f}\n"
        f"  ROC-AUC  : {test_selected_metrics['roc_auc']:.4f}"
    )
    print("\nTest Confusion Matrix:")
    print(test_cm)
    print("\nTest Classification Report (Selected Threshold):")
    print(
        classification_report(
            y_test,
            test_preds,
            target_names=["Benign (0)", "Phishing/Malicious (1)"],
            zero_division=0,
        )
    )

    # 6. Sensitivity check: Test set excluding flagged near-duplicates
    test_no_near_dups_metrics = None
    flagged_test_indices = set()
    if FLAGGED_FILE.exists():
        flagged_df = pd.read_csv(FLAGGED_FILE)
        idx_col = "query_id" if "query_id" in flagged_df.columns else "query_index"
        test_flagged = flagged_df[flagged_df["query_partition"] == "test"]
        for val in test_flagged[idx_col]:
            flagged_test_indices.add(int(str(val).split("_")[-1]))

        keep_mask = np.ones(len(y_test), dtype=bool)
        for idx in flagged_test_indices:
            if 0 <= idx < len(y_test):
                keep_mask[idx] = False

        test_no_near_dups_metrics, _, _ = evaluate_predictions(
            y_test[keep_mask], test_probs[keep_mask], best_threshold
        )
        test_no_near_dups_metrics["excluded_flagged_test_rows"] = int((~keep_mask).sum())

        print("=" * 65)
        print("SENSITIVITY CHECK: TEST EXCLUDING FLAGGED NEAR-DUPLICATES")
        print("=" * 65)
        print(
            f"Excluded flagged test rows: {test_no_near_dups_metrics['excluded_flagged_test_rows']} "
            f"(remaining: {test_no_near_dups_metrics['samples']})"
        )
        print(
            f"  Accuracy : {test_no_near_dups_metrics['accuracy']:.4f} | "
            f"Precision: {test_no_near_dups_metrics['precision']:.4f} | "
            f"Recall: {test_no_near_dups_metrics['recall']:.4f} | "
            f"F1: {test_no_near_dups_metrics['f1_score']:.4f} | "
            f"PR-AUC: {test_no_near_dups_metrics['pr_auc']:.4f} | "
            f"ROC-AUC: {test_no_near_dups_metrics['roc_auc']:.4f}"
        )

    # 7. Extract top interpretable features
    feature_names = vectorizer.get_feature_names_out()
    coefs = classifier.coef_[0]
    top_pos_idx = np.argsort(coefs)[-15:][::-1]
    top_neg_idx = np.argsort(coefs)[:15]
    top_phishing_features = [
        {"feature": str(feature_names[i]), "weight": round(float(coefs[i]), 4)}
        for i in top_pos_idx
    ]
    top_benign_features = [
        {"feature": str(feature_names[i]), "weight": round(float(coefs[i]), 4)}
        for i in top_neg_idx
    ]

    # 8. Save confusion matrix plot
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=test_cm,
        display_labels=["Benign (0)", "Phishing/Malicious (1)"],
    )
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title(
        f"Phishing Model (TREC7 Test, threshold={best_threshold:.3f})"
    )
    plt.tight_layout()
    plt.savefig(CM_PLOT_PATH, dpi=150)
    plt.close(fig)

    # 9. Save model artifact bundle
    model_bundle = {
        "model_name": "phishing_tfidf_logistic",
        "vectorizer": vectorizer,
        "classifier": classifier,
        "threshold": float(best_threshold),
        "preprocessing": "src.prepare_phishing_text.normalize_email_text",
        "label_mapping": {
            "0": "benign",
            "1": "phishing_or_malicious",
        },
        "trained_on_source": "trec5",
        "threshold_selected_on_source": "trec6",
        "evaluated_on_source": "trec7",
    }
    joblib.dump(model_bundle, MODEL_PATH)

    # 10. Save metrics & limitations report
    metrics_report = {
        "model_name": "TF-IDF + Logistic Regression (MeAJOR Phishing Baseline)",
        "model_path": str(MODEL_PATH),
        "confusion_matrix_plot": str(CM_PLOT_PATH),
        "random_state": RANDOM_STATE,
        "label_mapping": {
            "0": "benign",
            "1": "phishing_or_malicious",
        },
        "splits": {
            "train": {"source": "trec5", "rows": int(len(train_df))},
            "validation": {"source": "trec6", "rows": int(len(val_df))},
            "test": {"source": "trec7", "rows": int(len(test_df))},
        },
        "vectorizer_config": {
            "lowercase": True,
            "max_features": 50000,
            "ngram_range": [1, 2],
            "min_df": 3,
            "sublinear_tf": True,
            "vocabulary_size": int(len(vectorizer.vocabulary_)),
        },
        "classifier_config": {
            "algorithm": "LogisticRegression",
            "C": 1.0,
            "class_weight": "balanced",
            "max_iter": 1000,
        },
        "selected_threshold": round(float(best_threshold), 4),
        "validation_metrics_default_0_5": val_default_metrics,
        "validation_metrics_selected_threshold": val_selected_metrics,
        "test_metrics_default_0_5": test_default_metrics,
        "test_metrics_selected_threshold": test_selected_metrics,
        "test_metrics_excluding_flagged_near_duplicates": test_no_near_dups_metrics,
        "top_positive_features": top_phishing_features,
        "top_negative_features": top_benign_features,
        "limitations": [
            "Published MeAJOR Hugging Face release contains historical TREC 2005/2006/2007 corpora (trec5, trec6, trec7), where label 1 includes broader malicious/spam emails alongside phishing.",
            "Validation threshold was selected strictly on TREC6 (validation) before evaluating TREC7 (test).",
            "TREC7 test partition contains flagged cross-partition near-duplicate matches (~0.24% vs train, ~0.22% vs validation); both full and filtered test metrics are reported transparently.",
            "Historical 2005-2007 corpus language does not guarantee equivalent recall on modern targeted spear-phishing without additional modern phishing data and complementary URL/sender/brand checks.",
        ],
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_report, f, indent=2)

    print("\n" + "=" * 65)
    print("TRAINING & EVALUATION COMPLETED")
    print("=" * 65)
    print(f"Saved model bundle : {MODEL_PATH}")
    print(f"Saved metrics JSON : {METRICS_PATH}")
    print(f"Saved CM plot      : {CM_PLOT_PATH}")
    print("=" * 65)


if __name__ == "__main__":
    main()

