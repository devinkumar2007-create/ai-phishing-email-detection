import json
import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# ----------------------------------------
# 1. CONFIGURATION
# ----------------------------------------
DATA_FILE = "data/processed/emails.csv"
MODELS_DIR = "models"
REPORTS_DIR = "reports"
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.joblib")
METRICS_PATH = os.path.join(REPORTS_DIR, "model_metrics.json")
RANDOM_STATE = 42

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# ----------------------------------------
# 2. LOAD DATASET
# ----------------------------------------
print("Loading dataset...")
df = pd.read_csv(DATA_FILE)
df["subject"] = df["subject"].fillna("")
df["body"] = df["body"].fillna("")
df["text"] = (df["subject"] + " " + df["body"]).str.strip()

X = df["text"]
y = df["label"]

print(f"Total samples: {len(df)}")
print(f"Class distribution:\n{y.value_counts().to_string()}\n")

# ----------------------------------------
# 3. TRAIN / TEST SPLIT
# ----------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y,
)
print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# ----------------------------------------
# 4. DEFINE MODELS
# ----------------------------------------
models = {
    "Logistic Regression": Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                max_features=30000,
                ngram_range=(1, 2),
                min_df=2,
                sublinear_tf=True,
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        ),
    ]),
    "Naive Bayes": Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                max_features=30000,
                ngram_range=(1, 2),
                min_df=2,
            ),
        ),
        (
            "classifier",
            MultinomialNB(alpha=0.5),
        ),
    ]),
}

# ----------------------------------------
# 5. TRAIN AND EVALUATE
# ----------------------------------------
results = {}
best_model = None
best_model_name = None
best_f1 = -1.0

for name, model in models.items():
    print("\n" + "=" * 55)
    print(f"TRAINING: {name}")
    print("=" * 55)

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    cm = confusion_matrix(y_test, predictions)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Legitimate (0)", "Spam (1)"],
            zero_division=0,
        )
    )

    # Save confusion matrix plot
    slug = name.lower().replace(" ", "_")
    cm_path = os.path.join(REPORTS_DIR, f"{slug}_confusion_matrix.png")
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Legitimate", "Spam"],
    )
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title(f"{name} - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=150)
    plt.close(fig)

    results[name] = {
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "confusion_matrix": cm.tolist(),
        "false_negatives": int(cm[1][0]),
        "false_positives": int(cm[0][1]),
        "confusion_matrix_plot": cm_path,
    }

    if f1 > best_f1:
        best_f1 = f1
        best_model = model
        best_model_name = name

# ----------------------------------------
# 6. SAVE BEST MODEL AND METRICS
# ----------------------------------------
joblib.dump(best_model, BEST_MODEL_PATH)

summary = {
    "dataset": DATA_FILE,
    "total_samples": int(len(df)),
    "train_samples": int(len(X_train)),
    "test_samples": int(len(X_test)),
    "best_model": best_model_name,
    "best_f1_score": round(float(best_f1), 4),
    "models": results,
}

with open(METRICS_PATH, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("\n" + "=" * 55)
print("MODEL SELECTION SUMMARY")
print("=" * 55)
print(f"Selected Best Model: {best_model_name} (F1-score: {best_f1:.4f})")
print(f"Saved model to     : {BEST_MODEL_PATH}")
print(f"Saved metrics to   : {METRICS_PATH}")

