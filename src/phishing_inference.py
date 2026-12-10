"""Inference module for Model 2 (MeAJOR TF-IDF + Logistic Regression).

Note on scores:
The numeric score returned by this module is the raw classifier output
(`predict_proba` positive-class score) from a model trained on historical
TREC/MeAJOR email corpora. It is NOT a calibrated real-world phishing
probability and must not be combined with Model 1 (SpamAssassin) scores
into a single probability or risk percentage.
"""

from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np

from src.prepare_phishing_text import normalize_email_text

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = ROOT / "models" / "phishing" / "phishing_tfidf_logistic.joblib"

REQUIRED_ARTIFACT_KEYS = ("vectorizer", "classifier", "threshold")

SCORE_DISCLAIMER = (
    "Model 2 score is an uncalibrated classifier output based on historical "
    "MeAJOR/TREC training data, not a calibrated phishing probability."
)


def load_phishing_artifact(
    model_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load and validate the saved Model 2 joblib artifact without modifying it."""
    path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH

    if not path.exists():
        raise FileNotFoundError(
            f"Phishing model artifact not found at: {path}. "
            "Run `python3 src/train_phishing_model.py` to generate it."
        )

    try:
        artifact = joblib.load(path)
    except Exception as exc:
        raise ValueError(
            f"Failed to load phishing model artifact at {path}: {exc}"
        ) from exc

    if not isinstance(artifact, dict):
        raise ValueError(
            f"Corrupt phishing model artifact at {path}: expected a dict bundle."
        )

    missing_keys = [k for k in REQUIRED_ARTIFACT_KEYS if k not in artifact]
    if missing_keys:
        raise ValueError(
            f"Corrupt phishing model artifact at {path}: "
            f"missing required keys {missing_keys}."
        )

    vectorizer = artifact["vectorizer"]
    classifier = artifact["classifier"]
    if not hasattr(vectorizer, "transform"):
        raise ValueError(
            f"Corrupt phishing model artifact at {path}: "
            "saved vectorizer does not implement transform()."
        )
    if not hasattr(classifier, "predict_proba"):
        raise ValueError(
            f"Corrupt phishing model artifact at {path}: "
            "saved classifier does not implement predict_proba()."
        )

    try:
        threshold = float(artifact["threshold"])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Corrupt phishing model artifact at {path}: "
            "threshold must be numeric."
        ) from exc

    if not np.isfinite(threshold) or not (0.0 <= threshold <= 1.0):
        raise ValueError(
            f"Corrupt phishing model artifact at {path}: "
            f"threshold {threshold} must be between 0.0 and 1.0."
        )

    return artifact


def _extract_positive_score(classifier: Any, features: Any) -> float:
    """Extract the malicious-class (label 1) score from classifier.predict_proba."""
    probs = classifier.predict_proba(features)
    row = probs[0]

    pos_index = 1
    classes = getattr(classifier, "classes_", None)
    if classes is not None:
        class_list = list(classes)
        if 1 in class_list:
            pos_index = class_list.index(1)
        elif "1" in class_list:
            pos_index = class_list.index("1")

    score = float(row[pos_index])
    if not np.isfinite(score):
        raise ValueError("Classifier produced a non-finite score.")
    return max(0.0, min(1.0, score))


def _extract_top_contributing_terms(
    vectorizer: Any,
    classifier: Any,
    features: Any,
    top_k: int = 5,
) -> list:
    """Identify top positive (phishing-leaning) terms present in this email."""
    if not hasattr(classifier, "coef_") or not hasattr(
        vectorizer, "get_feature_names_out"
    ):
        return []

    try:
        coefs = np.asarray(classifier.coef_).ravel()
        feature_names = vectorizer.get_feature_names_out()
        row = features[0]

        if hasattr(row, "tocoo"):
            coo = row.tocoo()
            indices = coo.col
            values = coo.data
        else:
            arr = np.asarray(row).ravel()
            indices = np.nonzero(arr)[0]
            values = arr[indices]

        contributions = []
        for idx, val in zip(indices, values):
            if idx < len(coefs) and idx < len(feature_names):
                contrib = float(val * coefs[idx])
                if contrib > 0:
                    contributions.append((contrib, str(feature_names[idx])))

        contributions.sort(key=lambda item: item[0], reverse=True)
        return [term for _, term in contributions[:top_k]]
    except Exception:
        return []


def predict_phishing(
    subject: str,
    body: str,
    artifact: Optional[Dict[str, Any]] = None,
    model_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run Model 2 (MeAJOR) inference using subject and body only.

    Reuses `src.prepare_phishing_text.normalize_email_text` and applies the
    validation-selected threshold saved inside the model artifact.

    Note: The returned `score` is NOT a calibrated probability.
    """
    bundle = (
        artifact
        if artifact is not None
        else load_phishing_artifact(model_path=model_path)
    )

    # Validate caller-supplied artifact bundles too.
    missing_keys = [k for k in REQUIRED_ARTIFACT_KEYS if k not in bundle]
    if missing_keys:
        raise ValueError(
            f"Invalid phishing model artifact: missing required keys {missing_keys}."
        )

    vectorizer = bundle["vectorizer"]
    classifier = bundle["classifier"]
    threshold = float(bundle["threshold"])

    # Normalize subject and body only (sender is intentionally excluded to match training).
    normalized_text = normalize_email_text(subject, body)

    metadata = {
        "model_name": bundle.get("model_name", "phishing_tfidf_logistic"),
        "trained_on_source": bundle.get("trained_on_source", "trec5"),
        "threshold_selected_on_source": bundle.get(
            "threshold_selected_on_source", "trec6"
        ),
        "evaluated_on_source": bundle.get("evaluated_on_source", "trec7"),
        "artifact_label_mapping": bundle.get(
            "label_mapping", {"0": "benign", "1": "phishing_or_malicious"}
        ),
        "is_calibrated_probability": False,
        "disclaimer": SCORE_DISCLAIMER,
        "normalized_char_count": len(normalized_text),
        "is_empty_input": not bool(normalized_text),
        "top_phishing_terms": [],
    }

    if not normalized_text:
        return {
            "label": "Benign",
            "prediction": 0,
            "score": 0.0,
            "threshold": threshold,
            "indicators": [
                "No analyzable text remained after placeholder-aware normalization; "
                "defaulted to Benign with score 0.0000."
            ],
            "metadata": metadata,
        }

    features = vectorizer.transform([normalized_text])
    score = _extract_positive_score(classifier, features)
    prediction = 1 if score >= threshold else 0
    label = "Phishing" if prediction == 1 else "Benign"

    top_terms = _extract_top_contributing_terms(vectorizer, classifier, features)
    metadata["top_phishing_terms"] = top_terms

    indicators = []
    if prediction == 1:
        indicators.append(
            f"Model 2 score ({score:.4f}) met or exceeded the saved validation "
            f"threshold ({threshold:.4f})."
        )
    else:
        indicators.append(
            f"Model 2 score ({score:.4f}) remained below the saved validation "
            f"threshold ({threshold:.4f})."
        )

    if top_terms:
        indicators.append(
            "Top phishing-leaning text features matched: "
            + ", ".join(top_terms)
        )

    return {
        "label": label,
        "prediction": prediction,
        "score": round(score, 6),
        "threshold": round(threshold, 6),
        "indicators": indicators,
        "metadata": metadata,
    }

