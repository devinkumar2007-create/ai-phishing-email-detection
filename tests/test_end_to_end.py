import sys
from pathlib import Path

import joblib

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.phishing_inference import (
    DEFAULT_MODEL_PATH,
    load_phishing_artifact,
    predict_phishing,
)
from src.security_analyzer import analyze_email_security

MODEL_1_PATH = ROOT_DIR / "models" / "best_model.joblib"

SAMPLE_A_BENIGN = {
    "name": "Sample A - Benign",
    "subject": "Meeting Schedule for Tomorrow",
    "sender": "manager@example.com",
    "body": (
        "Hello team, our regular project meeting is scheduled for tomorrow "
        "at 10 AM. Please review the agenda before the meeting. Thank you."
    ),
}

SAMPLE_B_SUSPICIOUS = {
    "name": "Sample B - Suspicious",
    "subject": "Urgent SBI Account Verification Required",
    "sender": "SBI Support <security@fake-sbi-example.invalid>",
    "body": (
        "Your SBI account will be suspended today. Verify your account "
        "immediately using http://198.51.100.25/verify-sbi-login or your "
        "account access may be restricted."
    ),
}


def _run_model_1(model_1, subject: str, body: str) -> dict:
    """Run Model 1 (SpamAssassin) using the exact same logic as analyze_email.py."""
    email_text = f"{subject} {body}".strip()
    prediction = int(model_1.predict([email_text])[0])
    probabilities = model_1.predict_proba([email_text])[0]
    spam_score = float(probabilities[1])
    label = "Spam-like" if prediction == 1 else "Legitimate-like"
    return {
        "prediction": prediction,
        "label": label,
        "score": spam_score,
        "score_percent": spam_score * 100.0,
    }


def _print_diagnostic_report(
    sample_name: str,
    m1: dict,
    m2: dict,
    security: dict,
) -> None:
    sender_info = security["sender_analysis"]
    brand_info = security["brand_analysis"]
    url_results = security["url_analysis"]

    print("\n" + "=" * 65)
    print(f" END-TO-END DIAGNOSTIC REPORT: {sample_name}")
    print("=" * 65)
    print(
        f"Model 1 (SpamAssassin) : {m1['label']} "
        f"| score={m1['score']:.4f} ({m1['score_percent']:.2f}%)"
    )
    print(
        f"Model 2 (MeAJOR)       : {m2['label']} "
        f"| score={m2['score']:.4f} | threshold={m2['threshold']:.4f}"
    )
    print(
        f"Sender Analysis        : domain={sender_info['domain'] or '(none)'} "
        f"| indicators={sender_info['indicators']}"
    )
    print(
        f"Brand Analysis         : matched={brand_info['matched_brands']} "
        f"| indicators={brand_info['indicators']}"
    )
    url_indicators = [
        f"{item['url']} -> {item['indicators']}" for item in url_results
    ]
    print(
        f"URL Analysis           : total={security['total_urls']}, "
        f"suspicious={security['suspicious_urls']} | indicators={url_indicators}"
    )
    print("=" * 65)


def _validate_model_outputs(m1: dict, m2: dict, expected_threshold: float) -> None:
    # Model 1 structure & score bounds
    assert m1["prediction"] in (0, 1)
    assert m1["label"] in ("Legitimate-like", "Spam-like")
    assert 0.0 <= m1["score"] <= 1.0

    # Model 2 structure, score bounds, and saved threshold consistency
    assert set(m2.keys()) >= {
        "label",
        "prediction",
        "score",
        "threshold",
        "indicators",
        "metadata",
    }
    assert m2["prediction"] in (0, 1)
    assert m2["label"] in ("Benign", "Phishing")
    assert 0.0 <= m2["score"] <= 1.0
    assert abs(m2["threshold"] - expected_threshold) < 1e-6
    expected_pred = 1 if m2["score"] >= m2["threshold"] else 0
    assert m2["prediction"] == expected_pred
    assert m2["label"] == ("Phishing" if expected_pred == 1 else "Benign")
    assert m2["metadata"]["is_calibrated_probability"] is False


def test_end_to_end_sample_a_benign():
    assert MODEL_1_PATH.exists(), f"Missing Model 1 artifact: {MODEL_1_PATH}"
    assert DEFAULT_MODEL_PATH.exists(), f"Missing Model 2 artifact: {DEFAULT_MODEL_PATH}"

    model_1 = joblib.load(MODEL_1_PATH)
    artifact_2 = load_phishing_artifact(DEFAULT_MODEL_PATH)
    saved_threshold = float(artifact_2["threshold"])

    m1 = _run_model_1(model_1, SAMPLE_A_BENIGN["subject"], SAMPLE_A_BENIGN["body"])
    m2 = predict_phishing(
        SAMPLE_A_BENIGN["subject"],
        SAMPLE_A_BENIGN["body"],
        artifact=artifact_2,
    )
    security = analyze_email_security(
        SAMPLE_A_BENIGN["subject"],
        SAMPLE_A_BENIGN["sender"],
        SAMPLE_A_BENIGN["body"],
    )

    _print_diagnostic_report(SAMPLE_A_BENIGN["name"], m1, m2, security)
    _validate_model_outputs(m1, m2, saved_threshold)

    # Security analyzer checks for benign sample
    assert security["sender_analysis"]["domain"] == "example.com"
    assert security["sender_analysis"]["indicators"] == []
    assert security["brand_analysis"]["matched_brands"] == []
    assert security["brand_analysis"]["indicators"] == []
    assert security["total_urls"] == 0
    assert security["suspicious_urls"] == 0


def test_end_to_end_sample_b_suspicious():
    assert MODEL_1_PATH.exists(), f"Missing Model 1 artifact: {MODEL_1_PATH}"
    assert DEFAULT_MODEL_PATH.exists(), f"Missing Model 2 artifact: {DEFAULT_MODEL_PATH}"

    model_1 = joblib.load(MODEL_1_PATH)
    artifact_2 = load_phishing_artifact(DEFAULT_MODEL_PATH)
    saved_threshold = float(artifact_2["threshold"])

    m1 = _run_model_1(
        model_1, SAMPLE_B_SUSPICIOUS["subject"], SAMPLE_B_SUSPICIOUS["body"]
    )
    m2 = predict_phishing(
        SAMPLE_B_SUSPICIOUS["subject"],
        SAMPLE_B_SUSPICIOUS["body"],
        artifact=artifact_2,
    )
    security = analyze_email_security(
        SAMPLE_B_SUSPICIOUS["subject"],
        SAMPLE_B_SUSPICIOUS["sender"],
        SAMPLE_B_SUSPICIOUS["body"],
    )

    _print_diagnostic_report(SAMPLE_B_SUSPICIOUS["name"], m1, m2, security)
    _validate_model_outputs(m1, m2, saved_threshold)

    # Sender analysis checks
    assert security["sender_analysis"]["email_address"] == "security@fake-sbi-example.invalid"
    assert security["sender_analysis"]["domain"] == "fake-sbi-example.invalid"

    # Brand impersonation checks
    assert "SBI" in security["brand_analysis"]["matched_brands"]
    assert len(security["brand_analysis"]["indicators"]) >= 1
    assert any(
        "SBI" in ind for ind in security["brand_analysis"]["indicators"]
    )

    # Suspicious URL checks (never visiting the URL)
    assert security["total_urls"] == 1
    assert security["suspicious_urls"] == 1
    url_item = security["url_analysis"][0]
    assert url_item["url"] == "http://198.51.100.25/verify-sbi-login"
    assert url_item["is_ip"] is True
    assert any("IP-based URL" in ind for ind in url_item["indicators"])
    assert any("Suspicious URL keywords" in ind for ind in url_item["indicators"])
    assert any("Insecure HTTP" in ind for ind in url_item["indicators"])


def test_models_independent_and_artifacts_unchanged():
    m1_stat_before = MODEL_1_PATH.stat()
    m2_stat_before = DEFAULT_MODEL_PATH.stat()

    model_1 = joblib.load(MODEL_1_PATH)
    artifact_2 = load_phishing_artifact(DEFAULT_MODEL_PATH)

    m1_a = _run_model_1(model_1, SAMPLE_A_BENIGN["subject"], SAMPLE_A_BENIGN["body"])
    m2_a = predict_phishing(
        SAMPLE_A_BENIGN["subject"],
        SAMPLE_A_BENIGN["body"],
        artifact=artifact_2,
    )

    m1_b = _run_model_1(
        model_1, SAMPLE_B_SUSPICIOUS["subject"], SAMPLE_B_SUSPICIOUS["body"]
    )
    m2_b = predict_phishing(
        SAMPLE_B_SUSPICIOUS["subject"],
        SAMPLE_B_SUSPICIOUS["body"],
        artifact=artifact_2,
    )

    # Outputs are separate structures and do not overwrite or combine each other
    assert m1_a is not m2_a
    assert m1_b is not m2_b
    assert "threshold" not in m1_a
    assert "threshold" in m2_a

    # Deterministic repeat check for Model 2
    m2_b_repeat = predict_phishing(
        SAMPLE_B_SUSPICIOUS["subject"],
        SAMPLE_B_SUSPICIOUS["body"],
        artifact=artifact_2,
    )
    assert m2_b["score"] == m2_b_repeat["score"]
    assert m2_b["prediction"] == m2_b_repeat["prediction"]

    # Saved model artifacts were never modified
    m1_stat_after = MODEL_1_PATH.stat()
    m2_stat_after = DEFAULT_MODEL_PATH.stat()
    assert m1_stat_before.st_mtime == m1_stat_after.st_mtime
    assert m1_stat_before.st_size == m1_stat_after.st_size
    assert m2_stat_before.st_mtime == m2_stat_after.st_mtime
    assert m2_stat_before.st_size == m2_stat_after.st_size

