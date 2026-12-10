import inspect
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import phishing_inference
from src.phishing_inference import (
    DEFAULT_MODEL_PATH,
    load_phishing_artifact,
    predict_phishing,
)
from src.prepare_phishing_text import normalize_email_text


class MockVectorizer:
    """Lightweight mock vectorizer that records received text."""

    def __init__(self, features_out=None):
        self.received_texts = []
        self._features_out = (
            features_out if features_out is not None else np.array([[0.5, 0.8]])
        )

    def transform(self, texts):
        self.received_texts.extend(list(texts))
        return self._features_out

    def get_feature_names_out(self):
        return np.array(["verify", "urltoken"])


class MockClassifier:
    """Lightweight mock classifier returning a fixed positive-class score."""

    def __init__(self, pos_score, fail_if_called=False):
        self.pos_score = float(pos_score)
        self.fail_if_called = fail_if_called
        self.classes_ = np.array([0, 1])
        self.coef_ = np.array([[1.2, 0.9]])
        self.call_count = 0

    def predict_proba(self, features):
        self.call_count += 1
        if self.fail_if_called:
            raise AssertionError("Classifier should not be called for empty input.")
        return np.array([[1.0 - self.pos_score, self.pos_score]])


def make_mock_artifact(pos_score, threshold=0.6353, fail_if_called=False):
    vectorizer = MockVectorizer()
    classifier = MockClassifier(pos_score=pos_score, fail_if_called=fail_if_called)
    return {
        "model_name": "mock_phishing_tfidf_logistic",
        "vectorizer": vectorizer,
        "classifier": classifier,
        "threshold": threshold,
        "label_mapping": {"0": "benign", "1": "phishing_or_malicious"},
        "trained_on_source": "trec5",
        "threshold_selected_on_source": "trec6",
        "evaluated_on_source": "trec7",
    }


def test_normalization_reused_from_training_module():
    print("\nTEST 1: Training normalization reused & sender excluded")
    assert phishing_inference.normalize_email_text is normalize_email_text

    sig = inspect.signature(predict_phishing)
    assert "sender" not in sig.parameters
    assert list(sig.parameters.keys())[:2] == ["subject", "body"]

    subject = "Urgent [NAME] alert <|EMOJI|>"
    body = "Verify now at http://192.0.2.1/login or email test@example.com"
    expected_norm = normalize_email_text(subject, body)

    artifact = make_mock_artifact(pos_score=0.80, threshold=0.6353)
    predict_phishing(subject, body, artifact=artifact)

    assert len(artifact["vectorizer"].received_texts) == 1
    assert artifact["vectorizer"].received_texts[0] == expected_norm
    assert "URLTOKEN" in expected_norm
    assert "EMAILTOKEN" in expected_norm
    assert "[NAME]" not in expected_norm
    assert "<|EMOJI|>" not in expected_norm
    print("  Passed: Exact normalize_email_text(subject, body) reused.")


def test_benign_and_phishing_predictions_structure():
    print("\nTEST 2: Benign and Phishing result structure")
    required_keys = {"label", "prediction", "score", "threshold", "indicators", "metadata"}

    benign_artifact = make_mock_artifact(pos_score=0.18, threshold=0.6353)
    benign_res = predict_phishing(
        "Team meeting notes",
        "Here are the notes from today's sprint review.",
        artifact=benign_artifact,
    )
    assert required_keys.issubset(benign_res.keys())
    assert benign_res["label"] == "Benign"
    assert benign_res["prediction"] == 0
    assert abs(benign_res["score"] - 0.18) < 1e-6
    assert abs(benign_res["threshold"] - 0.6353) < 1e-6
    assert benign_res["metadata"]["is_calibrated_probability"] is False
    assert "not a calibrated" in benign_res["metadata"]["disclaimer"].lower()

    phishing_artifact = make_mock_artifact(pos_score=0.89, threshold=0.6353)
    phishing_res = predict_phishing(
        "Urgent account suspension",
        "Click http://192.0.2.1/verify immediately.",
        artifact=phishing_artifact,
    )
    assert required_keys.issubset(phishing_res.keys())
    assert phishing_res["label"] == "Phishing"
    assert phishing_res["prediction"] == 1
    assert abs(phishing_res["score"] - 0.89) < 1e-6
    assert abs(phishing_res["threshold"] - 0.6353) < 1e-6
    assert len(phishing_res["indicators"]) >= 1
    print("  Passed: Benign and Phishing return complete, valid structures.")


def test_saved_threshold_applied():
    print("\nTEST 3: Saved validation threshold enforcement (not hardcoded 0.50)")
    # Score 0.60 is above 0.50, but below saved threshold 0.6353 -> must be Benign.
    below_art = make_mock_artifact(pos_score=0.60, threshold=0.6353)
    below_res = predict_phishing("Subject", "Body text", artifact=below_art)
    assert below_res["prediction"] == 0
    assert below_res["label"] == "Benign"

    # Score exactly equal to saved threshold -> Phishing.
    exact_art = make_mock_artifact(pos_score=0.6353, threshold=0.6353)
    exact_res = predict_phishing("Subject", "Body text", artifact=exact_art)
    assert exact_res["prediction"] == 1
    assert exact_res["label"] == "Phishing"

    # Score above saved threshold -> Phishing.
    above_art = make_mock_artifact(pos_score=0.65, threshold=0.6353)
    above_res = predict_phishing("Subject", "Body text", artifact=above_art)
    assert above_res["prediction"] == 1
    assert above_res["label"] == "Phishing"
    print("  Passed: Saved threshold 0.6353 applied accurately.")


def test_empty_input_handled_safely():
    print("\nTEST 4: Empty and placeholder-only input handled safely")
    cases = [
        ("", ""),
        ("   ", "\n\t  "),
        (None, None),
        ("[NAME]", "<|EMOJI|> [ORGANIZATION]"),
    ]
    for subj, body in cases:
        artifact = make_mock_artifact(
            pos_score=0.95, threshold=0.6353, fail_if_called=True
        )
        res = predict_phishing(subj, body, artifact=artifact)
        assert res["prediction"] == 0
        assert res["label"] == "Benign"
        assert res["score"] == 0.0
        assert res["metadata"]["is_empty_input"] is True
        assert artifact["classifier"].call_count == 0
    print("  Passed: All empty inputs short-circuited safely.")


def test_missing_and_corrupt_model_artifacts():
    print("\nTEST 5: Missing and corrupt model artifacts produce clear errors")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # 5a. Missing artifact file
        missing_path = tmp / "does_not_exist.joblib"
        try:
            load_phishing_artifact(model_path=missing_path)
            raise AssertionError("Expected FileNotFoundError for missing model.")
        except FileNotFoundError as exc:
            assert "not found" in str(exc).lower()

        # 5b. Corrupt non-joblib file
        corrupt_path = tmp / "corrupt.joblib"
        corrupt_path.write_text("this is not a joblib file", encoding="utf-8")
        try:
            load_phishing_artifact(model_path=corrupt_path)
            raise AssertionError("Expected ValueError for corrupt artifact.")
        except ValueError as exc:
            assert "failed to load" in str(exc).lower()

        # 5c. Dict missing required keys
        incomplete_path = tmp / "incomplete.joblib"
        joblib.dump({"vectorizer": MockVectorizer()}, incomplete_path)
        try:
            load_phishing_artifact(model_path=incomplete_path)
            raise AssertionError("Expected ValueError for incomplete artifact.")
        except ValueError as exc:
            assert "missing required keys" in str(exc).lower()

        # 5d. Invalid threshold range
        bad_thresh_path = tmp / "bad_thresh.joblib"
        joblib.dump(
            {
                "vectorizer": MockVectorizer(),
                "classifier": MockClassifier(0.5),
                "threshold": 1.5,
            },
            bad_thresh_path,
        )
        try:
            load_phishing_artifact(model_path=bad_thresh_path)
            raise AssertionError("Expected ValueError for invalid threshold.")
        except ValueError as exc:
            assert "threshold" in str(exc).lower()

    print("  Passed: Missing and corrupt artifacts raise clear errors.")


def test_model_1_and_model_2_independence():
    print("\nTEST 6: Model 1 and Model 2 remain independent")
    model1_path = ROOT_DIR / "models" / "best_model.joblib"
    assert model1_path.exists(), f"Model 1 missing at {model1_path}"
    assert DEFAULT_MODEL_PATH.exists(), f"Model 2 missing at {DEFAULT_MODEL_PATH}"

    mtime_before = DEFAULT_MODEL_PATH.stat().st_mtime

    # Run Model 1 directly
    model1 = joblib.load(model1_path)
    subject = "Urgent! Your SBI bank account is suspended"
    body = "Verify immediately at http://192.0.2.1/sbi/login/verify-account"
    m1_prob = float(model1.predict_proba([f"{subject} {body}"])[0][1])

    # Run Model 2 directly via phishing_inference
    m2_res = predict_phishing(subject, body)

    mtime_after = DEFAULT_MODEL_PATH.stat().st_mtime
    assert mtime_before == mtime_after, "Model 2 artifact must not be modified."
    assert 0.0 <= m1_prob <= 1.0
    assert m2_res["label"] in {"Benign", "Phishing"}
    assert 0.0 <= m2_res["score"] <= 1.0
    assert 0.0 < m2_res["threshold"] < 1.0
    print(
        f"  Passed: Model 1 spam prob={m1_prob:.4f} | "
        f"Model 2 label={m2_res['label']} score={m2_res['score']:.4f} "
        f"(threshold={m2_res['threshold']:.4f})"
    )


def run_all_tests():
    test_normalization_reused_from_training_module()
    test_benign_and_phishing_predictions_structure()
    test_saved_threshold_applied()
    test_empty_input_handled_safely()
    test_missing_and_corrupt_model_artifacts()
    test_model_1_and_model_2_independence()
    print("\nALL PHISHING INFERENCE TESTS PASSED!")


if __name__ == "__main__":
    run_all_tests()

