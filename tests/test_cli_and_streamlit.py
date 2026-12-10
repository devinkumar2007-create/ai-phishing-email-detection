import io
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import analyze_email as cli_module
from src import phishing_inference

SAMPLE_A = {
    "subject": "Meeting Schedule for Tomorrow",
    "sender": "manager@example.com",
    "body": (
        "Hello team, our regular project meeting is scheduled for tomorrow "
        "at 10 AM. Please review the agenda before the meeting. Thank you."
    ),
}

SAMPLE_B = {
    "subject": "Urgent SBI Account Verification Required",
    "sender": "SBI Support <security@fake-sbi-example.invalid>",
    "body": (
        "Your SBI account will be suspended today. Verify your account "
        "immediately using http://198.51.100.25/verify-sbi-login or your "
        "account access may be restricted."
    ),
}


def _run_cli_with_sample(monkeypatch, capsys, sample):
    lines = [sample["subject"], sample["sender"], sample["body"], "END"]
    it = iter(lines)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(it))
    cli_module.analyze_email()
    return capsys.readouterr().out


def test_cli_sample_a_and_b_full_output(monkeypatch, capsys):
    out_a = _run_cli_with_sample(monkeypatch, capsys, SAMPLE_A)
    assert "1. MODEL 1 - SPAM DETECTION (SpamAssassin)" in out_a
    assert "2. MODEL 2 - PHISHING/MALICIOUS DETECTION (MeAJOR)" in out_a
    assert "Threshold      : 0.6353" in out_a
    assert "not a calibrated phishing probability" in out_a.lower()
    assert "3. SENDER ANALYSIS" in out_a
    assert "4. BRAND IMPERSONATION ANALYSIS" in out_a
    assert "5. URL SECURITY ANALYSIS" in out_a
    assert "Total Warnings      : 0" in out_a

    out_b = _run_cli_with_sample(monkeypatch, capsys, SAMPLE_B)
    assert "1. MODEL 1 - SPAM DETECTION (SpamAssassin)" in out_b
    assert "2. MODEL 2 - PHISHING/MALICIOUS DETECTION (MeAJOR)" in out_b
    assert "Threshold      : 0.6353" in out_b
    assert "Matched Brands : SBI" in out_b
    assert "Possible SBI brand impersonation" in out_b
    assert "http://198.51.100.25/verify-sbi-login" in out_b
    assert "IP-based URL" in out_b
    assert "Total Warnings      : 4" in out_b


def test_cli_fault_isolation_when_model_2_fails(monkeypatch, capsys):
    def _broken_predict(*args, **kwargs):
        raise FileNotFoundError("Simulated missing Model 2 artifact")

    monkeypatch.setattr(cli_module, "predict_phishing", _broken_predict)
    out = _run_cli_with_sample(monkeypatch, capsys, SAMPLE_B)

    # CLI must still complete Model 1 and heuristic security analysis
    assert "1. MODEL 1 - SPAM DETECTION (SpamAssassin)" in out
    assert "Spam Likelihood:" in out
    assert "Simulated missing Model 2 artifact" in out
    assert "Matched Brands : SBI" in out
    assert "Total Warnings      : 4" in out
    assert "Email security analysis completed." in out


def test_cli_fault_isolation_when_model_1_fails(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(cli_module, "MODEL_PATH", tmp_path / "missing_m1.joblib")
    out = _run_cli_with_sample(monkeypatch, capsys, SAMPLE_B)

    # CLI must still complete Model 2 and heuristic security analysis
    assert "1. MODEL 1 - SPAM DETECTION (SpamAssassin)" in out
    assert "Error          :" in out
    assert "2. MODEL 2 - PHISHING/MALICIOUS DETECTION (MeAJOR)" in out
    assert "Threshold      : 0.6353" in out
    assert "Total Warnings      : 4" in out
    assert "Email security analysis completed." in out


def test_streamlit_app_both_samples_and_scan_history():
    at = AppTest.from_file(str(ROOT_DIR / "app" / "app.py"), default_timeout=30)
    at.run()
    assert len(at.exception) == 0

    # Initial session counter = 0
    sidebar_metrics = {m.label: m.value for m in at.sidebar.metric}
    assert sidebar_metrics["Emails Scanned (Session)"] == "0"

    # Submit Sample A (Benign)
    at.text_input[0].set_value(SAMPLE_A["subject"])
    at.text_input[1].set_value(SAMPLE_A["sender"])
    at.text_area[0].set_value(SAMPLE_A["body"])
    at.button[0].click().run()
    assert len(at.exception) == 0

    subheaders = [s.value for s in at.subheader]
    assert "1. SpamAssassin Model (Model 1)" in subheaders
    assert "2. Phishing/Malicious-Email Model (MeAJOR — Model 2)" in subheaders
    assert "3. Security Analysis (Heuristic Analysis)" in subheaders

    main_metrics_a = [(m.label, m.value) for m in at.main.metric]
    assert ("Saved Decision Threshold", "0.6353") in main_metrics_a
    assert ("Total Security Warnings", "0") in main_metrics_a
    assert len(at.session_state["scan_history"]) == 1
    assert {m.label: m.value for m in at.sidebar.metric}["Emails Scanned (Session)"] == "1"

    # Verify uncalibrated score disclaimer is shown
    all_captions = " ".join(c.value for c in at.caption).lower()
    assert "not a calibrated" in all_captions or "verified probability" in all_captions

    # Submit Sample B (Suspicious)
    at.text_input[0].set_value(SAMPLE_B["subject"])
    at.text_input[1].set_value(SAMPLE_B["sender"])
    at.text_area[0].set_value(SAMPLE_B["body"])
    at.button[0].click().run()
    assert len(at.exception) == 0

    main_metrics_b = [(m.label, m.value) for m in at.main.metric]
    assert ("Saved Decision Threshold", "0.6353") in main_metrics_b
    assert ("Total Security Warnings", "4") in main_metrics_b

    errors_text = " ".join(e.value for e in at.error)
    warnings_text = " ".join(w.value for w in at.warning)
    assert "Possible SBI brand impersonation" in errors_text
    assert "IP-based URL" in warnings_text
    assert "Suspicious URL keywords" in warnings_text
    assert "Insecure HTTP" in warnings_text

    # Scan history recorded both analyses and live sidebar counter updated to 2
    assert len(at.session_state["scan_history"]) == 2
    assert {m.label: m.value for m in at.sidebar.metric}["Emails Scanned (Session)"] == "2"
    history_df = at.dataframe[0].value
    assert len(history_df) == 2
    assert SAMPLE_B["subject"] in history_df["Subject"].tolist()
    assert SAMPLE_A["subject"] in history_df["Subject"].tolist()
    assert "MeAJOR Model (Model 2)" in history_df.columns
    assert "Model 2 Score" in history_df.columns


def test_streamlit_graceful_error_when_model_2_fails(monkeypatch):
    def _broken_predict(*args, **kwargs):
        raise ValueError("Simulated corrupt Model 2 bundle")

    monkeypatch.setattr(phishing_inference, "predict_phishing", _broken_predict)

    at = AppTest.from_file(str(ROOT_DIR / "app" / "app.py"), default_timeout=30)
    at.run()
    at.text_input[0].set_value(SAMPLE_B["subject"])
    at.text_input[1].set_value(SAMPLE_B["sender"])
    at.text_area[0].set_value(SAMPLE_B["body"])
    at.button[0].click().run()

    # Must not crash; Model 1 and Security Analysis still render
    assert len(at.exception) == 0
    errors_text = " ".join(e.value for e in at.error)
    assert "Simulated corrupt Model 2 bundle" in errors_text
    assert "Possible SBI brand impersonation" in errors_text
    assert len(at.session_state["scan_history"]) == 1

