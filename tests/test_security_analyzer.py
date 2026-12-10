import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.security_analyzer import (
    analyze_email_security,
    analyze_sender,
    analyze_url,
    extract_urls,
)


def test_url_extraction():
    sample = """Your account needs verification.
Visit https://example.com/verify-account"""
    urls = extract_urls(sample)
    assert len(urls) == 1
    assert urls[0] == "https://example.com/verify-account"


def test_ip_based_url():
    result = analyze_url("http://192.0.2.1/login")
    assert result["is_ip"] is True
    assert any("IP-based URL" in ind for ind in result["indicators"])
    assert any("Suspicious URL keywords" in ind for ind in result["indicators"])
    assert any("Insecure HTTP" in ind for ind in result["indicators"])


def test_url_shortener_and_punycode():
    short_result = analyze_url("https://bit.ly/free-prize")
    assert any("URL shortener" in ind for ind in short_result["indicators"])

    puny_result = analyze_url("https://xn--pypal-4ve.com/signin")
    assert any("Punycode" in ind for ind in puny_result["indicators"])


def test_sender_analysis():
    sender_res = analyze_sender("Security Team <alerts@gmail.com>")
    assert sender_res["domain"] == "gmail.com"
    assert any("free webmail" in ind for ind in sender_res["indicators"])

    invalid_sender = analyze_sender("not-an-email")
    assert any("Missing or invalid" in ind for ind in invalid_sender["indicators"])


def test_full_email_security_analysis():
    email_res = analyze_email_security(
        subject="Urgent! Your SBI bank account is suspended",
        sender="SBI Security Department <security-alert@sbionline-verification.example.com>",
        body="Click here immediately: http://192.0.2.1/login/verify-account",
    )
    assert email_res["total_urls"] == 1
    assert email_res["suspicious_urls"] == 1
    assert "SBI" in email_res["brand_analysis"]["matched_brands"]
    assert len(email_res["brand_analysis"]["indicators"]) == 1
    assert len(email_res["url_analysis"][0]["indicators"]) >= 3
