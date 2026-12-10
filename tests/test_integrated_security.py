import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.security_analyzer import analyze_email_security


def test_integrated_sbi_security_analysis():
    result = analyze_email_security(
        "URGENT: Your SBI account will be blocked",
        "SBI Security Department "
        "<security-alert@sbionline-verification.example.com>",
        """
        Your account has been suspended.
        Verify your account immediately.
        http://192.0.2.1/sbi/login/verify-account
        """,
    )
    assert result["total_urls"] == 1
    assert result["brand_analysis"]["indicators"]
