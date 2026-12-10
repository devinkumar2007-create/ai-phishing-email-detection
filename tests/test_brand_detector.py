import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.brand_detector import (
    detect_brand_impersonation,
    domain_matches,
)


def test_suspicious_sbi_sender():
    result = detect_brand_impersonation(
        "SBI Security Department "
        "<security-alert@sbionline-verification.example.com>"
    )
    assert "SBI" in result["matched_brands"]
    assert len(result["indicators"]) > 0


def test_official_sbi_domain():
    result = detect_brand_impersonation(
        "SBI Security <security@onlinesbi.sbi>"
    )
    assert "SBI" in result["matched_brands"]
    assert len(result["indicators"]) == 0


def test_lookalike_domain_rejected():
    lookalike = domain_matches("onlinesbi.sbi.fake-example.com", "onlinesbi.sbi")
    assert lookalike is False


def test_valid_subdomain_accepted():
    valid_sub = domain_matches("alerts.onlinesbi.sbi", "onlinesbi.sbi")
    assert valid_sub is True
