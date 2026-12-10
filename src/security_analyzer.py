import ipaddress
import re
from email.utils import parseaddr
from urllib.parse import urlparse

from src.brand_detector import detect_brand_impersonation

# Known URL shortening services.
SHORTENERS = {
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "is.gd",
    "ow.ly",
    "buff.ly",
    "cutt.ly",
    "shorturl.at",
}

# Common words found in suspicious URL paths and queries.
SUSPICIOUS_URL_WORDS = {
    "login",
    "verify",
    "secure",
    "account",
    "password",
    "update",
    "confirm",
    "banking",
    "signin",
    "suspended",
}

# Common free webmail providers.
FREE_EMAIL_DOMAINS = {
    "gmail.com",
    "yahoo.com",
    "outlook.com",
    "hotmail.com",
    "aol.com",
    "protonmail.com",
    "icloud.com",
}

URL_PATTERN = re.compile(r"https?://[^\s<>\"'()]+", re.IGNORECASE)


def extract_urls(text):
    """Extract unique HTTP/HTTPS URLs from email text without visiting them."""
    if not text:
        return []

    raw_urls = URL_PATTERN.findall(text)
    cleaned = []
    seen = set()

    for url in raw_urls:
        url = url.rstrip(".,;:!?]>")
        if url and url not in seen:
            seen.add(url)
            cleaned.append(url)

    return cleaned


def _is_ip_address(hostname):
    if not hostname:
        return False
    try:
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        return False


def analyze_url(url):
    """Analyze a single URL string for suspicious structural indicators."""
    parsed = urlparse(url)
    scheme = (parsed.scheme or "").lower()
    hostname = (parsed.hostname or "").lower()
    path_and_query = f"{parsed.path or ''} {parsed.query or ''}".lower()

    indicators = []
    score = 0

    # 1. IP-based URL
    if _is_ip_address(hostname):
        indicators.append("IP-based URL: uses a raw IP address instead of a domain name")
        score += 30

    # 2. URL shortener
    if hostname in SHORTENERS or any(hostname.endswith(f".{s}") for s in SHORTENERS):
        indicators.append(f"URL shortener detected ({hostname}): hides final destination")
        score += 20

    # 3. Punycode / IDN homograph indicator
    if "xn--" in hostname:
        indicators.append("Punycode domain detected (xn--): may represent a visually deceptive domain")
        score += 25

    # 4. Suspicious keywords in path/query
    found_words = sorted(
        word for word in SUSPICIOUS_URL_WORDS if word in path_and_query
    )
    if found_words:
        indicators.append(
            f"Suspicious URL keywords found: {', '.join(found_words)}"
        )
        score += min(25, 10 * len(found_words))

    # 5. Unencrypted HTTP connection
    if scheme == "http":
        indicators.append("Insecure HTTP connection: does not use HTTPS encryption")
        score += 10

    # 6. Excessively long URL
    if len(url) > 75:
        indicators.append(f"Unusually long URL ({len(url)} characters)")
        score += 10

    # 7. '@' symbol in URL (credential/redirect obfuscation)
    if "@" in url:
        indicators.append("Contains '@' symbol in URL, which can obscure the real destination")
        score += 20

    return {
        "url": url,
        "scheme": scheme,
        "domain": hostname,
        "is_ip": _is_ip_address(hostname),
        "indicators": indicators,
        "risk_score": min(score, 100),
    }


def analyze_sender(sender):
    """Analyze the sender header for address validity and domain anomalies."""
    display_name, email_address = parseaddr(sender or "")
    email_address = email_address.strip().lower()
    display_name = display_name.strip()

    indicators = []
    score = 0
    domain = ""

    if not email_address or "@" not in email_address:
        indicators.append("Missing or invalid sender email address")
        score += 25
    else:
        _, domain = email_address.rsplit("@", 1)

        if "xn--" in domain:
            indicators.append("Sender domain uses Punycode (xn--)")
            score += 25

        # Check if display name embeds a different email address
        embedded_emails = re.findall(r"[\w.+-]+@[\w-]+\.[\w.-]+", display_name.lower())
        for embedded in embedded_emails:
            if embedded != email_address:
                indicators.append(
                    f"Display name contains a different email address ({embedded})"
                )
                score += 30

        # Check if an official-sounding display name uses a free webmail provider
        official_terms = {"bank", "security", "support", "admin", "billing", "verify", "service"}
        if domain in FREE_EMAIL_DOMAINS and any(
            term in display_name.lower() for term in official_terms
        ):
            indicators.append(
                f"Official-sounding display name '{display_name}' paired with free webmail domain ({domain})"
            )
            score += 20

    return {
        "raw": sender or "",
        "display_name": display_name,
        "email_address": email_address,
        "domain": domain,
        "indicators": indicators,
        "risk_score": min(score, 100),
    }


def analyze_email_security(subject, sender, body):
    email_text = f"{subject} {body}"

    # URL analysis
    urls = extract_urls(email_text)
    url_results = [analyze_url(url) for url in urls]

    # Sender analysis
    sender_result = analyze_sender(sender)

    # Brand impersonation analysis
    brand_result = detect_brand_impersonation(sender)

    return {
        "sender_analysis": sender_result,
        "brand_analysis": brand_result,
        "url_analysis": url_results,
        "total_urls": len(urls),
        "suspicious_urls": sum(
            bool(item["indicators"]) for item in url_results
        ),
    }

