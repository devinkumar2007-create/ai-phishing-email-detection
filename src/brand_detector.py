import json
import re
from email.utils import parseaddr
from pathlib import Path

CONFIG_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "config"
    / "trusted_brands.json"
)


def load_trusted_brands():
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return json.load(file)["brands"]


def domain_matches(domain, trusted_domain):
    domain = domain.lower().strip(".")
    trusted_domain = trusted_domain.lower().strip(".")
    return (
        domain == trusted_domain
        or domain.endswith("." + trusted_domain)
    )


def detect_brand_impersonation(sender):
    display_name, email_address = parseaddr(sender or "")
    display_name = display_name.strip()
    email_address = email_address.strip().lower()

    domain = ""
    if "@" in email_address:
        _, domain = email_address.rsplit("@", 1)

    result = {
        "display_name": display_name,
        "email": email_address,
        "domain": domain,
        "matched_brands": [],
        "indicators": [],
    }

    if not display_name:
        return result

    brands = load_trusted_brands()

    for brand_name, brand_info in brands.items():
        aliases = brand_info.get("aliases", [])
        trusted_domains = brand_info.get("trusted_domains", [])

        alias_matched = any(
            re.search(rf"\b{re.escape(alias)}\b", display_name, re.IGNORECASE)
            for alias in aliases
        )

        if alias_matched:
            result["matched_brands"].append(brand_name)

            is_trusted = bool(domain) and any(
                domain_matches(domain, trusted) for trusted in trusted_domains
            )

            if not is_trusted:
                result["indicators"].append(
                    f"Possible {brand_name} brand impersonation: display name mentions "
                    f"'{brand_name}' but sender domain '{domain or 'unknown'}' is not in "
                    f"the configured trusted domains."
                )

    return result

