import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
from src.phishing_inference import SCORE_DISCLAIMER, predict_phishing
from src.security_analyzer import analyze_email_security

MODEL_PATH = ROOT_DIR / "models" / "best_model.joblib"


def analyze_email():
    print("\n" + "=" * 55)
    print(" AI EMAIL SECURITY ANALYZER")
    print("=" * 55)

    subject = input("\nEnter email subject: ")
    sender = input("Enter sender email address: ")

    print("\nEnter email body.")
    print("Type END on a new line when finished.")
    body_lines = []
    while True:
        line = input()
        if line.strip().upper() == "END":
            break
        body_lines.append(line)

    body = "\n".join(body_lines)

    # 1. Model 1: Machine Learning Spam Analysis (SpamAssassin)
    print("\nRunning Model 1 (SpamAssassin) and Model 2 (MeAJOR)...")
    spam_error = None
    ml_label = None
    spam_prob = None
    try:
        model = joblib.load(MODEL_PATH)
        email_text = f"{subject} {body}".strip()
        prediction = model.predict([email_text])[0]
        probabilities = model.predict_proba([email_text])[0]
        spam_prob = float(probabilities[1]) * 100.0
        ml_label = "Spam-like" if prediction == 1 else "Legitimate-like"
    except Exception as error:
        spam_error = str(error)

    # 2. Model 2: Machine Learning Phishing Analysis (MeAJOR - subject & body only)
    phishing_result = None
    phishing_error = None
    try:
        phishing_result = predict_phishing(subject, body)
    except Exception as error:
        phishing_error = str(error)

    # 3. Independent Security Indicator Analysis (Sender, Brand & URLs)
    security = None
    security_error = None
    try:
        security = analyze_email_security(subject, sender, body)
        sender_info = security["sender_analysis"]
        brand_info = security["brand_analysis"]
        url_results = security["url_analysis"]
        warning_count = (
            len(sender_info["indicators"])
            + len(brand_info["indicators"])
            + sum(len(ua["indicators"]) for ua in url_results)
        )
    except Exception as error:
        security_error = str(error)

    print("\n" + "=" * 55)
    print(" 1. MODEL 1 - SPAM DETECTION (SpamAssassin)")
    print("=" * 55)
    if spam_error:
        print(f"Error          : {spam_error}")
    else:
        print(f"Classification : {ml_label}")
        print(f"Spam Likelihood: {spam_prob:.2f}%")
        print("Note: Model 1 reflects SpamAssassin spam-vs-legitimate training.")

    print("\n" + "=" * 55)
    print(" 2. MODEL 2 - PHISHING/MALICIOUS DETECTION (MeAJOR)")
    print("=" * 55)
    if phishing_error:
        print(f"Error          : {phishing_error}")
    else:
        display_label = (
            "Phishing / Malicious"
            if phishing_result["prediction"] == 1
            else "Benign"
        )
        print(f"Classification : {display_label}")
        print(f"Model Score    : {phishing_result['score']:.4f}")
        print(f"Threshold      : {phishing_result['threshold']:.4f}")
        if phishing_result["indicators"]:
            print("Details:")
            for ind in phishing_result["indicators"]:
                print(f"  - {ind}")
        print(f"Note: {SCORE_DISCLAIMER}")

    if security_error:
        print("\n" + "=" * 55)
        print(" 3. SECURITY ANALYSIS (HEURISTIC)")
        print("=" * 55)
        print(f"Error          : {security_error}")
    else:
        print("\n" + "=" * 55)
        print(" 3. SENDER ANALYSIS")
        print("=" * 55)
        print(f"Display Name   : {sender_info['display_name'] or '(none)'}")
        print(f"Email Address  : {sender_info['email_address'] or '(invalid/missing)'}")
        print(f"Sender Domain  : {sender_info['domain'] or '(none)'}")
        if sender_info["indicators"]:
            print("Sender Warnings:")
            for ind in sender_info["indicators"]:
                print(f"  - {ind}")
        else:
            print("Sender Warnings: None detected")

        print("\n" + "=" * 55)
        print(" 4. BRAND IMPERSONATION ANALYSIS")
        print("=" * 55)
        if brand_info["matched_brands"]:
            print(f"Matched Brands : {', '.join(brand_info['matched_brands'])}")
            if brand_info["indicators"]:
                print("Brand Warnings:")
                for ind in brand_info["indicators"]:
                    print(f"  - {ind}")
            else:
                print("Brand Warnings : None (matched configured trusted domain)")
        else:
            print("No configured brand names detected in sender display name.")

        print("\n" + "=" * 55)
        print(" 5. URL SECURITY ANALYSIS")
        print("=" * 55)
        if not url_results:
            print("No URLs detected in email.")
        else:
            for idx, ua in enumerate(url_results, start=1):
                print(f"\nURL #{idx}: {ua['url']}")
                print(f"  Domain     : {ua['domain']}")
                print(f"  Risk Score : {ua['risk_score']}/100")
                if ua["indicators"]:
                    print("  Warnings:")
                    for ind in ua["indicators"]:
                        print(f"    - {ind}")
                else:
                    print("  Warnings   : None detected")

        print("\n" + "=" * 55)
        print(" 6. SECURITY INDICATOR SUMMARY")
        print("=" * 55)
        print(f"Total URLs          : {security['total_urls']}")
        print(f"Suspicious URLs     : {security['suspicious_urls']}")
        print(f"Total Warnings      : {warning_count}")

    print(
        "\nNote: Model 1, Model 2, and security indicators are reported "
        "separately and are not combined into a single risk percentage."
    )
    print("Email security analysis completed.")
    print("=" * 55)


if __name__ == "__main__":
    analyze_email()

