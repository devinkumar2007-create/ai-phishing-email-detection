import datetime
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "models" / "best_model.joblib"
METRICS_PATH = ROOT_DIR / "reports" / "model_metrics.json"
PHISHING_METRICS_PATH = (
    ROOT_DIR / "reports" / "phishing" / "phishing_model_metrics.json"
)

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.phishing_inference import (
    SCORE_DISCLAIMER,
    load_phishing_artifact,
    predict_phishing,
)
from src.security_analyzer import analyze_email_security

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="AI Phishing Email Detection",
    page_icon="🛡️",
    layout="wide",
)

# --------------------------------------------------
# ENTERPRISE DARK-CHARCOAL & EMERALD ACCENT STYLING
# --------------------------------------------------
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

      html, body, [class*="css"] {
        font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      }

      /* Main & Sidebar surfaces */
      .stApp {
        background-color: #080D0B;
        color: #F3F7F4;
      }

      section[data-testid="stSidebar"] {
        background-color: #101713;
        border-right: 1px solid #26362C;
      }

      /* Headings */
      h1, h2, h3 {
        color: #F3F7F4 !important;
        letter-spacing: -0.02em;
      }

      /* Inputs & Textareas */
      .stTextInput > div > div > input,
      .stTextArea > div > div > textarea {
        background-color: #141E18 !important;
        color: #F3F7F4 !important;
        border: 1px solid #26362C !important;
        border-radius: 8px !important;
        transition: border-color 160ms ease, box-shadow 160ms ease;
      }

      .stTextInput > div > div > input:focus,
      .stTextArea > div > div > textarea:focus {
        border-color: #16A36A !important;
        box-shadow: 0 0 0 1px rgba(22, 163, 106, 0.35) !important;
      }

      /* Primary Analyze Button */
      .stButton > button[kind="primary"] {
        background-color: #16A36A !important;
        color: #06130D !important;
        border: 1px solid rgba(53, 201, 138, 0.4) !important;
        border-radius: 7px !important;
        font-weight: 600 !important;
        padding: 0.55rem 1.25rem !important;
        transition: background-color 180ms ease, transform 120ms ease, box-shadow 180ms ease !important;
      }

      .stButton > button[kind="primary"]:hover {
        background-color: #1BB677 !important;
        box-shadow: 0 4px 16px rgba(22, 163, 106, 0.25) !important;
      }

      .stButton > button[kind="primary"]:active {
        transform: translateY(1px) scale(0.985) !important;
      }

      /* Metric Cards */
      div[data-testid="stMetric"] {
        background-color: #141E18;
        border: 1px solid #26362C;
        border-radius: 10px;
        padding: 14px 16px;
      }

      div[data-testid="stMetricValue"] {
        font-family: "JetBrains Mono", monospace !important;
        color: #F3F7F4 !important;
      }

      section[data-testid="stSidebar"] div[data-testid="stMetric"] {
        padding: 10px 10px !important;
      }

      section[data-testid="stSidebar"] div[data-testid="stMetricValue"] {
        font-size: 1.15rem !important;
      }

      div[data-testid="stMetricLabel"] {
        color: #A5B2A9 !important;
      }

      /* Progress Bar */
      div[data-testid="stProgress"] > div > div > div > div {
        background-color: #16A36A !important;
      }

      /* Alert / Info Banners */
      div[data-testid="stAlert"] {
        background-color: #141E18 !important;
        border: 1px solid #26362C !important;
        border-radius: 8px !important;
      }

      /* Expanders & Dividers */
      details[data-testid="stExpander"] {
        background-color: #141E18 !important;
        border: 1px solid #26362C !important;
        border-radius: 10px !important;
      }

      hr {
        border-color: #26362C !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# LOAD MACHINE LEARNING MODEL & METRICS
# --------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_phishing_model():
    return load_phishing_artifact()


@st.cache_data
def load_metrics():
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


@st.cache_data
def load_phishing_metrics():
    if PHISHING_METRICS_PATH.exists():
        with open(PHISHING_METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


if "scan_history" not in st.session_state:
    st.session_state.scan_history = []


# --------------------------------------------------
# SIDEBAR – MODEL ANALYTICS
# --------------------------------------------------
with st.sidebar:
    st.header("📊 Model Overview")
    metrics = load_metrics()
    if metrics:
        best_name = metrics.get("best_model", "Unknown")
        best_stats = metrics.get("models", {}).get(best_name, {})
        st.markdown(f"**Active Model:** {best_name}")
        st.metric("F1-Score", f"{best_stats.get('f1_score', 0):.4f}")
        col_a, col_b = st.columns(2)
        col_a.metric("Precision", f"{best_stats.get('precision', 0):.4f}")
        col_b.metric("Recall", f"{best_stats.get('recall', 0):.4f}")
        st.caption(
            f"Trained on {metrics.get('train_samples', 0)} emails, "
            f"evaluated on {metrics.get('test_samples', 0)} emails."
        )
    else:
        st.caption("Model metrics file not found.")

    st.divider()
    phishing_metrics = load_phishing_metrics()
    if phishing_metrics:
        test_stats = phishing_metrics.get("test_metrics_selected_threshold", {})
        st.markdown("**Model 2 – Phishing/Malicious (MeAJOR)**")
        st.metric("TREC7 Test F1", f"{test_stats.get('f1_score', 0):.4f}")
        col_c, col_d = st.columns(2)
        col_c.metric("PR-AUC", f"{test_stats.get('pr_auc', 0):.4f}")
        col_d.metric("Threshold", f"{phishing_metrics.get('selected_threshold', 0):.4f}")
        st.caption(
            "Phishing/malicious-email detector trained on TREC5, threshold selected "
            "on TREC6, evaluated on TREC7."
        )
    else:
        st.caption("Model 2 (MeAJOR) metrics file not found.")

    st.divider()
    scan_count_placeholder = st.empty()
    scan_count_placeholder.metric(
        "Emails Scanned (Session)", len(st.session_state.scan_history)
    )


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------
st.title("🛡️ AI-Based Phishing Email Detection System")
st.markdown(
    """
    Analyze email content, sender information and URLs to identify suspicious characteristics.
    """
)
st.info(
    "This system displays three separate analyses: Model 1 (SpamAssassin spam classifier), "
    "Model 2 (MeAJOR phishing/malicious classifier), and rule-based security checks "
    "(sender, brand, and URL indicators). Model scores are uncalibrated outputs and are "
    "not combined into a single phishing probability."
)
st.divider()


# --------------------------------------------------
# EMAIL INPUT SECTION
# --------------------------------------------------
st.subheader("📩 Enter Email Details")

subject = st.text_input(
    "Email Subject",
    placeholder="Example: Urgent! Verify your account",
)
sender = st.text_input(
    "Sender Email Address",
    placeholder="Example: support@example.com",
)
body = st.text_area(
    "Email Body",
    placeholder="Paste the complete email content here...",
    height=220,
)

analyze_clicked = st.button("🔍 Analyze Email", type="primary")


# --------------------------------------------------
# ANALYSIS FUNCTION
# --------------------------------------------------
def run_analysis(email_subject: str, email_sender: str, email_body: str):
    # Model 1: SpamAssassin spam classifier (isolated error handling)
    ml_label = None
    spam_likelihood = None
    spam_error = None
    try:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Trained Model 1 not found at `{MODEL_PATH}`. "
                "Run `python3 src/train_model.py` first."
            )
        model = load_model()
        combined_text = f"{email_subject} {email_body}".strip()
        prediction = int(model.predict([combined_text])[0])
        probabilities = model.predict_proba([combined_text])[0]
        spam_likelihood = float(probabilities[1]) * 100.0
        ml_label = "Spam-like" if prediction == 1 else "Legitimate-like"
    except Exception as exc:
        spam_error = str(exc)

    # Model 2: MeAJOR phishing/malicious classifier (independent, subject & body only)
    phishing_result = None
    phishing_error = None
    try:
        phishing_artifact = load_phishing_model()
        phishing_result = predict_phishing(
            email_subject,
            email_body,
            artifact=phishing_artifact,
        )
    except Exception as exc:
        phishing_error = str(exc)

    # Independent security indicator checks (sender, brand, URLs)
    security_results = analyze_email_security(email_subject, email_sender, email_body)

    sender_data = security_results["sender_analysis"]
    brand_data = security_results["brand_analysis"]
    url_analyses = security_results["url_analysis"]

    warning_count = (
        len(sender_data["indicators"])
        + len(brand_data["indicators"])
        + sum(
            len(item["indicators"])
            for item in security_results["url_analysis"]
        )
    )

    # Keep existing risk-scoring logic unchanged for now
    risk_score = sender_data["risk_score"]
    if url_analyses:
        risk_score += max(ua["risk_score"] for ua in url_analyses)
    risk_score = min(risk_score, 100)

    if risk_score >= 50:
        risk_level = "High"
    elif risk_score >= 20:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    return {
        "timestamp": datetime.datetime.now().strftime("%H:%M:%S"),
        "subject": email_subject or "(no subject)",
        "sender": email_sender or "(none)",
        "ml_label": ml_label,
        "spam_likelihood": spam_likelihood,
        "spam_error": spam_error,
        "phishing_result": phishing_result,
        "phishing_error": phishing_error,
        "security_results": security_results,
        "warning_count": warning_count,
        "risk_score": risk_score,
        "risk_level": risk_level,
    }


if analyze_clicked:
    if not subject.strip() and not body.strip():
        st.warning("Please enter at least an email subject or body to analyze.")
    else:
        result = run_analysis(subject, sender, body)
        st.session_state.scan_history.insert(0, result)
        scan_count_placeholder.metric(
            "Emails Scanned (Session)", len(st.session_state.scan_history)
        )

        st.divider()
        st.header("🔎 Independent Analysis Results")

        security_results = result["security_results"]
        sender_data = security_results["sender_analysis"]
        brand_data = security_results["brand_analysis"]
        warning_count = result["warning_count"]
        risk_level = result["risk_level"]
        risk_score = result["risk_score"]

        # ------------------------------------------
        # 1. SPAMASSASSIN MODEL (MODEL 1)
        # ------------------------------------------
        st.subheader("1. SpamAssassin Model (Model 1)")
        st.caption(
            "General spam-like email classifier trained on the Apache SpamAssassin corpus."
        )
        if result.get("spam_error"):
            st.error(f"SpamAssassin model could not run: {result['spam_error']}")
        else:
            m1_col1, m1_col2 = st.columns(2)

            with m1_col1:
                st.metric("Classification", result["ml_label"])
                if result["ml_label"] == "Spam-like":
                    st.error("Content resembles spam patterns from SpamAssassin training data.")
                else:
                    st.success("Content resembles legitimate email patterns.")

            with m1_col2:
                st.metric("Model 1 Score", f"{result['spam_likelihood']:.2f}%")
                st.progress(min(max(result["spam_likelihood"] / 100.0, 0.0), 1.0))
                st.caption("Spam-trained ML score (not a verified phishing probability).")

        st.divider()

        # ------------------------------------------
        # 2. MEAJOR PHISHING / MALICIOUS MODEL (MODEL 2)
        # ------------------------------------------
        st.subheader("2. Phishing/Malicious-Email Model (MeAJOR — Model 2)")
        st.caption(
            "Phishing/malicious-email detector trained on MeAJOR (TREC5/6/7), which "
            "includes general spam/scam messages alongside phishing emails."
        )
        phishing_result = result.get("phishing_result")
        phishing_error = result.get("phishing_error")

        if phishing_error:
            st.error(
                f"MeAJOR phishing/malicious model could not run: {phishing_error}"
            )
        elif phishing_result:
            p_col1, p_col2, p_col3 = st.columns(3)

            with p_col1:
                display_label = (
                    "Phishing / Malicious"
                    if phishing_result["prediction"] == 1
                    else "Benign"
                )
                st.metric("Classification", display_label)
                if phishing_result["prediction"] == 1:
                    st.error(
                        "Classified as Phishing / Malicious using the saved "
                        "validation threshold."
                    )
                else:
                    st.success(
                        "Classified as Benign using the saved validation threshold."
                    )

            with p_col2:
                st.metric("Model 2 Score (Uncalibrated)", f"{phishing_result['score']:.4f}")
                st.progress(min(max(float(phishing_result["score"]), 0.0), 1.0))

            with p_col3:
                st.metric("Saved Decision Threshold", f"{phishing_result['threshold']:.4f}")
                st.caption("Validation-selected threshold (TREC6).")

            st.caption(
                f"⚠️ Disclaimer: {phishing_result['metadata'].get('disclaimer', SCORE_DISCLAIMER)} "
                "Do not interpret this score as a verified probability."
            )

            for ind in phishing_result.get("indicators", []):
                st.write(f"- {ind}")

        st.divider()

        # ------------------------------------------
        # 3. SECURITY ANALYSIS (HEURISTIC ANALYSIS)
        # ------------------------------------------
        st.subheader("3. Security Analysis (Heuristic Analysis)")
        st.caption(
            "Rule-based inspection of sender anomalies, brand impersonation, "
            "suspicious URLs, and structural security indicators."
        )
        st.metric("Total Security Warnings", warning_count)
        if risk_level == "High" or warning_count >= 3:
            st.error(
                f"Indicator Risk: {risk_level} ({risk_score}/100) — "
                f"{warning_count} security warning(s) detected."
            )
        elif risk_level == "Medium" or warning_count > 0:
            st.warning(
                f"Indicator Risk: {risk_level} ({risk_score}/100) — "
                f"{warning_count} security warning(s) detected."
            )
        else:
            st.success("No major URL, sender, or brand risk indicators detected.")

        # Sender, Brand & URL Details
        left_col, right_col = st.columns(2)

        with left_col:
            st.subheader("👤 Sender Analysis")
            st.write(f"**Display Name:** {sender_data['display_name'] or '(none)'}")
            st.write(
                f"**Email Address:** {sender_data['email_address'] or '(invalid/missing)'}"
            )
            st.write(f"**Domain:** {sender_data['domain'] or '(none)'}")

            if sender_data["indicators"]:
                for warning in sender_data["indicators"]:
                    st.warning(warning)
            else:
                st.success("No sender anomalies detected.")

            # ------------------------------------------
            # BRAND IMPERSONATION ANALYSIS
            # ------------------------------------------
            st.header("🏢 Brand Impersonation Analysis")

            if brand_data["matched_brands"]:
                st.write(
                    "**Brand names detected:**",
                    ", ".join(brand_data["matched_brands"]),
                )
                if brand_data["indicators"]:
                    for indicator in brand_data["indicators"]:
                        st.error("⚠️ " + indicator)
                else:
                    st.success(
                        "No brand/domain mismatch found "
                        "against the configured trusted-domain list."
                    )
            else:
                st.info(
                    "No configured brand names were detected "
                    "in the sender display name."
                )

        with right_col:
            st.subheader("🔗 URL Security Analysis")
            url_analyses = security_results["url_analysis"]
            if not url_analyses:
                st.info("No URLs detected in this email.")
            else:
                for idx, ua in enumerate(url_analyses, start=1):
                    with st.expander(
                        f"URL #{idx}: {ua['url']} (Risk: {ua['risk_score']}/100)",
                        expanded=True,
                    ):
                        st.write(f"**Domain / Host:** `{ua['domain']}`")
                        st.write(f"**Scheme:** `{ua['scheme']}`")
                        if ua["indicators"]:
                            for warning in ua["indicators"]:
                                st.warning(warning)
                        else:
                            st.success("No suspicious URL indicators detected.")


# --------------------------------------------------
# SCAN HISTORY SECTION
# --------------------------------------------------
if st.session_state.scan_history:
    st.divider()
    st.subheader("🕒 Recent Scan History")
    history_rows = []
    for item in st.session_state.scan_history:
        p_res = item.get("phishing_result")
        p_err = item.get("phishing_error")
        if p_res:
            phishing_label = (
                "Phishing / Malicious" if p_res["prediction"] == 1 else "Benign"
            )
            phishing_score = f"{p_res['score']:.4f}"
        elif p_err:
            phishing_label = "Error"
            phishing_score = "N/A"
        else:
            phishing_label = "N/A"
            phishing_score = "N/A"

        spam_label = item.get("ml_label") or ("Error" if item.get("spam_error") else "N/A")
        spam_score_val = item.get("spam_likelihood")
        spam_score_str = f"{spam_score_val:.2f}%" if spam_score_val is not None else "N/A"

        history_rows.append(
            {
                "Time": item["timestamp"],
                "Subject": item["subject"],
                "Sender": item["sender"],
                "Spam Model (Model 1)": spam_label,
                "Model 1 Score": spam_score_str,
                "MeAJOR Model (Model 2)": phishing_label,
                "Model 2 Score": phishing_score,
                "Indicator Risk": item["risk_level"],
                "Warnings": item["warning_count"],
            }
        )
    st.dataframe(pd.DataFrame(history_rows), width="stretch", hide_index=True)

