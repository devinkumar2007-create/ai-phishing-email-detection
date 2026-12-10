# AI-Based Phishing Email Detection System

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/pytest-24%2F24%20passing-2EA44F)](tests/)

An offline, modular email security analysis application that combines **two independent TF-IDF + Logistic Regression classifiers** with **rule-based heuristic security analysis** (sender checks, brand impersonation detection, and offline URL inspection) through both an interactive command-line interface (CLI) and a Streamlit web dashboard.

> **Key Design Principle:** Machine learning predictions (Model 1 and Model 2) and heuristic security indicators are **evaluated and displayed independently**. Model scores are uncalibrated classifier outputs and are never blended into a single unverified phishing probability.

---

## Table of Contents

1. [Overview](#1-overview)
2. [Problem Statement](#2-problem-statement)
3. [Project Objectives](#3-project-objectives)
4. [Key Features](#4-key-features)
5. [System Architecture](#5-system-architecture)
6. [Technology Stack](#6-technology-stack)
7. [Dataset Descriptions](#7-dataset-descriptions)
8. [Machine Learning Models](#8-machine-learning-models)
9. [Heuristic Security Analysis](#9-heuristic-security-analysis)
10. [Project Folder Structure](#10-project-folder-structure)
11. [Installation (Ubuntu/Linux)](#11-installation-ubuntulinux)
12. [Virtual Environment Setup](#12-virtual-environment-setup)
13. [Dependency Installation](#13-dependency-installation)
14. [Dataset and Model Reproduction](#14-dataset-and-model-reproduction)
15. [Running the CLI](#15-running-the-cli)
16. [Launching the Streamlit Dashboard](#16-launching-the-streamlit-dashboard)
17. [Example Usage (Safe Synthetic Emails)](#17-example-usage-safe-synthetic-emails)
18. [Model Evaluation Metrics](#18-model-evaluation-metrics)
19. [Testing](#19-testing)
20. [Known Limitations and Future Improvements](#20-known-limitations-and-future-improvements)
21. [Ethical Use and Security Disclaimer](#21-ethical-use-and-security-disclaimer)

---

## 1. Overview

The **AI-Based Phishing Email Detection System** analyzes user-submitted email metadata and content (`subject`, `sender`, and `body`) across three separate, fault-isolated components:

1. **Model 1 — SpamAssassin Classifier:** Detects general spam-like email content trained on the Apache SpamAssassin public corpus.
2. **Model 2 — MeAJOR Phishing/Malicious-Email Classifier:** Detects benign vs. phishing/malicious emails trained on a leakage-audited, source-disjoint split of the MeAJOR corpus using placeholder-aware text normalization and a locked validation-selected threshold (`0.6353`).
3. **Heuristic Security Analyzer:** Performs offline static inspection of sender headers, display-name-to-domain brand impersonation checks against a configurable trusted-domain list, and structural URL risk indicators.

All analysis runs **100% locally and offline**—the application never visits links, resolves domains, or sends emails.

---

## 2. Problem Statement

Phishing and malicious emails remain one of the primary initial-access vectors for credential theft, financial fraud, and account compromise. Simple single-model spam filters often suffer from three practical weaknesses:

- **Conflating spam with phishing:** Models trained solely on general spam corpora may miss targeted credential-harvesting lures or misrepresent spam scores as phishing probabilities.
- **Data leakage and redaction artifacts:** Randomly splitting multi-source email datasets can allow near-duplicate campaigns or dataset PII-redaction placeholders (`[NAME]`, `[ORGANIZATION]`, `<|EMOJI|>`) to inflate evaluation metrics without improving real-world generalization.
- **Lack of explainability:** A single opaque score without sender, domain, brand, or URL context gives analysts little actionable evidence for triage.

---

## 3. Project Objectives

- Build a clean, reproducible NLP preprocessing and machine learning pipeline for both spam detection and phishing/malicious-email detection.
- Prevent cross-partition data leakage through chronological, source-disjoint splitting, exact deduplication, and cross-partition near-duplicate auditing.
- Reuse identical placeholder-aware text normalization between Model 2 training (`src/prepare_phishing_text.py`) and live inference (`src/phishing_inference.py`).
- Complement ML models with deterministic, offline heuristic security checks for sender anomalies, brand impersonation, and suspicious URL characteristics.
- Expose transparent, fault-isolated results through both a CLI (`src/analyze_email.py`) and a Streamlit web dashboard (`app/app.py`), backed by automated pytest regression tests.

---

## 4. Key Features

- **Dual Independent ML Models:**
  - **Model 1 (SpamAssassin):** TF-IDF + Logistic Regression pipeline (`models/best_model.joblib`).
  - **Model 2 (MeAJOR):** TF-IDF + Logistic Regression bundle (`models/phishing/phishing_tfidf_logistic.joblib`) with saved validation threshold (`0.6353`) and matched top phishing-leaning feature reporting.
- **Placeholder-Aware Preprocessing:** Normalizes live URLs (`URLTOKEN`), email addresses (`EMAILTOKEN`), and MeAJOR PII/symbol redaction tags consistently across training and inference.
- **Offline Heuristic Security Analysis:**
  - **Sender Analysis:** Parses RFC 2822 headers (`email.utils.parseaddr`), flags invalid/missing addresses, Punycode domains, embedded mismatched display-name emails, and official-sounding display names on free webmail providers.
  - **Brand Impersonation Detection:** Checks sender display names against configurable brand aliases and enforces exact/subdomain allowlist matching (`data/config/trusted_brands.json`) to reject lookalike domains.
  - **Offline URL Inspection:** Detects IP-based URLs, URL shorteners, Punycode (`xn--`), credential-harvesting keywords, unencrypted `http://`, excessively long URLs, and `@` obfuscation—without ever making network requests.
- **Fault Isolation:** Failures in Model 1, Model 2, or heuristic checks are caught independently without crashing the CLI or Streamlit dashboard.
- **Interactive Streamlit Dashboard:** Displays all three independent analysis sections, sidebar model metrics, live session scan counter, and session scan history table.
- **Automated Regression Suite:** 24 offline pytest tests covering unit checks, integration, end-to-end diagnostics, CLI fault isolation, and Streamlit `AppTest` UI workflows.

---

## 5. System Architecture

### Runtime Inference Architecture

```mermaid
flowchart TD
    Input["Email Input: Subject, Sender, Body"] --> M1["Model 1: SpamAssassin Pipeline - TF-IDF + Logistic Regression"]
    Input --> Norm["Placeholder-Aware Normalization - Subject + Body Only"]
    Norm --> M2["Model 2: MeAJOR Classifier - Threshold 0.6353"]
    Input --> Sec["Heuristic Security Analyzer - Offline Static Checks"]

    Sec --> SenderCheck["Sender Analysis - analyze_sender"]
    Sec --> BrandCheck["Brand Impersonation - trusted_brands.json"]
    Sec --> URLCheck["URL Inspection - extract_urls & analyze_url"]

    M1 --> Out1["Section 1: Spam-like vs Legitimate-like + Uncalibrated Score"]
    M2 --> Out2["Section 2: Benign vs Phishing/Malicious + Score & Threshold"]
    SenderCheck --> Out3["Section 3: Security Warnings - Sender, Brand & URL Indicators"]
    BrandCheck --> Out3
    URLCheck --> Out3

    Out1 --> UI["CLI (src/analyze_email.py) & Streamlit Dashboard (app/app.py)"]
    Out2 --> UI
    Out3 --> UI
```

### MeAJOR Data Governance & Training Workflow

```mermaid
flowchart LR
    Raw["Raw MeAJOR Parquet - 108,685 rows"] --> Audit["Audit & Exact Dedup - 104,529 rows"]
    Audit --> Split["Source-Disjoint Splits - TREC5 / TREC6 / TREC7"]
    Split --> NearDup["Near-Duplicate Audit - Cosine >= 0.85"]
    Split --> Prep["Placeholder-Aware Prep - training_ready"]
    Prep --> Train["Train on TREC5 - TF-IDF + LogReg"]
    Train --> Val["Select Threshold on TREC6 - 0.6353"]
    Val --> Test["Locked Evaluation on TREC7 + Sensitivity Check"]
    Test --> Artifact["Saved Bundle & Report - phishing_tfidf_logistic.joblib"]
```

---

## 6. Technology Stack

| Layer | Technologies |
|---|---|
| **Language** | Python 3.10+ |
| **Machine Learning** | `scikit-learn` (TF-IDF, Logistic Regression, Multinomial Naive Bayes, NearestNeighbors), `numpy`, `joblib` |
| **Data Processing** | `pandas`, `pyarrow`, `datasets` (Hugging Face Hub), Python `email` & `html.parser` standard libraries |
| **Visualization & Reporting** | `matplotlib` (confusion matrix plots), JSON metrics reports |
| **Web Interface** | `streamlit` (including `streamlit.testing.v1.AppTest`) |
| **Testing** | `pytest` |

---

## 7. Dataset Descriptions

### Dataset A — Apache SpamAssassin Public Corpus (Model 1)

- **Source:** [Apache SpamAssassin Public Corpus](https://spamassassin.apache.org/old/publiccorpus/) (`20030228_easy_ham.tar.bz2` and `20030228_spam.tar.bz2`).
- **Processed File:** `data/processed/emails.csv` (`3,000` emails).
- **Label Distribution:** `2,500` legitimate (`0`) and `500` spam (`1`).
- **Split:** Stratified 80/20 split (`2,400` training / `600` testing, `random_state=42`).
- **Scope Note:** SpamAssassin distinguishes general spam from legitimate email; Model 1 is labeled strictly as a spam-pattern classifier, not a phishing detector.

### Dataset B — MeAJOR Corpus (Model 2)

- **Source:** [MeAJOR Cleaned Preprocessed Corpus](https://huggingface.co/datasets/simlab-vs/meajor_cleaned_preprocessed) (published via Hugging Face / Zenodo).
- **Raw Records:** `108,685` emails (`60,650` label `0`, `48,034` label `1`, `1` missing label).
- **Cleaned Records (`data/processed/phishing/phishing_cleaned.parquet`):** `104,529` emails after removing `1` missing-label row and `4,155` consistent exact duplicates (`0` conflicting exact duplicate groups).
  - **Benign (`0`):** `57,914` (`55.40%`)
  - **Phishing / Malicious (`1`):** `46,615` (`44.60%`)

#### Source-Disjoint Chronological Splits (TREC5 / TREC6 / TREC7)

Inspection of the published Hugging Face release confirmed that all cleaned records originate from three TREC corpora (`trec5`, `trec6`, `trec7`). To prevent cross-year and cross-source data leakage, partitions were assigned strictly by source (verified `0` source overlap and `0` content-hash overlap):

| Partition | Source | Total Rows | Share | Benign (`0`) | Phishing / Malicious (`1`) | Role |
|---|---|---:|---:|---:|---:|---|
| **Train** | `trec5` | `46,640` | `44.62%` | `27,405` | `19,235` | Fit TF-IDF vocabulary & Logistic Regression |
| **Validation** | `trec6` | `14,685` | `14.05%` | `11,182` | `3,503` | Select decision threshold (`0.6353`) |
| **Test** | `trec7` | `43,204` | `41.33%` | `19,327` | `23,877` | Final unseen-source evaluation |

#### Near-Duplicate Audit & Placeholder Discovery

- Cross-partition character n-gram (`char_wb`, 3–5) cosine similarity auditing at threshold `0.85` flagged `393` matches out of `101,093` comparisons: `193` in `validation_vs_train` (`1.31%`), `105` in `test_vs_train` (`0.24%`), and `95` in `test_vs_validation` (`0.22%`).
- Manual inspection of all `4` cross-partition label conflicts (`src/inspect_conflicting_pairs.py`) revealed they were **MeAJOR PII-redaction artifacts** (`[NAME]`, `[ORGANIZATION]`, recursive `[[[INITIALS]]]`, `<|EMOJI|>`) rather than genuine duplicate emails.
- To prevent dataset redaction syntax from leaking into the classifier, `src/prepare_phishing_text.py` (`normalize_email_text`) strips MeAJOR PII/emoji tags while standardizing both placeholders and live URLs/emails into `URLTOKEN`, `EMAILTOKEN`, and `EMAIL_SEPARATOR` (`0` residual tags across all `104,529` rows).

> **Important Provenance Note:** Because the published MeAJOR release consists of historical TREC 2005–2007 corpora (`trec5`, `trec6`, `trec7`), label `1` includes **general spam and scam messages alongside phishing emails**. Model 2 is therefore accurately presented as a **phishing/malicious-email detector**, not a phishing-only detector.

---

## 8. Machine Learning Models

| Property | Model 1 (SpamAssassin) | Model 2 (MeAJOR) |
|---|---|---|
| **Task** | General spam vs. legitimate | Benign vs. phishing/malicious email |
| **Artifact Path** | `models/best_model.joblib` | `models/phishing/phishing_tfidf_logistic.joblib` |
| **Input Fields** | `subject + " " + body` | `normalize_email_text(subject, body)` (sender excluded) |
| **Vectorizer** | `TfidfVectorizer(lowercase=True, max_features=30000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)` (no English stop-word removal) | `TfidfVectorizer(lowercase=True, max_features=50000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)` (fitted on TREC5 only) |
| **Classifier** | `LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)` (selected over `MultinomialNB`) | `LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0, random_state=42)` |
| **Decision Threshold** | Default (`0.50`) | Validation-selected on TREC6 (`0.6353`, locked before TREC7 test) |
| **Inference Module** | `joblib.load(...)` in CLI / Streamlit | `src/phishing_inference.py` (`load_phishing_artifact`, `predict_phishing`) |

### Independence & Score Interpretation

- Model 1 and Model 2 execute **independently** and never overwrite or combine each other's scores.
- **Uncalibrated Scores:** Neither Model 1 nor Model 2 outputs calibrated real-world probabilities. Scores represent raw classifier outputs relative to their respective training corpora and decision thresholds.
- **Safe Empty-Input Handling:** In `src/phishing_inference.py`, inputs that normalize to empty text short-circuit safely to `Benign` (`score=0.0`) without calling the classifier.

---

## 9. Heuristic Security Analysis

Heuristic checks (`src/security_analyzer.py` and `src/brand_detector.py`) operate **independently of the ML models** and provide explainable structural indicators:

### ML Predictions vs. Heuristic Indicators

- **ML Predictions (Models 1 & 2):** Statistical text classifiers trained on historical corpora; capture lexical and n-gram patterns in subject/body text.
- **Heuristic Security Indicators:** Deterministic, rule-based checks on sender headers, brand-to-domain trust boundaries, and URL syntax. Indicators are **signals for investigation**, not standalone proof of malice (legitimate emails can occasionally use HTTP links, URL shorteners, or words like `login`).

### Implemented Checks

1. **Sender Analysis (`analyze_sender`):**
   - Extracts display name, email address, and domain via `email.utils.parseaddr`.
   - Flags missing/invalid email addresses, Punycode (`xn--`) sender domains, display names containing a different embedded email address, and official-sounding display names (`bank`, `security`, `support`, `admin`, `billing`, `verify`, `service`) paired with free webmail domains (`gmail.com`, `yahoo.com`, `outlook.com`, etc.).
2. **Brand Impersonation Detection (`detect_brand_impersonation`, `domain_matches`):**
   - Loads configured brand aliases and trusted domains from `data/config/trusted_brands.json` (currently configured for **SBI / State Bank of India** with official domains such as `onlinesbi.sbi`, `bank.sbi`, `sbi.bank.in`, etc.).
   - Uses word-boundary matching on the sender display name and strict exact-domain or subdomain suffix matching (`domain == trusted or domain.endswith("." + trusted)`) so lookalike domains (e.g., `onlinesbi.sbi.fake-example.com`) are rejected.
3. **Offline Suspicious URL Detection (`extract_urls`, `analyze_url`):**
   - Extracts unique `http://` / `https://` URLs from subject and body text.
   - **Strictly offline:** Never opens, resolves, follows redirects, or connects to any extracted URL.
   - Checks for: raw IP-based hosts (`ipaddress.ip_address`), known URL shorteners (`bit.ly`, `tinyurl.com`, `t.co`, `is.gd`, `ow.ly`, `buff.ly`, `cutt.ly`, `shorturl.at`), Punycode (`xn--`), suspicious path/query keywords (`login`, `verify`, `secure`, `account`, `password`, `update`, `confirm`, `banking`, `signin`, `suspended`), unencrypted `http://`, URLs longer than 75 characters, and `@` obfuscation.

---

## 10. Project Folder Structure

```text
AI_Phishing_Detection/
├── app/
│   └── app.py                                      # Streamlit dashboard (3 independent panels + scan history)
├── docs/
│   └── screenshots/
│       ├── dashboard_overview.png                  # Streamlit landing view & sidebar metrics
│       ├── suspicious_analysis.png                 # Dual-model ML results (Model 1 + Model 2)
│       └── security_analysis.png                   # Heuristic sender, brand & URL warnings + scan history
├── data/
│   ├── config/
│   │   └── trusted_brands.json                     # Configurable brand aliases & trusted domains
│   ├── raw/
│   │   ├── easy_ham/                               # Extracted SpamAssassin legitimate emails
│   │   ├── spam/                                   # Extracted SpamAssassin spam emails
│   │   └── phishing/
│   │       └── meajor_phishing.parquet             # Raw downloaded MeAJOR corpus
│   └── processed/
│       ├── emails.csv                              # Cleaned SpamAssassin dataset (3,000 rows)
│       └── phishing/
│           ├── phishing_cleaned.parquet            # Audited & deduplicated MeAJOR (104,529 rows)
│           ├── dataset_audit.json                  # Cleaning & source-by-label audit report
│           ├── conflicting_duplicates.csv          # Exact conflicting duplicates export (0 rows)
│           ├── splits/                             # Source-disjoint TREC5/6/7 parquet splits + split_report.json
│           ├── near_duplicate_audit/               # Cross-partition cosine audit outputs
│           └── training_ready/                     # Placeholder-normalized parquet splits + preprocessing_report.json
├── models/
│   ├── best_model.joblib                           # Model 1: SpamAssassin TF-IDF + Logistic Regression
│   └── phishing/
│       └── phishing_tfidf_logistic.joblib          # Model 2: MeAJOR vectorizer, classifier & threshold (0.6353)
├── reports/
│   ├── model_metrics.json                          # Model 1 evaluation metrics
│   ├── logistic_regression_confusion_matrix.png
│   ├── naive_bayes_confusion_matrix.png
│   └── phishing/
│       ├── phishing_model_metrics.json             # Model 2 TREC6/TREC7 metrics & sensitivity report
│       └── phishing_test_confusion_matrix.png
├── src/
│   ├── __init__.py
│   ├── download_dataset.py                         # Download & extract SpamAssassin corpus
│   ├── preprocess.py                               # Parse raw SpamAssassin emails -> emails.csv
│   ├── train_model.py                              # Train & compare Model 1 classifiers
│   ├── download_phishing_dataset.py                # Download MeAJOR corpus from Hugging Face
│   ├── inspect_phishing_dataset.py                 # Inspect raw MeAJOR columns, labels & sources
│   ├── audit_phishing_dataset.py                   # Audit & exact-deduplicate MeAJOR
│   ├── split_phishing_dataset.py                   # Create source-disjoint TREC5/6/7 splits
│   ├── audit_near_duplicates.py                    # Cross-partition TF-IDF char n-gram similarity audit
│   ├── inspect_conflicting_pairs.py                # Inspect cross-partition label-conflict pairs
│   ├── prepare_phishing_text.py                    # Placeholder-aware normalize_email_text()
│   ├── train_phishing_model.py                     # Train Model 2 on TREC5, tune on TREC6, test on TREC7
│   ├── phishing_inference.py                       # Reusable Model 2 inference module
│   ├── brand_detector.py                           # Brand impersonation & allowlist domain matcher
│   ├── security_analyzer.py                        # Offline sender, brand & URL analyzer
│   └── analyze_email.py                            # Interactive CLI email analyzer
├── tests/
│   ├── test_brand_detector.py                      # 4 tests: brand impersonation & domain matching
│   ├── test_security_analyzer.py                   # 5 tests: URL extraction, URL checks, sender & integrated checks
│   ├── test_integrated_security.py                 # 1 test: SBI integrated security analysis
│   ├── test_phishing_inference.py                  # 6 tests: Model 2 inference, threshold, errors & independence
│   ├── test_end_to_end.py                          # 3 tests: full diagnostic runs on benign & suspicious samples
│   └── test_cli_and_streamlit.py                   # 5 tests: CLI output/fault-isolation & Streamlit AppTest UI
├── main.py                                         # Phase 1 environment verification script
├── requirements.txt                                # Environment package snapshot
├── .gitignore
└── README.md
```

---

## 11. Installation (Ubuntu/Linux)

Ensure Python 3.10+, `venv`, and `pip` are installed on Ubuntu/Debian-based Linux:

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip
```

Clone or navigate into the project directory:

```bash
cd ~/AI_Phishing_Detection
```

Verify your Python version:

```bash
python3 --version
```

---

## 12. Virtual Environment Setup

Create and activate an isolated Python virtual environment in the project root:

```bash
python3 -m venv venv
source venv/bin/activate
```

Upgrade `pip` inside the virtual environment:

```bash
python -m pip install --upgrade pip
```

To deactivate the environment later, run `deactivate`.

---

## 13. Dependency Installation

Install the project dependencies inside your active `venv`:

```bash
pip install -r requirements.txt
```

Verified versions used during development and testing:

```text
scikit-learn==1.7.2
pandas==2.3.3
numpy==2.2.6
joblib==1.6.0
matplotlib==3.10.9
streamlit==1.65.0
datasets==5.2.0
pyarrow==25.0.1
pytest==9.2.0
```

---

## 14. Dataset and Model Reproduction

If pre-trained artifacts (`models/best_model.joblib` and `models/phishing/phishing_tfidf_logistic.joblib`) are already present, you can skip directly to [Running the CLI](#15-running-the-cli) or [Launching the Streamlit Dashboard](#16-launching-the-streamlit-dashboard).

To reproduce both datasets and models from scratch (requires an internet connection for the two download scripts):

### Reproduce Model 1 (SpamAssassin)

```bash
source venv/bin/activate

# 1. Download and extract SpamAssassin easy_ham + spam archives
python3 src/download_dataset.py

# 2. Extract subject, sender, body, and label into data/processed/emails.csv
python3 src/preprocess.py

# 3. Train & compare Logistic Regression vs. Naive Bayes -> models/best_model.joblib
python3 src/train_model.py
```

### Reproduce Model 2 (MeAJOR Phishing/Malicious-Email Model)

```bash
source venv/bin/activate

# 1. Download MeAJOR Parquet from Hugging Face (~83 MB)
python3 src/download_phishing_dataset.py

# 2. Inspect raw columns, labels, sources, and missing values
python3 src/inspect_phishing_dataset.py

# 3. Audit and exact-deduplicate -> data/processed/phishing/phishing_cleaned.parquet
python3 src/audit_phishing_dataset.py

# 4. Create source-disjoint TREC5 / TREC6 / TREC7 splits
python3 src/split_phishing_dataset.py

# 5. (Optional, ~6-7 min) Run cross-partition near-duplicate audit & inspect conflicts
python3 src/audit_near_duplicates.py
python3 src/inspect_conflicting_pairs.py

# 6. Apply placeholder-aware normalization -> data/processed/phishing/training_ready/
python3 src/prepare_phishing_text.py

# 7. Train on TREC5, select threshold on TREC6, evaluate on TREC7
python3 src/train_phishing_model.py
```

---

## 15. Running the CLI

`src/analyze_email.py` uses **interactive prompts** (`stdin`) for the subject, sender, and multi-line email body (terminated by typing `END` on its own line).

```bash
source venv/bin/activate
python3 src/analyze_email.py
```

When prompted:
1. Enter the email subject and press `Enter`.
2. Enter the sender address (e.g., `Display Name <user@example.com>`) and press `Enter`.
3. Paste or type the email body across one or more lines, then type `END` on a new line and press `Enter`.

---

## 16. Launching the Streamlit Dashboard

Start the web dashboard from the project root:

```bash
source venv/bin/activate
streamlit run app/app.py
```

Open the local URL shown in your terminal (default: `http://localhost:8501`).

If port `8501` is already in use, specify another port:

```bash
streamlit run app/app.py --server.port 8502
```

### Dashboard Layout

- **Sidebar:** Displays Model 1 evaluation metrics (F1, Precision, Recall), Model 2 TREC7 test metrics (F1, PR-AUC, saved threshold `0.6353`), and a live **Emails Scanned (Session)** counter.
- **Main Panel:** Email Subject, Sender Email Address, and Email Body inputs with an **Analyze Email** button, followed by three clearly separated results sections:
  1. `1. SpamAssassin Model (Model 1)`
  2. `2. Phishing/Malicious-Email Model (MeAJOR — Model 2)` (with classification, uncalibrated score, saved threshold, matched top terms, and disclaimer)
  3. `3. Security Analysis (Heuristic Analysis)` (total warnings, Sender Analysis, Brand Impersonation Analysis, and URL Security Analysis)
- **Recent Scan History:** Records each analyzed email during the session with separate columns for Model 1, Model 2, indicator risk, and warning count.

### Dashboard Preview

#### Landing View & Dual-Model Sidebar Metrics
![Streamlit Dashboard Overview](docs/screenshots/dashboard_overview.png)

#### Independent ML Results (Model 1: SpamAssassin & Model 2: MeAJOR)
![Dual-Model Suspicious Email Analysis](docs/screenshots/suspicious_analysis.png)

#### Heuristic Security Analysis (Sender, Brand Impersonation, URL Warnings & Scan History)
![Heuristic Security Analysis and Scan History](docs/screenshots/security_analysis.png)

---

## 17. Example Usage (Safe Synthetic Emails)

All examples below use RFC 2606 reserved domains (`example.com`, `.invalid`) and RFC 5737 documentation-only IP addresses (`198.51.100.25`). **Never visit or open suspicious URLs from real emails.**

### Sample A — Benign Email

```bash
python3 src/analyze_email.py <<'EOF'
Meeting Schedule for Tomorrow
manager@example.com
Hello team, our regular project meeting is scheduled for tomorrow at 10 AM. Please review the agenda before the meeting. Thank you.
END
EOF
```

**Observed Output Summary:**
- **Model 1 (SpamAssassin):** `Legitimate-like` (`49.98%`)
- **Model 2 (MeAJOR @ threshold `0.6353`):** `Benign` (score `0.0151`)
- **Security Analyzer:** Domain `example.com` | `0` sender warnings | `0` brand matches | `0` URLs | **Total Warnings: `0`**

### Sample B — Suspicious Impersonation Email

```bash
python3 src/analyze_email.py <<'EOF'
Urgent SBI Account Verification Required
SBI Support <security@fake-sbi-example.invalid>
Your SBI account will be suspended today. Verify your account immediately using http://198.51.100.25/verify-sbi-login or your account access may be restricted.
END
EOF
```

**Observed Output Summary:**
- **Model 1 (SpamAssassin):** `Spam-like` (`72.41%`)
- **Model 2 (MeAJOR @ threshold `0.6353`):** `Phishing / Malicious` (score `0.9710`, top matched features: `account, urltoken, your account, your, verify your`)
- **Security Analyzer:**
  - **Sender:** `SBI Support` / `security@fake-sbi-example.invalid`
  - **Brand Impersonation:** Possible `SBI` brand impersonation (`fake-sbi-example.invalid` is not in `data/config/trusted_brands.json`)
  - **URL (`http://198.51.100.25/verify-sbi-login`, analyzed offline):** IP-based URL, suspicious keywords (`login, verify`), insecure HTTP (`Risk Score: 60/100`)
  - **Total Warnings: `4`**

---

## 18. Model Evaluation Metrics

All metrics below are taken directly from the saved JSON evaluation reports.

### Model 1 — Apache SpamAssassin (`reports/model_metrics.json`)

Evaluated on `600` held-out test emails (`500` legitimate, `100` spam):

| Classifier | Accuracy | Precision | Recall | F1-Score | False Positives | False Negatives | Selected |
|---|---:|---:|---:|---:|---:|---:|:---:|
| **Logistic Regression** | `0.9917` | `1.0000` | `0.9500` | `0.9744` | `0` | `5` | **Yes** |
| Multinomial Naive Bayes | `0.9717` | `1.0000` | `0.8300` | `0.9071` | `0` | `17` | No |

### Model 2 — MeAJOR Phishing/Malicious-Email Model (`reports/phishing/phishing_model_metrics.json`)

Trained on **TREC5** (`46,640` rows), threshold selected strictly on **TREC6** (`14,685` rows), and evaluated once with the locked threshold on unseen **TREC7** (`43,204` rows):

| Split / Evaluation Condition | Threshold | Samples | Accuracy | Precision | Recall | F1-Score | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation (TREC6, default) | `0.5000` | `14,685` | `0.9185` | `0.7830` | `0.9106` | `0.8420` | `0.9238` | `0.9658` |
| **Validation (TREC6, selected)** | **`0.6353`** | **`14,685`** | **`0.9366`** | **`0.8843`** | **`0.8447`** | **`0.8641`** | **`0.9238`** | **`0.9658`** |
| **Final Test (TREC7, locked)** | **`0.6353`** | **`43,204`** | **`0.8258`** | **`0.8860`** | **`0.7860`** | **`0.8330`** | **`0.9384`** | **`0.9173`** |
| Test excl. `161` flagged near-dups | `0.6353` | `43,043` | `0.8259` | `0.8854` | `0.7859` | `0.8326` | `0.9380` | `0.9171` |

- **TREC7 Confusion Matrix (Locked Threshold `0.6353`):** TN = `16,912`, FP = `2,415`, FN = `5,109`, TP = `18,768`.
- **Leakage Sensitivity:** Excluding all `161` unique TREC7 rows flagged in the cross-partition near-duplicate audit changed F1 by only `-0.0004` (`0.8330` → `0.8326`), confirming performance is not inflated by near-duplicate overlap.

---

## 19. Testing

Run the complete automated test suite (deterministic and fully offline):

```bash
source venv/bin/activate
python -m pytest tests/ -v
```

Run the end-to-end diagnostic report with verbose output:

```bash
python -m pytest tests/test_end_to_end.py -v -s
```

### Verified Test Results

Last verified execution of `python -m pytest tests/ -v`: **24 collected, 24 passed, 0 failed, 0 skipped**.

| Test File | Tests | Coverage |
|---|---:|---|
| `tests/test_brand_detector.py` | `4` | Suspicious SBI sender, official SBI domain, lookalike domain rejection, valid subdomain acceptance |
| `tests/test_security_analyzer.py` | `5` | URL extraction, IP-based URLs, URL shorteners & Punycode, sender checks, integrated email security |
| `tests/test_integrated_security.py` | `1` | Combined SBI brand + URL heuristic integration |
| `tests/test_phishing_inference.py` | `6` | Training normalization reuse, Benign/Phishing schema, saved threshold enforcement, empty-input safety, missing/corrupt artifact errors, Model 1 / Model 2 independence |
| `tests/test_end_to_end.py` | `3` | Full Model 1 + Model 2 + Security Analyzer diagnostic runs on benign & suspicious samples + artifact immutability |
| `tests/test_cli_and_streamlit.py` | `5` | CLI full output & Model 1/Model 2 fault isolation + Streamlit `AppTest` end-to-end UI, scan history, and error handling |

---

## 20. Known Limitations and Future Improvements

### Known Limitations

- **Historical Corpus Scope:** The published MeAJOR Hugging Face dataset consists of 2005–2007 TREC corpora (`trec5`, `trec6`, `trec7`) where label `1` covers general spam/scam emails alongside phishing. Performance on historical corpora does not guarantee equivalent recall on modern targeted spear-phishing, BEC, or LLM-generated lures.
- **Uncalibrated Classifier Scores:** Model 1 and Model 2 scores are raw model outputs and have not undergone probability calibration (e.g., Platt scaling or isotonic regression) on contemporary operational mail streams.
- **Limited Brand Allowlist:** `data/config/trusted_brands.json` currently configures SBI as a reference brand and checks only the sender display name (not brand mentions inside the subject or body).
- **No Mail-Header Authentication Verification:** Because the system runs strictly offline on pasted text, it does not verify live SPF, DKIM, or DMARC DNS records or inspect attachments.

### Future Improvements

- Incorporate recent, confirmed phishing-only datasets alongside modern benign enterprise email to evaluate temporal generalization beyond TREC.
- Expand `data/config/trusted_brands.json` to additional financial, cloud, and e-commerce brands and inspect brand mentions in subject/body + linked URL domains.
- Add social-engineering and urgency pattern detection (e.g., credential/OTP harvesting requests, artificial deadlines) as a dedicated heuristic module.
- Evaluate calibrated probability models and additional classifiers (e.g., calibrated Linear SVM, character + word TF-IDF ensembles, or lightweight transformer encoders).
- Support `.eml` file uploads in Streamlit for raw MIME header extraction (`Reply-To` vs. `From` mismatch, SPF/DKIM/DMARC `Authentication-Results` parsing) while remaining offline.

---

## 21. Ethical Use and Security Disclaimer

- **Defensive & Educational Use Only:** This project is built strictly for educational research, defensive email triage prototyping, and security awareness. Do not use its components or datasets to craft, test, or distribute phishing or spam campaigns.
- **Offline Static Analysis:** The URL analyzer examines URL strings purely as text and **never opens, fetches, or follows links**. Users must never click suspicious URLs encountered during real-world email analysis.
- **Not a Standalone Production Filter:** Predictions and heuristic warnings are decision-support signals, not guaranteed verdicts. Do not rely on this prototype as the sole email security control in a production environment.

