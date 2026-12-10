import csv
import email
from email.header import decode_header
from html.parser import HTMLParser
import os
import re

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
OUTPUT_FILE = os.path.join(PROCESSED_DIR, "emails.csv")


class HTMLTextExtractor(HTMLParser):
    """Extract readable text from HTML email bodies."""

    def __init__(self):
        super().__init__()
        self.text = []
        self._skip = False

    def handle_starttag(self, tag, attrs):
        if tag.lower() in ("script", "style"):
            self._skip = True

    def handle_endtag(self, tag):
        if tag.lower() in ("script", "style"):
            self._skip = False
        elif tag.lower() in ("p", "br", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"):
            self.text.append(" ")

    def handle_data(self, data):
        if not self._skip:
            self.text.append(data)

    def get_text(self):
        return " ".join(self.text)


def html_to_text(html_content):
    parser = HTMLTextExtractor()
    parser.feed(html_content)
    parser.close()
    return parser.get_text()


def decode_subject(raw_subject):
    """Decode MIME-encoded email subjects into a UTF-8 string."""
    if not raw_subject:
        return ""

    decoded_parts = []
    for part, encoding in decode_header(raw_subject):
        if isinstance(part, bytes):
            charset = encoding or "utf-8"
            try:
                decoded_parts.append(part.decode(charset, errors="replace"))
            except LookupError:
                decoded_parts.append(part.decode("utf-8", errors="replace"))
        else:
            decoded_parts.append(str(part))

    return "".join(decoded_parts)


def _decode_payload(part):
    payload = part.get_payload(decode=True)
    if payload is None:
        return ""
    charset = part.get_content_charset() or "utf-8"
    try:
        return payload.decode(charset, errors="replace")
    except LookupError:
        return payload.decode("utf-8", errors="replace")


def extract_email(filepath):
    """Read a raw email file and extract subject, sender, and body."""
    with open(filepath, "rb") as f:
        msg = email.message_from_binary_file(f)

    subject = decode_subject(msg.get("Subject", ""))
    sender = decode_subject(msg.get("From", ""))

    plain_parts = []
    html_parts = []

    if msg.is_multipart():
        for part in msg.walk():
            content_type = part.get_content_type()
            disposition = str(part.get("Content-Disposition", "")).lower()
            if "attachment" in disposition:
                continue

            if content_type == "text/plain":
                plain_parts.append(_decode_payload(part))
            elif content_type == "text/html":
                html_parts.append(html_to_text(_decode_payload(part)))
    else:
        content_type = msg.get_content_type()
        decoded = _decode_payload(msg)
        if content_type == "text/html":
            html_parts.append(html_to_text(decoded))
        else:
            plain_parts.append(decoded)

    body = "\n".join(plain_parts).strip() if plain_parts else "\n".join(html_parts).strip()
    return subject, sender, body


def clean_text(text):
    """Normalize whitespace while preserving URLs, punctuation, and suspicious words."""
    if not text:
        return ""
    text = text.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def process_dataset():
    """Process raw email folders and write a structured CSV dataset."""
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    folders = [
        ("easy_ham", 0),
        ("spam", 1),
    ]

    records = []

    for folder_name, label in folders:
        folder_path = os.path.join(RAW_DIR, folder_name)
        if not os.path.isdir(folder_path):
            print(f"Folder not found: {folder_path}")
            continue

        print(f"Processing {folder_name} emails...")
        folder_count = 0

        for filename in sorted(os.listdir(folder_path)):
            filepath = os.path.join(folder_path, filename)
            if not os.path.isfile(filepath) or filename == "cmds":
                continue

            try:
                subject, sender, body = extract_email(filepath)
                subject = clean_text(subject)
                sender = clean_text(sender)
                body = clean_text(body)

                # Ignore completely empty emails
                if not subject and not body:
                    continue

                records.append({
                    "subject": subject,
                    "sender": sender,
                    "body": body,
                    "label": label,
                })
                folder_count += 1
            except Exception as error:
                print(f"Skipping {filename}: {error}")

        print(f"Extracted {folder_count} emails.")

    if not records:
        raise RuntimeError("No emails were extracted. Check dataset folders.")

    # Save structured CSV
    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as csvfile:
        fieldnames = ["subject", "sender", "body", "label"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print("\n====================================")
    print("EMAIL PREPROCESSING COMPLETED")
    print("====================================")
    print(f"Total emails: {len(records)}")
    print(f"Legitimate: {sum(r['label'] == 0 for r in records)}")
    print(f"Spam: {sum(r['label'] == 1 for r in records)}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    process_dataset()

