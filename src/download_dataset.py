import os
import urllib.request
import tarfile

DATA_DIR = "data/raw"
os.makedirs(DATA_DIR, exist_ok=True)

datasets = {
    "easy_ham.tar.bz2": "https://spamassassin.apache.org/old/publiccorpus/20030228_easy_ham.tar.bz2",
    "spam.tar.bz2": "https://spamassassin.apache.org/old/publiccorpus/20030228_spam.tar.bz2",
}

for filename, url in datasets.items():
    filepath = os.path.join(DATA_DIR, filename)

    if not os.path.exists(filepath):
        print(f"Downloading {filename}...")
        urllib.request.urlretrieve(url, filepath)
    else:
        print(f"{filename} already exists.")

    print(f"Extracting {filename}...")
    with tarfile.open(filepath, "r:bz2") as archive:
        archive.extractall(
            path=DATA_DIR,
            filter="data"
        )

