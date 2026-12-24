# manage_global_document.py
# For the app owner only. Run it on your own laptop:
#   python manage_global_document.py add path/to/file.pdf    (add or replace the PDF)
#   python manage_global_document.py remove                  (delete the PDF)
# Then commit data/global_document.enc and push.

import sys
import tomllib
from pathlib import Path

import pymupdf
from cryptography.fernet import Fernet

import config

SECRETS_FILE = Path(".streamlit/secrets.toml")


def get_key():
    """Read the secret key, or make one the first time."""
    text = SECRETS_FILE.read_text() if SECRETS_FILE.exists() else ""
    saved = tomllib.loads(text).get("global_document", {}).get("key")
    if saved:
        return saved
    key = Fernet.generate_key().decode()
    SECRETS_FILE.parent.mkdir(exist_ok=True)
    SECRETS_FILE.write_text(f'{text.rstrip()}\n\n[global_document]\nkey = "{key}"\n'.lstrip())
    print(f"Made a new secret key in {SECRETS_FILE}")
    return key


def add(pdf_path):
    data = Path(pdf_path).expanduser().read_bytes()
    with pymupdf.open(stream=data, filetype="pdf") as pdf:  # stops here if it isn't a real PDF
        if not any(page.get_text().strip() for page in pdf):
            sys.exit("This PDF has no selectable text.")
    target = Path(config.GLOBAL_DOC_FILE)
    target.parent.mkdir(exist_ok=True)
    target.write_bytes(Fernet(get_key()).encrypt(data))
    print(f"Saved the encrypted PDF to {target}")


def remove():
    Path(config.GLOBAL_DOC_FILE).unlink(missing_ok=True)
    print("Removed the built-in PDF.")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "add":
        add(sys.argv[2])
    elif sys.argv[1:] == ["remove"]:
        remove()
    else:
        sys.exit("Use: python manage_global_document.py add file.pdf   (or: remove)")
