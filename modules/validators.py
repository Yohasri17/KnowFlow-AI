# modules/validators.py
# Checks uploaded files before processing. Returns (valid_files, errors).

import hashlib

import pymupdf

import config

MB = 1024 * 1024  # bytes in one megabyte


def validate_files(files):
    """files = [(file_name, file_bytes), ...]"""
    if len(files) > config.MAX_FILES:
        return [], [f"Please upload at most {config.MAX_FILES} PDFs at a time."]

    valid, errors = [], []
    seen = set()  # fingerprints of files we've already accepted
    total_size, total_pages = 0, 0

    for name, data in files:
        size = len(data)

        if not name.lower().endswith(".pdf"):
            errors.append(f"{name}: only PDF files are allowed.")
            continue
        if size == 0:
            errors.append(f"{name}: the file is empty.")
            continue
        if size > config.MAX_FILE_SIZE_MB * MB:
            errors.append(f"{name}: larger than {config.MAX_FILE_SIZE_MB} MB.")
            continue

        fingerprint = hashlib.md5(data).hexdigest()
        if fingerprint in seen:
            errors.append(f"{name}: duplicate file, skipped.")
            continue

        try:
            with pymupdf.open(stream=data, filetype="pdf") as pdf:
                page_count = pdf.page_count
                has_text = any(page.get_text().strip() for page in pdf)
        except Exception:
            errors.append(f"{name}: could not be read (corrupted PDF?).")
            continue

        if not has_text:
            errors.append(f"{name}: no selectable text (scanned PDFs aren't supported).")
            continue

        seen.add(fingerprint)
        total_size += size
        total_pages += page_count
        valid.append((name, data))

    if total_size > config.MAX_TOTAL_SIZE_MB * MB:
        return [], [f"All files together must be under {config.MAX_TOTAL_SIZE_MB} MB."]
    if total_pages > config.MAX_TOTAL_PAGES:
        return [], [f"All files together must be under {config.MAX_TOTAL_PAGES} pages."]

    return valid, errors