# modules/pdf_loader.py
# Reads a PDF and returns its text, one item per page.

import pymupdf


def load_pdf(file_bytes, file_name):
    """Return a list of pages: [{"doc_name", "page", "text"}, ...]"""
    pages = []

    # Open the PDF straight from memory (no need to save it to disk)
    with pymupdf.open(stream=file_bytes, filetype="pdf") as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text().strip()
            if text:  # skip blank pages
                pages.append({
                    "doc_name": file_name,
                    "page": page_number,
                    "text": text,
                })

    return pages