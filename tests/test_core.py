# tests/test_core.py
# Automated checks for the core modules. Run: python -m pytest -v

import pymupdf

import config
from modules.pdf_loader import load_pdf
from modules.chunking import chunk_pages
from modules.validators import validate_files


def make_pdf(text="Employees get 20 days of paid annual leave.", pages=1):
    """Create a small PDF in memory and return its bytes."""
    pdf = pymupdf.open()
    for _ in range(pages):
        page = pdf.new_page()
        page.insert_text((72, 72), text)
    data = pdf.tobytes()
    pdf.close()
    return data


def test_load_pdf_reads_text_and_page_numbers():
    pages = load_pdf(make_pdf(pages=2), "policy.pdf")
    assert len(pages) == 2
    assert pages[1]["page"] == 2
    assert "annual leave" in pages[0]["text"]


def test_chunks_respect_size_and_keep_labels():
    long_text = "word " * 1000  # 5,000 characters
    chunks = chunk_pages([{"doc_name": "a.pdf", "page": 3, "text": long_text}])
    assert len(chunks) > 1
    assert all(len(c.page_content) <= config.CHUNK_SIZE for c in chunks)
    assert chunks[0].metadata == {"doc_name": "a.pdf", "page": 3, "heading": ""}


def test_validator_accepts_good_pdf():
    valid, errors = validate_files([("ok.pdf", make_pdf())])
    assert len(valid) == 1
    assert errors == []


def test_validator_rejects_bad_files():
    pdf = make_pdf()
    valid, errors = validate_files([
        ("ok.pdf", pdf),
        ("copy.pdf", pdf),          # duplicate
        ("notes.txt", b"hello"),    # wrong type
        ("empty.pdf", b""),         # empty
        ("broken.pdf", b"junk"),    # corrupted
    ])
    assert [name for name, data in valid] == ["ok.pdf"]
    assert len(errors) == 4


def test_validator_rejects_too_many_files():
    files = [(f"{i}.pdf", make_pdf(text=f"doc {i}")) for i in range(config.MAX_FILES + 1)]
    valid, errors = validate_files(files)
    assert valid == []
    assert len(errors) == 1


def test_validator_rejects_pdf_without_text():
    pdf = pymupdf.open()
    pdf.new_page()  # blank page = like a scanned PDF
    data = pdf.tobytes()
    pdf.close()
    valid, errors = validate_files([("scan.pdf", data)])
    assert valid == []
    assert "no selectable text" in errors[0]