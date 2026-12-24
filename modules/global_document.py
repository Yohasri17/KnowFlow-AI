# modules/global_document.py
# The one built-in document (the app's own documentation) that every visitor can ask about.
#
# This repo is public, so the PDF is stored encrypted in data/global_document.enc.
# Only the secret key opens it, and the key lives in Streamlit's secrets, never on GitHub.
# To add, replace or remove the PDF: see manage_global_document.py

import re
from pathlib import Path

import pymupdf
import streamlit as st
from cryptography.fernet import Fernet, InvalidToken
from langchain_core.documents import Document

import config
from modules.vector_store import build_vector_store, search


def load_pdf_bytes():
    """Unlock the built-in PDF (server memory only). None if the file or the key is missing."""
    path = Path(config.GLOBAL_DOC_FILE)
    try:
        key = st.secrets["global_document"]["key"]
        return Fernet(key).decrypt(path.read_bytes())
    except (FileNotFoundError, KeyError, ValueError, InvalidToken):
        return None


def read_lines(pdf_bytes):
    """Read the PDF as a list of facts: one sentence or one table row each, with its section."""
    lines, section = [], ""
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf:
        for number, page in enumerate(pdf, start=1):
            # Collect the tables and the text around them, then sort by height on the page
            tables = page.find_tables().tables
            parts = [(table.bbox[1], table.extract()) for table in tables]
            for block in page.get_text("blocks"):
                box = pymupdf.Rect(block[:4])
                if not any(box.intersects(pymupdf.Rect(table.bbox)) for table in tables):
                    parts.append((block[1], " ".join(block[4].split())))

            for _, part in sorted(parts, key=lambda item: item[0]):
                if isinstance(part, str):
                    if re.fullmatch(r"\d+\. [A-Z].{0,75}", part):
                        section = part.split(". ", 1)[1]  # "7. Technology stack"
                        continue
                    texts = re.split(r"(?<=[.!?”]) (?=[A-Z])", part)
                else:
                    texts = table_rows(part)
                # Skip page headers and titles: they have no section yet, or do not end like a sentence
                lines += [{"text": text, "section": section, "page": number} for text in texts
                          if section and (": " in text or text[-1:] in ".!?”")]
    return lines


def table_rows(rows):
    """Turn a two-column table into lines like "File type: PDF only"."""
    rows = [[" ".join((cell or "").split()) for cell in row] for row in rows]
    if rows[1][0].startswith("1. "):  # two numbered lists side by side
        return [f"{title}: {steps}" for title, steps in zip(*rows[:2])]
    return [": ".join(cell for cell in row if cell) for row in rows[1:]]


def build_global_store(pdf_bytes, embedding_model):
    """Index the built-in PDF. It gets its own store, apart from every user's uploads."""
    # The label replaces the real file name, so the name never reaches the page
    return build_vector_store([
        Document(page_content=f"{line['section']}. {line['text']}",
                 metadata={"doc_name": config.GLOBAL_DOC_LABEL, **line})
        for line in read_lines(pdf_bytes)
    ], embedding_model)


APP = r"(it|this|(this |the )?(app|application|website|chatbot|demo|tool)|know ?flow( ai)?)"

# Questions about a whole topic get that section of the documentation.
# (words in the question, word in the section's heading, most lines to show)
TOPICS = [
    (r"\b(features?|capabilit\w+|functionalit\w+|functions)\b", "capabilities", 7),
    (r"\b(technolog\w+|tech|stack|frameworks?|librar\w+|built (with|using))\b", "stack", 11),
    (rf"\bhow (does|do|did) {APP} (work|function)|\bhow {APP} works?\b|\bworkflow\b"
     rf"|\bhow (to|do i|can i|should i) (use {APP}|(upload|add)\b)", "workflow", 4),
    (rf"\b{APP} (used|useful|good) for\b|\bwhat ((can|could|should) i|(can|does) {APP}) do\b|\buse ?cases?\b|\buseful\b|\bwhy (should|would) i\b", "cases", 5),
    (r"\b(limits|limitations?|restrictions?)\b", "limits", 8),
    (r"\barchitecture\b", "architecture", 5),
]

# Everyday words, and the words the documentation uses for the same thing
SAME_MEANING = {
    "llm": "language model qwen", "model": "qwen", "gpt": "qwen", "chatgpt": "third-party", "openai": "third-party",
    "embedding": "sentence minilm", "embeddings": "sentence minilm", "rag": "retrieval-augmented",
    "chunk": "splitter", "chunks": "splitter", "database": "faiss", "code": "app.py modules",
    "private": "third-party memory", "privacy": "third-party memory", "safe": "third-party memory",
    "secure": "third-party memory", "stored": "memory", "saved": "memory", "store": "memory",
    "word": "docx", "doc": "docx", "txt": "docx", "excel": "file type", "csv": "file type", "format": "file type",
    "formats": "file type", "types": "file type", "ocr": "scanned", "image": "scanned", "images": "scanned",
    "read": "extraction", "max": "up", "maximum": "up", "biggest": "size", "big": "size", "large": "size",
    "many": "count", "delete": "remove", "deleting": "remove", "remember": "history conversational",
    "long": "seconds", "slow": "seconds", "fast": "seconds", "speed": "seconds", "time": "seconds",
    "cost": "paid free", "price": "paid free", "free": "paid", "hosted": "hosting", "deployed": "hosting",
    "roadmap": "future enhancements", "future": "enhancements", "signin": "login", "account": "login",
    "hindi": "language english", "tamil": "language english", "languages": "language english",
    "accurate": "invented facts", "wrong": "invented", "hallucinate": "invented facts", "hallucination": "invented facts", "faiss": "cpu",
    "citations": "source", "references": "source", "tested": "testing",
}

# Words that say nothing about the topic of a question
COMMON_WORDS = set("""a about ai an and any app application are at be been by can could did do does explain file files for from get
give has have how i if in into is it its kind me much my of on or pdf pdfs please say should show
support supports tell that the there these this to type upload uploaded uploads use used uses using was website were
what when where which who whom why will with work works would you your""".split())


def roots(text):
    """The words of a text without endings, so "chunks" and "chunking" match "chunk"."""
    return {re.sub(r"(?<=\w{3})(ings?|ed|e?s)$", "", word) for word in re.findall(r"[a-z0-9]{2,}", text.lower())}


def search_global(store, question):
    """Find the lines of the built-in document that answer a question. [] = it is not in there."""
    lines = [store.docstore.search(key) for key in store.index_to_docstore_id.values()]
    question = question.lower()

    for pattern, heading, count in TOPICS:
        if re.search(pattern, question):
            section = [doc for doc in lines if heading in doc.metadata["section"].lower().split()]
            if section:
                return [(doc, 0.0) for doc in section[:count]]

    # The whole document is about KnowFlow AI, so its name does not help to find a line
    question = re.sub(r"\bknow ?flow( ai)?('s)?\b", "it", question)

    # Search by meaning, and move lines up that hold the exact words of the question
    asked = [word for word in re.findall(r"[a-z0-9]+", question) if word not in COMMON_WORDS]
    extra = " ".join(SAME_MEANING[word] for word in asked if word in SAME_MEANING)
    wanted = roots(" ".join(asked) + " " + extra)
    found = []
    for doc, score in search(store, f"{question} {extra}", k=len(lines)):
        matches = len(wanted & roots(doc.metadata["text"]))
        if matches or score < 0.7:  # a line that shares no word with the question is a guess
            found.append((score - 0.3 * min(matches, 3), matches, doc))
    found = sorted(found, key=lambda item: item[0])[:2]
    # The second line is only shown when it fits the question just as well
    return [(doc, rank) for rank, matches, doc in found
            if rank < min(1.15, found[0][0] + 0.1) and matches >= found[0][1]]


def first_lines(store, count=2):
    """The opening lines of the built-in document: what the application is."""
    return [(store.docstore.search(store.index_to_docstore_id[i]), 0.0) for i in range(count)]


def write_answer(results):
    """The found lines as an answer, in the documentation's own words, so nothing can be made up."""
    texts = [re.sub(r"^([^:]{2,60}): ", r"**\1:** ", doc.metadata["text"]) for doc, _ in results]
    if len(texts) > 1 and any(text.startswith("**") for text in texts):
        return "\n".join(f"- {text}" for text in texts)
    return " ".join(texts)
