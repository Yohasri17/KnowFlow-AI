# modules/chunking.py
# Splits page text into small chunks, one topic each. Small, exact chunks help our small LLM most.

import re

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

import config


def is_heading(line, next_line):
    """A short line without a full stop, like "3. Sick leave" or "WORK EXPERIENCE"."""
    return (len(line) <= 60 and next_line and re.match(r"\d*[.)]?\s*[A-Z]", line)
            and not re.search(r"[.,;:!?|@]\s*$|: ", line) and len(line.split()) <= 8
            and not re.match(r"[-•*]", line))


def find_headings(lines):
    """The numbers of the lines that are headings. A page uses one style: CAPITALS, "3. Title" or Title."""
    short = [i for i, line in enumerate(lines) if is_heading(line, "".join(lines[i + 1:i + 2]))]
    capitals = [i for i in short if lines[i].isupper()]
    numbered = [i for i in short if re.match(r"\d+[.)]?\s", lines[i])]
    for style in (numbered, capitals):
        if len(style) >= 2:
            return set(style) | set(capitals)
    return set(short)


def split_sections(text):
    """Cut a page at its headings: [(heading, text), ...]"""
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    headings = find_headings(lines)
    sections = [["", []]]
    for number, line in enumerate(lines):
        if number in headings:
            if not sections[-1][1] and len(sections[-1][0]) < 100:  # two headings in a row belong together
                sections[-1][0] = f"{sections[-1][0]} - {line}".strip(" -")
            else:
                sections.append([line, []])
        else:
            sections[-1][1].append(line)
    return [(heading, "\n".join(body)) for heading, body in sections if heading or body]


def chunk_pages(pages):
    """Turn a list of pages into a list of LangChain Document chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n- ", "\n• ", ". ", "\n", " ", ""],
        keep_separator=True,
    )
    chunks = []
    for page in pages:
        for heading, body in split_sections(page["text"]):
            for piece in splitter.split_text(body) or [""]:
                # Every piece keeps its heading, so it still says what it is about
                chunks.append(Document(
                    page_content=f"{heading}\n{piece.lstrip(' .')}".strip() if heading else piece.lstrip(' .'),
                    metadata={"doc_name": page["doc_name"], "page": page["page"], "heading": heading},
                ))
    return chunks
