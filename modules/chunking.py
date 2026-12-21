# modules/chunking.py
# Splits page text into small overlapping chunks.

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

import config


def chunk_pages(pages):
    """Turn a list of pages into a list of LangChain Document chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )

    # Wrap each page as a Document, keeping its file name and page number
    documents = []
    for page in pages:
        documents.append(Document(
            page_content=page["text"],
            metadata={"doc_name": page["doc_name"], "page": page["page"]},
        ))

    # Cut every Document into chunks (metadata is copied to each chunk)
    return splitter.split_documents(documents)