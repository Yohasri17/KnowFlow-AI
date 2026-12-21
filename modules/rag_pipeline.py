# modules/rag_pipeline.py
# Connects all modules into two simple jobs: build_index() and ask().

from modules.pdf_loader import load_pdf
from modules.chunking import chunk_pages
from modules.vector_store import build_vector_store, search
from modules.prompts import build_messages
from modules.llm import generate_answer


def build_index(files, embedding_model):
    """files = [(file_name, file_bytes), ...]. Returns (vector_store, chunk_count)."""
    all_pages = []
    for file_name, file_bytes in files:
        all_pages.extend(load_pdf(file_bytes, file_name))

    chunks = chunk_pages(all_pages)
    vector_store = build_vector_store(chunks, embedding_model)
    return vector_store, len(chunks)


def ask(question, vector_store, llm):
    """Answer a question. Returns (answer_text, sources)."""
    results = search(vector_store, question)
    messages = build_messages(question, results)
    answer = generate_answer(llm, messages)

    sources = []
    for doc, score in results:
        sources.append({
            "doc_name": doc.metadata["doc_name"],
            "page": doc.metadata["page"],
            "snippet": doc.page_content[:200],
            "score": round(float(score), 3),
        })

    return answer, sources