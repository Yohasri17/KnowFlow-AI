# modules/rag_pipeline.py
# Connects all modules into two simple jobs: build_index() and ask().

from modules.pdf_loader import load_pdf
from modules.chunking import chunk_pages
from modules.vector_store import build_vector_store, search
from modules.prompts import build_messages
from modules.llm import generate_answer

# Friendly replies for small talk (no PDF search, so no sources)
HELLO = "Hello! 👋 How can I help you with your documents today?"
THANKS = "You're welcome! 😊 Ask me anything else about your documents."
BYE = "Goodbye! 👋 Have a great day, and come back anytime."
SMALL_TALK = {
    "hi": HELLO, "hii": HELLO, "hiii": HELLO, "hello": HELLO, "hey": HELLO, "hi there": HELLO,
    "heyy": HELLO, "hey there": HELLO, "hello there": HELLO, "how are you": HELLO, "hi how are you": HELLO,
    "good morning": HELLO, "good afternoon": HELLO, "good evening": HELLO,
    "thanks": THANKS, "thank you": THANKS, "thank you so much": THANKS, "thank u": THANKS, "ty": THANKS,
    "bye": BYE, "bye bye": BYE, "goodbye": BYE, "good night": BYE, "see you": BYE,
}


def build_index(files, embedding_model):
    """files = [(file_name, file_bytes), ...]. Returns (vector_store, chunk_count)."""
    all_pages = []
    for file_name, file_bytes in files:
        all_pages.extend(load_pdf(file_bytes, file_name))

    chunks = chunk_pages(all_pages)
    vector_store = build_vector_store(chunks, embedding_model)
    return vector_store, len(chunks)


def ask(question, vector_store, load_llm, on_step, on_text):
    """Answer a question. Returns (answer_text, sources).

    on_step(message) is called when a new step starts, on_text(text) while the answer is written.
    """
    # Greetings get an instant reply, without searching the PDFs
    words = question.lower().strip(" .,!?")
    if words in SMALL_TALK:
        return SMALL_TALK[words], []

    on_step("Searching your documents")
    results = search(vector_store, question)

    on_step("Getting the AI model ready")
    llm = load_llm()

    pages = {(doc.metadata["doc_name"], doc.metadata["page"]) for doc, score in results}
    on_step(f"Reading {len(pages)} matching page(s)")
    messages = build_messages(question, results)
    answer = generate_answer(llm, messages, on_text)

    sources = []
    for doc, score in results:
        sources.append({
            "doc_name": doc.metadata["doc_name"],
            "page": doc.metadata["page"],
            "snippet": doc.page_content[:200],
            "score": round(float(score), 3),
        })

    return answer, sources
