# modules/prompts.py
# Builds the instructions + context we send to the LLM.

SYSTEM_PROMPT = (
    "You are KnowFlow AI, a helpful assistant that answers questions "
    "using ONLY the document excerpts provided. "
    "If the answer is not in the excerpts, reply exactly: "
    "\"I couldn't find this in the uploaded documents.\" "
    "Do not make up information. Keep answers short and clear."
)


def build_messages(question, results):
    """Build chat messages from the question and search results [(doc, score), ...]."""
    # Join the chunks into one context block, each labelled with its source
    context_parts = []
    for doc, score in results:
        label = f"[{doc.metadata['doc_name']}, page {doc.metadata['page']}]"
        context_parts.append(f"{label}\n{doc.page_content}")
    context = "\n\n".join(context_parts)

    user_message = f"Document excerpts:\n{context}\n\nQuestion: {question}"

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]