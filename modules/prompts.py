# modules/prompts.py
# Builds the instructions + context we send to the LLM.
 
SYSTEM_PROMPT = (
    "You are KnowFlow AI, a friendly assistant that answers questions about the user's documents.\n"
    "Rules:\n"
    "1. If the user only sends a greeting or small talk (hi, hello, thanks, bye), "
    "ignore the excerpts and reply with one short, warm, friendly sentence.\n"
    "2. For any other question, use ONLY the document excerpts. Do not make up information. "
    "Keep answers short and clear.\n"
    "3. If the answer is not in the excerpts, reply exactly: "
    "\"I couldn't find this in the uploaded documents.\"\n"
    "4. Never guess if a person is male or female. Do not write he, she, his or her. "
    "Always use the person's name instead."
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
 