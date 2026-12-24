# modules/prompts.py
# Builds the instructions + context we send to the LLM.

import re

# Greetings are answered in rag_pipeline.py, so the LLM only gets real questions.
# Our model is small: it follows a few short rules better than a long list.
NOT_FOUND = "I couldn't find this in the documents."
SYSTEM_PROMPT = (
    "You answer questions using the document excerpts you are given.\n"
    "Rules:\n"
    "1. Use only facts from the excerpts. Keep the answer short and clear.\n"
    "2. When you write about a person, use the person's name.\n"
    "3. If the excerpts do not contain the answer, reply: "
    f"\"{NOT_FOUND}\"\n"
    "4. If asked whether a person knows or has something, first look for that exact word "
    "in the excerpts. If the word is missing, use the reply from rule 3."
)


def neutral(question):
    """Swap he/she/his/her for "the person", because the LLM copies the words it reads."""
    question = re.sub(r"\b(his|her)\b(?=\s+\w)", "the person's", question, flags=re.IGNORECASE)
    return re.sub(r"\b(he|she|him|her|his|hers)\b", "the person", question, flags=re.IGNORECASE)


def build_messages(question, results):
    """Build chat messages from the question and search results [(doc, score), ...]."""
    # Join the chunks into one context block, each labelled with its source
    context_parts = []
    for doc, score in results:
        label = f"[{doc.metadata['doc_name']}, page {doc.metadata['page']}]"
        context_parts.append(f"{label}\n{doc.page_content}")
    context = "\n\n".join(context_parts)

    user_message = f"Document excerpts:\n{context}\n\nQuestion: {neutral(question)}"

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]
