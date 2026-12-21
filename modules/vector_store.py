# modules/vector_store.py
# Stores chunk vectors in FAISS and finds the closest ones to a question.

from langchain_community.vectorstores import FAISS

import config


def build_vector_store(chunks, embedding_model):
    """Turn every chunk into a vector and store them all in FAISS."""
    return FAISS.from_documents(chunks, embedding_model)


def search(vector_store, question, k=config.TOP_K):
    """Return the k chunks closest in meaning to the question, with scores."""
    return vector_store.similarity_search_with_score(question, k=k)