# modules/embeddings.py
# Loads the embedding model that turns text into numbers (vectors).

from langchain_huggingface import HuggingFaceEmbeddings

import config


def get_embedding_model():
    """Return the sentence-transformers embedding model."""
    return HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)