# modules/llm.py
# Loads the open-source LLM and generates answers.

from transformers import pipeline

import config


def get_llm():
    """Load the text-generation model (downloads ~1 GB the first time)."""
    return pipeline("text-generation", model=config.LLM_MODEL)


def generate_answer(llm, messages):
    """Send chat messages to the LLM and return only its reply text."""
    output = llm(
        messages,
        max_new_tokens=config.MAX_NEW_TOKENS,
        do_sample=False,  # same question -> same answer (no randomness)
    )
    # output holds the whole conversation; the last message is the AI's reply
    return output[0]["generated_text"][-1]["content"].strip()