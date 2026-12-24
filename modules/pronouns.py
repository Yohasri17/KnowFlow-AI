# modules/pronouns.py
# Our small LLM guesses "he" or "she". This corrects its answer, also while it is being written.

import re

import config

PRONOUN = r"he|she|him|her|his|hers|himself|herself"
SHE = {"he": "she", "him": "her", "his": "her", "himself": "herself"}
# After "her", these words show that it means "to her", not "her skills"
NOT_OWNED = r"(?:\s+(?:a|an|the|and|or|as|at|by|for|from|in|on|to|with|when|while|because|is|was|has)\b|\s*(?:[^\w\s]|$))"


def person_in(question, excerpts):
    """The name in questions like "who is ravi" or "ravi's skills", if the PDF has that name too."""
    match = re.search(r"\b(?:who(?: is|'s|s)|about)((?: \w+){1,2})|\b(\w+)'s\b", question, re.IGNORECASE)
    words = (match.group(1) or match.group(2)).lower().split() if match else []
    if words and words[0] in ("the", "this", "that", "these", "a", "an", "my", "your", "our"):
        return None  # "about the policy" is not a person
    excerpts = re.sub(r"\S*[@/]\S*", " ", excerpts)  # without email addresses and links
    # A name is always written with a capital letter in the PDF
    names = [word.title() for word in words
             if re.search(rf"\b{word}", excerpts, re.IGNORECASE) and not re.search(rf"\b{word}\b", excerpts)]
    return " ".join(names) or None


def fix_pronouns(answer, question, excerpts):
    """Use "she" for people listed in config.USES_SHE. For others, only a pronoun the PDF uses itself."""
    name = person_in(question, excerpts)
    about = (name or excerpts).lower()
    is_she = any(person in about for person in config.USES_SHE)
    in_pdf = set(re.findall(rf"\b(?:{PRONOUN})\b", excerpts.lower()))
    pdf_says_he = bool(in_pdf & {"he", "him", "his", "himself"})
    pdf_says_she = bool(in_pdf & {"she", "her", "hers", "herself"})
    pdf_text = " ".join(excerpts.lower().split())

    def swap(match):
        word = match.group()
        low = word.lower()
        male = low in SHE
        # Words copied from the PDF stay as they are
        before = re.search(r"\S*\s*$", answer[:match.start()]).group()
        after = re.match(r"\s*\S*", answer[match.end():]).group()
        if " ".join((before + word + after).lower().split()) in pdf_text and before.strip() and after.strip():
            return word
        if is_she:
            new = SHE.get(low, low)
            if low == "his" and re.match(r"\s*(?:[^\w\s]|$)", answer[match.end():]):
                new = "hers"  # "the idea was his."
        elif pdf_says_he if male else pdf_says_she:
            return word
        else:  # the PDF does not say, so repeat the name
            new = name or "the person"
            if low in ("his", "hers") or (low == "her" and not re.match(NOT_OWNED, answer[match.end():])):
                new += "'s"
        return new[0].upper() + new[1:] if word[0].isupper() else new

    return re.sub(rf"\b(?:{PRONOUN})\b", swap, answer, flags=re.IGNORECASE)


def fix_while_writing(text, question, excerpts):
    """The same for a half-written answer: a pronoun at the very end waits for the next word."""
    ready = re.sub(rf"\s*\b(?:{PRONOUN})\b(?:\s+\S*)?$", "", text, flags=re.IGNORECASE)
    return fix_pronouns(ready, question, excerpts)
