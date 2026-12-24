# modules/questions.py
# Makes quickly typed questions easier to search: short forms, spelling mistakes, two questions in one.

import difflib
import re

SHORT_FORMS = {
    "abt": "about", "wat": "what", "wht": "what", "whats": "what is", "wats": "what is", "wh": "what", "hw": "how",
    "whos": "who is", "wheres": "where is", "whens": "when is", "y": "why", "r": "are", "u": "you", "ur": "your",
    "n": "and", "nd": "and", "pls": "please", "plz": "please", "bcoz": "because", "bcz": "because", "diff": "difference",
    "exp": "experience", "edu": "education", "certs": "certifications", "cert": "certificate", "qual": "qualification",
    "tech": "technical", "lang": "language", "langs": "languages", "org": "organization", "dept": "department",
    "mgr": "manager", "emp": "employee", "sal": "salary", "amt": "amount", "acc": "account", "info": "information",
    "doc": "document", "docs": "documents", "max": "maximum", "min": "minimum", "no.": "number", "num": "number",
    "ph": "phone", "mob": "mobile", "mail": "email", "dob": "date of birth", "wfh": "work from home",
    "yrs": "years", "yr": "year", "hrs": "hours", "mins": "minutes", "tmrw": "tomorrow", "govt": "government",
}
# Words that say nothing about the topic of a question
COMMON_WORDS = set("""a about all also am an and any anything are as at be been but by can could did do does document documents
doing done each explain file for from get gets give given go goes got had has have he her hers him his how i id if in into is
it its just know let like list long make many me mean meaning much my need no not of off on one or our out pdf person
please say says shall she should show so some tell than that the their them then there these they thing this those to too
under up us use used uses very want was we were what when where whether which who whom whose why will with without would
yes you your""".split())
QUESTION_WORDS = r"what|which|who|whom|whose|when|where|why|how|is|are|does|do|did|can|could|will|should"


def expand(question):
    """Write short forms like "wht" and "exp" in full."""
    return re.sub(r"[\w.']+", lambda m: SHORT_FORMS.get(m.group().lower(), m.group()), question)


def fix_spelling(question, vocabulary):
    """Correct words that are nearly the same as a word in the documents ("certifcations")."""
    def fix(match):
        word = match.group().lower()
        if len(word) < 4 or word in COMMON_WORDS or word in vocabulary or root(word) in {root(w) for w in vocabulary}:
            return match.group()
        close = difflib.get_close_matches(word, vocabulary, n=1, cutoff=0.84)
        return close[0] if close and close[0][0] == word[0] else match.group()
    return re.sub(r"[A-Za-z]+", fix, question)


def split_questions(question):
    """ "who is meera? what does she do" -> two questions. At most 3."""
    parts = [part.strip(" .,;!") for part in re.split(r"\?+|\n", question)]
    parts = [piece for part in parts
             for piece in re.split(rf"(?:,|\band\b|&)+\s+(?=(?:{QUESTION_WORDS})\b)", part, flags=re.IGNORECASE)]
    parts = [part.strip(" .,;!") for part in parts if re.search(r"\w", part)]
    return parts if 1 < len(parts) <= 3 else [question]


def root(word):
    """A word without its ending, so "carried" matches "carry" and "batteries" matches "battery"."""
    word = re.sub(r"(ies|ied)$", "y", word) if len(word) > 4 else word
    return re.sub(r"(?<=\w{3})(ings?|ed|e?s|e)$", "", word)


# "wfh allowed? how many days": these words alone do not say what the second question is about
VAGUE = {"day", "tim", "hour", "month", "year", "number", "nam", "dat", "amount", "percent", "cost"}


def topic_words(text):
    """The roots of the words that carry the meaning."""
    return {root(word) for word in re.findall(r"[a-z0-9]+", text.lower()) if word not in COMMON_WORDS}
