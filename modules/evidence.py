# modules/evidence.py
# Finds the parts of the uploaded PDFs that answer a question: first chunks, then single sentences.

import math
import re

from modules.questions import root, topic_words
from modules.vector_store import search


def words_in(text):
    """The word roots of a text. An address counts as "email", a long number as "phone"."""
    words = {root(word) for word in re.findall(r"[a-z0-9]+", text.lower())}
    if "@" in text:
        words |= {"email", "contact"}
    if re.search(r"\+?\d[\d -]{8,}\d", text):
        words |= {root("phone"), root("mobile"), "contact", "number"}
    return words


# Everyday words, and words that documents often use for the same thing
SAME_MEANING = {
    "teaches": "instructor", "teacher": "instructor", "professor": "instructor", "studied": "education university",
    "study": "education university", "college": "university", "degree": "education university",
    "company": "experience present", "employer": "experience present", "job": "experience present",
    "internship": "intern", "timing": "hours", "timings": "hours", "cost": "price fee", "price": "cost fee",
    "late": "delay", "phone": "number", "call": "phone", "change": "replace", "heavy": "weight", "size": "up",
    "ends": "end period", "end": "period", "begin": "start", "quit": "leaving notice", "resign": "leaving notice",
    "dog": "pet", "cat": "pet", "broken": "repairs", "fix": "repairs", "salary": "pay", "vacation": "leave",
    "cancel": "ending notice", "shifting": "moving", "refund": "cancelled returned", "child": "children",
}


def expected(question):
    """What kind of answer the question asks for: a name, a date or a number (as a search pattern)."""
    question = question.lower()
    if re.match(r"who\b", question):
        return r"\b(Mr|Ms|Mrs|Dr|King|Queen|President)\.? |(?<!^)\b[A-Z][a-z]+ [A-Z][a-z]+"
    if re.match(r"when\b|(what|which) (date|day|time)\b", question):
        return r"\d|\b(Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day"
    if re.search(r"\bhow (many|much|long|old|big|heavy|often)\b", question):
        return r"\d"
    return None


ASKS_CONTACT = {root(word) for word in ("email", "contact", "phone", "mobile", "number", "call", "reach", "linkedin", "github", "link")}


def is_private(question, sentence):
    """A line with an email address is only shown to someone who asks for contact details."""
    return "@" in sentence and not topic_words(question) & ASKS_CONTACT


# "she from", "from which state", "where does yoha live", "is he from chennai", "location"
WHO = r"(?P<who>he|she|they|the person|[a-z]+(?: [a-z]+)?)"
WHERE = r"(?P<area>state|city|country|place|town)"
ASKS_PLACE = [re.compile(pattern) for pattern in (
    rf"{WHO}(?: is)? from(?: where| (?:which|what) {WHERE})?",
    rf"(?:from )?where(?: is| does| do)? {WHO}(?: is)?(?: from| based| located| live| lives| stay| living| staying| come from)?(?: in| at)?",
    rf"(?:from |in )?(?:which|what) {WHERE}(?:(?: is| does)? {WHO}(?: is)?(?: from| in| live in| lives in| based in| belong to)?)?",
    rf"(?:is|are) {WHO} (?:from|in|based in|living in) (?P<guess>[a-z ]+)",
    r"(?:what is )?(?:(?:his|her|their) )?(?:current )?(?:location|hometown|home town|native place|native)",
)]


def find_place(question, store):
    """Where the person of an uploaded resume is from: [(sentence, chunk), ...], or [] for other questions."""
    question = re.sub(r"\s+", " ", question.lower()).strip(" .,!?")
    asked = next((match for match in (pattern.fullmatch(question) for pattern in ASKS_PLACE) if match), None)
    parts = asked.groupdict() if asked else {}
    who = parts.get("who")
    found = []
    for doc in store.docstore._dict.values():
        text = doc.page_content[:600]
        contact = next((line for line in text.split("\n") if "@" in line or re.search(r"\+\d[\d -]{8,}", line)), "")
        lines = text[:text.find(contact) + len(contact)].split("\n") if contact else []
        pieces = [piece.strip() for line in lines for piece in re.split(r"[|•·]", line)]
        place = next((p for p in pieces if re.fullmatch(r"[A-Z][A-Za-z.]+(?: [A-Z][a-z]+)*(?:, [A-Z][A-Za-z.]+(?: [A-Z][a-z]+)*)+", p)), None)
        name = lines[0].strip().title() if lines else ""
        if doc.metadata["page"] != 1 or not place or not 1 <= len(name.split()) <= 4:
            continue  # only the top of a resume has a name, a place and contact details together
        if asked:
            if who and who not in ("he", "she", "they", "the person") and who.split()[0] not in name.lower():
                continue
            guess = (parts.get("guess") or "").strip()
            sure = "Yes. " if guess and guess in place.lower() else ""
            more = " The document does not name the state." if parts.get("area") == "state" and place.count(",") < 2 else ""
        elif question in [part.lower() for part in [place, *place.split(", ")]]:  # only "chennai?"
            sure, more = "Yes. ", ""
        else:
            continue
        found.append((f"{sure}{name}'s location in the document is {place}.{more}", doc))
    return found


def can_answer(question, sentence):
    """False when the sentence is the wrong kind: no name for "who", or only a contact line."""
    wanted = expected(question)
    if wanted and not re.search(wanted, sentence):
        return False
    return not is_private(question, sentence)


def vocabulary(store):
    """Every word in the uploaded PDFs, to correct spelling mistakes with."""
    text = " ".join(doc.page_content for doc in store.docstore._dict.values())
    return set(re.findall(r"[a-z]{4,}", text.lower()))


def search_uploads(store, question, count):
    """Rank chunks by meaning AND by the exact words of the question. Rare words count most."""
    results = search(store, question, k=min(60, store.index.ntotal))
    extra = " ".join(SAME_MEANING.get(word, "") for word in re.findall(r"[a-z]+", question.lower()))
    words = topic_words(f"{question} {extra}")
    wanted = expected(question)
    texts = [words_in(doc.page_content) for doc, _ in results]
    weight = {word: math.log(1 + len(texts) / (1 + sum(word in text for text in texts))) for word in words}
    total = sum(weight.values()) or 1

    def rank(position):
        found = sum(weight[word] for word in words & texts[position]) / total
        kind = 0.2 * bool(wanted and re.search(wanted, results[position][0].page_content))
        return results[position][1] - 0.8 * found - kind

    best = sorted(range(len(results)), key=rank)[:count]
    return [(results[i][0], rank(i)) for i in best]


def split_sentences(chunk):
    """The sentences and list lines of a chunk, without its heading."""
    heading = chunk.metadata.get("heading", "")
    text = chunk.page_content.removeprefix(heading).strip()
    lines = []
    for line in text.split("\n"):
        before = lines[-1] if lines else ""
        wrapped = before and (line[:1].islower() or (len(before) >= 60 and before[-1] not in ".!?:"))
        if wrapped and not re.match(r"[-•*]|[A-Z][\w /-]{0,40}:|\d+\.", line):
            lines[-1] += f" {line}"
        else:
            lines.append(line)
    pieces = [piece.strip(" -•*") for line in lines for piece in re.split(r"(?<!\bMr\.)(?<!\bMs\.)(?<!\bDr\.)(?<!\bRs\.)(?<!\bNo\.)(?<=[a-z\d)][.!?]) (?=[A-Z])", line)]
    return [piece for piece in pieces if piece] or ([heading] if heading else [])


def best_sentences(store, question, results):
    """Sentences of the found chunks, best first: [(score, share of the words found, sentence, chunk), ...]. Lower is better."""
    words = topic_words(question)
    extra = {root(new) for word in re.findall(r"[a-z]+", question.lower()) for new in SAME_MEANING.get(word, "").split()}
    wanted = expected(question)
    # "bees" says little in a text about bees: words that are in many chunks count less
    texts = [words_in(doc.page_content) for doc in store.docstore._dict.values()]
    weight = {word: math.log(1.1 + len(texts) / (1 + sum(word in text for text in texts))) for word in words}
    total = sum(weight.values()) or 1
    rows = [(sentence, doc) for doc, _ in results for sentence in split_sentences(doc)]
    if not rows:
        return []
    model = store.embedding_function
    asked = model.embed_query(question)
    vectors = model.embed_documents([f"{doc.metadata.get('heading', '')}: {sentence}" for sentence, doc in rows])
    scored = []
    for (sentence, doc), vector in zip(rows, vectors):
        distance = 2 - 2 * sum(a * b for a, b in zip(asked, vector))
        inside = words_in(sentence)
        near = words_in(doc.metadata.get("heading", ""))
        found = sum(weight[word] for word in words & inside) + 0.7 * sum(weight[word] for word in (words & near) - inside)
        share = found / total
        score = distance - 0.8 * share - 0.25 * bool(extra & (inside | near))
        score -= 0.2 * bool(wanted and re.search(wanted, sentence))
        scored.append((score, max(share, 0.4 * bool(extra & (inside | near))), sentence, doc))
    scored.sort(key=lambda row: row[0])
    seen, unique = set(), []
    for row in scored:  # neighbouring chunks share some text
        if row[2].strip(".") not in seen:
            seen.add(row[2].strip("."))
            unique.append(row)
    return unique


def with_next(sentence, chunk):
    """The sentence and the one after it: "Bees are in danger. The main reasons are pesticides..." """
    sentences = split_sentences(chunk)
    position = sentences.index(sentence)
    return sentences[position:position + 2]


def named_section(store, question):
    """The whole section when the question is just its heading, like "projects?" or "sick leave"."""
    if re.match(r"(who|when)\b", question.lower()):
        return []  # asks for one name or date, not for a whole section
    sides = re.split(r"\s+(?:and|&)\s+", question)
    if len(sides) > 1:  # "rent and deposit?"
        both = [named_section(store, side) for side in sides]
        if all(both):
            return [doc for section in both for doc in section]
    words = topic_words(question)
    chunks = [store.docstore.search(key) for key in store.index_to_docstore_id.values()]
    found = [doc for doc in chunks if words and words <= words_in(doc.metadata.get("heading", ""))]
    sections = {(doc.metadata["doc_name"], doc.metadata["heading"]) for doc in found}
    if len(sections) == 1 and sum(len(doc.page_content) for doc in found) <= 1000:
        return found
    return []
