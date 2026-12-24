# modules/rag_pipeline.py
# Connects all modules into two simple jobs: build_index() and ask().

import re

import config
from modules.pdf_loader import load_pdf
from modules.chunking import chunk_pages
from modules.global_document import first_lines, search_global, write_answer
from modules.evidence import (best_sentences, can_answer, find_place, is_private, named_section, search_uploads, split_sentences,
                              vocabulary, with_next)
from modules.questions import QUESTION_WORDS, expand, fix_spelling, root, split_questions, topic_words, VAGUE
from modules.vector_store import build_vector_store
from modules.pronouns import fix_pronouns, fix_while_writing
from modules.prompts import NOT_FOUND, build_messages
from modules.llm import generate_answer

# Friendly replies for small talk (no PDF search, so no sources)
HELLO = "Hello! 👋 How can I help you with your documents today?"
THANKS = "You're welcome! 😊 Ask me anything else about your documents."
BYE = "Goodbye! 👋 Have a great day, and come back anytime."
MORE = "What would you like to know? Ask me anything about your documents."
OKAY = "Okay! 👍 Let me know what you'd like to ask next."
ASSISTANT = ("I'm KnowFlow AI, an AI assistant. I answer questions from PDF documents and show the pages "
             "I used. Upload your own PDFs on the Documents page, or ask me how this application works.")
SMALL_TALK = {
    "hi": HELLO, "hii": HELLO, "hiii": HELLO, "hello": HELLO, "hey": HELLO, "hi there": HELLO,
    "heyy": HELLO, "hey there": HELLO, "hello there": HELLO, "how are you": HELLO, "hi how are you": HELLO,
    "good morning": HELLO, "good afternoon": HELLO, "good evening": HELLO,
    "thanks": THANKS, "thank you": THANKS, "thank you so much": THANKS, "thank u": THANKS, "ty": THANKS,
    "bye": BYE, "byee": BYE, "byr": BYE, "bye bye": BYE, "goodbye": BYE, "good night": BYE, "see you": BYE,
}

# Short reactions like "okay", "hmm okay", "cool, got it": there is no question to search for
REACTION = (r"(o+k+(a+y+|e+y*|i+e*)?|k+|h*m+|a+h+|o+h+|wo+w+|ye+s+|ye+a+h*|y[eu]p|ya+|no+|no+pe|nah|cool|great|nice|good|"
            r"super|perfect|awesome|amazing|excellent|fine|sure|right|alright|all right|correct|understood|done|"
            r"got it|i see|i understand|sounds good|good job|well done|very good|very nice|not now|nothing|lol|ha(ha)+)")
JUST_REACTING = re.compile(rf"{REACTION}( (and |then |so )?{REACTION})*( (then|bro|now|really))?")
JUST_THANKING = re.compile(rf"({REACTION} )+(thanks|thank you|thank u|thx|ty)( so much| a lot)?|thx|thanks a lot|many thanks")

GOING_ON = re.compile(rf"({REACTION} )*(and|then|so|next|what|huh|more|what else|and then|so what|anything else|tell me|tell me more|go on|continue)")

ASKS_ASSISTANT = re.compile(
    r"(hi |hey |hello )?(who|what|wat) (are|r) (you|u)( exactly)?|(introduce|tell me about|about) (you|yourself|your ?self)"
    r"|(are|r) (you|u) .*\b(ai|bot|chatbot|robot|human|real|person|assistant|chatgpt)"
    r"|what(?: is|'s|s) your name|your name|(what|wat) (can|do|does) (you|u) do|how (can|do) (you|u) (help|work)( me)?")

# Which source answers a question? With uploads, it is the uploads, unless the question is about the app.
ABOUT_APP = re.compile(r"\bknow ?flow\b|\bth(is|e) (app|application|website|web ?app|chatbot|demo|tool)\b"
                       r"|\b(app|application|built.?in|preloaded) (documentation|document|docs?)\b")
WHAT_IS_APP = re.compile(r"(what(?: is|'s|s)|tell me about|tell about|explain|describe|summari[sz]e|about|say about)? ?"
                         r"(know ?flow( ai)?|th(is|e) (app|application|website|chatbot|demo|tool))( about)?")
ASKS_BOTH = re.compile(r"\b(both (sources|documents|docs|the)|compare|comparison|versus|vs|difference between)\b")

# Broad questions match no single part of a PDF, so they are not searched like the others.
# We read the start of the documents instead, and ask the LLM a clearer question.
START = r"(please |can you |could you )?(say|tell|give|write|share|explain|describe|summari[sz]e|know)?( me| us)?"
FILLER = r"( an?| the| short| brief| quick| summary| overview| intro| introduction| of| about| on| more)*"
PERSON = r"( he| she| him| her| them| person|( his| her| their)( professional)? (profile|background|bio))"
WHOLE = r"( key points?| main points?| everything| all| it| this| (this |my |these |uploaded )*(documents?|docs?|pdfs?|files?|resumes?))"
MAIN_TOPICS = re.compile(r"(list |show |what are |give me )?(the |all )?(main |key |important )?topics( covered)?")
WHAT_ABOUT = re.compile(r"what(?: is|'s|s) (this|it)|what(?: is|'s|s| are) (this|it|these|the)( (documents?|pdfs?|files?))? about")
ABOUT_PERSON = re.compile(rf"what(?: is| does| do)? (?:he|she|they)(?: do| does| doing)?|{START}{FILLER}{PERSON}|who (is|are)( the)?{PERSON}|(his|her|their)( professional)? (profile|background|bio)")
ABOUT_DOCUMENT = re.compile(rf"{START}{FILLER}{WHOLE}|summary|summari[sz]e|overview")
WHO_IS = re.compile(r"who(?: is|'s|s) ([\w.]+(?: [\w.]+)?)")
ABOUT_NAME = re.compile(r"(?:tell|say|talk|explain)?(?: me| us)? ?about ([\w.]+(?: [\w.]+)?)")
BROAD_QUESTIONS = [  # (pattern, clearer question for the LLM)
    (ABOUT_PERSON, "Write a short summary of the person in 3 to 4 sentences: current role, experience, "
                   "main skills and interests. Do not write he or she."),
    (MAIN_TOPICS, "List the main topics of these excerpts as 3 to 6 short bullet points."),
    (WHAT_ABOUT, "What are these excerpts about? Answer in one or two sentences."),
    (ABOUT_DOCUMENT, "Write a short summary of the main points of these excerpts in 3 to 5 sentences."),
]


def build_index(files, embedding_model):
    """files = [(file_name, file_bytes), ...]. Returns (vector_store, chunk_count)."""
    all_pages = []
    for file_name, file_bytes in files:
        all_pages.extend(load_pdf(file_bytes, file_name))

    chunks = chunk_pages(all_pages)
    vector_store = build_vector_store(chunks, embedding_model)
    return vector_store, len(chunks)


def clean(question):
    """Lower case, single spaces, no punctuation at the ends: easier to compare."""
    return re.sub(r"\s+", " ", question.lower()).strip(" .,!?")


def choose_stores(question, user_store, global_store):
    """Decide which source answers. Returns (user_store or None, global_store or None).

    - No uploads: the built-in document.
    - Uploads: only the uploads, so the sources never mix.
    - The question is about KnowFlow AI or "this application": only the built-in document.
    - The question compares KnowFlow AI with something: both, in two separate parts.
    """
    if user_store is None or global_store is None:
        return user_store, global_store
    words = clean(question)
    if words in [clean(q) for q in config.SUGGESTED_QUESTIONS]:
        return None, global_store
    if ABOUT_APP.search(words):
        return (user_store if ASKS_BOTH.search(words) else None), global_store
    return user_store, None


def split_topics(question):
    """"Compare my leave policy with KnowFlow AI limits" -> ("my leave policy", "KnowFlow AI limits")."""
    parts = re.split(r"\b(?:compare|difference|between|with|and|versus|vs|to)\b", question, flags=re.IGNORECASE)
    parts = [part.strip(" .,?") for part in parts if part.strip(" .,?")]
    app = " ".join(part for part in parts if ABOUT_APP.search(part.lower()))
    mine = " ".join(part for part in parts if not ABOUT_APP.search(part.lower()))
    return mine or question, app or question


def first_chunks(store, size=2400):
    """The opening chunks of a store, taking turns between its documents, up to a total size."""
    chunks = [store.docstore.search(store.index_to_docstore_id[i]) for i in range(store.index.ntotal)]
    turns, seen = [], {}
    for position, doc in enumerate(chunks):
        name = doc.metadata["doc_name"]
        seen[name] = seen.get(name, 0) + 1
        turns.append((seen[name], position, doc))  # 1st chunk of every document, then every 2nd...
    turns.sort(key=lambda item: item[:2])
    picked, used = [], 0
    for turn, _, doc in turns:
        if turn > 1 and used + len(doc.page_content) > size:
            break
        picked.append((doc, 0.0))
        used += len(doc.page_content)
    return picked


def tidy(question, store):
    """Turn a quickly typed question into clear ones: "who meera? wht she do" -> ["who is meera"]."""
    question = fix_spelling(expand(question), vocabulary(store))
    parts, person = [], None
    split = split_questions(question)
    if any(topic_words(part) <= VAGUE and not broad_task(part, store) for part in split):
        split = [question]  # "when and where is the event": one part needs the other to make sense
    for part in split:
        part = re.sub(rf"^who (?!{QUESTION_WORDS}|has\b|have\b)(\w+)$", r"who is \1", part, flags=re.IGNORECASE)
        named = WHO_IS.fullmatch(clean(part))
        if named:
            person = named.group(1)
        elif person and ABOUT_PERSON.fullmatch(clean(part)):
            continue  # the answer to "who is meera" also says what she does
        elif person:
            part = re.sub(r"\b(he|she|him|her|they|them)\b", person, part, flags=re.IGNORECASE)
        parts.append(part)
    return parts


def broad_task(question, store):
    """Broad questions read the start of the documents. Returns a clearer question for the LLM, or None."""
    words = clean(question)
    for pattern, task in BROAD_QUESTIONS:
        if pattern.fullmatch(words) or pattern.fullmatch(" " + words):
            return task
    # "who is meera" and "about meera", when a document opens with that name, like a resume
    who = WHO_IS.fullmatch(words) or ABOUT_NAME.fullmatch(words)
    if who and any(who.group(1).split()[0] in doc.page_content[:40].lower()
                   for doc, _ in first_chunks(store, size=0)):
        return (f"Who is {who.group(1).title()}? Describe the role, experience and skills "
                "in 2 to 3 sentences. Do not write he or she.")
    return None


def answer_from_uploads(question, store, llm, on_step, on_text):
    """Answer one question from the uploaded PDFs. Returns (answer, chunks used)."""
    places = find_place(question, store)
    if places:  # "she from" or "chennai?": only the place, not the whole contact line
        return " ".join(text for text, _ in places), [(doc, 0.0) for _, doc in places]

    if re.fullmatch(r"(what are |give me |show )?(his |her |their |the )?contact( details?| info(rmation)?)?", clean(question)):
        for doc, _ in first_chunks(store):
            lines = [line for line in split_sentences(doc) if "@" in line]
            if lines:
                return as_text(lines[:1]), [(doc, 0.0)]

    task = broad_task(question, store)
    if task:
        results = first_chunks(store)
        answer = write(llm, task, question, results, on_step, on_text)
        return (answer, results) if answer != NOT_FOUND else (NOT_FOUND, [])

    section = named_section(store, question)
    if section:  # "projects?" or "sick leave": show that part of the PDF
        return as_text([text for doc in section for text in split_sentences(doc)]), [(doc, 0.0) for doc in section]

    results = search_uploads(store, question, config.TOP_K)
    sentences = [row for row in best_sentences(store, question, results) if not is_private(question, row[2])]
    if not sentences or (sentences[0][1] == 0 and sentences[0][0] > 1.45):
        return NOT_FOUND, []  # nothing in the PDFs is about this, so the LLM cannot make something up
    score, share, best, _ = sentences[0]
    explain = re.match(r"why\b|how\b(?! (many|much|long|old|big|heavy|often|far|tall))|what is .* for$|explain", question.lower())
    if share >= (0.9 if explain else 0.35) and score < 0.6 and can_answer(question, best):  # clearly the answer: quote it, word for word
        clear = [row for row in sentences[:2] if row[0] < score + 0.25]
        if explain:  # "Bees are in danger. The main reasons are ..."
            both = with_next(sentences[0][2], sentences[0][3])
            return as_text(both), [(sentences[0][3], 0.0)]
        clear.sort(key=lambda row: [doc.page_content for doc, _ in results].index(row[3].page_content))
        return as_text([row[2] for row in clear]), [(row[3], 0.0) for row in clear]
    answer = write(llm, question, question, results, on_step, on_text)
    answer, used = check(answer, question, sentences, vocabulary(store))
    if answer == NOT_FOUND:
        return NOT_FOUND, []
    return answer, ([(used, 0.0)] if used else results)


def as_text(sentences):
    """Quoted sentences as an answer: a list when there are many."""
    if len(sentences) > 2:
        return "\n".join(f"- {sentence}" for sentence in sentences)
    return " ".join(text if text[-1] in ".!?" else f"{text}." for text in sentences)


def fix_names(answer, excerpts):
    """Our small LLM drops the number of names like "3Pillar". Put it back when the PDF always has it."""
    for number, name in set(re.findall(r"\b(\d+)([A-Z][a-z]\w+)", excerpts)):
        if not re.search(rf"\b{name}\b", excerpts):
            answer = re.sub(rf"\b{name}\b", number + name, answer)
    return answer


def write(llm, llm_question, question, results, on_step, on_text):
    """Let the LLM write an answer from these chunks."""
    excerpts = " ".join(doc.page_content for doc, _ in results)
    writing = []

    def show(text):
        text = text.split("\n\nI couldn")[0]
        if len(text.split()) > 12:  # short answers are checked first, see check()
            on_text(fix_names(fix_while_writing(text, question, excerpts), excerpts))
        elif not writing:
            writing.append(True)
            on_step("Writing the answer")

    answer = generate_answer(llm, build_messages(llm_question, results), show)
    answer = fix_names(fix_pronouns(answer, question, excerpts), excerpts)
    # Sometimes the LLM adds the "not found" sentence after a good answer: keep the answer
    start = answer.split(NOT_FOUND.rstrip("."))[0].strip()
    if start != answer:
        return start if len(start.split()) >= 12 else NOT_FOUND
    return answer


def check(answer, question, sentences, words):
    """Compare the LLM's answer with the sentences that fit the question best.

    Returns (answer, chunk it came from or None). Our small LLM often picks a wrong number, or says
    yes, no or "not found" too quickly. Then the PDF's own sentence is the better answer.
    """
    score, share, sentence, chunk = sentences[0]
    if answer == NOT_FOUND:
        return NOT_FOUND, None
    # "Yes, it works with Alexa": no PDF has the word Alexa, so the LLM made this up
    known = {root(word) for word in words}
    if any(len(word) > 3 and word not in known and re.search(rf"\b{word}", answer.lower())
           for word in topic_words(question)):
        return NOT_FOUND, None
    short = re.sub(r"^(yes|no)\b[\s,.]*", "", answer, flags=re.IGNORECASE).strip(" .")
    if len(short.split()) > 12:
        return answer, None
    for _, _, text, doc in sentences:
        if short and re.search(rf"\b{re.escape(short.lower())}\b", text.lower()):
            return as_text([text]), doc  # show the whole sentence instead of only "10 days"
    if share and can_answer(question, sentence):
        return as_text([sentence]), chunk
    return answer, None


def find_lines(question, global_store):
    """Pick the lines of the built-in documentation that answer the question."""
    words = clean(question)
    if WHAT_IS_APP.fullmatch(words) or any(p.fullmatch(words) or p.fullmatch(" " + words) for p, _ in BROAD_QUESTIONS):
        return first_lines(global_store)
    return search_global(global_store, question)


def make_sources(results):
    """The document and page of each chunk, for the small labels under an answer."""
    return [{
        "doc_name": doc.metadata["doc_name"],
        "page": doc.metadata["page"],
        # Chats are saved in the browser, so never put the built-in document's text there
        "snippet": "" if doc.metadata["doc_name"] == config.GLOBAL_DOC_LABEL else doc.page_content[:200],
        "score": round(float(score), 3),
    } for doc, score in results]


def ask(question, vector_store, load_llm, on_step, on_text, load_global=None):
    """Answer a question. Returns (answer_text, sources).

    on_step(message) is called when a new step starts, on_text(text) while the answer is written.
    load_global() gives the built-in document's store. It is None when that document is off.
    """
    # Greetings get an instant reply, without searching the PDFs
    words = question.lower().strip(" .,!?")
    if words in SMALL_TALK:
        return SMALL_TALK[words], []
    spoken = " ".join(re.findall(r"\w+", words))  # without commas, dots and emojis
    if JUST_THANKING.fullmatch(spoken):
        return THANKS, []
    if not spoken or JUST_REACTING.fullmatch(spoken):
        return OKAY, []
    if GOING_ON.fullmatch(spoken):
        return MORE, []
    if ASKS_ASSISTANT.fullmatch(words):
        return ASSISTANT, []

    on_step("Searching your documents")
    global_store = load_global() if load_global else None
    user_store, global_store = choose_stores(expand(question), vector_store, global_store)

    # The documentation is quoted word for word. Our small LLM often says "Yes" when the
    # answer is no, so it only writes the answers about uploaded PDFs.
    app_question = question = expand(question)
    if user_store and global_store:
        question, app_question = split_topics(question)
    lines = find_lines(app_question, global_store) if global_store else []
    about_app = write_answer(lines) if lines else NOT_FOUND
    if not user_store:
        return about_app, make_sources(lines)

    on_step("Getting the AI model ready")
    llm = load_llm()
    on_step("Reading the best matches")
    parts = tidy(question, user_store)
    written, results = [], []
    for part in parts:
        before = "\n\n".join(written)
        # With the documentation in the answer too, both parts are shown when they are ready
        show = (lambda text: None) if global_store else (lambda text: on_text(f"{before}\n\n{text}".strip()))
        answer, used = answer_from_uploads(part, user_store, llm, on_step, show)
        if answer == NOT_FOUND and len(parts) > 1:
            answer = f"I couldn't find \"{part}\" in the documents."
        if answer not in written:
            written.append(answer)
        results += used
    answer = "\n\n".join(written)
    if global_store:  # both were asked for: two separate parts, so the sources never mix
        answer = f"**Your documents:** {answer}\n\n**{config.GLOBAL_DOC_LABEL}:**\n\n{about_app}"
    return answer, make_sources(results + lines)
