# modules/rag_pipeline.py
# Connects all modules into two simple jobs: build_index() and ask().

import re

import config
from modules.pdf_loader import load_pdf
from modules.chunking import chunk_pages
from modules.global_document import first_lines, search_global, write_answer
from modules.vector_store import build_vector_store, search
from modules.pronouns import fix_pronouns, fix_while_writing
from modules.prompts import NOT_FOUND, build_messages
from modules.llm import generate_answer

# Friendly replies for small talk (no PDF search, so no sources)
HELLO = "Hello! 👋 How can I help you with your documents today?"
THANKS = "You're welcome! 😊 Ask me anything else about your documents."
BYE = "Goodbye! 👋 Have a great day, and come back anytime."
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
WHAT_ABOUT = re.compile(r"what(?: is|'s|s| are) (this|it|these|the)( (documents?|pdfs?|files?))? about")
ABOUT_PERSON = re.compile(rf"{START}{FILLER}{PERSON}|who (is|are)( the)?{PERSON}|(his|her|their)( professional)? (profile|background|bio)")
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
SHORT_WORDS = {"abt": "about", "exp": "experience", "edu": "education", "certs": "certifications"}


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


def first_chunks(store, count=4):
    """The opening chunks of a store, taking turns between its documents."""
    chunks = [store.docstore.search(store.index_to_docstore_id[i]) for i in range(store.index.ntotal)]
    turns, seen = [], {}
    for position, doc in enumerate(chunks):
        name = doc.metadata["doc_name"]
        seen[name] = seen.get(name, 0) + 1
        turns.append((seen[name], position, doc))  # 1st chunk of every document, then every 2nd...
    turns.sort(key=lambda item: item[:2])
    return [(doc, 0.0) for _, _, doc in turns[:max(count, len(seen))]]


def find_chunks(question, user_store):
    """Pick the chunks of the user's PDFs to read. Returns (chunks, question for the LLM)."""
    words = clean(question)
    for pattern, task in BROAD_QUESTIONS:
        if pattern.fullmatch(words) or pattern.fullmatch(" " + words):
            return first_chunks(user_store), task

    results = search(user_store, question)
    who = WHO_IS.fullmatch(words)
    about = ABOUT_NAME.fullmatch(words)
    if about and any(about.group(1) in doc.page_content[:60].lower() for doc, _ in first_chunks(user_store)):
        who = about  # a PDF that opens with this name, like a resume
    if who:
        text = " ".join(doc.page_content.lower() for doc, _ in results)
        if not any(part in text for part in who.group(1).split() if len(part) > 2):
            return [], question  # this person is in none of the documents
        question = (f"Who is {who.group(1).title()}? Describe the role, experience and skills "
                    "in 2 to 3 sentences. Do not write he or she.")
    return results, question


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
    if ASKS_ASSISTANT.fullmatch(words):
        return ASSISTANT, []

    on_step("Searching your documents")
    global_store = load_global() if load_global else None
    question = re.sub(r"\w+", lambda w: SHORT_WORDS.get(w.group().lower(), w.group()), question)
    user_store, global_store = choose_stores(question, vector_store, global_store)

    # The documentation is quoted word for word. Our small LLM often says "Yes" when the
    # answer is no, so it only writes the answers about uploaded PDFs.
    app_question = question
    if user_store and global_store:
        question, app_question = split_topics(question)
    lines = find_lines(app_question, global_store) if global_store else []
    about_app = write_answer(lines) if lines else NOT_FOUND
    if not user_store:
        return about_app, make_sources(lines)

    results, llm_question = find_chunks(question, user_store)
    if global_store:  # both were asked for: two separate parts, so the sources never mix
        llm_question = f"What is {question}?"
        on_text = lambda text: None  # shown when both parts are ready
    elif not results:
        return NOT_FOUND, []

    on_step("Getting the AI model ready")
    llm = load_llm()

    pages = {(doc.metadata["doc_name"], doc.metadata["page"]) for doc, score in results}
    on_step(f"Reading {len(pages)} matching page(s)")
    messages = build_messages(llm_question, results)
    excerpts = " ".join(doc.page_content for doc, _ in results)
    answer = generate_answer(llm, messages,
                             lambda text: on_text(fix_while_writing(text.split("\n\nI couldn")[0], question, excerpts)))
    answer = fix_pronouns(answer, question, excerpts)
    # Sometimes the LLM adds the "not found" sentence after a good answer: keep the answer
    start = answer.split(NOT_FOUND.rstrip("."))[0].strip()
    if start != answer and len(start.split()) >= 12:
        answer = start
    if NOT_FOUND.rstrip(".") in answer:
        answer, results = NOT_FOUND, []  # nothing was found, so there is no source to show
    if global_store:
        answer = f"**Your documents:** {answer}\n\n**{config.GLOBAL_DOC_LABEL}:**\n\n{about_app}"
    return answer, make_sources(results + lines)
