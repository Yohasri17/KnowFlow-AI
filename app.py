# app.py
# KnowFlow AI - Streamlit web app (run: streamlit run app.py)
 
import datetime
import hashlib
import html
import json
import re
import time
import uuid
from pathlib import Path
from zoneinfo import ZoneInfo
 
import streamlit as st
from streamlit_js_eval import streamlit_js_eval
 
import config
from modules.embeddings import get_embedding_model
from modules.global_document import build_global_store, load_pdf_bytes
from modules.llm import get_llm
from modules.login_page import show_login_page
from modules.answer_job import AnswerJob
from modules.chip import LOGO, show_chip
from modules.validators import validate_files
from modules.rag_pipeline import build_index, ask
 
# On Streamlit Cloud the app lives in /mount/src. There we do NOT save to disk,
# so visitors never see each other's chats or files (each visit stays private).
SAVE_TO_DISK = not Path("/mount/src").exists()
 
st.set_page_config(page_title="KnowFlow AI", page_icon="assets/favicon.png", layout="wide")
 
PAGES = {"Chat": ":material/chat_bubble:", "Documents": ":material/description:",
         "History": ":material/history:"}
 
 
# ---------- Login (Sign in with Google) ----------
if not st.user.get("is_logged_in"):
    show_login_page()
    st.stop()  # nothing below runs until the person signs in
 
USER_EMAIL = st.user.email.lower()
USER_NAME = st.user.get("name") or USER_EMAIL
# A private code made from the email. It keeps each account's chats and files apart.
USER_ID = hashlib.sha256(USER_EMAIL.encode()).hexdigest()[:40]
 
 
# ---------- Models (loaded once, then reused) ----------
@st.cache_resource(show_spinner=False)
def load_embedding_model():
    return get_embedding_model()
 
 
@st.cache_resource(show_spinner=False)
def load_llm():
    return get_llm()


@st.cache_resource(show_spinner=False, max_entries=1)
def load_global_store(pdf_bytes):
    """Index of the built-in document: made once, shared by all visitors, read-only."""
    return build_global_store(pdf_bytes, load_embedding_model())
 
 
# ---------- Small helpers ----------
def local_now():
    """Current India time (Asia/Kolkata), even when the server runs in another time zone."""
    return datetime.datetime.now(ZoneInfo("Asia/Kolkata")).replace(tzinfo=None)
 
 
def now():
    """Current time like '3:14 PM'."""
    return local_now().strftime("%I:%M %p").lstrip("0")
 
 
def safe(text):
    """Make text safe to show inside HTML, keeping line breaks."""
    return html.escape(str(text)).replace("\n", "<br>")
 
 
def answer_html(text):
    """An answer inside HTML: **bold** words and "- " lists, everything else as plain text."""
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", safe(text))
    return re.sub(r"(^|<br>)- ", r"\1• ", text)
 
 
def show(html_text):
    st.markdown(html_text, unsafe_allow_html=True)
 
 
def go_to(page):
    st.session_state.page = page
    st.session_state.close_sidebar = True
 
 
def close_menu(key):
    """Close a row's ... menu, so it doesn't stay open behind a pop-up box."""
    st.session_state[key] = False


def new_chat():
    st.session_state.close_sidebar = True
    # Reuse an empty chat instead of making lots of blank ones
    for chat_id, chat in st.session_state.chats.items():
        if not chat["messages"]:
            st.session_state.current_chat = chat_id
            st.session_state.page = "Chat"
            return
    chat_id = uuid.uuid4().hex[:8]
    st.session_state.chats[chat_id] = {"title": "New chat", "messages": [], "created": now(),
                                       "created_at": local_now()}
    st.session_state.current_chat = chat_id
    st.session_state.page = "Chat"
 
 
def live_search(input_key, row_prefix):
    """Hide rows that don't match the search box while typing (runs in the browser)."""
    st.html(f"""<script>
    (function () {{
      const doc = window.parent.document;
      function hook() {{
        const box = doc.querySelector('.st-key-{input_key} input');
        if (!box) return setTimeout(hook, 200);  // wait until the box is on the page
        if (box.dataset.live) return;
        box.dataset.live = "1";
        box.addEventListener('input', () => {{
          const q = box.value.toLowerCase();
          doc.querySelectorAll('[class*="st-key-{row_prefix}"]').forEach(row => {{
            row.style.display = row.innerText.toLowerCase().includes(q) ? '' : 'none';
          }});
        }});
      }}
      hook();
    }})();
    </script>""", unsafe_allow_javascript=True)
 
 
def scroll_page(chat):
    """Keep the newest message in view, like other chat apps (runs in the browser).

    It starts again when a chat is opened or a question is sent. Scrolling up stops it,
    so you can read in peace, and scrolling back to the end switches it on again.
    """
    chatting = st.session_state.page == "Chat" and bool(chat["messages"])
    questions = sum(message["role"] == "user" for message in chat["messages"]) if chatting else 0
    st.html(f"""<script>
    /* {st.session_state.page} {st.session_state.current_chat} {questions} : a new text runs it again */
    (function start() {{
      const main = document.querySelector('[data-testid="stMain"]');
      if (!main) return setTimeout(start, 100);
      const toEnd = () => {{ if (main.kfFollow) main.scrollTop = main.scrollHeight; }};
      if (!main.kfReady) {{
        main.kfReady = true;
        let last = 0;
        main.addEventListener('scroll', () => {{
          const gap = main.scrollHeight - main.clientHeight - main.scrollTop;
          if (main.scrollTop - last > 0 && 40 > gap) main.kfFollow = main.kfChat;
          else if (last - main.scrollTop > 2 && gap > 40) main.kfFollow = false;
          last = main.scrollTop;
        }});
        // Every new word or message changes the page: go to the end again
        new MutationObserver(toEnd).observe(main, {{childList: true, subtree: true, characterData: true}});
        new ResizeObserver(toEnd).observe(main.querySelector('[data-testid="stMainBlockContainer"]') || main);
      }}
      main.kfChat = main.kfFollow = {"true" if chatting else "false"};
      if (main.kfChat) toEnd(); else main.scrollTop = 0;
    }})();
    </script>""", unsafe_allow_javascript=True)
 
 
def show_question_at_once():
    """Draw the sent question right away, in the browser.

    The server needs a moment to answer, above all online. Until its own message arrives,
    this copy stands in the same place.
    """
    st.html("""<script>
    (function start() {
      const main = document.querySelector('[data-testid="stMain"]');
      if (!main) return setTimeout(start, 100);
      if (main.kfInstant) return;
      main.kfInstant = true;
      const real = () => main.querySelectorAll('.row-user:not(.kf-sent)').length;
      let copy = null, before = 0, timer = 0;

      function clear() {
        if (copy) copy.remove();
        copy = null;
        clearTimeout(timer);
        delete main.dataset.sending;
      }
      function send(text) {
        const box = main.querySelector('[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"]');
        if (!text.trim() || copy || !box) return;
        before = real();
        copy = document.createElement('div');
        copy.className = 'row-user kf-sent';
        const bubble = document.createElement('div'), time = document.createElement('div');
        bubble.className = 'bubble-user';
        bubble.textContent = text.trim();
        time.className = 'time';
        time.textContent = new Date().toLocaleTimeString('en-US',
          {hour: 'numeric', minute: '2-digit', timeZone: 'Asia/Kolkata'});
        bubble.append(time);
        copy.append(bubble);
        main.dataset.sending = 'yes';  // hides the welcome text and the suggestions
        box.append(copy);
        main.kfFollow = main.kfChat = true;
        main.scrollTop = main.scrollHeight;
        timer = setTimeout(clear, 60000);  // the server never answered, e.g. no internet
      }

      // The server's own message is here: swap them before the browser paints
      new MutationObserver(() => { if (copy && real() > before) clear(); })
        .observe(main, {childList: true, subtree: true});

      const input = () => main.querySelector('[data-testid="stChatInput"] textarea');
      document.addEventListener('keydown', event => {
        if (event.key === 'Enter' && !event.shiftKey && !event.isComposing
            && event.target === input() && !input().disabled) send(input().value);
      }, true);
      document.addEventListener('click', event => {
        const suggestion = event.target.closest('.st-key-suggestions button');
        const button = event.target.closest('[data-testid="stChatInputSubmitButton"]');
        if (suggestion) send(suggestion.innerText);
        else if (button && !button.disabled && input() && !input().disabled) send(input().value);
        else if (event.target.closest('[data-testid="stSidebar"] button')) clear();  // another page or chat
      }, true);
    })();
    </script>""", unsafe_allow_javascript=True)
 
 
def rebuild_index():
    """Re-index all documents in the library (after adding or removing files)."""
    docs = st.session_state.docs
    if docs:
        files = [(d["name"], d["data"]) for d in docs]
        store, chunk_count = build_index(files, load_embedding_model())
    else:
        store, chunk_count = None, 0
    st.session_state.vector_store = store
    st.session_state.chunk_count = chunk_count
 
 
# ---------- Saving chat history to a file (kept after refresh) ----------
HISTORY_FILE = Path("data/chat_history.json")
 
 
def chats_to_json():
    """All chats that have messages, as JSON text."""
    chats = {}
    for chat_id, chat in st.session_state.chats.items():
        if chat["messages"]:
            chats[chat_id] = {**chat, "created_at": chat.get("created_at", local_now()).isoformat()}
    return json.dumps(chats)
 
 
def chats_from_json(text):
    """Turn saved JSON text back into chats."""
    chats = json.loads(text or "{}")
    for chat in chats.values():
        chat["created_at"] = datetime.datetime.fromisoformat(chat["created_at"])
    return chats
 
 
def save_chats():
    """Write all chats that have messages to data/chat_history.json."""
    if not SAVE_TO_DISK:
        return  # online, chats are saved in the visitor's browser instead
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_FILE.write_text(chats_to_json())
 
 
def load_chats():
    """Read saved chats back (empty if there is no file yet)."""
    if not SAVE_TO_DISK:
        return {}
    if not HISTORY_FILE.exists():
        return {}
    return chats_from_json(HISTORY_FILE.read_text())
 
 
# ---------- Saving uploaded documents (kept after refresh) ----------
def docs_folder():
    """Where PDFs are kept. Online, each account gets its own private folder."""
    if SAVE_TO_DISK:
        return Path("data")
    return Path("data/visitors") / USER_ID
 
 
def save_docs():
    """Keep each PDF in data/uploads/ and a list of them in data/documents.json."""
    UPLOAD_DIR, DOCS_FILE = docs_folder() / "uploads", docs_folder() / "documents.json"
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    for doc in st.session_state.docs:
        (UPLOAD_DIR / doc["name"]).write_bytes(doc["data"])
    names = {doc["name"] for doc in st.session_state.docs}
    for old in UPLOAD_DIR.glob("*.pdf"):
        if old.name not in names:
            old.unlink()  # removed from the library
    info = [{k: doc[k] for k in ("name", "size_kb", "uploaded")} for doc in st.session_state.docs]
    DOCS_FILE.write_text(json.dumps(info, indent=2))
 
 
def load_docs():
    """Read the saved PDFs back (empty if nothing was saved)."""
    UPLOAD_DIR, DOCS_FILE = docs_folder() / "uploads", docs_folder() / "documents.json"
    if not DOCS_FILE.exists():
        return []
    docs = []
    for info in json.loads(DOCS_FILE.read_text()):
        path = UPLOAD_DIR / info["name"]
        if path.exists():
            docs.append({**info, "data": path.read_bytes()})
    return docs
 
 
# ---------- Memory for this visit ----------
if "chats" not in st.session_state:
    st.session_state.docs = load_docs()  # [{"name", "size_kb", "uploaded", "data"}]
    st.session_state.vector_store = None
    st.session_state.chunk_count = 0
    st.session_state.chats = load_chats()  # {id: {"title", "messages", "created", "created_at"}}
    st.session_state.notes = []          # messages to show after a page refresh
    st.session_state.uploader_key = 0
    st.session_state.theme = "dark"
    if st.session_state.chats:
        # Continue the most recent chat after a refresh
        st.session_state.current_chat = list(st.session_state.chats)[-1]
        st.session_state.page = "Chat"
    else:
        new_chat()
    st.session_state.needs_index = bool(st.session_state.docs)
 
# The built-in document: on for every visitor, until they switch it off for their own visit.
if "use_global" not in st.session_state:
    st.session_state.use_global = True
GLOBAL_PDF = load_pdf_bytes()  # stays on the server; None if the owner has not added one


if "jobs" not in st.session_state:
    st.session_state.jobs = {}  # {chat id: the answer that is being written}
 
 
def global_on():
    return GLOBAL_PDF is not None and st.session_state.use_global


def has_documents():
    """Is there anything to ask about?"""
    return st.session_state.vector_store is not None or global_on()


# Online: read this account's saved chats from the browser (localStorage).
BROWSER_KEY = f"knowflow_chats_{USER_ID}"
if not SAVE_TO_DISK and "browser_loaded" not in st.session_state:
    # Chats saved before login existed move once to the first account that signs in.
    saved = streamlit_js_eval(js_expressions=(
        "(() => { const old = localStorage.getItem('knowflow_chats'); "
        f"if (old && !localStorage.getItem('{BROWSER_KEY}')) "
        f"localStorage.setItem('{BROWSER_KEY}', old); "
        "localStorage.removeItem('knowflow_chats'); "
        f"return localStorage.getItem('{BROWSER_KEY}') || '{{}}'; }})()"),
        key="read_browser_chats")
    if saved is None:
        st.stop()  # the browser answers in a moment, then the app runs again
    try:
        browser_chats = chats_from_json(saved)
    except (ValueError, KeyError):
        browser_chats = {}
    if browser_chats:
        st.session_state.chats = browser_chats
        st.session_state.current_chat = list(browser_chats)[-1]
    st.session_state.browser_loaded = True
    st.session_state.last_browser_save = saved
 
# Load our design. In dark mode, add the dark colours on top.
css = Path("assets/style.css").read_text()
if st.session_state.theme == "dark":
    css += Path("assets/dark.css").read_text()
# Steps shown while an answer is being made (Searching, Reading, ...).
css += (".step{display:flex;align-items:center;gap:.6rem;font-size:14px;padding:.2rem 0}"
        ".step.done{opacity:.55}.step .mi{font-size:18px}"
        ".step-dot{width:10px;height:10px;margin:0 4px;border-radius:50%;background:#FF7A3D;"
        "animation:step-pulse 1s ease-in-out infinite alternate}"
        "@keyframes step-pulse{from{opacity:.25}to{opacity:1}}"
        ".dots{display:inline-flex;gap:4px;margin-left:-.2rem}"
        ".dots i{width:5px;height:5px;border-radius:50%;background:#FF7A3D;"
        "animation:step-pulse .5s ease-in-out infinite alternate}"
        ".dots i:nth-child(2){animation-delay:.17s}.dots i:nth-child(3){animation-delay:.34s}"
        ".cursor{display:inline-block;width:8px;height:1em;vertical-align:-2px;border-radius:2px;"
        "background:#FF7A3D;animation:step-pulse .5s ease-in-out infinite alternate}")
# Sign out button sits at the right end of the name bar.
css += ('.st-key-logout{position:fixed;bottom:.75rem;left:220px;width:40px !important;z-index:5}'
        '[data-testid="stSidebar"][data-collapsed="true"] .st-key-logout{display:none}'
        '.st-key-logout button{background:transparent !important;border:none !important}'
        '[class*="_browser_chats"]{position:absolute !important;height:0 !important;overflow:hidden}'
        '.user-name{margin-right:44px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}')
# Built-in document card on the Documents page.
card, line, text, soft = (("#0E1B40", "#2B4180", "#F2F6FF", "#A9B9DC") if st.session_state.theme == "dark"
                          else ("#F8FAFF", "#DCE5F6", "#0A1738", "#46577F"))
css += (f'.st-key-global_doc{{background:{card};border:1px solid {line};border-radius:12px;'
        'padding:1.1rem 1.2rem}'
        '.st-key-global_doc [data-testid=stMarkdownContainer]{margin-bottom:0}'
        '.global-row{display:flex;align-items:center;gap:1rem}'
        f'.global-title{{font-weight:600;color:{text}}}'
        f'.global-row .global-sub{{font-size:13px;color:{soft} !important}}')
# Highlighted note below that card.
tint, accent = (("rgba(255,122,61,.12)", "#FF9A66") if st.session_state.theme == "dark"
                else ("#FFF1E8", "#B8430A"))
css += (f'.info-note{{display:flex;gap:.65rem;background:{tint};border:1px solid {accent};border-radius:12px;'
        f'padding:.85rem 1rem;margin-bottom:1.6rem;font-size:14px;line-height:1.5;color:{text} !important}}'
        f'.info-note b{{color:{accent} !important}}.info-note .mi{{font-size:20px;color:{accent} !important}}')
# Pop-up boxes (Delete, Rename, View): same colours as the rest of the page.
css += (f'[data-testid=stDialog] > div{{background:{card} !important;border:1px solid {line}}}'
        f'[data-testid=stDialog] h2,[data-testid=stDialog] p,[data-testid=stDialog] button svg,'
        f'[data-testid=stDialog] [data-testid=stText] *{{color:{text}}}'
        '[data-testid=stDialog] .stButton > button[kind=primary]{background:#FF7A3D !important}'
        '[data-testid=stDialog] .stButton > button[kind=primary] *{color:#1D0A02 !important}')
# Streamlit's own "Connection error" box, and the switch when it is off.
track = "#4A68B5" if st.session_state.theme == "dark" else "#8FA3CC"
css += (f'[data-testid=stDialog] > div{{color:{text} !important}}'
        f'[data-testid=stDialog] section div:not([class*="stMarkdown"] *){{color:inherit}}'
        f'[data-testid=stDialog] pre{{background:{line} !important}}'
        f'[data-testid=stDialog] pre code{{color:{text} !important;background:transparent !important}}'
        f'[data-testid=stDialog] [data-testid=stElementToolbarButton] button{{background:{card} !important;'
        f'color:{text} !important}}'
        f'.st-key-global_doc label:has(input:not(:checked)) > div:first-of-type{{background:{track} !important}}')
if st.session_state.theme == "dark":  # the ... button must not turn white under the mouse
    css += '.stMain [class*="row_"] [data-testid=stPopover] button:hover{background:#16275A !important}'
    css += '.files-ready b{color:#7FD4FF !important}'
# The button over each History row stays invisible, also while the page is updating.
css += '.stMain [class*="st-key-histrow_"] [class*="st-key-open_"] button{opacity:0 !important}'
# The invisible upload button must stay invisible, also while the page is updating.
css += '.stMain .st-key-dropzone [data-testid=stFileUploaderDropzone]{opacity:0 !important}'
# A question that is being sent (see show_question_at_once).
css += ('.stMain[data-sending] [data-testid=stLayoutWrapper]:has(> .st-key-intro),'
        '.stMain[data-sending] [data-testid=stLayoutWrapper]:has(> .st-key-intro) ~ [data-testid=stElementContainer]'
        '{display:none !important}')
css += '.st-key-scroller,[data-testid=stLayoutWrapper]:has(> .st-key-scroller){position:absolute !important;height:0 !important}'
css += Path("assets/mobile.css").read_text()  # layout for phones
# Hide leftovers from other pages while the app is busy (e.g. thinking).
if st.session_state.page != "Documents":
    css += '.st-key-dropzone,[class*="st-key-docrow_"]{display:none !important}'
if st.session_state.page != "History":
    css += '[class*="st-key-histrow_"]{display:none !important}'
if st.session_state.page == "Chat":
    css += '[data-testid=stPopoverBody]{display:none !important}'
for other in ("Documents", "History"):
    if other != st.session_state.page:
        css += f'.st-key-page_{other}{{display:none !important}}'
st.html(f"<style>{css}</style>")
 
# Build the search index after the design is loaded, so the page never looks unstyled.
if st.session_state.get("needs_index"):
    st.session_state.needs_index = False
    with st.spinner("Loading your documents..."):
        rebuild_index()
 
 
# ---------- Chat drawing ----------
def source_chips(sources):
    if not sources:
        return ""  # greetings have no sources
    unique = []
    for s in sources:
        key = (s["doc_name"], s["page"])
        if key not in unique:
            unique.append(key)
    chips = "".join(
        f'<span class="chip"><span class="mi pdf">picture_as_pdf</span>{safe(name)} · p.{page}</span>'
        for name, page in unique
    )
    return f'<div class="sources"><span class="sources-label">Sources:</span>{chips}</div>'
 
 
def show_message(message):
    if message["role"] == "user":
        show(
            f'<div class="row-user"><div class="bubble-user">{safe(message["content"])}'
            f'<div class="time">{message["time"]}</div></div></div>'
        )
    else:
        show(
            f'<div class="row-bot"><div class="bot-avatar">{LOGO}</div><div>'
            f'<div class="bubble-bot"><div class="bot-text">{answer_html(message["content"])}</div>'
            f'{source_chips(message["sources"])}</div>'
            f'<div class="time-bot">{message["time"]}</div></div></div>'
        )
 
 
def bot_box(content):
    """An assistant bubble, used while the answer is still being made."""
    return (f'<div class="row-bot"><div class="bot-avatar">{LOGO}</div>'
            f'<div class="bubble-bot">{content}</div></div>')
 
 
def start_answer(chat_id, question):
    """Begin an answer in the background. It goes on when the visitor opens another page."""
    store = st.session_state.vector_store
    # Switched off = the built-in document is never searched
    load_global = (lambda: load_global_store(GLOBAL_PDF)) if global_on() else None
    job = AnswerJob(lambda on_step, on_text: ask(question, store, load_llm, on_step, on_text, load_global))
    st.session_state.jobs[chat_id] = job
    job.start()
    job.join(0.4)  # quick answers, like a greeting, are ready at once
 
 
def collect_answers():
    """Put finished answers into their chats, on whichever page the visitor is."""
    for chat_id, job in list(st.session_state.jobs.items()):
        chat = st.session_state.chats.get(chat_id)
        if chat is None:  # the chat was deleted
            job.stopped = True
        elif job.result:
            answer, sources = job.result
            chat["messages"].append({"role": "assistant", "content": answer,
                                     "time": now(), "sources": sources})
            save_chats()
        else:
            continue
        del st.session_state.jobs[chat_id]
 
 
def answer_box(job):
    """What the visitor sees now: the steps, or the text as far as it is shown."""
    if job.shown:
        text = answer_html(job.text[:job.shown].strip())
        return bot_box(f'<div class="bot-text">{text} <span class="cursor"></span></div>')
    steps = list(job.steps) or ["Starting"]
    rows = "".join(f'<div class="step done"><span class="mi">check_circle</span>{safe(s)}</div>'
                   for s in steps[:-1])
    dots = '<span class="dots"><i></i><i></i><i></i></span>'  # these keep moving, also when the server is busy
    return bot_box(rows + f'<div class="step now"><span class="step-dot"></span>{safe(steps[-1])}{dots}</div>')
 
 
@st.fragment(run_every=0.3)
def watch_answer(chat_id):
    """Show the steps and then the text while it is written. Only this part is redrawn."""
    job = st.session_state.jobs.get(chat_id)
    box = st.empty()
    if job and st.session_state.pop("page_drawn", False):
        job.shown = len(job.text)  # back from another page: show everything written so far
        box.markdown(answer_box(job), unsafe_allow_html=True)
        return  # let the page finish first; the next run, 0.3 s later, starts the loop below
    while job and st.session_state.jobs.get(chat_id) is job:
        job.reveal()
        box.markdown(answer_box(job), unsafe_allow_html=True)  # also when nothing is new, so that clicks are noticed quickly
        if job.result and job.shown >= len(job.text):
            break
        time.sleep(0.1)
    st.rerun()  # ready: redraw the page with the finished answer and unlock the box
 
 
def set_theme(theme):
    st.session_state.theme = theme
 
 
def top_bar(title, subtitle=None, icon=None):
    if has_documents():
        status = '<span class="status ready"><span class="dot">●</span>Ready</span>'
    else:
        status = '<span class="status waiting"><span class="dot">●</span>No documents</span>'
    with st.container(horizontal=True, vertical_alignment="center", key="topbar"):
        if subtitle:
            show(f'<div class="page-head"><div class="page-icon"><span class="mi">{icon}</span></div>'
                 f'<div><div class="page-title big">{title}</div>'
                 f'<div class="page-sub">{subtitle}</div></div></div>')
        else:
            show(f'<div class="page-title">{title}</div>')
        st.space("stretch")
        show(status)
        with st.container(horizontal=True, gap="small", key="theme_toggle", width="content"):
            dark = st.session_state.theme == "dark"
            st.button("", icon=":material/light_mode:", key="theme_light", help="Light theme",
                      type="secondary" if dark else "primary", on_click=set_theme, args=("light",))
            st.button("", icon=":material/dark_mode:", key="theme_dark", help="Dark theme",
                      type="primary" if dark else "secondary", on_click=set_theme, args=("dark",))
 
 
# ---------- Sidebar ----------
with st.sidebar:
    show(
        f'<div class="brand"><div class="brand-logo">{LOGO}</div><div>'
        '<div class="brand-title">KnowFlow AI</div>'
        '<div class="brand-sub">Document intelligence</div></div></div>'
    )
 
    for page, icon in PAGES.items():
        active = st.session_state.page == page
        st.button(page, icon=icon, key=f"nav_{page}", width="stretch",
                  type="primary" if active else "secondary", on_click=go_to, args=(page,))
 
    show('<hr class="side-hr">')
 
    with st.container(horizontal=True, vertical_alignment="center", key="hist_label"):
        show('<div class="side-label">Chat History</div>')
        st.space("stretch")
        st.button("", icon=":material/edit_square:", key="new_chat", help="New chat", on_click=new_chat)
 
    for chat_id, chat in reversed(list(st.session_state.chats.items())):
        if not chat["messages"]:
            continue  # empty "New chat" entries are not listed
        active = chat_id == st.session_state.current_chat and st.session_state.page == "Chat"
        if st.button(chat["title"], key=f"chat_{chat_id}", width="stretch",
                     type="primary" if active else "secondary"):
            st.session_state.current_chat = chat_id
            go_to("Chat")
            st.rerun()
 
    initials = "".join(part[0] for part in USER_NAME.split()[:2]).upper()
    show(f'<div class="user-card"><div class="user-avatar">{initials}</div>'
         f'<div class="user-name">{safe(USER_NAME)}</div></div>')
    st.button("", icon=":material/logout:", key="logout", help="Sign out", on_click=st.logout)
 
 
# ---------- Page: Documents ----------
def save_global_choice():
    st.session_state.use_global = st.session_state.global_switch


def global_document_card():
    """On/off switch for the built-in document. No view, download or remove here."""
    with st.container(horizontal=True, vertical_alignment="center", key="global_doc"):
        show('<div class="global-row"><div class="stat-icon"><span class="mi">menu_book</span></div>'
             f'<div><div class="global-title">{config.GLOBAL_DOC_LABEL}</div>'
             '<div class="global-sub">Built in, so you can ask questions without uploading</div></div></div>')
        st.space("stretch")
        st.toggle("Use in answers", value=st.session_state.use_global, key="global_switch",
                  on_change=save_global_choice)
    show('<div class="info-note"><span class="mi">info</span><div><b>Note:</b> This is the KnowFlow AI '
         'application documentation, preloaded for demonstration purposes. You can upload your own PDF '
         'documents and ask questions about their contents using the chatbot.</div></div>')


def documents_page():
 
    for kind, text in st.session_state.notes:
        if kind == "ok":
            st.success(text)
        else:
            st.warning(text)
    st.session_state.notes = []
 
    # Big upload box: the whole box is the drop area
    with st.container(key="dropzone"):
        show(
            '<div class="drop-icon"><span class="mi">cloud_upload</span></div>'
            '<div class="drop-title">Upload PDF Documents</div>'
            '<div class="drop-text">Drag and drop your PDFs here, or <b>click to browse</b></div>'
            f'<div class="pills"><span>Up to {config.MAX_FILES} files</span>'
            f'<span>Max {config.MAX_FILE_SIZE_MB} MB per file</span><span>PDF only</span></div>'
        )
        uploaded = st.file_uploader(
            "Upload PDFs", type="pdf", accept_multiple_files=True, label_visibility="collapsed",
            key=f"uploader_{st.session_state.uploader_key}",
        )
        if uploaded:
            names = ", ".join(safe(f.name) for f in uploaded)
            show(f'<div class="files-ready"><b>{len(uploaded)} file(s) ready:</b> {names}</div>')
            if st.button("Process documents", icon=":material/bolt:", type="primary", key="process"):
                existing = [(d["name"], d["data"]) for d in st.session_state.docs]
                new_files = [(f.name, f.getvalue()) for f in uploaded]
                # Check old + new together, so limits and duplicates cover the whole library
                valid, errors = validate_files(existing + new_files)
                added = valid[len(existing):] if valid else []
 
                # The built-in PDF is already indexed, so a second copy is not added
                copies = [name for name, data in added if data == GLOBAL_PDF]
                added = [(name, data) for name, data in added if data != GLOBAL_PDF]
                errors += [f"{name}: this PDF is already built in, skipped." for name in copies]
 
                st.session_state.notes = [("warn", e) for e in errors]
                if added:
                    for name, data in added:
                        st.session_state.docs.append({
                            "name": name, "size_kb": round(len(data) / 1024, 1),
                            "uploaded": now(), "data": data,
                        })
                    save_docs()
                    with st.spinner("Reading, chunking and indexing your documents..."):
                        rebuild_index()
                    st.session_state.notes.append(("ok", f"Added {len(added)} document(s). Ready to chat!"))
                st.session_state.uploader_key += 1  # clears the upload box
                st.rerun()
 
 
    docs = st.session_state.docs
    stats = [
        ("description", f"{len(docs)} / {config.MAX_FILES}", "Documents Uploaded"),
        ("stacks", st.session_state.chunk_count, "Searchable Chunks"),
        ("chat_bubble", len(st.session_state.chats), "Chats"),
    ]
    show('<div class="stats">' + "".join(
        f'<div class="stat"><div class="stat-icon"><span class="mi">{icon}</span></div>'
        f'<div><div class="num">{num}</div><div class="label">{label}</div></div></div>'
        for icon, num, label in stats) + '</div>')
 
    if GLOBAL_PDF is not None:
        global_document_card()

    with st.container(horizontal=True, vertical_alignment="center", key="docs_head"):
        show('<div class="section-title">Your Documents</div>')
        st.space("stretch")
        st.text_input("Search", placeholder="Search documents...", icon=":material/search:",
                               label_visibility="collapsed", key="doc_search", width=300)
 
    if not docs:
        show('<div class="empty-card"><div class="empty-icon"><span class="mi">description</span></div>'
             '<div class="empty-title">No documents yet</div>'
             '<div class="empty-text">Upload PDF documents to start asking questions.</div></div>')
        return
 
    for index, doc in enumerate(docs):
        with st.container(key=f"docrow_{index}"):
            info_col, menu_col = st.columns([12, 1], vertical_alignment="center")
            info_col.markdown(
                f'<div class="doc-row"><span class="doc-icon"><span class="mi">picture_as_pdf</span></span>'
                f'<span class="name">{safe(doc["name"])}</span>'
                f'<span class="meta">{doc["size_kb"]} KB · Uploaded {doc["uploaded"]}</span>'
                f'<span class="ok"><span class="mi">check</span> Indexed</span></div>',
                unsafe_allow_html=True,
            )
            menu = f"docmenu_{index}"
            with menu_col.popover("", icon=":material/more_horiz:", key=menu, on_change="rerun"):
                if st.button("View", icon=":material/visibility:", key=f"view_{index}", width="stretch",
                             on_click=close_menu, args=(menu,)):
                    view_dialog(doc)
                st.download_button("Download", doc["data"], file_name=doc["name"], mime="application/pdf",
                                   icon=":material/download:", key=f"down_{index}", width="stretch")
                if st.button("Remove", icon=":material/delete:", key=f"remove_{index}", width="stretch",
                             on_click=close_menu, args=(menu,)):
                    remove_dialog(index)
 
    live_search("doc_search", "docrow_")
 
 
@st.dialog("Document preview", width="large")
def view_dialog(doc):
    import pymupdf
    pdf = pymupdf.open(stream=doc["data"], filetype="pdf")
    st.caption(f'{doc["name"]} · {len(pdf)} page(s)')
    for number, page in enumerate(pdf, start=1):
        st.markdown(f"**Page {number}**")
        st.text(page.get_text().strip() or "(no text on this page)")
        if number == 3:
            st.caption("Showing the first 3 pages.")
            break
 
 
@st.dialog(" ")
def remove_dialog(index):
    doc = st.session_state.docs[index]
    show(f'<div class="confirm"><div class="confirm-icon"><span class="mi">delete</span></div>'
         f'<div class="confirm-title">Remove Document?</div>'
         f'<div class="confirm-text">Are you sure you want to remove<br>"{safe(doc["name"])}"?</div></div>')
    cancel_col, remove_col = st.columns(2)
    if cancel_col.button("Cancel", width="stretch"):
        st.rerun()
    if remove_col.button("Remove", type="primary", width="stretch", key="confirm_remove"):
        st.session_state.docs.pop(index)
        save_docs()
        with st.spinner("Updating the search index..."):
            rebuild_index()
        st.rerun()
 
 
# ---------- Page: History ----------
def day_group(created_at):
    """Today / Yesterday / Earlier, for grouping chats."""
    days = (local_now().date() - created_at.date()).days
    return "Today" if days == 0 else "Yesterday" if days == 1 else "Earlier"
 
 
def open_chat(chat_id):
    st.session_state.current_chat = chat_id
    st.session_state.page = "Chat"
 
 
@st.dialog(" ")
def delete_chat_dialog(chat_id):
    chat = st.session_state.chats[chat_id]
    show(f'<div class="confirm"><div class="confirm-icon"><span class="mi">delete</span></div>'
         f'<div class="confirm-title">Delete Chat?</div>'
         f'<div class="confirm-text">Are you sure you want to delete<br>"{safe(chat["title"])}"?</div></div>')
    cancel_col, delete_col = st.columns(2)
    if cancel_col.button("Cancel", width="stretch"):
        st.rerun()
    if delete_col.button("Delete", type="primary", width="stretch", key="confirm_delete"):
        del st.session_state.chats[chat_id]
        save_chats()
        if not st.session_state.chats:
            new_chat()
        elif chat_id == st.session_state.current_chat:
            st.session_state.current_chat = list(st.session_state.chats)[-1]
        st.session_state.page = "History"
        st.rerun()
 
 
@st.dialog("Rename chat")
def rename_dialog(chat_id):
    chat = st.session_state.chats[chat_id]
    title = st.text_input("New name", value=chat["title"], max_chars=60)
    if st.button("Save", type="primary", width="stretch") and title.strip():
        chat["title"] = title.strip()
        save_chats()
        st.rerun()
 
 
def history_page():
 
    # Only chats that have at least one question
    chats = [(cid, c) for cid, c in reversed(list(st.session_state.chats.items())) if c["messages"]]
 
    with st.container(horizontal=True, vertical_alignment="center", key="hist_head"):
        st.text_input("Search", placeholder="Search conversations...", icon=":material/search:",
                      label_visibility="collapsed", key="hist_search")
        show(f'<div class="count-pill">{len(chats)} Chats</div>')
 
    if not chats:
        show('<div class="empty-card"><div class="empty-icon"><span class="mi">history</span></div>'
             '<div class="empty-title">No conversations yet</div>'
             '<div class="empty-text">Ask a question on the Chat page and it will show up here.</div></div>')
        return
 
    for group in ["Today", "Yesterday", "Earlier"]:
        rows = [(cid, c) for cid, c in chats
                if day_group(c.get("created_at", local_now())) == group]
        if not rows:
            continue
        show(f'<div class="group-title">{group}</div>')
        for chat_id, chat in rows:
            created_at = chat.get("created_at", local_now())
            when = chat["created"] if group != "Earlier" else created_at.strftime("%b %d")
            preview = chat["messages"][0]["content"]
            with st.container(key=f"histrow_{chat_id}"):
                info_col, menu_col = st.columns([12, 1], vertical_alignment="center")
                info_col.markdown(
                    f'<div class="hist-item"><span class="hist-icon"><span class="mi">chat_bubble</span></span>'
                    f'<span class="hist-text"><span class="title">{safe(chat["title"])}</span>'
                    f'<span class="preview">{safe(preview[:90])}</span></span>'
                    f'<span class="when">{when}</span></div>',
                    unsafe_allow_html=True,
                )
                # Invisible button over the whole row: click anywhere to open the chat
                st.button("Open", key=f"open_{chat_id}", on_click=open_chat, args=(chat_id,))
                menu = f"histmenu_{chat_id}"
                with menu_col.popover("", icon=":material/more_horiz:", key=menu, on_change="rerun"):
                    st.button("Open", icon=":material/chat:", key=f"menu_open_{chat_id}",
                              width="stretch", on_click=open_chat, args=(chat_id,))
                    if st.button("Rename", icon=":material/edit:", key=f"rename_{chat_id}", width="stretch",
                                 on_click=close_menu, args=(menu,)):
                        rename_dialog(chat_id)
                    if st.button("Delete", icon=":material/delete:", key=f"delete_{chat_id}", width="stretch",
                                 on_click=close_menu, args=(menu,)):
                        delete_chat_dialog(chat_id)
 
    live_search("hist_search", "histrow_")
 
 
# ---------- Page: Chat ----------
def add_question(question=None):
    """Save a new question. It runs before the page is drawn, so the question shows at once."""
    question = question or st.session_state.question_box
    chat = st.session_state.chats[st.session_state.current_chat]
    if not question or (chat["messages"] and chat["messages"][-1]["role"] == "user"):
        return  # nothing typed, or still busy with the last question
    if not chat["messages"]:
        chat["title"] = question[:40]  # first question becomes the chat title
    chat["messages"].append({"role": "user", "content": question, "time": now()})
 
 
def chat_page():
    chat = st.session_state.chats[st.session_state.current_chat]
 
    if not has_documents():
        with st.container(key="welcome"):
            show_chip()
            show('<div class="welcome-title">Upload documents to start chatting</div>'
                 '<div class="welcome-text">Add your PDFs on the Documents page, then come back '
                 'and ask anything. Answers come with page references.</div>')
            st.button("Upload documents", icon=":material/upload:", type="primary",
                      on_click=go_to, args=("Documents",))
        return
 
    intro = st.empty()  # welcome + suggestions; cleared once a question is sent
    if not chat["messages"]:
        with intro.container(key="intro"):
            show_chip()
            if st.session_state.vector_store is None:  # only the built-in document
                show('<div class="welcome-title">Ask anything about KnowFlow AI</div>'
                     '<div class="welcome-text">Answers come from the application documentation, '
                     'with page references. No upload needed.</div>')
            else:
                about = " The questions below are about this application." if global_on() else ""
                show('<div class="welcome-title">Ask anything about your documents</div>'
                     '<div class="welcome-text">Answers come only from your uploaded PDFs, '
                     f'with page references.{about}</div>')
            # The first list is answered from the built-in document, so it needs the switch to be on
            suggestions = config.SUGGESTED_QUESTIONS if global_on() else config.GENERAL_QUESTIONS
            with st.container(horizontal=True, horizontal_alignment="center", key="suggestions"):
                for text in suggestions:
                    st.button(text, on_click=add_question, args=(text,))
 
    for message in chat["messages"]:
        show_message(message)
 
    # Waiting for an answer? Then the last message is the user's question.
    waiting = bool(chat["messages"]) and chat["messages"][-1]["role"] == "user"
 
    # The box is locked while an answer is coming. A new question is saved by add_question().
    with st.bottom:
        st.chat_input("Ask a question...", disabled=waiting, key="question_box", on_submit=add_question)
 
    if waiting:
        chat_id = st.session_state.current_chat
        if chat_id not in st.session_state.jobs:
            start_answer(chat_id, chat["messages"][-1]["content"])
        if st.session_state.jobs[chat_id].result:
            st.rerun()
        st.session_state.page_drawn = True
        watch_answer(chat_id)
 
 
collect_answers()
 
 
# ---------- Show the selected page ----------
# Each page lives in its own box, so leftovers from another page can be hidden.
# One top bar for every page, always drawn in the same place.
PAGE_INFO = {
    "Chat": ("Ask questions and get answers from your documents", "chat_bubble"),
    "Documents": ("Upload, manage, and use your documents for Q&A", "upload_file"),
    "History": ("Your past conversations and document chats", "history"),
}
subtitle, icon = PAGE_INFO.get(st.session_state.page, PAGE_INFO["Chat"])
top_bar(st.session_state.page if st.session_state.page in PAGE_INFO else "Chat", subtitle, icon)
with st.container(key="scroller"):  # takes no space on the page
    scroll_page(st.session_state.chats[st.session_state.current_chat])
    show_question_at_once()
 
# Documents and History live in their own box, so their leftovers can be hidden.
# Chat stays outside a box so its message field stays pinned at the bottom.
if st.session_state.page == "Documents":
    with st.container(key="page_Documents"):
        documents_page()
elif st.session_state.page == "History":
    with st.container(key="page_History"):
        history_page()
else:
    chat_page()
 
# Online: save this visitor's chats in their own browser whenever they change.
if not SAVE_TO_DISK:
    data = chats_to_json()
    if data != st.session_state.get("last_browser_save"):
        streamlit_js_eval(js_expressions=f"localStorage.setItem('{BROWSER_KEY}', {json.dumps(data)})",
                          key=f"save_browser_chats_{uuid.uuid4().hex}")
        st.session_state.last_browser_save = data

# On a phone the sidebar covers the page, so close it after a choice.
if st.session_state.pop("close_sidebar", False):
    st.html(f"""<script>
    /* {uuid.uuid4().hex} : a new text each time, so the browser runs it again */
    if (window.innerWidth <= 700) {{
      const side = document.querySelector('[data-testid="stSidebar"]');
      const button = document.querySelector('[data-testid="stSidebarCollapseButton"] button');
      if (side && button && side.dataset.collapsed !== "true") button.click();
    }}
    </script>""", unsafe_allow_javascript=True)

# Get the built-in document ready before the first question. It is indexed once for everybody.
if global_on():
    load_global_store(GLOBAL_PDF)
