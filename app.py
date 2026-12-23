# app.py
# KnowFlow AI - Streamlit web app (run: streamlit run app.py)
 
import datetime
import hashlib
import html
import json
import uuid
from pathlib import Path
from zoneinfo import ZoneInfo
 
import streamlit as st
from streamlit_js_eval import streamlit_js_eval
 
import config
from modules.embeddings import get_embedding_model
from modules.llm import get_llm
from modules.login_page import show_login_page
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
 
 
def show(html_text):
    st.markdown(html_text, unsafe_allow_html=True)
 
 
def go_to(page):
    st.session_state.page = page
 
 
def new_chat():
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
        "@keyframes step-pulse{from{opacity:.25}to{opacity:1}}")
# Sign out button sits at the right end of the name bar.
css += ('.st-key-logout{position:fixed;bottom:.75rem;left:220px;width:40px !important;z-index:5}'
        '[data-testid="stSidebar"][data-collapsed="true"] .st-key-logout{display:none}'
        '.st-key-logout button{background:transparent !important;border:none !important}'
        '[class*="_browser_chats"]{position:absolute !important;height:0 !important;overflow:hidden}'
        '.user-name{margin-right:44px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}')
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
            f'<div class="bubble-bot"><div class="bot-text">{safe(message["content"])}</div>'
            f'{source_chips(message["sources"])}</div>'
            f'<div class="time-bot">{message["time"]}</div></div></div>'
        )
 
 
def bot_box(content):
    """An assistant bubble, used while the answer is still being made."""
    return (f'<div class="row-bot"><div class="bot-avatar">{LOGO}</div>'
            f'<div class="bubble-bot">{content}</div></div>')
 
 
def answer_live(question):
    """Answer a question, showing each step and then the text as it is written."""
    box = st.empty()
    steps = []
 
    def on_step(message):
        steps.append(message)
        rows = "".join(f'<div class="step done"><span class="mi">check_circle</span>{safe(s)}</div>'
                       for s in steps[:-1])
        rows += f'<div class="step now"><span class="step-dot"></span>{safe(steps[-1])}...</div>'
        box.markdown(bot_box(rows), unsafe_allow_html=True)
 
    def on_text(text):
        if text.strip():
            box.markdown(bot_box(f'<div class="bot-text">{safe(text.strip())} ▌</div>'),
                         unsafe_allow_html=True)
 
    return ask(question, st.session_state.vector_store, load_llm, on_step, on_text)
 
 
def set_theme(theme):
    st.session_state.theme = theme
 
 
def top_bar(title, subtitle=None, icon=None):
    if st.session_state.vector_store is not None:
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
            st.session_state.page = "Chat"
            st.rerun()
 
    initials = "".join(part[0] for part in USER_NAME.split()[:2]).upper()
    show(f'<div class="user-card"><div class="user-avatar">{initials}</div>'
         f'<div class="user-name">{safe(USER_NAME)}</div></div>')
    st.button("", icon=":material/logout:", key="logout", help="Sign out", on_click=st.logout)
 
 
# ---------- Page: Documents ----------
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
            with menu_col.popover("", icon=":material/more_horiz:"):
                if st.button("View", icon=":material/visibility:", key=f"view_{index}", width="stretch"):
                    view_dialog(doc)
                st.download_button("Download", doc["data"], file_name=doc["name"], mime="application/pdf",
                                   icon=":material/download:", key=f"down_{index}", width="stretch")
                if st.button("Remove", icon=":material/delete:", key=f"remove_{index}", width="stretch"):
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
                with menu_col.popover("", icon=":material/more_horiz:"):
                    st.button("Open", icon=":material/chat:", key=f"menu_open_{chat_id}",
                              width="stretch", on_click=open_chat, args=(chat_id,))
                    if st.button("Rename", icon=":material/edit:", key=f"rename_{chat_id}", width="stretch"):
                        rename_dialog(chat_id)
                    if st.button("Delete", icon=":material/delete:", key=f"delete_{chat_id}", width="stretch"):
                        delete_chat_dialog(chat_id)
 
    live_search("hist_search", "histrow_")
 
 
# ---------- Page: Chat ----------
def chat_page():
    chat = st.session_state.chats[st.session_state.current_chat]
 
    if st.session_state.vector_store is None:
        with st.container(key="welcome"):
            show_chip()
            show('<div class="welcome-title">Upload documents to start chatting</div>'
                 '<div class="welcome-text">Add your PDFs on the Documents page, then come back '
                 'and ask anything. Answers come with page references.</div>')
            st.button("Upload documents", icon=":material/upload:", type="primary",
                      on_click=go_to, args=("Documents",))
        return
 
    suggested = None
    intro = st.empty()  # welcome + suggestions; cleared once a question is sent
    if not chat["messages"]:
        with intro.container(key="intro"):
            show_chip()
            show('<div class="welcome-title">Ask anything about your documents</div>'
                 '<div class="welcome-text">Answers come only from your uploaded PDFs, '
                 'with page references.</div>')
            suggestions = ["Summarize the key points", "List the important dates",
                           "Compare my documents"]
            for column, text in zip(st.columns(3), suggestions):
                if column.button(text, width="stretch"):
                    suggested = text
 
    for message in chat["messages"]:
        show_message(message)
 
    # Waiting for an answer? Then the last message is the user's question.
    waiting = bool(chat["messages"]) and chat["messages"][-1]["role"] == "user"
 
    # Step 1: take a new question (the box is locked while an answer is coming)
    question = st.chat_input("Ask a question about your documents...", disabled=waiting) or suggested
    if question and not waiting:
        if not chat["messages"]:
            chat["title"] = question[:40]  # first question becomes the chat title
        chat["messages"].append({"role": "user", "content": question, "time": now()})
        st.rerun()  # redraw at once: question shown, input box locked
 
    # Step 2: answer the waiting question, then unlock the box
    if waiting:
        answer, sources = answer_live(chat["messages"][-1]["content"])
        chat["messages"].append({"role": "assistant", "content": answer,
                                 "time": now(), "sources": sources})
        save_chats()
        st.rerun()  # redraw so the answer shows and the box unlocks
 
 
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
 