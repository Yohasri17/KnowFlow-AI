# app.py
# KnowFlow AI - Streamlit web app (run: streamlit run app.py)

import streamlit as st

from modules.embeddings import get_embedding_model
from modules.llm import get_llm
from modules.validators import validate_files
from modules.rag_pipeline import build_index, ask

st.set_page_config(page_title="KnowFlow AI", page_icon="📚", layout="wide")


# Load the models ONCE and reuse them (loading is slow)
@st.cache_resource
def load_embedding_model():
    return get_embedding_model()


@st.cache_resource
def load_llm():
    return get_llm()


# Memory that survives button clicks during one visit
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
    st.session_state.doc_names = []
    st.session_state.messages = []


# ---------- Sidebar: upload and process ----------
with st.sidebar:
    st.header("📄 Your documents")
    uploaded = st.file_uploader(
        "Upload up to 5 PDFs (10 MB each)",
        type="pdf",
        accept_multiple_files=True,
    )

    if st.button("Process documents", disabled=not uploaded, type="primary"):
        files = [(f.name, f.getvalue()) for f in uploaded]
        valid, errors = validate_files(files)

        for error in errors:
            st.error(error)

        if valid:
            with st.spinner("Reading, chunking and indexing..."):
                store, chunk_count = build_index(valid, load_embedding_model())
            st.session_state.vector_store = store
            st.session_state.doc_names = [name for name, data in valid]
            st.session_state.messages = []  # new documents -> fresh chat
            st.success(f"Indexed {len(valid)} file(s) into {chunk_count} chunks.")

    if st.session_state.doc_names:
        st.subheader("Ready to search")
        for name in st.session_state.doc_names:
            st.write(f"✅ {name}")


# ---------- Main area ----------
st.title("📚 KnowFlow AI")
st.caption("Ask questions across your PDFs. Answers come only from your documents.")

if st.session_state.vector_store is None:
    st.info("👈 Upload PDFs in the sidebar and click **Process documents** to start.")
    

# ---------- Chat ----------
def show_sources(sources):
    """Show where the answer came from, inside a collapsible box."""
    with st.expander(f"📎 Sources ({len(sources)})"):
        for s in sources:
            st.markdown(f"**{s['doc_name']}**, page {s['page']} (score {s['score']})")
            st.caption(s["snippet"] + "...")


with st.sidebar:
    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []

# Show the conversation so far
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            show_sources(message["sources"])

# Question box (disabled until documents are processed)
question = st.chat_input(
    "Ask a question about your documents...",
    disabled=st.session_state.vector_store is None,
)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking... (can take up to a minute)"):
            answer, sources = ask(question, st.session_state.vector_store, load_llm())
        st.markdown(answer)
        show_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )