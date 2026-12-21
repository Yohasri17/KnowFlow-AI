# 📚 KnowFlow AI – Multi-PDF Question Answering with RAG

Upload multiple PDFs and ask questions in plain English. KnowFlow AI finds the
most relevant passages across your documents and uses a small open-source LLM
to write an answer **with source citations** (file name + page number).

Runs 100% free: open-source models, no paid APIs, no API keys.

## ✨ Features
- Upload up to 5 PDFs at once (10 MB each, 25 MB / 200 pages total)
- Semantic search: finds answers by meaning, not exact keywords
- Answers across multiple documents, with file and page citations
- Says "I couldn't find this" instead of making things up
- File validation: rejects non-PDFs, empty, corrupted, duplicate and scanned files

## 🛠️ Tech stack
| Part | Tool |
|---|---|
| UI | Streamlit |
| PDF text extraction | PyMuPDF |
| Chunking | LangChain RecursiveCharacterTextSplitter |
| Embeddings | Sentence Transformers (all-MiniLM-L6-v2) |
| Vector search | FAISS (CPU) |
| LLM | Qwen2.5-0.5B-Instruct (Hugging Face Transformers) |
| Tests | pytest |

## ⚙️ How it works (RAG pipeline)
1. **Upload** → PDFs are validated
2. **Extract** → text is read page by page
3. **Chunk** → text is split into ~800-character pieces
4. **Embed** → each chunk becomes a 384-number vector
5. **Index** → vectors are stored in FAISS
6. **Ask** → the question is embedded and the 4 closest chunks are found
7. **Answer** → the LLM answers using only those chunks, with citations

## 📁 Project structure
```
app.py                  Streamlit web app
config.py               All settings (limits, chunk size, models)
modules/
  pdf_loader.py         PDF → pages
  chunking.py           pages → chunks
  embeddings.py         embedding model
  vector_store.py       FAISS index + search
  prompts.py            LLM instructions + context
  llm.py                loads the LLM, generates answers
  rag_pipeline.py       connects everything: build_index() and ask()
  validators.py         upload checks
tests/test_core.py      automated tests
```

## 🚀 Run locally
```bash
git clone https://github.com/yohasri17/KnowFlow-AI.git
cd KnowFlow-AI
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
The first run downloads the models (about 1.1 GB).

## 🧪 Run tests
```bash
python -m pytest -v
```

## ⚠️ Limitations
- Text-based PDFs only (no OCR for scanned PDFs)
- A small CPU model means answers take 10–60 seconds and are fairly simple
- Documents are kept only for the current browser session

## 🔮 Future ideas
OCR for scanned PDFs · DOCX/TXT support · highlighted PDF preview ·
hybrid keyword + semantic search · RAG evaluation with RAGAS