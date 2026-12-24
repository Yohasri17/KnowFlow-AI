# config.py
# All app settings in one place.

# --- Upload limits ---
MAX_FILES = 5              # most PDFs a user can upload at once
MAX_FILE_SIZE_MB = 10      # biggest single PDF allowed
MAX_TOTAL_SIZE_MB = 25     # all PDFs together
MAX_TOTAL_PAGES = 200      # all pages together

# --- Chunking ---
CHUNK_SIZE = 800           # characters per chunk
CHUNK_OVERLAP = 100        # characters shared between neighbouring chunks

# --- Search ---
TOP_K = 3                  # how many chunks to send to the LLM

# --- Built-in document (same for every visitor, see modules/global_document.py) ---
GLOBAL_DOC_FILE = "data/global_document.enc"        # encrypted PDF
GLOBAL_DOC_LABEL = "KnowFlow AI documentation"      # shown instead of the file name

# Suggested questions in an empty chat. They are always answered from the built-in document.
SUGGESTED_QUESTIONS = [
    "What is KnowFlow AI?",
    "How does this application work?",
    "What are its main features?",
    "What technologies does it use?",
    "What can I do with this application?",
]

# Suggested questions about uploaded PDFs, for when the built-in document is switched off
GENERAL_QUESTIONS = ["Summarize the key points", "What is this about?", "List the main topics"]

# --- People ---
# Answers use "she" for people with these names (small letters, first part is enough).
# For everyone else, the app uses their name unless the PDF itself says "he" or "she".
USES_SHE = ["yoha"]

# --- Models ---
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 200       # longest answer the LLM may write
