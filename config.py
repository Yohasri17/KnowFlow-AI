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

# --- Models ---
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 200       # longest answer the LLM may write