"""All project settings in one place."""
from pathlib import Path

# Local models served by Ollama
LLM_MODEL = "llama3.1:8b"
EMBEDDING_MODEL = "nomic-embed-text"
LLM_NUM_CTX = 8192

# Folders (computed from the file location, so they work from any directory)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DOCS_DIR = PROJECT_ROOT / "data" / "raw"
VECTOR_DB_PATH = str(PROJECT_ROOT / "data" / "qdrant")
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHILDREN_FILE = PROCESSED_DIR / "children.jsonl"
PARENTS_FILE = PROCESSED_DIR / "parents.jsonl"
MANIFEST_FILE = PROCESSED_DIR / "manifest.json"
CHUNKING_VERSION = "v1"

VERSIONS = ["1.36", "1.37"]
SECTIONS = ["concepts", "tasks", "tutorials"]

DOC_BASE_URLS = {
    "1.36": "https://v1-36.docs.kubernetes.io",   # older version → archive site
    "1.37": "https://kubernetes.io",              # newest version → main site
}

MIN_CHARS = 200   # skip pages with almost no text

CHILD_TARGET_CHARS = 1200
CHILD_MAX_CHARS = 1800
MIN_CHILD_CHARS = 250
CODE_BLOCK_MAX_CHARS = 3000
PARENT_MAX_CHARS = 4800
OVERLAP_CHARS = 150
HARD_MAX_CHARS = 4000
MIN_CONTENT_WORDS = 5