"""All project settings in one place."""

# Local models served by Ollama
LLM_MODEL = "llama3.1:8b"
EMBEDDING_MODEL = "nomic-embed-text"

# Context window we ask Ollama to use (see the note below)
LLM_NUM_CTX = 8192

# Folders
VECTOR_DB_PATH = "../data/qdrant"