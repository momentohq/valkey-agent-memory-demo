"""Settings. The recall knobs are the interesting part of the demo."""

import os
import pathlib

VALKEY_HOST = os.getenv("VALKEY_HOST", "localhost")
VALKEY_PORT = int(os.getenv("VALKEY_PORT", "6379"))
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

# Any tool-capable Ollama model works as the responder.
RESPONSE_MODEL = os.getenv("RESPONSE_MODEL_ID", "qwen2.5:3b")

# Embeddings come from Ollama. mxbai-embed-large returns 1024 dimensions;
# change both together if you swap the model.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL_ID", "mxbai-embed-large")
EMBEDDING_DIM = 1024

# How recall behaves: how many memories to fetch, how similar they must be,
# and how recent they must be.
RECALL_TOP_K = 3
RECALL_MAX_DISTANCE = float(os.getenv("RECALL_MAX_DISTANCE", "0.5"))
RECALL_MAX_AGE_DAYS = int(os.getenv("RECALL_MAX_AGE_DAYS", "30"))

# Room for a cold run to explore (list_tables, a SQL attempt or two, answer)
# without tripping the cap and getting recorded as a failure.
MAX_AGENT_TURNS = 6
SQL_ROW_LIMIT = 50
ENABLE_REFLECTION = False

MEMORY_INDEX = "idx:memory"
MEMORY_PREFIX = "memory:"
DB_PATH = pathlib.Path("data/store.db")
