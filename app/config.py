"""Settings. The recall knobs are the interesting part of the demo."""

import os
import pathlib

VALKEY_HOST = os.getenv("VALKEY_HOST", "localhost")
VALKEY_PORT = int(os.getenv("VALKEY_PORT", "6379"))
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

# Any tool-capable Ollama model works as the responder.
RESPONSE_MODEL = os.getenv("RESPONSE_MODEL_ID", "qwen2.5:3b")

# The local embedding dimensionality used by the demo.
EMBEDDING_DIM = 1024

# How recall behaves: how many memories to fetch and how recent they must be.
RECALL_TOP_K = 3
RECALL_MAX_AGE_DAYS = int(os.getenv("RECALL_MAX_AGE_DAYS", "30"))

MAX_AGENT_TURNS = 3
SQL_ROW_LIMIT = 50
ENABLE_REFLECTION = False

MEMORY_INDEX = "idx:memory"
MEMORY_PREFIX = "memory:"
DB_PATH = pathlib.Path("data/store.db")
