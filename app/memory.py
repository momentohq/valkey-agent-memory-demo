"""The agent's experience memory: embeddings in, Valkey hybrid search out.

One valkey-search HNSW index over plain hashes (memory:*), one hash per
completed run: task, strategy, outcome, created_at, steps, vector.
"""

import struct
import time
import uuid

import ollama
import valkey
from valkey.commands.search.field import NumericField, TagField, TextField, VectorField
from valkey.commands.search.indexDefinition import IndexDefinition, IndexType
from valkey.commands.search.query import Query

from . import config

db = valkey.Valkey(host=config.VALKEY_HOST, port=config.VALKEY_PORT,
                   decode_responses=True)
embedder = ollama.Client(host=config.OLLAMA_HOST)


def embed(text: str) -> bytes:
    """Embed the task with mxbai-embed-large, packed as the float32 bytes
    valkey-search indexes.

    Meaning, not wording, is what makes recall work: "top categories by
    revenue" and "best selling categories" land near each other here.
    """
    vector = embedder.embed(model=config.EMBEDDING_MODEL, input=text).embeddings[0]
    return struct.pack(f"<{config.EMBEDDING_DIM}f", *vector)


def create_index() -> None:
    """Create the memory index. Safe to call again after a restart."""
    try:
        db.ft(config.MEMORY_INDEX).create_index(
            fields=(
                TextField("task"),
                TextField("strategy"),
                TagField("outcome"),
                NumericField("created_at"),
                NumericField("steps"),
                VectorField("vector", "HNSW", {
                    "TYPE": "FLOAT32",
                    "DIM": config.EMBEDDING_DIM,
                    "DISTANCE_METRIC": "COSINE",
                }),
            ),
            definition=IndexDefinition(prefix=[config.MEMORY_PREFIX],
                                       index_type=IndexType.HASH),
        )
    except valkey.ResponseError as e:
        if "already exists" not in str(e).lower():
            raise


def build_recall_query(oldest: int) -> Query:
    query = (
        Query(f"(@outcome:{{success}} @created_at:[{oldest} +inf])"
              f"=>[KNN {config.RECALL_TOP_K} @vector $vec AS distance]")
        .return_fields("task", "strategy", "steps", "distance")
        .dialect(2)
    )
    return query


def recall(vector: bytes) -> list[dict]:
    """The heart of the demo: one hybrid FT.SEARCH, three predicates,
    all evaluated server side in a single round trip.

    vector   KNN on the task embedding     "have I seen a task like this?"
    tag      @outcome:{success}            "one that I actually solved?"
    numeric  @created_at range             "recently enough to trust?"

    KNN always returns its K nearest, however far away they are, so the
    distance cutoff below is what lets recall come back empty on a task the
    agent has genuinely never seen.
    """
    oldest = int(time.time()) - config.RECALL_MAX_AGE_DAYS * 86400
    query = build_recall_query(oldest)
    try:
        docs = db.ft(config.MEMORY_INDEX).search(query, {"vec": vector}).docs
    except valkey.ResponseError:
        return []
    memories = [
        {"task": d.task, "strategy": d.strategy, "steps": int(d.steps),
         "distance": float(d.distance)}
        for d in docs
    ]
    return sorted((m for m in memories if m["distance"] <= config.RECALL_MAX_DISTANCE),
                  key=lambda m: m["distance"])


def remember(task: str, vector: bytes, strategy: str, outcome: str, steps: int) -> str:
    """Store one completed run as experience. Returns the new key."""
    key = f"{config.MEMORY_PREFIX}{uuid.uuid4().hex[:8]}"
    db.hset(key, mapping={
        "task": task, "strategy": strategy, "outcome": outcome,
        "created_at": int(time.time()), "steps": steps, "vector": vector,
    })
    return key


def count() -> int:
    return int(db.ft(config.MEMORY_INDEX).info()["num_docs"])


def forget() -> int:
    """Delete every memory. Returns how many were removed."""
    keys = list(db.scan_iter(f"{config.MEMORY_PREFIX}*"))
    if keys:
        db.delete(*keys)
    return len(keys)
