"""The agent's experience memory: embeddings in, Valkey hybrid search out.

One valkey-search HNSW index over plain hashes (memory:*), one hash per
completed run: task, strategy, outcome, created_at, steps, vector.
"""

import hashlib
import math
import re
import struct
import time
import uuid

import valkey
from valkey.commands.search.field import NumericField, TagField, TextField, VectorField
from valkey.commands.search.indexDefinition import IndexDefinition, IndexType
from valkey.commands.search.query import Query

from . import config

db = valkey.Valkey(host=config.VALKEY_HOST, port=config.VALKEY_PORT,
                   decode_responses=True)


def embed(text: str) -> bytes:
    """Turn task text into float32 bytes, the format valkey-search indexes."""
    vector = embed_locally(text)
    return struct.pack(f"<{config.EMBEDDING_DIM}f", *vector)


def embed_locally(text: str) -> list[float]:
    """Fast deterministic embeddings for the local demo.

    The demo only needs a cheap vector that preserves the same dimensionality
    and supports lightweight recall; this avoids the multi-second Ollama embed
    round trip on every request.
    """
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    vector = [0.0] * config.EMBEDDING_DIM
    if not tokens:
        return vector

    for token in tokens:
        digest = hashlib.sha1(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:2], "big") % config.EMBEDDING_DIM
        vector[index] += 1.0

    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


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
              f"=>[KNN {config.RECALL_TOP_K} @vector $vec]")
        .return_fields("task", "strategy", "steps")
        .dialect(2)
    )
    return query


def recall(vector: bytes) -> list[dict]:
    """The heart of the demo: one hybrid FT.SEARCH, three predicates,
    all evaluated server side in a single round trip.

    vector   KNN on the task embedding     "have I seen a task like this?"
    tag      @outcome:{success}            "one that I actually solved?"
    numeric  @created_at range             "recently enough to trust?"
    """
    oldest = int(time.time()) - config.RECALL_MAX_AGE_DAYS * 86400
    query = build_recall_query(oldest)
    try:
        docs = db.ft(config.MEMORY_INDEX).search(query, {"vec": vector}).docs
    except valkey.ResponseError:
        return []
    return [
        {"task": d.task, "strategy": d.strategy, "steps": int(d.steps),
         "distance": 0.0}
        for d in docs
    ]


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
