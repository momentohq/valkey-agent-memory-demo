"""End-to-end smoke test for the Valkey side of the demo. Needs no AWS.

Uses synthetic embeddings to verify, against a real valkey-bundle instance,
the exact hybrid query the agent relies on: KNN + tag filter + numeric range
in one FT.SEARCH, plus the distance cutoff.

Run (after `docker compose up -d`):
    python scripts/smoke_test.py
"""

import math
import pathlib
import struct
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from app import config, memory


def unit_vector(angle: float) -> bytes:
    """Deterministic embedding stand-in; nearby angles => small cosine distance."""
    values = [math.cos(angle), math.sin(angle)] + [0.0] * (config.EMBEDDING_DIM - 2)
    return struct.pack(f"<{config.EMBEDDING_DIM}f", *values)


def main() -> None:
    assert memory.db.ping(), "Valkey did not respond to PING"
    print("ok: connected to Valkey")
    assert "search" in str(memory.db.execute_command("MODULE", "LIST")).lower(), \
        "valkey-search module not loaded"
    print("ok: search module loaded")

    memory.forget()
    memory.create_index()
    print("ok: idx:memory created")

    # Four experiences that differ along each leg of the hybrid query.
    memory.remember("similar successful recent", unit_vector(0.00),
                    "the right strategy", "success", steps=3)
    memory.remember("similar but failed", unit_vector(0.05), "n/a", "failure", steps=12)
    memory.remember("unrelated success", unit_vector(2.00),
                    "irrelevant strategy", "success", steps=4)
    stale_key = memory.remember("similar success but ancient", unit_vector(0.02),
                                "stale strategy", "success", steps=2)
    memory.db.hset(stale_key, "created_at",
                   int(time.time()) - (config.RECALL_MAX_AGE_DAYS + 5) * 86400)

    recalled = memory.recall(unit_vector(0.01))
    tasks = [m["task"] for m in recalled]
    assert "similar successful recent" in tasks, recalled
    assert "similar but failed" not in tasks, "tag filter leg failed"
    assert "similar success but ancient" not in tasks, "numeric recency leg failed"
    assert "unrelated success" not in tasks, "distance cutoff failed"
    print(f"ok: hybrid recall returned exactly the right memory "
          f"(distance {recalled[0]['distance']:.4f})")

    assert recalled[0]["strategy"] == "the right strategy"
    assert recalled[0]["steps"] == 3
    print("ok: strategy and steps fields round-trip")

    assert memory.count() == 4
    print(f"ok: FT.INFO reports {memory.count()} experiences")

    memory.forget()
    print("\nAll smoke tests passed. The hybrid memory query works end to end.")


if __name__ == "__main__":
    main()
