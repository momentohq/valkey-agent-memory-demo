"""Unit tests for the pure logic. Needs neither Valkey nor AWS.

Run:  python -m pytest tests/ -q
"""

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from app.analyst import BASE_SYSTEM, system_prompt


def test_system_prompt_without_memories_is_base():
    assert system_prompt([]) == BASE_SYSTEM


def test_system_prompt_injects_experience():
    prompt = system_prompt(
        [{"task": "top categories", "strategy": "join order_items to products",
          "distance": 0.08, "steps": 3}]
    )
    assert "Prior experience" in prompt
    assert "join order_items to products" in prompt
    assert "similarity 0.92" in prompt


def test_runtime_defaults_are_lightweight():
    from app import config

    assert config.ENABLE_REFLECTION is False
    assert config.MAX_AGENT_TURNS <= 6


def test_stored_strategy_keeps_the_sql_and_drops_the_numbers():
    from app.analyst import strategy_from

    strategy = strategy_from([
        {"tool": "list_tables", "input": {}},
        {"tool": "run_sql", "input": {"query": "SELECT category, SUM(quantity) FROM x"}},
    ])
    assert "SELECT category" in strategy
    assert "list_tables" not in strategy


def test_strategy_is_honest_when_no_sql_ran():
    from app.analyst import strategy_from

    assert "no new SQL" in strategy_from([])


def test_base_system_includes_compact_schema_hint():
    assert "customers" in BASE_SYSTEM
    assert "products" in BASE_SYSTEM
    assert "orders" in BASE_SYSTEM
    assert "order_items" in BASE_SYSTEM


def _seeded(tmp_path, monkeypatch):
    from app import config, seed_data

    monkeypatch.setattr(config, "DB_PATH", tmp_path / "store.db")
    seed_data.build(config.DB_PATH)


def test_read_only_connection_rejects_writes(tmp_path, monkeypatch):
    from app.analyst import run_sql

    _seeded(tmp_path, monkeypatch)
    assert "SQL error" in run_sql("DROP TABLE orders")
    assert "SQL error" in run_sql("DELETE FROM orders")


def test_run_sql_selects_and_limits_rows(tmp_path, monkeypatch):
    from app import config
    from app.analyst import run_sql

    _seeded(tmp_path, monkeypatch)
    assert len(json.loads(run_sql("SELECT * FROM orders"))["rows"]) == config.SQL_ROW_LIMIT
    result = json.loads(run_sql("SELECT COUNT(*) FROM customers"))
    assert result["rows"][0][0] == 400


def test_list_tables_reports_schema(tmp_path, monkeypatch):
    from app.analyst import list_tables

    _seeded(tmp_path, monkeypatch)
    listing = list_tables()
    for table in ("customers", "products", "orders", "order_items"):
        assert table in listing


def test_seed_data_is_deterministic(tmp_path):
    import hashlib

    from app import seed_data

    digests = set()
    for name in ("a.db", "b.db"):
        seed_data.build(tmp_path / name)
        digests.add(hashlib.sha256((tmp_path / name).read_bytes()).hexdigest())
    assert len(digests) == 1


def test_recall_query_returns_the_distance_it_filters_on():
    from app import memory

    args = memory.build_recall_query(0).get_args()

    assert "RETURN" in args
    assert "distance" in args           # returned, so the cutoff can be applied
    assert "AS distance" in " ".join(str(a) for a in args)
