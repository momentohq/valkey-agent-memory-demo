"""The Strands analyst agent, wrapped in an experience loop.

    embed the task
    recall similar experience from Valkey
    run the agent with that experience in its system prompt
    reflect on what worked and remember it

The second run of a similar task recalls the first: fewer steps, fewer
tokens, a faster answer.
"""

import json
import sqlite3
import time

from strands import Agent, tool

from . import config, memory

BASE_SYSTEM = (
    "You are a concise data analyst over a SQLite e-commerce database. "
    "The schema is: customers(id, name, state, joined_date), "
    "products(id, name, category, price), orders(id, customer_id, order_date, status), "
    "and order_items(order_id, product_id, quantity, unit_price). "
    "Answer the user's question directly. Prefer the fewest steps possible. "
    "If prior experience below shows a working approach, reuse its SQL directly "
    "and skip schema exploration. State the final answer clearly with key numbers."
)

REFLECT_SYSTEM = (
    "You just completed a data-analysis task. In 2 sentences, record the "
    "approach that worked so a future agent can reuse it. Name the tables "
    "and joins that mattered and include the final SQL verbatim. Leave the "
    "numbers out of it; the data may change."
)


@tool
def list_tables() -> str:
    """List every table with its columns, types, and row count."""
    db = connect_readonly()
    lines = []
    for (table,) in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"):
        columns = ", ".join(f"{c[1]} {c[2]}" for c in db.execute(f"PRAGMA table_info({table})"))
        rows = db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        lines.append(f"{table} ({rows} rows): {columns}")
    db.close()
    return "\n".join(lines)


@tool
def run_sql(query: str) -> str:
    """Run one SQL SELECT (SQLite dialect) against the store database.

    Args:
        query: A SELECT statement. Returns at most 50 rows as JSON.
    """
    db = connect_readonly()
    try:
        cursor = db.execute(query)
        return json.dumps({"columns": [d[0] for d in cursor.description],
                           "rows": cursor.fetchmany(config.SQL_ROW_LIMIT)})
    except sqlite3.Error as e:
        return f"SQL error: {e}"
    finally:
        db.close()


def connect_readonly() -> sqlite3.Connection:
    # mode=ro is the whole write guard: SQLite rejects writes on its own.
    return sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)


def chat_model():
    """The model behind the agent."""
    from strands.models.ollama import OllamaModel

    return OllamaModel(host=config.OLLAMA_HOST,
                       model_id=config.RESPONSE_MODEL,
                       temperature=0.0,
                       max_tokens=256,
                       options={"num_ctx": 2048, "num_predict": 256})


def system_prompt(memories: list[dict]) -> str:
    if not memories:
        return BASE_SYSTEM
    experience = "\n".join(
        f"{i}. (similarity {1 - m['distance']:.2f}, solved in {m['steps']} steps) "
        f"Task: {m['task']}\n   What worked: {m['strategy']}"
        for i, m in enumerate(memories, 1)
    )
    return f"{BASE_SYSTEM}\n\n## Prior experience (recalled from memory)\n{experience}"


def run_task(task: str) -> dict:
    started = time.perf_counter()
    vector = memory.embed(task)

    t = time.perf_counter()
    memories = memory.recall(vector)
    recall_ms = round((time.perf_counter() - t) * 1000, 1)

    analyst = Agent(model=chat_model(), system_prompt=system_prompt(memories),
                    tools=[list_tables, run_sql], callback_handler=None)
    result = analyst(task, limits={"turns": config.MAX_AGENT_TURNS})

    tool_calls = [{"tool": block["toolUse"]["name"], "input": block["toolUse"]["input"]}
                  for message in analyst.messages
                  for block in message.get("content", [])
                  if "toolUse" in block]
    solved = result.stop_reason == "end_turn"
    answer = str(result).strip() if solved else f"Stopped early ({result.stop_reason})."

    strategy = strategy_from(tool_calls) if solved else "Run failed."
    if config.ENABLE_REFLECTION and solved:
        strategy = reflect(task, tool_calls, answer)
    memory.remember(task, vector, strategy,
                    "success" if solved else "failure", len(tool_calls))

    return {
        "answer": answer,
        "outcome": "success" if solved else "failure",
        "recalled": memories,
        "events": tool_calls,
        "stats": {"steps": len(tool_calls),
                  "tokens_total": result.metrics.accumulated_usage["totalTokens"]},
        "timings": {"recall_ms": recall_ms,
                    "total_ms": round((time.perf_counter() - started) * 1000, 1)},
    }


def strategy_from(tool_calls: list[dict]) -> str:
    """The reusable half of a run: the SQL that worked, not the numbers it
    returned. Storing the answer instead would teach the next agent to repeat
    last quarter's figures for this quarter's question.
    """
    sql = [c["input"]["query"] for c in tool_calls
           if c["tool"] == "run_sql" and "query" in c["input"]]
    if not sql:
        return "Answered from recalled experience; no new SQL was needed."
    return "This SQL worked:\n" + "\n".join(sql)


def reflect(task: str, tool_calls: list[dict], answer: str) -> str:
    """Ask the model to write the reusable lesson from this run."""
    reflector = Agent(model=chat_model(), system_prompt=REFLECT_SYSTEM,
                      callback_handler=None)
    return str(reflector(
        f"Task: {task}\nTool calls: {json.dumps(tool_calls)}\nAnswer: {answer}"
    )).strip()
