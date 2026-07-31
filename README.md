# Agent Experience Memory on Valkey

A small, functional demo of Valkey Search inside an agent's inference loop. A [Strands Agents](https://strandsagents.com) data analyst works over a SQLite dataset with tools, and every task it completes becomes experience, stored and indexed in Valkey. When a similar task arrives later, a hybrid `FT.SEARCH` recalls what worked before and the agent plans from experience. This results in fewer steps, fewer tokens, and faster answers.

The whole thing runs on your machine with `docker compose up -d`, models included.

Run the same type of task twice and watch the difference:

| | Run 1 (no experience) | Run 2 (similar task) |
|---|---|---|
| Behavior | inspects schema, iterates on SQL | reuses recalled SQL |
| Tool calls | 3 to 5 | 1 to 2 |
| Tokens | ~4-6k | ~1-2k |
| Memory recall | n/a | single-digit ms |

(Illustrative. Actual numbers depend on the model; the UI shows them live.)

```mermaid
flowchart TD
    A["Task: 'Top categories by revenue in Q4?'"] --> B["Embed task<br/>with mxbai-embed-large on Ollama"]
    B --> C["Hybrid recall in Valkey<br/>one FT.SEARCH on idx:memory"]
    C --> D["Strands agent loop<br/>on Ollama"]
    D --> E["Remember the SQL<br/>that worked in Valkey"]

    P1["vector KNN<br/>seen a task like this?"] -.-> C
    P2["tag filter @outcome:{success}<br/>one I actually solved?"] -.-> C
    P3["numeric range @created_at<br/>recent enough to trust?"] -.-> C
```

## This is a big deal for inference

Agents are the dominant users of inference, and their cost is primarily driven by exploration. They often take steps rediscovering what the system already learned in a previous run. This demo shows how Valkey fixes it.

- **Hybrid search is the point** - Useful recall means similar, successful, and recent. valkey-search evaluates all three predicates server side in a single query.
- **Experience compounds** - Every run writes memory and every future run reads it. The agent improves with use, visible in the step and token counters on each answer.
- **It works with the Strands ecosystem** - Strands' [Valkey session manager](https://strandsagents.com/docs/community/session-managers/strands-valkey-session-manager/) persists conversation state within a session. This demo adds searchable experience across sessions, recalled by meaning.
- **It's still "just Valkey"** - Memories are plain hashes with expirable keys, operated like any Valkey deployment you already run.

## What runs where

Everything runs on your machine, in three containers `docker compose` brings up together:

| Container | Image | Job |
|---|---|---|
| `valkey` | `valkey/valkey-bundle` | Valkey with the valkey-search module already loaded |
| `ollama` | `ollama/ollama` | serves the agent model and the embedding model |
| `app` | built from `./Dockerfile` on `python:3.12-slim` | FastAPI JSON API and the demo UI |

A fourth short-lived container, `ollama-pull`, downloads the two models on first start and exits. The app waits for it.

## Prerequisites

- Docker with Compose v2 (`docker compose version` should print 2.x)
- About 8 GB of free disk for the images and the two Ollama models
- 8 GB of RAM is enough for the default `qwen2.5:3b`. With 16 GB, set `RESPONSE_MODEL_ID` to a larger tool-capable tag such as `qwen3:8b` for a sharper contrast between the two runs.

The demo itself needs Docker alone. The smoke test and the unit tests run on the host, so those want Python 3.10+ and `pip install -r requirements.txt`.

## Quick start

```bash
docker compose up -d      # then open http://localhost:8000
```

That builds the app image, starts Valkey and Ollama, pulls the configured response model and `mxbai-embed-large` into a named volume, creates the Valkey index, and seeds the sample dataset. First start downloads the models, so it takes a while; later starts are quick because the volume persists.

Watch it come up with `docker compose logs -f app`, and shut it down with `docker compose down`. Add `-v` to that to drop the model volume too.

To run the demo from a terminal instead of the browser:

```bash
docker compose exec app python -m app.cli
```

## How to use the demo

1. Ask: *"What were our top 5 product categories by revenue in Q4 2025?"*
   The agent has no prior experience, so it inspects the schema, writes SQL, and answers.
2. Ask: *"Show me the best selling categories by revenue during Q1 2026"*
   Different words, different quarter, same shape of task. The memory panel lights up with the recalled strategy (including the exact SQL that worked), and the run finishes in fewer steps and fewer tokens.
3. Click *"forget everything"* and re-run step 2. Exploration is back. That difference is Valkey's role in this workflow.

The dataset is deterministic (seeded RNG), so answers are stable across machines. It is created automatically on first start; to rebuild it, run
`docker compose exec app python -m app.seed_data`.

Any tool-capable Ollama model works as the agent; set `RESPONSE_MODEL_ID` to swap. Smaller models are faster and often better for this demo, while larger models can provide a sharper contrast between the first run and the recalled second run. Tool call count is the clearest signal to watch, since token accounting depends on what the model backend reports.

## Making it faster

### ⚠️ More Docker resources

Because the local Ollama models run inside Docker on CPU, giving Docker more RAM and CPU cores can noticeably improve responsiveness. In Docker Desktop, open Settings or Preferences, then increase Resources (for example, 8+ GB of RAM and 2+ CPUs if your machine allows it). After changing those settings, apply the changes and restart Docker. This is especially helpful on the first run, when the models are still warming up.

The default local runtime is intentionally lightweight: the app uses `qwen2.5:3b` and a short agent loop so the demo stays responsive without sacrificing the Valkey recall story.

### Faster models on macOS

Ollama inside Docker has no access to Apple's GPU, so it runs on CPU. If you already have [Ollama](https://ollama.com) installed on the host, point the app at it and the agent gets several times faster:

```bash
ollama pull qwen3:8b
ollama pull mxbai-embed-large

echo 'OLLAMA_HOST=http://host.docker.internal:11434' >> .env
echo 'RESPONSE_MODEL_ID=qwen3:8b' >> .env
docker compose up -d --no-deps valkey app
```

`--no-deps` is what keeps the containerized Ollama out of it.

## HTTP API (headless use)

The web UI is a thin client over three endpoints, so everything works from curl or a script:

```bash
# run a task
curl -s localhost:8000/api/run -H 'Content-Type: application/json' \
  -d '{"task": "What were our top 5 product categories by revenue in Q4 2025?"}'
# -> {"answer": ..., "outcome": "success", "recalled": [...], "events": [...],
#     "stats": {"steps": ..., "tokens_total": ...},
#     "timings": {"recall_ms": ..., "total_ms": ...}}

# how many experiences are in memory
curl -s localhost:8000/api/stats

# wipe the agent's memory (handy when rehearsing the demo)
curl -s -X POST localhost:8000/api/forget
```

## Pointing at a managed Valkey

`VALKEY_HOST` and `VALKEY_PORT` are the only things that tie the app to the container. ElastiCache for Valkey 9.0 carries the search module, so
`FT.CREATE` and the hybrid `FT.SEARCH` behave there exactly as they do here. Set the two variables in `.env` and start the demo the usual way. The app
talks to the managed endpoint with no code change.

## Configurable values

| Env var | Default | What it does |
|---|---|---|
| `RECALL_MAX_DISTANCE` | `0.5` | Max cosine distance for a memory to count as similar. Lower is stricter. |
| `RECALL_MAX_AGE_DAYS` | `30` | The numeric leg of the hybrid query; older experience is ignored. |
| `RESPONSE_MODEL_ID` | `qwen2.5:3b` | Any tool-capable Ollama tag. |
| `EMBEDDING_MODEL_ID` | `mxbai-embed-large` | Any Ollama embedding model. Change `EMBEDDING_DIM` in `app/config.py` to match if it isn't 1024. |
| `OLLAMA_HOST` | `http://ollama:11434` | Point at `http://host.docker.internal:11434` to use an Ollama on the host. |
| `VALKEY_HOST` | `valkey` | Point at a managed endpoint to run against ElastiCache. |

Compose reads these from `.env`. Copying `.env.example` is optional, since every value already has a working default.

## License

MIT. See [LICENSE](LICENSE).
