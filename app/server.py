"""FastAPI server: JSON API plus the single-file demo UI.

Run:  docker compose up -d   then open http://localhost:8000
"""

import pathlib

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import config, memory
from .analyst import run_task

app = FastAPI(title="The Analyst That Remembers")


@app.on_event("startup")
def startup() -> None:
    memory.create_index()
    if not config.DB_PATH.exists():
        from . import seed_data
        seed_data.build()


class TaskRequest(BaseModel):
    task: str


@app.post("/api/run")
def api_run(request: TaskRequest) -> dict:
    return run_task(request.task.strip())


@app.get("/api/stats")
def api_stats() -> dict:
    return {"experiences": memory.count()}


@app.post("/api/forget")
def api_forget() -> dict:
    """Wipe the agent's memory, handy when rehearsing the demo."""
    return {"deleted": memory.forget()}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(pathlib.Path(__file__).parent / "ui" / "index.html")
