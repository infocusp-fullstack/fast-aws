"""FastAPI application.

    uv run uvicorn app.main:app --reload --port 8000
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.config import get_settings
from app.core.store import SQLiteStore

START_TIME = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI):
    store = SQLiteStore(get_settings().db_path)
    # Reviews run as in-process tasks, so a restart orphans any in flight.
    store.fail_unfinished_runs("Interrupted: the server restarted during this review.")
    app.state.store = store
    yield


app = FastAPI(
    title="PR Reviewer API",
    description="Reviews public GitHub pull requests with a LangGraph pipeline.",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origin_list,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/health")
def health_check() -> dict:
    return {"status": "healthy", "uptime_seconds": round(time.time() - START_TIME, 2)}
