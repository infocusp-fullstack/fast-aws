"""HTTP routes. Thin on purpose: all logic lives in app.core.service."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from app.config import get_settings
from app.core import llm, service
from app.core.github import GitHubError
from app.core.schemas import ModelChoice, Run, RunSummary
from app.core.store import Store

router = APIRouter(prefix="/api")

# Strong references, so in-flight reviews aren't garbage-collected.
_tasks: set[asyncio.Task] = set()


def _store(request: Request) -> Store:
    return request.app.state.store


class ReviewRequest(BaseModel):
    pr_url: str
    # Optional per-review override of the active model.
    provider: str | None = None
    model: str | None = None


# --- Models -------------------------------------------------------------------------


@router.get("/models")
async def list_models(request: Request) -> dict:
    """Every provider, whether it is usable, and its models."""

    async def describe(provider: llm.Provider) -> dict:
        try:
            models = await provider.list_models()
            return {
                "id": provider.id,
                "label": provider.label,
                "available": True,
                "error": None,
                "models": [m.__dict__ for m in models],
            }
        except llm.ProviderError as exc:
            return {
                "id": provider.id,
                "label": provider.label,
                "available": False,
                "error": str(exc),
                "models": [],
            }

    providers = await asyncio.gather(*(describe(p) for p in llm.PROVIDERS.values()))
    return {"active": service.active_model(_store(request)), "providers": providers}


@router.get("/settings")
async def get_settings_route(request: Request) -> dict:
    s = get_settings()
    return {
        "active": service.active_model(_store(request)),
        "limits": {
            "max_files": s.max_files,
            "max_patch_chars": s.max_patch_chars,
            "max_concurrency": s.max_concurrency,
            "ollama_num_ctx": s.ollama_num_ctx,
        },
        "github_token_set": bool(s.github_token),
    }


@router.put("/settings/model")
async def set_active_model(choice: ModelChoice, request: Request) -> ModelChoice:
    """Switch the model new reviews use. Takes effect immediately."""
    choice = await _check(choice)
    _store(request).set_model_choice(choice)
    return choice


# --- Reviews ------------------------------------------------------------------------


@router.post("/reviews", status_code=202)
async def create_review(body: ReviewRequest, request: Request) -> Run:
    store = _store(request)
    choice = service.active_model(store)
    if body.provider or body.model:
        choice = ModelChoice(
            provider=body.provider or choice.provider, model=body.model or choice.model
        )
    choice = await _check(choice)

    try:
        run = service.start_run(store, body.pr_url, choice)
    except GitHubError as exc:
        raise HTTPException(400, str(exc)) from exc

    task = asyncio.create_task(service.execute_run(store, run.id))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
    return run


@router.get("/reviews")
async def list_reviews(request: Request, limit: int = 50) -> list[RunSummary]:
    return _store(request).list_runs(limit=min(max(limit, 1), 200))


@router.get("/reviews/{run_id}")
async def get_review(run_id: str, request: Request) -> Run:
    run = _store(request).get_run(run_id)
    if run is None:
        raise HTTPException(404, "Review not found")
    return run


@router.delete("/reviews/{run_id}", status_code=204)
async def delete_review(run_id: str, request: Request) -> None:
    if not _store(request).delete_run(run_id):
        raise HTTPException(404, "Review not found")


async def _check(choice: ModelChoice) -> ModelChoice:
    try:
        model = await llm.check_model(choice.provider, choice.model)
    except llm.ProviderError as exc:
        raise HTTPException(400, str(exc)) from exc
    return ModelChoice(provider=choice.provider, model=model)
