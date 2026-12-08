"""The entry points for running a review, independent of any web framework.

FastAPI calls these today. A Lambda deployment calls the same two functions:
an API handler calls `start_run` and hands the run ID to a worker invocation
(async invoke or SQS), which calls `execute_run`. The dashboard only ever polls
`GET /api/reviews/{id}`, so it works unchanged with either.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable

from app.config import get_settings
from app.core import github
from app.core.graph import build_graph
from app.core.schemas import ModelChoice, ReviewResult, Run, RunEvent
from app.core.store import Store, now_iso

_graph = build_graph()


def active_model(store: Store) -> ModelChoice:
    """The model new reviews use unless a request names one."""
    s = get_settings()
    return store.get_model_choice() or ModelChoice(
        provider=s.default_provider, model=s.default_model
    )


def start_run(store: Store, pr_url: str, choice: ModelChoice | None = None) -> Run:
    """Validate the URL and record a queued run. Raises GitHubError on a bad URL."""
    owner, repo, number = github.parse_pr_url(pr_url)
    choice = choice or active_model(store)
    stamp = now_iso()
    run = Run(
        id=uuid.uuid4().hex,
        pr_url=f"https://github.com/{owner}/{repo}/pull/{number}",
        provider=choice.provider,
        model=choice.model,
        status="queued",
        created_at=stamp,
        updated_at=stamp,
    )
    store.create_run(run)
    return run


async def execute_run(
    store: Store, run_id: str, on_event: Callable[[RunEvent], None] | None = None
) -> None:
    """Run the graph for a queued run, recording progress as it goes. Never raises.

    `on_event` sees each progress event as it is recorded (the CLI's --verbose).
    """
    run = store.get_run(run_id)
    if run is None:
        return

    def event(kind: str, message: str, file: str | None = None) -> None:
        record = RunEvent(at=now_iso(), kind=kind, message=message, file=file)
        store.add_event(run_id, record)
        if on_event:
            on_event(record)

    store.update_run(run_id, status="running")
    event("info", f"Fetching {run.pr_url}")

    state: dict = {"pr_url": run.pr_url, "provider": run.provider, "model": run.model}
    files_done = 0
    try:
        async for update in _graph.astream(
            state,
            config={"max_concurrency": get_settings().max_concurrency},
            stream_mode="updates",
        ):
            for node, delta in update.items():
                if not delta:
                    continue
                for key, value in delta.items():
                    state[key] = state.get(key, []) + value if key == "file_reviews" else value

                if node == "fetch_pr":
                    pr, files = delta["pr"], delta["files"]
                    reviewable = [f for f in files if not f.get("skipped_reason")]
                    store.update_run(run_id, pr_title=pr["title"], files_total=len(reviewable))
                    event(
                        "info",
                        f"{len(files)} changed files, {len(reviewable)} to review with "
                        f"{run.model}",
                    )
                elif node == "review_file":
                    files_done += 1
                    store.update_run(run_id, files_done=files_done)
                    for r in delta["file_reviews"]:
                        if r.get("error"):
                            event("error", f"Could not review: {r['error']}", r["file"])
                        else:
                            event("file", _file_message(r), r["file"])
                elif node == "collect":
                    event("info", f"Verdict: {delta['verdict']}. Writing summary")

        result = ReviewResult(
            pr=state["pr"],
            provider=run.provider,
            model=run.model,
            verdict=state["verdict"],
            summary=state["summary"],
            findings=state["findings"],
            files=state["files"],
            file_errors=state["file_errors"],
            rejected_findings=state["rejected_findings"],
            markdown=state["markdown"],
        )
    except Exception as exc:  # noqa: BLE001 - the run records any failure
        message = str(exc) or type(exc).__name__
        event("error", message)
        store.update_run(run_id, status="failed", error=message)
        return

    store.update_run(
        run_id,
        status="completed",
        result=result,
        verdict=result.verdict,
        finding_count=len(result.findings),
    )
    event("done", "Review complete")


def _file_message(review: dict) -> str:
    n = len(review["findings"])
    message = f"{n} finding{'s' if n != 1 else ''}"
    rejected = len(review.get("rejected", []))
    if rejected:
        message += f", {rejected} rejected after reading the whole file"
    elif n and any(x.get("verified") for x in review["findings"]):
        message += ", confirmed against the whole file"
    if review.get("verify_note"):
        message += f" ({review['verify_note']})"
    return message
