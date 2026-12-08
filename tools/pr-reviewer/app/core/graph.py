"""The review pipeline, as a LangGraph graph.

    fetch_pr ──Send per file──▶ review_file ─┐
        │                                    ├─▶ collect ─▶ summarize ─▶ render
        └──── (nothing reviewable) ──────────┘

The original CLI let the model drive a tool loop. Small local models are poor
at multi-step tool calling, so the graph fixes the order of work and each model
call does one narrow job against a JSON schema: review one file's diff, verify
that file's findings against the whole file, or write the summary. The per-file
reviews run in parallel, bounded by `max_concurrency`.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.config import get_settings
from app.core import github, llm, prompts
from app.core.diff import number_file, number_patch, truncate
from app.core.schemas import SEVERITY_ORDER, FileReview, SummaryOutput, VerifyOutput


# Shorter verification reasons are treated as no answer.
MIN_REASON_CHARS = 20


class ReviewError(Exception):
    """The review cannot produce a trustworthy result."""


class ReviewState(TypedDict, total=False):
    # Input
    pr_url: str
    provider: str
    model: str
    # fetch_pr
    pr: dict
    files: list[dict]
    # review_file (one entry per file, merged across parallel branches)
    file_reviews: Annotated[list[dict], operator.add]
    # collect
    findings: list[dict]
    file_errors: list[dict]
    rejected_findings: list[dict]
    verdict: str
    # summarize / render
    summary: str
    markdown: str


class FileTask(TypedDict):
    file: dict
    owner: str
    repo: str
    head_sha: str
    pr_title: str
    pr_body: str
    provider: str
    model: str


# --- Nodes -----------------------------------------------------------------------


async def fetch_pr(state: ReviewState) -> dict:
    pr, files = await github.fetch_pull_request(state["pr_url"])
    return {"pr": pr.model_dump(), "files": [f.model_dump() for f in files]}


def route_files(state: ReviewState) -> list[Send] | str:
    sends = [
        Send(
            "review_file",
            FileTask(
                file=f,
                owner=state["pr"]["owner"],
                repo=state["pr"]["repo"],
                head_sha=state["pr"]["head_sha"],
                pr_title=state["pr"]["title"],
                pr_body=state["pr"]["body"],
                provider=state["provider"],
                model=state["model"],
            ),
        )
        for f in state["files"]
        if not f.get("skipped_reason")
    ]
    return sends or "collect"


async def review_file(task: FileTask) -> dict:
    f = task["file"]
    # Truncate before numbering, so the citable lines are exactly the ones the
    # model was shown.
    limit = get_settings().max_patch_chars
    patch, was_cut = truncate(f["patch"], limit)
    numbered, valid_lines = number_patch(patch)
    if was_cut:
        numbered += f"\n… [diff truncated at {limit} characters; the rest is not shown]"
    messages = [
        SystemMessage(prompts.FILE_REVIEW_SYSTEM),
        HumanMessage(
            prompts.file_review_task(
                task["pr_title"], task["pr_body"], f["filename"], f["status"], numbered
            )
        ),
    ]

    try:
        review = await _structured_call(task["provider"], task["model"], FileReview, messages)
    except Exception as exc:  # noqa: BLE001 - one bad file must not sink the PR
        return {"file_reviews": [{"file": f["filename"], "findings": [], "error": _describe(exc)}]}

    findings = []
    dropped = 0
    for item in review.findings[:3]:
        if item.line not in valid_lines:
            # A line outside the diff is a hallucinated citation. Dropping it
            # is safer than guessing which line the model meant.
            dropped += 1
            continue
        findings.append({**item.model_dump(), "file": f["filename"], "verified": None})

    entry = {
        "file": f["filename"],
        "findings": findings,
        "error": None,
        "dropped": dropped,
        "rejected": [],
        "verify_note": None,
    }
    if findings and get_settings().verify_findings and f["status"] != "removed":
        await _verify(task, numbered, entry)
    return {"file_reviews": [entry]}


async def _verify(task: FileTask, numbered_patch: str, entry: dict) -> None:
    """Re-check a file's findings against the whole file, in place.

    The diff alone often hides the guard clause, default or caller that makes a
    suspected bug impossible. This is the step the original agent did with its
    get_file_content tool. If the check itself fails, the findings stand,
    marked unverified: a broken check must not silently hide a real bug.
    """
    findings = entry["findings"]
    try:
        text = await github.fetch_file_content(
            task["owner"], task["repo"], entry["file"], task["head_sha"]
        )
        numbered_file = number_file(
            text, [x["line"] for x in findings], get_settings().verify_context_lines
        )
        findings_text = "\n".join(
            f"[id {i}] line {x['line']} ({x['severity']}): {x['title']}. {x['trigger']} "
            f"Suggested fix: {x['fix']}"
            for i, x in enumerate(findings)
        )
        messages = [
            SystemMessage(prompts.VERIFY_SYSTEM),
            HumanMessage(
                prompts.verify_task(
                    task["pr_title"],
                    task["pr_body"],
                    entry["file"],
                    findings_text,
                    numbered_patch,
                    numbered_file,
                )
            ),
        ]
        out = await _structured_call(task["provider"], task["model"], VerifyOutput, messages)
    except Exception as exc:  # noqa: BLE001 - keep the findings, unverified
        entry["verify_note"] = f"not verified: {_describe(exc)}"
        return

    # A reason that is just a word ("rejected") means the model filled the
    # schema without checking anything. Treat that as no decision at all.
    decisions = {r.id: r for r in out.results if len(r.reason.strip()) >= MIN_REASON_CHARS}
    kept = []
    for i, x in enumerate(findings):
        decision = decisions.get(i)
        if decision and decision.verdict == "rejected":
            entry["rejected"].append(
                {
                    "file": x["file"],
                    "line": x["line"],
                    "severity": x["severity"],
                    "title": x["title"],
                    "reason": decision.reason,
                }
            )
            continue
        # No decision for this id: keep it, but don't claim it was checked.
        kept.append({**x, "verified": decision is not None})
    entry["findings"] = kept


def collect(state: ReviewState) -> dict:
    reviews = state.get("file_reviews", [])
    errors = [{"file": r["file"], "error": r["error"]} for r in reviews if r.get("error")]

    if reviews and len(errors) == len(reviews):
        # Every model call failed. Reporting "LGTM" here would be a lie.
        raise ReviewError(f"The model could not review any file. First error: {errors[0]['error']}")

    findings: list[dict] = []
    seen: set[tuple] = set()
    for r in reviews:
        for item in r["findings"]:
            key = (item["file"], item["line"], item["title"].strip().lower())
            if key not in seen:
                seen.add(key)
                findings.append(item)
    findings.sort(key=lambda x: (SEVERITY_ORDER[x["severity"]], x["file"], x["line"]))
    rejected = [item for r in reviews for item in r.get("rejected", [])]

    verdict = "Blocker" if any(x["severity"] == "blocker" for x in findings) else "LGTM"
    return {
        "findings": findings,
        "file_errors": errors,
        "rejected_findings": rejected,
        "verdict": verdict,
    }


async def summarize(state: ReviewState) -> dict:
    """The model describes the change; the merge verdict sentence comes from code.

    Small models contradict the verdict when asked to judge it in prose ("LGTM"
    above "not safe to merge"), so they are only asked what the PR does.
    """
    pr = state["pr"]
    files = [f["filename"] for f in state["files"] if not f.get("skipped_reason")]
    messages = [
        SystemMessage(prompts.SUMMARY_SYSTEM),
        HumanMessage(prompts.summary_task(pr["title"], pr["body"], files)),
    ]
    try:
        out = await _structured_call(state["provider"], state["model"], SummaryOutput, messages)
        description = out.summary.strip()
    except Exception:  # noqa: BLE001 - the verdict sentence stands on its own
        description = ""
    if description and not description.endswith((".", "!", "?")):
        description += "."
    verdict_line = _verdict_sentence(state["verdict"], state["findings"])
    return {"summary": f"{description} {verdict_line}".strip()}


def render(state: ReviewState) -> dict:
    return {"markdown": render_markdown(state)}


# --- Helpers ---------------------------------------------------------------------


async def _structured_call(provider: str, model: str, schema: type, messages: list) -> Any:
    """Call the model against a schema, with one retry on unparseable output."""
    runnable = llm.structured(provider, model, schema)
    last_error: Exception | None = None
    for _ in range(2):
        out = await runnable.ainvoke(messages)
        if out.get("parsed") is not None:
            return out["parsed"]
        last_error = out.get("parsing_error")
    raise ReviewError(f"the model's output did not match the expected JSON ({last_error})")


def _describe(exc: Exception) -> str:
    text = str(exc) or type(exc).__name__
    if "Connect" in type(exc).__name__ or "connection" in text.lower():
        return f"could not reach the model provider: {text}"
    return text[:300]


def _verdict_sentence(verdict: str, findings: list[dict]) -> str:
    blockers = sum(1 for x in findings if x["severity"] == "blocker")
    others = len(findings) - blockers
    if verdict == "Blocker":
        noun = "blocker" if blockers == 1 else "blockers"
        extra = f", plus {others} other issue{'s' if others != 1 else ''}" if others else ""
        return f"Not safe to merge: {blockers} {noun} must be fixed first{extra}."
    if others:
        return f"Safe to merge, with {others} issue{'s' if others != 1 else ''} worth fixing."
    return "No issues found. Safe to merge."


def render_markdown(state: ReviewState) -> str:
    """The review in the same Markdown format the CLI agent produced."""
    lines = [
        f"# Review: {state['pr']['title']}",
        "",
        f"**Verdict: {state['verdict']}**",
        "",
        state["summary"],
    ]
    if state["findings"]:
        lines += ["", "## Findings"]
        for x in state["findings"]:
            label = "Blocker" if x["severity"] == "blocker" else "Should fix"
            lines += [
                f"### {label} · `{x['file']}:{x['line']}`",
                f"{x['title']}. {x['trigger']}",
                f"**Fix:** {x['fix']}",
                "",
            ]
    if state.get("file_errors"):
        lines += ["", "## Not reviewed"]
        lines += [f"- `{e['file']}`: {e['error']}" for e in state["file_errors"]]
    return "\n".join(lines).strip() + "\n"


def build_graph():
    graph = StateGraph(ReviewState)
    graph.add_node("fetch_pr", fetch_pr)
    graph.add_node("review_file", review_file)
    graph.add_node("collect", collect)
    graph.add_node("summarize", summarize)
    graph.add_node("render", render)

    graph.add_edge(START, "fetch_pr")
    graph.add_conditional_edges("fetch_pr", route_files, ["review_file", "collect"])
    graph.add_edge("review_file", "collect")
    graph.add_edge("collect", "summarize")
    graph.add_edge("summarize", "render")
    graph.add_edge("render", END)
    # No checkpointer: a run is short-lived and its result is persisted by the
    # store. That also keeps the graph stateless for Lambda.
    return graph.compile()
