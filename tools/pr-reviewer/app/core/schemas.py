"""Data shapes shared by the graph, the store and the API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Severity = Literal["blocker", "should_fix"]
Verdict = Literal["Blocker", "LGTM"]
RunStatus = Literal["queued", "running", "completed", "failed"]

SEVERITY_ORDER: dict[str, int] = {"blocker": 0, "should_fix": 1}


# --- What the model returns for one file ---------------------------------------


class ModelFinding(BaseModel):
    """One issue, as the model reports it. Field descriptions go into the JSON
    schema the model is constrained to, so they double as instructions."""

    severity: Severity = Field(
        description="blocker: unsafe to merge (security hole, data loss, crash or wrong "
        "result on a realistic path, broken contract or build). should_fix: a real bug "
        "under realistic conditions that does not make merging unsafe."
    )
    line: int = Field(
        description="Line number in the NEW file, taken from the left-hand column of the "
        "numbered diff. Must be a line shown in the diff."
    )
    title: str = Field(description="What is wrong, in under 12 words.")
    trigger: str = Field(
        description="The concrete input or state that makes it go wrong, and what happens."
    )
    fix: str = Field(description="The specific change that fixes it, in one sentence.")


class FileReview(BaseModel):
    findings: list[ModelFinding] = Field(
        default_factory=list,
        description="Confirmed issues in this file. Empty when the change is fine.",
    )


class VerifyResult(BaseModel):
    # Field order is generation order: the model argues first, then decides.
    id: int = Field(description="The finding's id, as given in the list of findings.")
    reason: str = Field(
        description="Quote the line(s) of the whole file that decide it, and say why."
    )
    verdict: Literal["confirmed", "rejected"] = Field(
        description="confirmed only if the quoted code proves the problem happens. "
        "Otherwise rejected."
    )


class VerifyOutput(BaseModel):
    results: list[VerifyResult] = Field(description="One entry per finding.")


class SummaryOutput(BaseModel):
    summary: str = Field(description="One sentence: what the PR changes.")


# --- What the pipeline produces ---------------------------------------------------


class Finding(ModelFinding):
    file: str
    # True once confirmed against the whole file. None when not checked: the
    # check is off, the file was deleted, or the check itself failed.
    verified: bool | None = None


class RejectedFinding(BaseModel):
    """A finding the verify step threw out, kept so the decision can be audited."""

    file: str
    line: int
    severity: Severity
    title: str
    reason: str


class DiffFile(BaseModel):
    filename: str
    status: str
    additions: int
    deletions: int
    patch: str | None = None
    # Why a file was not sent to the model, if it wasn't.
    skipped_reason: str | None = None


class FileError(BaseModel):
    file: str
    error: str


class PullRequest(BaseModel):
    owner: str
    repo: str
    number: int
    url: str
    title: str
    author: str
    body: str
    state: str
    draft: bool
    head_sha: str
    base_ref: str
    head_ref: str
    additions: int
    deletions: int
    changed_files: int


class ReviewResult(BaseModel):
    pr: PullRequest
    provider: str
    model: str
    verdict: Verdict
    summary: str
    findings: list[Finding] = Field(default_factory=list)
    files: list[DiffFile] = Field(default_factory=list)
    file_errors: list[FileError] = Field(default_factory=list)
    rejected_findings: list[RejectedFinding] = Field(default_factory=list)
    markdown: str


class RunEvent(BaseModel):
    at: str
    kind: Literal["info", "file", "error", "done"]
    message: str
    file: str | None = None


class Run(BaseModel):
    id: str
    pr_url: str
    provider: str
    model: str
    status: RunStatus
    created_at: str
    updated_at: str
    pr_title: str | None = None
    verdict: Verdict | None = None
    finding_count: int | None = None
    files_total: int | None = None
    files_done: int = 0
    error: str | None = None
    events: list[RunEvent] = Field(default_factory=list)
    result: ReviewResult | None = None


class RunSummary(BaseModel):
    """A run without its events and result, for the history list."""

    id: str
    pr_url: str
    provider: str
    model: str
    status: RunStatus
    created_at: str
    updated_at: str
    pr_title: str | None = None
    verdict: Verdict | None = None
    finding_count: int | None = None
    files_total: int | None = None
    files_done: int = 0
    error: str | None = None


class ModelChoice(BaseModel):
    provider: str
    model: str
