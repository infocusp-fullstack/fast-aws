"""End-to-end runs of the graph and the service, with GitHub and the model stubbed."""

import asyncio
import re

import pytest

from app.core import github, graph, llm, service
from app.core.schemas import (
    DiffFile,
    FileReview,
    ModelChoice,
    PullRequest,
    SummaryOutput,
    VerifyOutput,
)
from app.core.store import SQLiteStore

PR = PullRequest(
    owner="acme", repo="shop", number=7, url="https://github.com/acme/shop/pull/7",
    title="Add discount codes", author="dev", body="Adds codes.", state="open",
    draft=False, head_sha="abc123", base_ref="main", head_ref="discounts",
    additions=4, deletions=1, changed_files=3,
)

FILES = [
    DiffFile(
        filename="shop/discount.py", status="modified", additions=3, deletions=1,
        patch="@@ -1,3 +1,4 @@\n def apply(price, code):\n-    return price\n"
        "+    pct = CODES[code]\n+    return price * pct\n+\n",
    ),
    DiffFile(
        filename="shop/util.py", status="modified", additions=1, deletions=0,
        patch="@@ -5,1 +5,2 @@\n x = 1\n+y = 2\n",
    ),
    DiffFile(
        filename="package-lock.json", status="modified", additions=900, deletions=10,
        patch="@@ ...", skipped_reason="generated or binary file",
    ),
]


class FakeRunnable:
    """Stands in for `model.with_structured_output(..., include_raw=True)`."""

    def __init__(self, respond):
        self.respond = respond

    async def ainvoke(self, messages):
        return self.respond(messages[-1].content)


def fake_model(per_file: dict, summary="Adds discount codes to checkout", verify=None):
    """`verify` maps finding id -> "confirmed"/"rejected", or is an Exception to raise.

    By default every finding is confirmed.
    """

    def structured(provider, model, schema):
        def respond(prompt):
            if schema is SummaryOutput:
                return {"parsed": SummaryOutput(summary=summary), "raw": None, "parsing_error": None}
            if schema is VerifyOutput:
                if isinstance(verify, Exception):
                    raise verify
                ids = [int(m) for m in re.findall(r"\[id (\d+)\]", prompt)]
                decisions = verify if verify is not None else {i: "confirmed" for i in ids}
                results = [
                    {"id": i, "verdict": v, "reason": f"line {i} quoted and checked in full"}
                    if v != "lazy"
                    else {"id": i, "verdict": "confirmed", "reason": "rejected"}
                    for i, v in decisions.items()
                ]
                return {"parsed": VerifyOutput(results=results), "raw": None, "parsing_error": None}
            for filename, outcome in per_file.items():
                if f"File: {filename}" in prompt:
                    if isinstance(outcome, Exception):
                        raise outcome
                    return {"parsed": FileReview(**outcome), "raw": None, "parsing_error": None}
            return {"parsed": FileReview(), "raw": None, "parsing_error": None}

        return FakeRunnable(respond)

    return structured


DISCOUNT_FILE = "def apply(price, code):\n    pct = CODES[code]\n    return price * pct\n"


@pytest.fixture
def stub_github(monkeypatch):
    """Stubs both GitHub calls. Returns the list of file fetches made."""
    fetched = []

    async def fetch(url):
        return PR, [f.model_copy() for f in FILES]

    async def content(owner, repo, path, ref):
        fetched.append((owner, repo, path, ref))
        return DISCOUNT_FILE

    monkeypatch.setattr(github, "fetch_pull_request", fetch)
    monkeypatch.setattr(github, "fetch_file_content", content)
    return fetched


BLOCKER = {
    "severity": "blocker", "line": 2, "title": "Unknown code raises KeyError",
    "trigger": "apply(10, 'BOGUS') raises KeyError and the checkout request 500s.",
    "fix": "Use CODES.get(code, 1).",
}


def run_graph(state):
    return asyncio.run(graph.build_graph().ainvoke(state))


def test_graph_reviews_only_reviewable_files_and_sets_verdict(stub_github, monkeypatch):
    calls = []
    structured = fake_model({"shop/discount.py": {"findings": [BLOCKER]}})

    def spy(provider, model, schema):
        calls.append((provider, model, schema.__name__))
        return structured(provider, model, schema)

    monkeypatch.setattr(llm, "structured", spy)
    out = run_graph({"pr_url": PR.url, "provider": "ollama", "model": "m:1"})

    assert out["verdict"] == "Blocker"
    assert [f["file"] for f in out["findings"]] == ["shop/discount.py"]
    # Two reviewable files, one verify (only the file with a finding), one summary.
    # The lock file never reaches the model.
    assert sorted(c[2] for c in calls) == [
        "FileReview", "FileReview", "SummaryOutput", "VerifyOutput"
    ]
    assert all(c[:2] == ("ollama", "m:1") for c in calls)
    assert out["summary"] == (
        "Adds discount codes to checkout. Not safe to merge: 1 blocker must be fixed first."
    )
    assert "**Verdict: Blocker**" in out["markdown"]
    assert "`shop/discount.py:2`" in out["markdown"]


def test_graph_drops_findings_on_lines_outside_the_diff(stub_github, monkeypatch):
    bad = {**BLOCKER, "line": 99}
    monkeypatch.setattr(llm, "structured", fake_model({"shop/discount.py": {"findings": [bad]}}))
    out = run_graph({"pr_url": PR.url, "provider": "ollama", "model": "m"})
    assert out["findings"] == []
    assert out["verdict"] == "LGTM"
    assert out["summary"].endswith("No issues found. Safe to merge.")


def test_graph_reports_partial_failures_without_failing(stub_github, monkeypatch):
    monkeypatch.setattr(
        llm, "structured", fake_model({"shop/util.py": RuntimeError("model crashed")})
    )
    out = run_graph({"pr_url": PR.url, "provider": "ollama", "model": "m"})
    assert out["file_errors"] == [{"file": "shop/util.py", "error": "model crashed"}]
    assert "## Not reviewed" in out["markdown"]


def test_graph_fails_rather_than_reporting_lgtm_when_every_file_fails(stub_github, monkeypatch):
    boom = ConnectionError("connection refused")
    monkeypatch.setattr(
        llm, "structured", fake_model({"shop/discount.py": boom, "shop/util.py": boom})
    )
    with pytest.raises(graph.ReviewError, match="could not review any file"):
        run_graph({"pr_url": PR.url, "provider": "ollama", "model": "m"})


def test_service_records_progress_and_result(stub_github, monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "structured", fake_model({"shop/discount.py": {"findings": [BLOCKER]}}))
    store = SQLiteStore(tmp_path / "t.db")

    run = service.start_run(store, "acme/shop#7", ModelChoice(provider="ollama", model="m"))
    assert run.status == "queued"
    assert run.pr_url == "https://github.com/acme/shop/pull/7"

    asyncio.run(service.execute_run(store, run.id))
    done = store.get_run(run.id)

    assert done.status == "completed"
    assert done.verdict == "Blocker"
    assert done.finding_count == 1
    assert (done.files_total, done.files_done) == (2, 2)
    assert done.result.pr.title == "Add discount codes"
    file_events = {e.file: e.message for e in done.events if e.kind == "file"}
    assert file_events == {
        "shop/discount.py": "1 finding, confirmed against the whole file",
        "shop/util.py": "0 findings",
    }
    assert done.events[-1].kind == "done"

    summaries = store.list_runs()
    assert [s.id for s in summaries] == [run.id]


def test_service_marks_run_failed_on_github_error(monkeypatch, tmp_path):
    async def fetch(url):
        raise github.GitHubError("Pull request not found.")

    monkeypatch.setattr(github, "fetch_pull_request", fetch)
    store = SQLiteStore(tmp_path / "t.db")
    run = service.start_run(store, "acme/shop#7", ModelChoice(provider="ollama", model="m"))
    asyncio.run(service.execute_run(store, run.id))

    failed = store.get_run(run.id)
    assert failed.status == "failed"
    assert failed.error == "Pull request not found."


def test_active_model_is_switchable_at_runtime(tmp_path):
    store = SQLiteStore(tmp_path / "t.db")
    default = service.active_model(store)
    store.set_model_choice(ModelChoice(provider="ollama", model="llama3.1:8b"))
    assert service.active_model(store) == ModelChoice(provider="ollama", model="llama3.1:8b")
    assert default.model != "llama3.1:8b" or default.provider != "ollama"


def test_unfinished_runs_are_failed_on_startup(tmp_path):
    store = SQLiteStore(tmp_path / "t.db")
    run = service.start_run(store, "acme/shop#7", ModelChoice(provider="ollama", model="m"))
    assert store.fail_unfinished_runs("restarted") == 1
    assert store.get_run(run.id).status == "failed"


# --- The verify step ---------------------------------------------------------------


def test_verify_fetches_the_flagged_file_at_the_head_sha(stub_github, monkeypatch):
    monkeypatch.setattr(llm, "structured", fake_model({"shop/discount.py": {"findings": [BLOCKER]}}))
    out = run_graph({"pr_url": PR.url, "provider": "ollama", "model": "m"})

    # Only the file with a finding is fetched, at the PR's head commit.
    assert stub_github == [("acme", "shop", "shop/discount.py", "abc123")]
    assert out["findings"][0]["verified"] is True
    assert out["rejected_findings"] == []


def test_verify_drops_rejected_findings_and_records_why(stub_github, monkeypatch):
    monkeypatch.setattr(
        llm,
        "structured",
        fake_model({"shop/discount.py": {"findings": [BLOCKER]}}, verify={0: "rejected"}),
    )
    out = run_graph({"pr_url": PR.url, "provider": "ollama", "model": "m"})

    assert out["findings"] == []
    assert out["verdict"] == "LGTM"
    assert out["rejected_findings"] == [
        {
            "file": "shop/discount.py", "line": 2, "severity": "blocker",
            "title": "Unknown code raises KeyError", "reason": "line 0 quoted and checked in full",
        }
    ]


def test_verify_keeps_findings_unverified_when_the_check_fails(stub_github, monkeypatch):
    monkeypatch.setattr(
        llm,
        "structured",
        fake_model({"shop/discount.py": {"findings": [BLOCKER]}}, verify=RuntimeError("boom")),
    )
    out = run_graph({"pr_url": PR.url, "provider": "ollama", "model": "m"})

    assert [f["verified"] for f in out["findings"]] == [None]
    assert out["verdict"] == "Blocker"


def test_verify_keeps_findings_the_model_did_not_answer_for(stub_github, monkeypatch):
    second = {**BLOCKER, "line": 3, "severity": "should_fix", "title": "Price can go negative"}
    monkeypatch.setattr(
        llm,
        "structured",
        fake_model({"shop/discount.py": {"findings": [BLOCKER, second]}}, verify={1: "rejected"}),
    )
    out = run_graph({"pr_url": PR.url, "provider": "ollama", "model": "m"})

    assert [(f["line"], f["verified"]) for f in out["findings"]] == [(2, False)]
    assert [r["line"] for r in out["rejected_findings"]] == [3]


def test_verify_can_be_turned_off(stub_github, monkeypatch):
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), "verify_findings", False)
    monkeypatch.setattr(llm, "structured", fake_model({"shop/discount.py": {"findings": [BLOCKER]}}))
    out = run_graph({"pr_url": PR.url, "provider": "ollama", "model": "m"})

    assert stub_github == []
    assert out["findings"][0]["verified"] is None


def test_verify_ignores_answers_without_real_reasoning(stub_github, monkeypatch):
    # Seen from llama3: the verdict word in the reason field, and no reasoning.
    monkeypatch.setattr(
        llm,
        "structured",
        fake_model({"shop/discount.py": {"findings": [BLOCKER]}}, verify={0: "lazy"}),
    )
    out = run_graph({"pr_url": PR.url, "provider": "ollama", "model": "m"})

    assert [f["verified"] for f in out["findings"]] == [False]
    assert out["rejected_findings"] == []
