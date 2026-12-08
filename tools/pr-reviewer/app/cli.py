"""Command-line interface for the LangGraph pipeline.

It mirrors the commands of the original CLI agent in ../src (`pr-reviewer`),
under its own name so both can be used side by side: `pr-reviewer` runs the
MiniMax tool-calling agent, `pr-reviewer-graph` runs this pipeline on any
configured model, Ollama or MiniMax.

    pr-reviewer-graph review pallets/flask#6153
    pr-reviewer-graph review https://github.com/pallets/flask/pull/6153 --verbose
    pr-reviewer-graph review pallets/flask#6153 --model qwen2.5-coder:7b --no-save

    pr-reviewer-graph tools get_pr_metadata  --args '{"owner":"pallets","repo":"flask","pr_number":6153}'
    pr-reviewer-graph tools list_pr_files    --args '{"owner":"pallets","repo":"flask","pr_number":6153}'
    pr-reviewer-graph tools get_file_diff    --args '{"owner":"pallets","repo":"flask","pr_number":6153,"filename":"src/flask/views.py"}'
    pr-reviewer-graph tools get_file_content --args '{"owner":"pallets","repo":"flask","path":"src/flask/views.py","ref":"main"}'

`review` runs the same LangGraph pipeline as the dashboard and saves the review
to reviews/<owner>-<repo>-<number>.md. `tools` calls one GitHub tool with no
model involved: the quickest way to check GitHub access, or to see exactly the
numbered diff a model is shown.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path

from app.config import get_settings
from app.core import github, llm, service
from app.core.diff import number_file, number_patch, truncate
from app.core.github import GitHubError
from app.core.schemas import ModelChoice, RunEvent
from app.core.store import SQLiteStore

TOOLS = ("get_pr_metadata", "list_pr_files", "get_file_diff", "get_file_content")


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="pr-reviewer-graph",
        description="Review a GitHub pull request with the LangGraph pipeline.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    review = commands.add_parser("review", help="Review a pull request")
    review.add_argument("target", help="owner/repo#123, or a GitHub PR link")
    review.add_argument("-v", "--verbose", action="store_true", help="Print progress as it happens")
    review.add_argument("--provider", choices=sorted(llm.PROVIDERS), help="Model provider")
    review.add_argument("--model", help="Model name. Default: the dashboard's active model")
    review.add_argument("--no-save", action="store_true", help="Print the review, don't save it")
    review.add_argument(
        "--out-dir", default="reviews", type=Path, help="Where to save reviews (default: reviews/)"
    )

    tools = commands.add_parser("tools", help="Call one GitHub tool directly, without a model")
    tools.add_argument("name", choices=TOOLS, help="Tool to call")
    tools.add_argument("--args", default="{}", help="Tool arguments as a JSON object")

    args = parser.parse_args()
    try:
        if args.command == "review":
            return asyncio.run(_review(args))
        return asyncio.run(_tool(args))
    except KeyboardInterrupt:
        _err("\nInterrupted.")
        return 130


# --- review ---------------------------------------------------------------------------


async def _review(args: argparse.Namespace) -> int:
    try:
        choice = _model_choice(args.provider, args.model)
        owner, repo, number = github.parse_pr_url(args.target)
        choice.model = await llm.check_model(choice.provider, choice.model)
    except (ValueError, GitHubError, llm.ProviderError) as exc:
        _err(f"error: {exc}")
        return 2

    _err(f"Reviewing {owner}/{repo}#{number} with {choice.provider}/{choice.model}")

    # Runs from the CLI aren't added to the dashboard's history.
    with tempfile.TemporaryDirectory() as tmp:
        store = SQLiteStore(Path(tmp) / "cli.db")
        run = service.start_run(store, args.target, choice)
        await service.execute_run(store, run.id, on_event=_trace if args.verbose else None)
        run = store.get_run(run.id)

    if run.status != "completed":
        _err(f"error: {run.error}")
        return 1

    result = run.result
    print(result.markdown)

    details = f"{len(result.findings)} findings"
    if result.rejected_findings:
        details += f", {len(result.rejected_findings)} rejected on verification"
    if result.file_errors:
        details += f", {len(result.file_errors)} files not reviewed"

    if args.no_save:
        _err(f"Verdict: {result.verdict} ({details})")
        return 0

    path = args.out_dir / f"{owner}-{repo}-{number}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(result.markdown, encoding="utf-8")
    _err(f"Verdict: {result.verdict} ({details}). Saved to {path}")
    return 0


def _model_choice(provider: str | None, model: str | None) -> ModelChoice:
    """Flags first, then the model picked in the dashboard, then the .env default."""
    s = get_settings()
    active = SQLiteStore(s.db_path).get_model_choice() if s.db_path.exists() else None
    active = active or ModelChoice(provider=s.default_provider, model=s.default_model)
    if provider and provider != active.provider and not model:
        raise ValueError(f"--model is required with --provider {provider}")
    return ModelChoice(provider=provider or active.provider, model=model or active.model)


def _trace(event: RunEvent) -> None:
    """The --verbose trace: one line per progress event."""
    colour = {"error": "31", "done": "32", "file": "36"}.get(event.kind)
    where = f"{event.file}: " if event.file else ""
    line = f"  {event.at[11:19]}  {where}{event.message}"
    _err(f"\033[{colour}m{line}\033[0m" if colour and sys.stderr.isatty() else line)


# --- tools ----------------------------------------------------------------------------


async def _tool(args: argparse.Namespace) -> int:
    try:
        params = json.loads(args.args)
    except json.JSONDecodeError as exc:
        _err(f"--args is not valid JSON: {exc}")
        return 2
    if not isinstance(params, dict):
        _err("--args must be a JSON object")
        return 2

    handler = {
        "get_pr_metadata": _get_pr_metadata,
        "list_pr_files": _list_pr_files,
        "get_file_diff": _get_file_diff,
        "get_file_content": _get_file_content,
    }[args.name]
    try:
        print(await handler(**params))
    except TypeError as exc:
        _err(f"wrong arguments for {args.name}: {exc}")
        return 2
    except GitHubError as exc:
        _err(f"Error: {exc}")
        return 1
    return 0


async def _fetch(owner: str, repo: str, pr_number: int):
    return await github.fetch_pull_request(f"{owner}/{repo}#{int(pr_number)}")


async def _get_pr_metadata(owner: str, repo: str, pr_number: int) -> str:
    pr, _ = await _fetch(owner, repo, pr_number)
    return "\n".join(
        [
            f"Title: {pr.title}",
            f"Author: {pr.author}",
            f"State: {pr.state}{' (draft)' if pr.draft else ''}",
            f"Branch: {pr.head_ref} → {pr.base_ref}",
            f"Head SHA: {pr.head_sha}",
            f"Changes: {pr.changed_files} files, +{pr.additions} / -{pr.deletions}",
            "",
            "Description:",
            pr.body or "(no description)",
        ]
    )


async def _list_pr_files(owner: str, repo: str, pr_number: int) -> str:
    _, files = await _fetch(owner, repo, pr_number)
    if not files:
        return "This PR changes no files."
    lines = [f"{len(files)} changed files:", ""]
    for f in files:
        note = f"   (skipped: {f.skipped_reason})" if f.skipped_reason else ""
        lines.append(f"  {f.status:<9} +{f.additions:<5} -{f.deletions:<5} {f.filename}{note}")
    return "\n".join(lines)


async def _get_file_diff(owner: str, repo: str, pr_number: int, filename: str) -> str:
    """The diff exactly as the model is shown it: cut to size, with line numbers."""
    _, files = await _fetch(owner, repo, pr_number)
    match = next((f for f in files if f.filename == filename), None)
    if match is None:
        available = ", ".join(f.filename for f in files[:30]) or "none"
        raise GitHubError(f"'{filename}' is not in this PR. Files in this PR: {available}")
    if not match.patch:
        return f"{filename} has no text diff (binary, or too large for the GitHub API)."
    limit = get_settings().max_patch_chars
    patch, was_cut = truncate(match.patch, limit)
    numbered, _ = number_patch(patch)
    if was_cut:
        numbered += f"\n… [diff truncated at {limit} characters]"
    return f"--- {filename} ({match.status}, +{match.additions} -{match.deletions}) ---\n{numbered}"


async def _get_file_content(owner: str, repo: str, path: str, ref: str) -> str:
    text = await github.fetch_file_content(owner, repo, path, ref)
    numbered = number_file(text, focus=[], max_lines=len(text.splitlines()) + 1)
    return f"--- {path} @ {ref[:12]} ---\n{numbered}"


def _err(message: str) -> None:
    print(message, file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
