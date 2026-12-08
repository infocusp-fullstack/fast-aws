"""Read-only GitHub access for public pull requests.

Async, and without module-level clients, so it runs the same under uvicorn and
inside a Lambda handler.
"""

from __future__ import annotations

import re
from fnmatch import fnmatch
from urllib.parse import quote

import httpx

from app.config import get_settings
from app.core.schemas import DiffFile, PullRequest

API_URL = "https://api.github.com"
ACCEPT_JSON = "application/vnd.github+json"
ACCEPT_RAW = "application/vnd.github.raw"

# Accepts every shape a PR link is pasted in:
#   https://github.com/owner/repo/pull/123
#   https://www.github.com/owner/repo/pull/123/files?w=1#diff-abc
#   github.com/owner/repo/pull/123/commits/<sha>
#   owner/repo/pull/123      owner/repo#123
_URL_RE = re.compile(
    r"^(?:https?://)?(?:www\.)?(?:github\.com/)?"
    r"(?P<owner>[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)/"
    r"(?P<repo>[A-Za-z0-9._-]+?)"
    r"(?:\.git)?"
    r"(?:/pulls?/|#)(?P<number>\d+)"
    r"(?:[/?#].*)?$"
)

# Generated and binary files carry no review signal but plenty of tokens.
SKIP_FILE_PATTERNS = (
    "*.lock", "package-lock.json", "pnpm-lock.yaml", "yarn.lock", "poetry.lock",
    "go.sum", "*.min.js", "*.min.css", "*.map", "*.snap", "*.png", "*.jpg",
    "*.jpeg", "*.gif", "*.ico", "*.svg", "*.pdf", "*.woff", "*.woff2", "*.ttf",
)
SKIP_DIRS = ("dist", "build", "vendor", "node_modules", "__pycache__", ".idea")

MAX_FILE_PAGES = 30  # GitHub's files endpoint stops at 3000 files anyway


class GitHubError(Exception):
    """A user-facing GitHub failure: bad URL, private repo, rate limit."""


def parse_pr_url(url: str) -> tuple[str, str, int]:
    match = _URL_RE.match(url.strip())
    if not match:
        raise GitHubError(
            "That isn't a GitHub pull request link. Expected something like "
            "https://github.com/owner/repo/pull/123 or owner/repo#123."
        )
    return match["owner"], match["repo"], int(match["number"])


def is_noise(filename: str) -> bool:
    """True for generated or binary files that aren't worth review tokens."""
    *dirs, basename = filename.lower().split("/")
    if any(fnmatch(basename, pattern) for pattern in SKIP_FILE_PATTERNS):
        return True
    return any(segment in SKIP_DIRS for segment in dirs)


def _headers(accept: str = ACCEPT_JSON) -> dict[str, str]:
    headers = {
        "Accept": accept,
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "pr-reviewer",
    }
    token = get_settings().github_token
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


async def _request(
    client: httpx.AsyncClient,
    path: str,
    *,
    params: dict | None = None,
    accept: str = ACCEPT_JSON,
    not_found: str = "Pull request not found. Check the link, and that the repository is public.",
) -> httpx.Response:
    try:
        response = await client.get(f"{API_URL}{path}", headers=_headers(accept), params=params)
    except httpx.TransportError as exc:
        raise GitHubError(f"Could not reach GitHub: {exc}") from exc

    if response.is_success:
        return response

    if response.status_code == 404:
        raise GitHubError(not_found)
    rate_limited = response.status_code == 429 or (
        response.status_code == 403 and response.headers.get("X-RateLimit-Remaining") == "0"
    )
    if rate_limited:
        raise GitHubError(
            "GitHub rate limit reached. Set GITHUB_TOKEN in backend/.env to raise the "
            "limit from 60 to 5000 requests per hour."
        )
    if response.status_code == 401:
        raise GitHubError("GitHub rejected GITHUB_TOKEN. Fix or remove it in backend/.env.")
    raise GitHubError(f"GitHub returned HTTP {response.status_code}: {response.text[:200]}")


async def _get(client: httpx.AsyncClient, path: str, params: dict | None = None):
    return (await _request(client, path, params=params)).json()


async def fetch_file_content(owner: str, repo: str, path: str, ref: str) -> str:
    """One file's full text at a commit, such as the PR's head SHA."""
    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        response = await _request(
            client,
            f"/repos/{owner}/{repo}/contents/{quote(path, safe='/')}",
            params={"ref": ref},
            accept=ACCEPT_RAW,
            not_found=f"'{path}' does not exist at {ref[:12]}.",
        )
    text = response.text
    if "\x00" in text[:1024]:
        raise GitHubError(f"'{path}' is a binary file.")
    return text


async def fetch_pull_request(url: str) -> tuple[PullRequest, list[DiffFile]]:
    """The PR's metadata and every changed file, with reviewable ones marked."""
    owner, repo, number = parse_pr_url(url)
    settings = get_settings()

    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        pr = await _get(client, f"/repos/{owner}/{repo}/pulls/{number}")

        raw_files: list[dict] = []
        for page in range(1, MAX_FILE_PAGES + 1):
            batch = await _get(
                client,
                f"/repos/{owner}/{repo}/pulls/{number}/files",
                params={"per_page": 100, "page": page},
            )
            raw_files.extend(batch)
            if len(batch) < 100:
                break

    files: list[DiffFile] = []
    reviewable = 0
    for f in raw_files:
        patch = f.get("patch")
        reason = None
        if is_noise(f["filename"]):
            reason = "generated or binary file"
        elif not patch:
            reason = "no text diff (binary, or too large for the GitHub API)"
        elif reviewable >= settings.max_files:
            reason = f"over the {settings.max_files}-file limit (MAX_FILES)"
        else:
            reviewable += 1
        files.append(
            DiffFile(
                filename=f["filename"],
                status=f["status"],
                additions=f["additions"],
                deletions=f["deletions"],
                patch=patch,
                skipped_reason=reason,
            )
        )

    pull = PullRequest(
        owner=owner,
        repo=repo,
        number=number,
        url=pr["html_url"],
        title=pr["title"],
        author=(pr.get("user") or {}).get("login", "unknown"),
        body=(pr.get("body") or "").strip(),
        state=pr["state"],
        draft=bool(pr.get("draft")),
        head_sha=pr["head"]["sha"],
        base_ref=pr["base"]["ref"],
        head_ref=pr["head"]["ref"],
        additions=pr.get("additions", 0),
        deletions=pr.get("deletions", 0),
        changed_files=pr.get("changed_files", len(files)),
    )
    return pull, files
