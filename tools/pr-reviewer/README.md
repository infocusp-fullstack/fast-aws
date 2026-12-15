# PR Reviewer backend

This directory contains a PR Reviewer LangGraph backend. It is used by the GitHub Actions workflow at [`../../.github/workflows/pr-review.yml`](../../.github/workflows/pr-review.yml) to review pull requests opened against `fast-aws` and post or update a review comment.

The backend fetches PR metadata and diffs from GitHub, reviews changed files with a language model, verifies findings, and returns a Markdown review. It does not modify the pull request's code.

## Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- A model provider:
  - OpenRouter for the automated workflow
  - Ollama or MiniMax for local use
- `GITHUB_TOKEN` when reviewing private repositories or to raise GitHub's API rate limit

## Automated workflow setup

Configure these values in the `fast-aws` repository under **Settings → Secrets and variables → Actions**:

| Name | Type | Purpose |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | Secret | Authenticates requests to OpenRouter |
| `OPENROUTER_MODEL` | Variable | Model ID used for reviews |

The workflow runs on new, updated, reopened, and ready-for-review pull requests from branches in this repository. It skips drafts and pull requests from forks, which GitHub gives no secrets, and creates or updates one automated review comment.

## Local setup

From the `fast-aws` repository root:

```bash
cd tools/pr-reviewer
uv sync
cp .env.example .env
```

Set the provider key in `.env`. For OpenRouter:

```dotenv
OPENROUTER_API_KEY=your-openrouter-key
OPENROUTER_MODELS=your-model-id
DEFAULT_PROVIDER=openrouter
DEFAULT_MODEL=your-model-id
```

For local use, select the model with `DEFAULT_MODEL`; `OPENROUTER_MODELS` allowlists additional model IDs (free tool-capable models are discovered automatically). The workflow uses the separate `OPENROUTER_MODEL` repository variable and supplies its settings through GitHub Actions environment variables, so no `.env` file is needed there. Keep local `.env` files and credentials out of version control.

## CLI

Review a pull request:

```bash
uv run pr-reviewer-graph review https://github.com/owner/repo/pull/123 \
  --provider openrouter \
  --model your-model-id
```

Add `--verbose` to print progress, or `--no-save` to avoid writing a Markdown report under `reviews/`.

Call a GitHub tool without running a model:

```bash
uv run pr-reviewer-graph tools get_pr_metadata \
  --args '{"owner":"owner","repo":"repo","pr_number":123}'
```

## API

The FastAPI backend can also be run without the dashboard frontend:

```bash
uv run uvicorn app.main:app --reload --port 8000
```

The API is available at <http://localhost:8000>; interactive documentation is at <http://localhost:8000/docs>.

## Tests

```bash
uv run pytest
```

## Updating the backend

The source project is `pr-reviewer/backend` in the `ai-coworker` repository. When updating this copy, include its `app/`, `tests/`, `pyproject.toml`, `uv.lock`, `.python-version`, and `.env.example` together. Do not copy local `.env`, `.venv/`, or database files.
