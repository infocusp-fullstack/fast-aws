"""Environment configuration.

These are deploy-time values: where Ollama lives, API keys, limits. The model a
review runs on is NOT fixed here. `DEFAULT_PROVIDER`/`DEFAULT_MODEL` only seed
the runtime setting, which the dashboard (or `PUT /api/settings`) can change at
any time without a restart, and every review request may override it.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # ../.env is the original CLI's file (pr-reviewer/.env), so one MINIMAX_API_KEY
    # serves both. backend/.env, read second, overrides it.
    model_config = SettingsConfigDict(env_file=("../.env", ".env"), extra="ignore")

    # --- Model defaults (seed values; switch at runtime from the UI) ---------
    default_provider: str = "ollama"
    default_model: str = "qwen2.5-coder:14b"

    # --- Ollama ---------------------------------------------------------------
    ollama_base_url: str = "http://localhost:11434"
    # Ollama silently truncates prompts longer than its context window, and its
    # default window is small. A truncated diff produces a confident review of
    # code the model never saw, so set this explicitly.
    ollama_num_ctx: int = 16384
    # How long Ollama keeps a model loaded after a request.
    ollama_keep_alive: str = "10m"

    # --- MiniMax (hosted; optional) -------------------------------------------
    # The same variables as the original CLI agent in ../src. Also the provider
    # for deployments without a local Ollama, such as Lambda.
    minimax_api_key: str = ""
    minimax_base_url: str = "https://api.minimax.io/v1"
    minimax_model: str = "MiniMax-M3"
    # Further models offered in the model picker, comma-separated.
    minimax_models: str = "MiniMax-M2.7,MiniMax-M2.5"

    # --- OpenRouter (hosted; optional) ----------------------------------------
    openrouter_api_key: str = ""
    # Paid models are opt-in. Free models supporting tool calls are discovered
    # automatically; additional IDs can be allowlisted here.
    openrouter_models: str = "openai/gpt-4o"

    # --- GitHub ---------------------------------------------------------------
    # Optional. Raises the GitHub API limit from 60 to 5000 requests per hour.
    github_token: str = ""

    # --- Guardrails -----------------------------------------------------------
    # Files reviewed per PR. Each one is an LLM call.
    max_files: int = 25
    # A patch longer than this is cut before it reaches the model.
    max_patch_chars: int = 12_000
    # After a file gets findings, re-read the whole file at the PR's head and
    # have the model confirm or reject each one. Costs one GitHub request and
    # one model call per flagged file.
    verify_findings: bool = True
    # Files up to this many lines are shown whole when verifying; longer ones
    # are shown as windows around the cited lines.
    verify_context_lines: int = 400
    # Concurrent LLM calls. Ollama serialises requests beyond OLLAMA_NUM_PARALLEL
    # anyway, so raising this past that only queues them on the Ollama side.
    max_concurrency: int = 2
    llm_timeout_seconds: float = 300.0
    temperature: float = 0.1

    # --- Storage --------------------------------------------------------------
    db_path: Path = Path("data/pr_reviewer.db")

    # Comma-separated origins allowed by CORS.
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    @property
    def minimax_model_list(self) -> list[str]:
        """MINIMAX_MODEL first, then MINIMAX_MODELS, without duplicates."""
        names = [self.minimax_model, *self.minimax_models.split(",")]
        return list(dict.fromkeys(n.strip() for n in names if n.strip()))

    @property
    def openrouter_model_list(self) -> list[str]:
        """Explicitly allowed OpenRouter models, without duplicates."""
        return list(dict.fromkeys(n.strip() for n in self.openrouter_models.split(",") if n.strip()))

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
