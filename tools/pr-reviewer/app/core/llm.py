"""Chat-model providers: Ollama (local), MiniMax, and OpenRouter.

A review names its provider and model explicitly, and the chat model is built
per review, so switching models is a settings change, not a restart. Adding a
provider means one entry in PROVIDERS.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Awaitable, Callable

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langchain_core.runnables import Runnable, RunnableLambda

from app.config import get_settings


class ProviderError(Exception):
    """The provider is unknown, unconfigured or unreachable."""


@dataclass
class ModelInfo:
    name: str
    size_bytes: int | None = None
    parameter_size: str | None = None
    family: str | None = None


@dataclass
class Provider:
    id: str
    label: str
    build: Callable[[str], BaseChatModel]
    list_models: Callable[[], Awaitable[list[ModelInfo]]]
    # Wraps a chat model so it returns a schema instance (see structured()).
    structured: Callable[[BaseChatModel, type], Runnable]


# --- Ollama -------------------------------------------------------------------


def _build_ollama(model: str) -> BaseChatModel:
    from langchain_ollama import ChatOllama

    s = get_settings()
    return ChatOllama(
        model=model,
        base_url=s.ollama_base_url,
        num_ctx=s.ollama_num_ctx,
        keep_alive=s.ollama_keep_alive,
        temperature=s.temperature,
        # Thinking models (qwen3, deepseek-r1) otherwise spend the context on
        # reasoning text that the JSON schema then has to fight with.
        reasoning=False,
        client_kwargs={"timeout": s.llm_timeout_seconds},
    )


async def _list_ollama() -> list[ModelInfo]:
    url = f"{get_settings().ollama_base_url.rstrip('/')}/api/tags"
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            response = await client.get(url)
            response.raise_for_status()
    except httpx.HTTPError as exc:
        raise ProviderError(
            f"Ollama is not reachable at {get_settings().ollama_base_url}. "
            "Install it from https://ollama.com and start it with `ollama serve`."
        ) from exc

    models = []
    for m in response.json().get("models", []):
        details = m.get("details") or {}
        if "embed" in (details.get("family") or "") or "embed" in m["name"]:
            continue  # embedding models can't chat
        models.append(
            ModelInfo(
                name=m["name"],
                size_bytes=m.get("size"),
                parameter_size=details.get("parameter_size"),
                family=details.get("family"),
            )
        )
    return sorted(models, key=lambda m: m.name)


# --- MiniMax (OpenAI-compatible API) ---------------------------------------------


def _build_minimax(model: str) -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    s = get_settings()
    if not s.minimax_api_key:
        raise ProviderError("MINIMAX_API_KEY is not set in pr-reviewer/.env or backend/.env.")
    return ChatOpenAI(
        model=model,
        base_url=s.minimax_base_url.rstrip("/"),
        api_key=s.minimax_api_key,
        temperature=s.temperature,
        timeout=s.llm_timeout_seconds,
        max_retries=3,
    )


async def _list_minimax() -> list[ModelInfo]:
    s = get_settings()
    if not s.minimax_api_key:
        raise ProviderError(
            "Not configured: set MINIMAX_API_KEY in pr-reviewer/.env (shared with the "
            "original CLI) or backend/.env."
        )
    return [ModelInfo(name=m) for m in s.minimax_model_list]


# --- OpenRouter (OpenAI-compatible API) ------------------------------------------


def _build_openrouter(model: str) -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    s = get_settings()
    if not s.openrouter_api_key:
        raise ProviderError("OPENROUTER_API_KEY is not set in backend/.env.")
    return ChatOpenAI(
        model=model,
        base_url="https://openrouter.ai/api/v1",
        api_key=s.openrouter_api_key,
        temperature=s.temperature,
        timeout=s.llm_timeout_seconds,
        max_retries=3,
    )


async def _list_openrouter() -> list[ModelInfo]:
    s = get_settings()
    if not s.openrouter_api_key:
        raise ProviderError("Not configured: set OPENROUTER_API_KEY in backend/.env.")

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.get(
                "https://openrouter.ai/api/v1/models",
                headers={"Authorization": f"Bearer {s.openrouter_api_key}"},
            )
            response.raise_for_status()
            payload = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise ProviderError(
            "Could not retrieve the OpenRouter model catalog. Check the API key and connection."
        ) from exc

    catalog = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(catalog, list):
        raise ProviderError("OpenRouter returned an unexpected model catalog response.")

    allowed_paid_models = set(s.openrouter_model_list)
    models = []
    for model in catalog:
        if not isinstance(model, dict):
            continue
        model_id = model.get("id")
        if not isinstance(model_id, str):
            continue
        supported_parameters = model.get("supported_parameters")
        if not isinstance(supported_parameters, list) or "tools" not in supported_parameters:
            continue
        pricing = model.get("pricing") or {}
        if not isinstance(pricing, dict):
            pricing = {}
        try:
            is_free = float(pricing["prompt"]) == 0 and float(pricing["completion"]) == 0
        except (KeyError, TypeError, ValueError):
            is_free = False
        if is_free or model_id in allowed_paid_models:
            models.append(ModelInfo(name=model_id))
    return sorted(models, key=lambda model: model.name)


# --- Structured output ------------------------------------------------------------


def _schema_format(model: BaseChatModel, schema: type) -> Runnable:
    """JSON-schema-constrained generation (Ollama's `format`)."""
    return model.with_structured_output(schema, method="json_schema", include_raw=True)


def _unforced_tool(model: BaseChatModel, schema: type) -> Runnable:
    """Offer the schema as a tool without forcing it with `tool_choice`.

    Leaving tool choice on "auto" is compatible across providers. A reply
    without the tool call parses to None, which the graph treats as unparseable
    and retries.
    """
    from langchain_core.output_parsers.openai_tools import PydanticToolsParser

    bound = model.bind_tools([schema])
    parser = PydanticToolsParser(tools=[schema], first_tool_only=True)
    hint = SystemMessage(f"Answer only by calling the {schema.__name__} tool.")

    async def call(messages: list) -> dict:
        raw = await bound.ainvoke([*messages, hint])
        try:
            return {"parsed": parser.invoke(raw), "raw": raw, "parsing_error": None}
        except Exception as exc:  # noqa: BLE001 - reported like a parse failure
            return {"parsed": None, "raw": raw, "parsing_error": exc}

    return RunnableLambda(call)


PROVIDERS: dict[str, Provider] = {
    "ollama": Provider(
        id="ollama",
        label="Ollama (local)",
        build=_build_ollama,
        list_models=_list_ollama,
        structured=_schema_format,
    ),
    "minimax": Provider(
        id="minimax",
        label="MiniMax",
        build=_build_minimax,
        list_models=_list_minimax,
        structured=_unforced_tool,
    ),
    "openrouter": Provider(
        id="openrouter",
        label="OpenRouter",
        build=_build_openrouter,
        list_models=_list_openrouter,
        structured=_unforced_tool,
    ),
}


def get_provider(provider_id: str) -> Provider:
    try:
        return PROVIDERS[provider_id]
    except KeyError:
        raise ProviderError(
            f"Unknown provider '{provider_id}'. Available: {', '.join(PROVIDERS)}."
        ) from None


def structured(provider_id: str, model: str, schema: type) -> Runnable:
    """A runnable that returns `{"parsed": schema | None, "raw": ..., "parsing_error": ...}`."""
    provider = get_provider(provider_id)
    return provider.structured(provider.build(model), schema)


async def check_model(provider_id: str, model: str) -> str:
    """Fail fast, before a review starts, if the model can't be used.

    Returns the model's name as the provider lists it.
    """
    provider = get_provider(provider_id)
    names = [m.name for m in await provider.list_models()]
    if model in names:
        return model
    # Ollama treats `name` and `name:latest` as the same model.
    if provider_id == "ollama" and ":" not in model and f"{model}:latest" in names:
        return f"{model}:latest"
    hint = f" Run `ollama pull {model}`." if provider_id == "ollama" else ""
    raise ProviderError(f"Model '{model}' is not available on {provider.label}.{hint}")
