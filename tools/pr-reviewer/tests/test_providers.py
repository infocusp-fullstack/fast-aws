"""Hosted provider configuration, model listing, and tool-call parsing."""

import asyncio

import pytest
from langchain_core.messages import AIMessage

from app.config import Settings, get_settings
from app.core import llm
from app.core.schemas import FileReview


def test_minimax_model_list_puts_minimax_model_first_without_duplicates():
    s = Settings(minimax_model="MiniMax-M3", minimax_models="MiniMax-M2.7, MiniMax-M3,,MiniMax-M2.5")
    assert s.minimax_model_list == ["MiniMax-M3", "MiniMax-M2.7", "MiniMax-M2.5"]


def test_minimax_is_unavailable_without_a_key(monkeypatch):
    monkeypatch.setattr(get_settings(), "minimax_api_key", "")
    with pytest.raises(llm.ProviderError, match="MINIMAX_API_KEY"):
        asyncio.run(llm.PROVIDERS["minimax"].list_models())
    with pytest.raises(llm.ProviderError, match="MINIMAX_API_KEY"):
        llm.PROVIDERS["minimax"].build("MiniMax-M3")


def test_minimax_lists_its_models_and_builds_with_a_key(monkeypatch):
    monkeypatch.setattr(get_settings(), "minimax_api_key", "test-key")
    models = asyncio.run(llm.PROVIDERS["minimax"].list_models())
    assert models[0].name == get_settings().minimax_model
    chat = llm.PROVIDERS["minimax"].build("MiniMax-M3")
    assert chat.model_name == "MiniMax-M3"
    assert str(chat.openai_api_base).startswith("https://api.minimax.io")


def test_openrouter_model_list_deduplicates_explicit_models():
    s = Settings(openrouter_models="provider/model-a, provider/model-b,provider/model-a")
    assert s.openrouter_model_list == ["provider/model-a", "provider/model-b"]


def test_openrouter_is_unavailable_without_a_key(monkeypatch):
    monkeypatch.setattr(get_settings(), "openrouter_api_key", "")
    with pytest.raises(llm.ProviderError, match="OPENROUTER_API_KEY"):
        asyncio.run(llm.PROVIDERS["openrouter"].list_models())
    with pytest.raises(llm.ProviderError, match="OPENROUTER_API_KEY"):
        llm.PROVIDERS["openrouter"].build("provider/model")


def test_openrouter_builds_chat_model_with_api_key(monkeypatch):
    monkeypatch.setattr(get_settings(), "openrouter_api_key", "test-key")
    chat = llm.PROVIDERS["openrouter"].build("provider/model")
    assert chat.model_name == "provider/model"
    assert str(chat.openai_api_base).startswith("https://openrouter.ai/api/v1")
    assert chat.root_client.api_key == "test-key"


def test_openrouter_lists_free_tool_models_and_explicitly_allowed_paid_models(monkeypatch):
    monkeypatch.setattr(get_settings(), "openrouter_api_key", "test-key")
    monkeypatch.setattr(get_settings(), "openrouter_models", "provider/paid")

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "data": [
                    {
                        "id": "provider/free",
                        "pricing": {"prompt": "0", "completion": "0"},
                        "supported_parameters": ["tools"],
                    },
                    {
                        "id": "provider/paid",
                        "pricing": {"prompt": "0.0001", "completion": "0.0002"},
                        "supported_parameters": ["tools"],
                    },
                    {
                        "id": "provider/paid-not-allowed",
                        "pricing": {"prompt": "0.0001", "completion": "0.0002"},
                        "supported_parameters": ["tools"],
                    },
                    {
                        "id": "provider/no-tools",
                        "pricing": {"prompt": "0", "completion": "0"},
                        "supported_parameters": [],
                    },
                ]
            }

    class Client:
        def __init__(self, **kwargs):
            assert kwargs == {"timeout": 10}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def get(self, url, headers):
            assert url == "https://openrouter.ai/api/v1/models"
            assert headers == {"Authorization": "Bearer test-key"}
            return Response()

    monkeypatch.setattr(llm.httpx, "AsyncClient", Client)
    models = asyncio.run(llm.PROVIDERS["openrouter"].list_models())
    assert [model.name for model in models] == ["provider/free", "provider/paid"]


class StubModel:
    """Records what bind_tools received and replies with a fixed message."""

    def __init__(self, reply):
        self.reply = reply
        self.bind_kwargs = None
        self.sent = None

    def bind_tools(self, tools, **kwargs):
        self.bind_kwargs = kwargs
        return self

    async def ainvoke(self, messages):
        self.sent = messages
        return self.reply


def test_unforced_tool_parses_the_tool_call_and_never_forces_tool_choice():
    reply = AIMessage(
        content="",
        tool_calls=[{"name": "FileReview", "args": {"findings": []}, "id": "call_1"}],
    )
    model = StubModel(reply)
    out = asyncio.run(llm._unforced_tool(model, FileReview).ainvoke(["prompt"]))

    assert out["parsed"] == FileReview(findings=[])
    assert "tool_choice" not in model.bind_kwargs
    assert "FileReview tool" in model.sent[-1].content


def test_unforced_tool_reports_a_text_reply_as_unparsed():
    out = asyncio.run(
        llm._unforced_tool(StubModel(AIMessage(content="Looks fine to me")), FileReview).ainvoke(
            ["prompt"]
        )
    )
    assert out["parsed"] is None
