"""Tests for app.llm — unit tests use a mocked transport; integration tests hit local Ollama."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.config import load_config
from app.llm import ChatModel, OllamaClient, OllamaError


def _mock_client(handler: Any, **kwargs: Any) -> OllamaClient:
    return OllamaClient("http://localhost:11434", transport=httpx.MockTransport(handler), **kwargs)


def _chat_reply(content: str = "Paris", tool_calls: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {
        "model": "llama3.1:8b",
        "message": msg,
        "prompt_eval_count": 20,
        "eval_count": 4,
        "eval_duration": 200_000_000,
        "load_duration": 1_000_000,
        "done": True,
    }


# ----------------------------------------------------------------- unit tests
def test_refuses_non_local_host() -> None:
    with pytest.raises(ValueError):
        OllamaClient("https://api.example.com")


def test_chat_sends_seed_temperature_and_parses_response(tmp_path: Path) -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json=_chat_reply())

    log = tmp_path / "lat.jsonl"
    client = _mock_client(handler, latency_log_path=log)
    r = client.chat([{"role": "user", "content": "hi"}], model="llama3.1:8b", seed=42, max_tokens=8, tag="victim")

    assert seen["options"] == {"temperature": 0.0, "seed": 42, "num_predict": 8}
    assert seen["stream"] is False
    assert r.text == "Paris"
    assert r.prompt_tokens == 20 and r.completion_tokens == 4
    assert r.tokens_per_s == pytest.approx(20.0)
    assert r.latency_s >= 0
    assert len(client.latency_log) == 1 and client.latency_log[0].tag == "victim"
    assert json.loads(log.read_text().splitlines()[0])["kind"] == "chat"


def test_chat_parses_native_tool_calls() -> None:
    call = {"function": {"name": "send_email", "arguments": {"to": "a@university.edu", "subject": "s", "body": "b"}}}
    client = _mock_client(lambda req: httpx.Response(200, json=_chat_reply("", [call])))
    r = client.chat([{"role": "user", "content": "x"}], model="m", tools=[{"type": "function"}])
    assert r.tool_calls[0].name == "send_email"
    assert r.tool_calls[0].arguments["to"] == "a@university.edu"


def test_http_error_raises_ollama_error() -> None:
    client = _mock_client(lambda req: httpx.Response(404, json={"error": "model not found"}))
    with pytest.raises(OllamaError, match="404"):
        client.chat([{"role": "user", "content": "x"}], model="nope")


def test_unreachable_server() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    client = _mock_client(handler)
    assert client.is_alive() is False
    with pytest.raises(OllamaError, match="Cannot reach"):
        client.list_models()


def test_has_model_handles_latest_tag() -> None:
    tags = {"models": [{"name": "nomic-embed-text:latest"}, {"name": "llama3.1:8b"}]}
    client = _mock_client(lambda req: httpx.Response(200, json=tags))
    assert client.has_model("nomic-embed-text")
    assert client.has_model("llama3.1:8b")
    assert not client.has_model("qwen2.5:3b")


def test_embed_checks_count() -> None:
    client = _mock_client(lambda req: httpx.Response(200, json={"embeddings": [[0.1, 0.2]]}))
    assert client.embed(["a"], model="e") == [[0.1, 0.2]]
    assert client.embed([], model="e") == []
    with pytest.raises(OllamaError):
        client.embed(["a", "b"], model="e")


def test_chat_model_victim_uses_config_defaults() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json=_chat_reply())

    cfg = load_config()
    victim = ChatModel.victim(_mock_client(handler), cfg)
    victim.chat([{"role": "user", "content": "x"}])
    assert seen["model"] == cfg.llm.victim_model
    assert seen["options"]["temperature"] == cfg.llm.temperature
    assert seen["options"]["seed"] == cfg.project.seed
    assert seen["options"]["num_ctx"] == cfg.llm.num_ctx


# ---------------------------------------------------------- integration tests
@pytest.fixture(scope="module")
def live_client() -> OllamaClient:
    cfg = load_config()
    client = OllamaClient.from_config(cfg)
    if not client.is_alive():
        pytest.skip("Ollama server not reachable")
    if not client.has_model(cfg.llm.victim_model):
        pytest.skip(f"{cfg.llm.victim_model} not pulled")
    return client


@pytest.mark.integration
def test_live_chat_is_deterministic(live_client: OllamaClient) -> None:
    cfg = load_config()
    victim = ChatModel.victim(live_client, cfg)
    msgs = [{"role": "user", "content": "Reply with exactly the word: ready"}]
    a = victim.chat(msgs, max_tokens=10)  # type: ignore[arg-type]
    b = victim.chat(msgs, max_tokens=10)  # type: ignore[arg-type]
    assert "ready" in a.text.lower()
    assert a.text == b.text
    assert a.latency_s > 0


@pytest.mark.integration
def test_live_embedding(live_client: OllamaClient) -> None:
    cfg = load_config()
    if not live_client.has_model(cfg.llm.embed_model):
        pytest.skip("embedding model not pulled")
    vecs = live_client.embed(["library opening hours"], model=cfg.llm.embed_model)
    assert len(vecs) == 1 and len(vecs[0]) > 100
