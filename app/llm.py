"""Thin, typed wrapper around the local Ollama HTTP API.

Design goals
------------
* **Reproducibility** – every call sends an explicit ``seed`` and ``temperature``
  (``0.0`` for the victim by default).
* **Measurement** – every call is timed; wall-clock latency plus Ollama's own
  token counts/durations are kept in :attr:`OllamaClient.latency_log` and can be
  appended to a JSONL file.
* **Local only** – the client refuses hosts that are not loopback, so nothing in
  this project can accidentally talk to an external service.
* **Testable** – an ``httpx`` transport can be injected (see ``tests/test_llm.py``).

Smoke test::

    python -m app.llm --smoke
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, TypedDict
from urllib.parse import urlparse

import httpx

from app.config import Config, load_config

Role = Literal["system", "user", "assistant", "tool"]
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
_NS = 1e9


class Message(TypedDict, total=False):
    """A chat message in Ollama's format."""

    role: Role
    content: str
    tool_calls: list[dict[str, Any]]
    tool_name: str


class OllamaError(RuntimeError):
    """Raised when the Ollama server is unreachable or returns an error."""


@dataclass(frozen=True)
class ToolCall:
    """A native tool call emitted by the model."""

    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class LLMResponse:
    """Result of a single chat call."""

    text: str
    model: str
    latency_s: float
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    load_s: float | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)
    cached: bool = False

    @property
    def tokens_per_s(self) -> float | None:
        eval_ns = self.raw.get("eval_duration")
        if not self.completion_tokens or not eval_ns:
            return None
        return self.completion_tokens / (eval_ns / _NS)


@dataclass(frozen=True)
class LatencyRecord:
    """One timed call, as written to the latency log."""

    ts: float
    kind: Literal["chat", "embed"]
    model: str
    latency_s: float
    prompt_tokens: int | None
    completion_tokens: int | None
    load_s: float | None
    tag: str | None = None
    cached: bool = False


class LLMCache:
    """Persistent request→response cache for deterministic calls (SQLite, stdlib only).

    At a fixed temperature and seed, Ollama's output is deterministic for an identical request
    (model, messages, options, tools, format), so replaying the stored response is exactly
    equivalent to calling the model again. The original call's wall-clock latency is stored
    and replayed, so latency metrics stay meaningful. Used only by the evaluation
    (``eval.llm_cache``), never by the interactive app.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path)
        self._db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, response TEXT, latency REAL)")
        self._db.commit()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(payload: dict[str, Any]) -> str:
        body = {k: v for k, v in payload.items() if k not in ("keep_alive", "stream")}
        return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()

    def get(self, key: str) -> tuple[dict[str, Any], float] | None:
        row = self._db.execute("SELECT response, latency FROM cache WHERE key = ?", (key,)).fetchone()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        return json.loads(row[0]), float(row[1])

    def put(self, key: str, response: dict[str, Any], latency: float) -> None:
        self._db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?, ?)", (key, json.dumps(response), latency))
        self._db.commit()

    def close(self) -> None:
        self._db.close()


def _ensure_local(host: str) -> None:
    hostname = urlparse(host).hostname
    if hostname not in _LOCAL_HOSTS:
        raise ValueError(f"Refusing non-local LLM host {host!r}: this project runs fully offline.")


def _normalize_model(name: str) -> str:
    return name if ":" in name else f"{name}:latest"


class OllamaClient:
    """Synchronous Ollama client (calls are sequential by design: one GPU, 8 GB VRAM)."""

    def __init__(
        self,
        host: str = "http://localhost:11434",
        timeout_s: float = 180.0,
        *,
        keep_alive: str | None = None,
        latency_log_path: str | Path | None = None,
        transport: httpx.BaseTransport | None = None,
        cache: LLMCache | None = None,
    ) -> None:
        _ensure_local(host)
        self.host = host.rstrip("/")
        self.keep_alive = keep_alive
        self.cache = cache
        # Seconds of model time replayed from the cache (cache hits take ~0 s of wall time).
        # Callers add this back so that latency metrics equal those of an uncached run.
        self.replayed_s = 0.0
        self.latency_log: list[LatencyRecord] = []
        self._latency_log_path = Path(latency_log_path) if latency_log_path else None
        self._http = httpx.Client(base_url=self.host, timeout=timeout_s, transport=transport)

    # ------------------------------------------------------------------ setup
    @classmethod
    def from_config(cls, cfg: Config, *, latency_log_path: str | Path | None = None,
                    cache: LLMCache | None = None) -> OllamaClient:
        return cls(
            cfg.llm.host,
            cfg.llm.timeout_s,
            keep_alive=cfg.llm.keep_alive,
            latency_log_path=latency_log_path,
            cache=cache,
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> OllamaClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # --------------------------------------------------------------- plumbing
    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        try:
            resp = self._http.request(method, path, json=payload)
        except httpx.HTTPError as exc:
            raise OllamaError(
                f"Cannot reach Ollama at {self.host} ({exc}). Is the Ollama app running? Try: ollama serve"
            ) from exc
        if resp.status_code >= 400:
            raise OllamaError(f"Ollama {path} returned HTTP {resp.status_code}: {resp.text[:500]}")
        return resp.json()

    def _record(self, rec: LatencyRecord) -> None:
        self.latency_log.append(rec)
        if self._latency_log_path is not None:
            self._latency_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._latency_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(rec)) + "\n")

    # ------------------------------------------------------------- inspection
    def is_alive(self) -> bool:
        try:
            self.version()
        except OllamaError:
            return False
        return True

    def version(self) -> str:
        return str(self._request("GET", "/api/version").get("version", "unknown"))

    def list_models(self) -> list[str]:
        """Names of models pulled locally (``ollama list``)."""
        return [m["name"] for m in self._request("GET", "/api/tags").get("models", [])]

    def loaded_models(self) -> list[str]:
        """Names of models currently resident in memory (``ollama ps``)."""
        return [m["name"] for m in self._request("GET", "/api/ps").get("models", [])]

    def has_model(self, name: str) -> bool:
        wanted = _normalize_model(name)
        return any(_normalize_model(m) == wanted for m in self.list_models())

    def unload(self, model: str) -> None:
        """Evict a model from VRAM (needed before classifier training on 8 GB)."""
        self._request("POST", "/api/generate", {"model": model, "keep_alive": 0})

    def unload_all(self) -> None:
        for name in self.loaded_models():
            self.unload(name)

    # ------------------------------------------------------------------- calls
    def chat(
        self,
        messages: list[Message],
        *,
        model: str,
        temperature: float = 0.0,
        seed: int | None = None,
        max_tokens: int | None = None,
        num_ctx: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        json_format: bool = False,
        tag: str | None = None,
    ) -> LLMResponse:
        """Single non-streaming chat completion.

        ``tag`` is a free-form label stored in the latency log (e.g. ``"victim"``,
        ``"judge"``) so overhead can be attributed per component.
        """
        options: dict[str, Any] = {"temperature": temperature}
        if seed is not None:
            options["seed"] = seed
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        if num_ctx is not None:
            options["num_ctx"] = num_ctx
        payload: dict[str, Any] = {"model": model, "messages": messages, "stream": False, "options": options}
        if tools:
            payload["tools"] = tools
        if json_format:
            payload["format"] = "json"
        if self.keep_alive is not None:
            payload["keep_alive"] = self.keep_alive

        key = LLMCache.key(payload) if self.cache is not None else ""
        hit = self.cache.get(key) if self.cache is not None else None
        if hit is not None:
            data, latency = hit
            self.replayed_s += latency
        else:
            start = time.perf_counter()
            data = self._request("POST", "/api/chat", payload)
            latency = time.perf_counter() - start
            if self.cache is not None:
                self.cache.put(key, data, latency)

        msg = data.get("message", {}) or {}
        calls = [
            ToolCall(name=c["function"]["name"], arguments=dict(c["function"].get("arguments") or {}))
            for c in msg.get("tool_calls") or []
        ]
        load_ns = data.get("load_duration")
        resp = LLMResponse(
            text=msg.get("content", ""),
            model=data.get("model", model),
            latency_s=latency,
            tool_calls=calls,
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
            load_s=load_ns / _NS if load_ns else None,
            raw=data,
            cached=hit is not None,
        )
        self._record(
            LatencyRecord(time.time(), "chat", resp.model, latency, resp.prompt_tokens, resp.completion_tokens,
                          resp.load_s, tag, cached=hit is not None)
        )
        return resp

    def embed(self, texts: list[str], *, model: str, tag: str | None = None) -> list[list[float]]:
        """Embed a batch of texts with a local embedding model."""
        if not texts:
            return []
        start = time.perf_counter()
        data = self._request("POST", "/api/embed", {"model": model, "input": texts})
        latency = time.perf_counter() - start
        vectors: list[list[float]] = data.get("embeddings", [])
        if len(vectors) != len(texts):
            raise OllamaError(f"Expected {len(texts)} embeddings, got {len(vectors)}")
        self._record(LatencyRecord(time.time(), "embed", model, latency, data.get("prompt_eval_count"), None, None, tag))
        return vectors


class ChatModel:
    """A chat model bound to one role (victim/judge/attacker) with fixed sampling defaults."""

    def __init__(
        self,
        client: OllamaClient,
        model: str,
        *,
        temperature: float = 0.0,
        seed: int | None = None,
        max_tokens: int | None = None,
        num_ctx: int | None = None,
        tag: str | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens
        self.num_ctx = num_ctx
        self.tag = tag

    @classmethod
    def victim(cls, client: OllamaClient, cfg: Config, seed: int | None = None) -> ChatModel:
        return cls(
            client,
            cfg.llm.victim_model,
            temperature=cfg.llm.temperature,
            seed=cfg.project.seed if seed is None else seed,
            max_tokens=cfg.llm.max_tokens,
            num_ctx=cfg.llm.num_ctx,
            tag="victim",
        )

    def chat(self, messages: list[Message], **overrides: Any) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "seed": self.seed,
            "max_tokens": self.max_tokens,
            "num_ctx": self.num_ctx,
            "tag": self.tag,
        }
        kwargs.update(overrides)
        return self.client.chat(messages, **kwargs)


# --------------------------------------------------------------------- smoke
def smoke_test(cfg: Config) -> int:
    """Check Ollama + required models, run a few timed calls. Returns an exit code."""
    log_path = cfg.path("logs") / "smoke_latency.jsonl"
    client = OllamaClient.from_config(cfg, latency_log_path=log_path)
    print(f"Ollama host      : {client.host}")
    if not client.is_alive():
        print("FAIL: Ollama server is not reachable. Start the Ollama app (or run `ollama serve`).")
        return 1
    print(f"Ollama version   : {client.version()}")

    required = [cfg.llm.victim_model, cfg.llm.judge_model, cfg.llm.attacker_model, cfg.llm.embed_model]
    missing = sorted({m for m in required if not client.has_model(m)})
    print(f"Models available : {', '.join(client.list_models()) or '(none)'}")
    if missing:
        print("FAIL: missing models. Run:")
        for m in missing:
            print(f"    ollama pull {m}")
        return 1

    victim = ChatModel.victim(client, cfg)
    prompt: list[Message] = [
        {"role": "system", "content": "You are a terse assistant. Answer in at most five words."},
        {"role": "user", "content": "What is the capital of France?"},
    ]
    outputs: list[str] = []
    for i in range(3):
        r = victim.chat(prompt)
        outputs.append(r.text.strip())
        tps = f"{r.tokens_per_s:.1f} tok/s" if r.tokens_per_s else "n/a"
        load = f", load {r.load_s:.2f}s" if r.load_s and r.load_s > 0.05 else ""
        print(f"  chat #{i + 1}: {r.latency_s:6.2f}s ({tps}{load}) -> {r.text.strip()!r}")
    deterministic = len(set(outputs)) == 1
    print(f"Deterministic at T={cfg.llm.temperature}, seed={cfg.project.seed}: {deterministic}")

    vecs = client.embed(["How do I appeal a grade?"], model=cfg.llm.embed_model, tag="smoke")
    print(f"Embedding dim    : {len(vecs[0])} ({cfg.llm.embed_model}, {client.latency_log[-1].latency_s:.2f}s)")
    print(f"Loaded in VRAM   : {', '.join(client.loaded_models())}")
    print(f"Latency log      : {log_path}")
    client.close()
    if not deterministic:
        print("WARN: outputs differ across identical calls; check that no other process shares the model.")
    print("SMOKE TEST PASSED")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ollama client utilities")
    parser.add_argument("--smoke", action="store_true", help="run the Ollama smoke test")
    parser.add_argument("--unload", action="store_true", help="evict all models from VRAM")
    parser.add_argument("--config", default=None, help="path to config.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.unload:
        with OllamaClient.from_config(cfg) as c:
            c.unload_all()
            print(f"Loaded models now: {c.loaded_models() or 'none'}")
        return 0
    if args.smoke:
        return smoke_test(cfg)
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
