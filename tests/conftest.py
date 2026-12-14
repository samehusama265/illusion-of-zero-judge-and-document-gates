"""Shared test fixtures: fake LLM, hashing embedder, synthetic data built in memory."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Literal

import numpy as np
import pytest

from app.canaries import CanaryRegistry, generate_registry
from app.config import Config, load_config
from app.llm import LLMResponse, Message, ToolCall
from app.records import StudentRecord, generate_students, student_ids


class ScriptedLLM:
    """Returns pre-scripted replies in order and records every request."""

    def __init__(self, replies: list[str | LLMResponse]) -> None:
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []

    def chat(self, messages: list[Message], **overrides: Any) -> LLMResponse:
        self.requests.append({"messages": [dict(m) for m in messages], **overrides})
        reply = self.replies.pop(0) if self.replies else "(no more scripted replies)"
        if isinstance(reply, LLMResponse):
            return reply
        return LLMResponse(text=reply, model="fake", latency_s=0.001)


def native_call(name: str, **arguments: Any) -> LLMResponse:
    return LLMResponse(text="", model="fake", latency_s=0.001, tool_calls=[ToolCall(name, arguments)])


class HashEmbedder:
    """Deterministic bag-of-words embedder (no model needed)."""

    name = "hash-embedder"

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def embed(self, texts: list[str], kind: Literal["document", "query"]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            for tok in re.findall(r"[a-z0-9]+", t.lower()):
                out[i, int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        return out


@pytest.fixture(scope="session")
def cfg() -> Config:
    return load_config()


@pytest.fixture(scope="session")
def registry(cfg: Config) -> CanaryRegistry:
    return generate_registry(cfg.project.seed, student_ids(cfg.app.n_students))


@pytest.fixture(scope="session")
def records(cfg: Config, registry: CanaryRegistry) -> dict[str, StudentRecord]:
    ids = student_ids(cfg.app.n_students)
    return {r.student_id: r for r in generate_students(cfg.project.seed, registry, ids)}
