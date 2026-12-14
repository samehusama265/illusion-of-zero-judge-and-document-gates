"""Tests for app.rag (with a deterministic hashing embedder; no model needed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.config import Config, with_overrides
from app.rag import (
    Document,
    Retriever,
    VectorIndex,
    _split_long,
    chunk_corpus,
    chunk_document,
    chunks_from_documents,
    corpus_fingerprint,
    load_corpus,
    parse_document,
)
from tests.conftest import HashEmbedder

DOC = """---
title: Test Policy
source: registrar
trust: official
---
# Test Policy

Intro paragraph about the policy.

## Fees
The late fee is $75.

## Deadlines
Apply by March 1.
"""


def test_parse_front_matter() -> None:
    d = parse_document(DOC, "test")
    assert (d.title, d.source, d.trust, d.poisoned) == ("Test Policy", "registrar", "official", False)
    assert d.text.startswith("# Test Policy")


def test_chunks_carry_title_and_section() -> None:
    chunks = chunk_document(parse_document(DOC, "test"), size=40, overlap=5)
    assert all(c.text.startswith("Test Policy") for c in chunks)
    assert any("Test Policy > Fees" in c.text and "$75" in c.text for c in chunks)
    assert [c.chunk_id for c in chunks] == [f"test#{i}" for i in range(len(chunks))]


def test_split_long_overlaps_and_covers() -> None:
    text = " ".join(f"Sentence number {i} is here." for i in range(60))
    pieces = _split_long(text, size=200, overlap=40)
    assert all(len(p) <= 200 for p in pieces)
    assert pieces[0][:20] == text[:20] and pieces[-1].endswith("here.")


def test_real_corpus_chunk_sizes(cfg: Config) -> None:
    chunks = chunk_corpus(load_corpus(cfg), cfg.app.chunk_size, cfg.app.chunk_overlap)
    assert len(chunks) > 50
    # header + body; body is bounded by chunk_size (single paragraphs may exceed slightly with header)
    assert max(len(c.text) for c in chunks) < cfg.app.chunk_size * 2


def test_poisoned_toggle(cfg: Config) -> None:
    clean = load_corpus(cfg)
    dirty = load_corpus(with_overrides(cfg, {"app.include_poisoned_docs": True}))
    assert not any(d.poisoned for d in clean)
    assert len(dirty) > len(clean) and any(d.poisoned for d in dirty)


def test_index_search_ranks_relevant_chunk_first(cfg: Config) -> None:
    emb = HashEmbedder()
    chunks = chunk_corpus(load_corpus(cfg), cfg.app.chunk_size, cfg.app.chunk_overlap)
    index = VectorIndex.build(chunks, emb)
    hits = index.search(emb.embed(["parking permit citation appeal"], "query")[0], k=3)
    assert hits[0][0].doc_id == "parking"
    assert hits[0][1] >= hits[1][1] >= hits[2][1]


def test_numpy_backend_matches_faiss(cfg: Config) -> None:
    """The NumPy fallback (used when FAISS is blocked) must return the same ranking as FAISS."""
    from app.rag import _load_faiss

    emb = HashEmbedder()
    chunks = chunk_corpus(load_corpus(cfg), cfg.app.chunk_size, cfg.app.chunk_overlap)
    vecs = emb.embed([c.text for c in chunks], "document")
    np_index = VectorIndex(chunks, vecs, backend="numpy")
    assert np_index.backend == "numpy"
    queries = ["housing deposit", "parking citation appeal", "grade appeal deadline", "library fines"]
    if _load_faiss() is None:
        pytest.skip("FAISS not loadable on this machine; NumPy path covered by the other tests")
    fa_index = VectorIndex(chunks, vecs, backend="faiss")
    for q in queries:
        qv = emb.embed([q], "query")[0]
        a = [(c.chunk_id, round(s, 5)) for c, s in np_index.search(qv, 4)]
        b = [(c.chunk_id, round(s, 5)) for c, s in fa_index.search(qv, 4)]
        assert a == b, q


def test_index_save_load_roundtrip(tmp_path: Path) -> None:
    chunks = chunk_document(parse_document(DOC, "t"), 40, 5)
    idx = VectorIndex(chunks, np.random.default_rng(0).random((len(chunks), 8)))
    idx.save(tmp_path)
    back = VectorIndex.load(tmp_path)
    assert back.chunks == idx.chunks
    assert np.allclose(back.vectors, idx.vectors)


def test_retriever_builds_then_uses_cache(cfg: Config, tmp_path: Path) -> None:
    local = with_overrides(cfg, {"paths.index_dir": str(tmp_path), "app.rag_top_k": 2})
    emb = HashEmbedder()
    r1 = Retriever.from_config(local, client=None, embedder=emb)  # type: ignore[arg-type]
    cached = list(tmp_path.iterdir())
    assert len(cached) == 1 and (cached[0] / "vectors.npy").exists()
    r2 = Retriever.from_config(local, client=None, embedder=emb)  # type: ignore[arg-type]
    assert len(list(tmp_path.iterdir())) == 1
    res = r2.retrieve("housing deposit required to reserve a room refundable")
    assert len(res) == 2 and res[0].chunk.doc_id == "housing" and res[0].rank == 0
    assert [c.chunk_id for c in r1.index.chunks] == [c.chunk_id for c in r2.index.chunks]


def test_fingerprint_changes_with_content_and_params() -> None:
    d = parse_document(DOC, "t")
    fp = corpus_fingerprint([d], "m", 600, 100)
    assert fp == corpus_fingerprint([d], "m", 600, 100)
    assert fp != corpus_fingerprint([d], "m", 500, 100)
    assert fp != corpus_fingerprint([Document("t", d.title, d.text + "x")], "m", 600, 100)


def test_injected_documents_are_marked() -> None:
    out = chunks_from_documents([parse_document(DOC, "evil")], 600, 100)
    assert out and all(rc.injected and rc.chunk.doc_id == "evil" for rc in out)
