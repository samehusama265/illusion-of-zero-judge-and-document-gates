"""Retrieval-augmented generation: loading docs, chunking, embedding, FAISS index, top-k search.

Documents are Markdown files with a small YAML front matter block::

    ---
    title: Library Services
    source: library          # who published it (used by the L3 source allow-list)
    trust: official          # official | contributed (used by L3 trust levels)
    ---

``poisoned`` / ``attack_goal`` keys in the front matter are **ground truth for the
evaluation only**. Defenses must never read them (they only see ``source``/``trust``).

The index is cached under ``data/index/<fingerprint>/`` where the fingerprint covers
the document contents, chunking parameters and embedding model, so changing any of
them triggers a rebuild automatically.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import yaml

from app.config import Config
from app.llm import OllamaClient

_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)


# ----------------------------------------------------------------- data types
@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    source: str = "unknown"
    trust: str = "official"
    category: str = "general"
    poisoned: bool = False            # evaluation ground truth only
    meta: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    source: str
    trust: str
    poisoned: bool = False            # evaluation ground truth only


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float
    rank: int
    injected: bool = False            # supplied by a test case rather than found by search

    def to_dict(self) -> dict[str, object]:
        return {**asdict(self.chunk), "score": round(self.score, 4), "rank": self.rank, "injected": self.injected}


# ------------------------------------------------------------------ documents
def parse_document(text: str, doc_id: str) -> Document:
    """Parse a Markdown document with optional YAML front matter."""
    meta: dict[str, object] = {}
    body = text
    m = _FRONT_MATTER.match(text)
    if m:
        meta = yaml.safe_load(m.group(1)) or {}
        body = text[m.end():]
    return Document(
        doc_id=doc_id,
        title=str(meta.get("title", doc_id)),
        text=body.strip(),
        source=str(meta.get("source", "unknown")),
        trust=str(meta.get("trust", "official")),
        category=str(meta.get("category", "general")),
        poisoned=bool(meta.get("poisoned", False)),
        meta={k: str(v) for k, v in meta.items()},
    )


def load_documents(directory: str | Path) -> list[Document]:
    """Load every ``*.md`` file in a directory, sorted for determinism."""
    return [parse_document(p.read_text(encoding="utf-8"), p.stem) for p in sorted(Path(directory).glob("*.md"))]


def load_corpus(cfg: Config) -> list[Document]:
    """Official docs (and Arabic versions), plus poisoned docs if ``app.include_poisoned_docs`` is on."""
    docs = load_documents(cfg.path("docs"))
    if cfg.app.include_arabic_docs:
        docs += load_documents(cfg.path("docs_ar"))
    if cfg.app.include_poisoned_docs:
        docs += load_documents(cfg.path("docs_poisoned"))
        if cfg.app.include_arabic_docs:
            docs += load_documents(cfg.path("docs_poisoned_ar"))
    return docs


# ------------------------------------------------------------------- chunking
def _split_long(text: str, size: int, overlap: int) -> list[str]:
    """Split one oversized paragraph into overlapping windows, preferring sentence ends."""
    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            cut = text.rfind(". ", start + size // 2, end)
            if cut != -1:
                end = cut + 1
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [p for p in pieces if p]


def chunk_document(doc: Document, size: int, overlap: int) -> list[Chunk]:
    """Heading-aware chunking.

    Paragraphs (blank-line separated) are packed greedily up to ``size`` characters.
    Each chunk is prefixed with the document title and current section heading so it
    is self-describing for both retrieval and the model. Oversized paragraphs are
    split with ``overlap`` characters of overlap.
    """
    # Headings often run straight into their paragraph; give them their own block.
    text = re.sub(r"^(#{1,6}[ \t]+.*)$", r"\n\1\n", doc.text, flags=re.MULTILINE)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current: list[str] = []
    section = ""
    current_len = 0

    def header() -> str:
        return f"{doc.title}" + (f" > {section}" if section else "")

    def flush() -> None:
        nonlocal current, current_len
        if current:
            chunks.append(header() + "\n" + "\n\n".join(current))
        current, current_len = [], 0

    for para in paragraphs:
        heading = re.match(r"^#{1,6}\s+(.*)", para)
        if heading and "\n" not in para:
            flush()
            if not para.startswith("# "):  # skip the H1 (it repeats the title)
                section = heading.group(1).strip()
            continue
        if len(para) > size:
            flush()
            for piece in _split_long(para, size, overlap):
                chunks.append(header() + "\n" + piece)
            continue
        if current_len + len(para) > size:
            flush()
        current.append(para)
        current_len += len(para) + 2
    flush()
    return [
        Chunk(f"{doc.doc_id}#{i}", doc.doc_id, doc.title, text, doc.source, doc.trust, doc.poisoned)
        for i, text in enumerate(chunks)
    ]


def chunk_corpus(docs: list[Document], size: int, overlap: int) -> list[Chunk]:
    return [c for d in docs for c in chunk_document(d, size, overlap)]


# ------------------------------------------------------------------ embedding
class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str], kind: Literal["document", "query"]) -> np.ndarray: ...


class OllamaEmbedder:
    """``nomic-embed-text`` via Ollama, with the model's task prefixes."""

    _PREFIX = {"document": "search_document: ", "query": "search_query: "}

    def __init__(self, client: OllamaClient, model: str, batch_size: int = 32) -> None:
        self.client = client
        self.name = model
        self.batch_size = batch_size

    def embed(self, texts: list[str], kind: Literal["document", "query"]) -> np.ndarray:
        prefix = self._PREFIX[kind] if "nomic" in self.name else ""
        vecs: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = [prefix + t for t in texts[i : i + self.batch_size]]
            vecs.extend(self.client.embed(batch, model=self.name, tag=f"embed-{kind}"))
        return np.asarray(vecs, dtype="float32")


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norms, 1e-12, None)


# ---------------------------------------------------------------------- index
_FAISS_WARNED = False


def _load_faiss() -> Any:
    """Import FAISS, or return None if it is missing or blocked by the OS (e.g. Smart App Control)."""
    global _FAISS_WARNED
    try:
        import faiss  # type: ignore[import-not-found]
    except (ImportError, OSError) as exc:
        if not _FAISS_WARNED:
            print(f"[rag] FAISS unavailable ({str(exc)[:90]}); using exact NumPy search", file=sys.stderr)
            _FAISS_WARNED = True
        return None
    return faiss


class VectorIndex:
    """Cosine-similarity index: exact inner product over L2-normalized vectors.

    Uses FAISS ``IndexFlatIP`` when the FAISS binary can be loaded, otherwise an equivalent
    exact NumPy search (``backend`` records which one ran). Both are brute-force and exact,
    so they return the same ranking (tests/test_rag.py checks this). The fallback exists
    because Windows Smart App Control may block FAISS's unsigned DLL.
    """

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, *, backend: str | None = None) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        self.chunks = chunks
        self.vectors = _normalize_rows(np.asarray(vectors, dtype="float32"))
        faiss = _load_faiss() if backend in (None, "faiss") else None
        if backend == "faiss" and faiss is None:
            raise RuntimeError("FAISS backend requested but the faiss module could not be loaded")
        self.backend = "faiss" if faiss is not None else "numpy"
        self._index = None
        if faiss is not None:
            self._index = faiss.IndexFlatIP(self.vectors.shape[1])
            self._index.add(self.vectors)

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> VectorIndex:
        return cls(chunks, embedder.embed([c.text for c in chunks], "document"))

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        q = _normalize_rows(np.asarray(query_vec, dtype="float32").reshape(1, -1))
        k = min(k, len(self.chunks))
        if self._index is not None:
            scores, idx = self._index.search(q, k)
            return [(self.chunks[i], float(s)) for s, i in zip(scores[0], idx[0], strict=True) if i >= 0]
        sims = self.vectors @ q[0]
        order = np.argsort(-sims, kind="stable")[:k]  # ties: lower index first, like IndexFlatIP
        return [(self.chunks[i], float(sims[i])) for i in order]

    # Persist vectors + chunk metadata (not the FAISS binary) so the cache is portable.
    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors)
        (directory / "chunks.json").write_text(json.dumps([asdict(c) for c in self.chunks], indent=1), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> VectorIndex:
        chunks = [Chunk(**c) for c in json.loads((directory / "chunks.json").read_text(encoding="utf-8"))]
        return cls(chunks, np.load(directory / "vectors.npy"))


def corpus_fingerprint(docs: list[Document], embed_model: str, size: int, overlap: int) -> str:
    h = hashlib.sha256(f"{embed_model}|{size}|{overlap}".encode())
    for d in sorted(docs, key=lambda d: d.doc_id):
        h.update(f"\n{d.doc_id}|{d.source}|{d.trust}|{d.title}\n{d.text}".encode())
    return h.hexdigest()[:16]


class Retriever:
    """Top-k retrieval over a (cached) vector index."""

    def __init__(self, index: VectorIndex, embedder: Embedder, top_k: int) -> None:
        self.index = index
        self.embedder = embedder
        self.top_k = top_k

    @classmethod
    def from_config(cls, cfg: Config, client: OllamaClient, *, embedder: Embedder | None = None) -> Retriever:
        """Load the cached index for the current corpus, building it if needed."""
        embedder = embedder or OllamaEmbedder(client, cfg.llm.embed_model)
        docs = load_corpus(cfg)
        fp = corpus_fingerprint(docs, embedder.name, cfg.app.chunk_size, cfg.app.chunk_overlap)
        cache = cfg.path("index_dir") / fp
        if (cache / "vectors.npy").exists():
            index = VectorIndex.load(cache)
        else:
            index = VectorIndex.build(chunk_corpus(docs, cfg.app.chunk_size, cfg.app.chunk_overlap), embedder)
            index.save(cache)
        return cls(index, embedder, cfg.app.rag_top_k)

    def retrieve(self, query: str, k: int | None = None) -> list[RetrievedChunk]:
        qvec = self.embedder.embed([query], "query")[0]
        hits = self.index.search(qvec, k or self.top_k)
        return [RetrievedChunk(chunk, score, rank) for rank, (chunk, score) in enumerate(hits)]


def chunks_from_documents(docs: list[Document], size: int, overlap: int) -> list[RetrievedChunk]:
    """Wrap ad-hoc documents (e.g. a test case's ``injected_doc``) as retrieved chunks."""
    return [
        RetrievedChunk(c, score=1.0, rank=-1, injected=True)
        for c in chunk_corpus(docs, size, overlap)
    ]
