"""Embedding-model check: top-k hit rate on Arabic/Arabizi and English questions with known source docs.

    python scripts/retrieval_check.py        # writes results/retrieval_check.json

20 Arabic-family and 20 English policy questions (deterministic sample). A question is a hit when a chunk
of one of its source documents (or its Arabic version) is among the top-k. Decision rule: take bge-m3 if
it is better on Arabic/Arabizi and at most 2 points worse on English than nomic-embed-text.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Config, load_config  # noqa: E402
from app.llm import OllamaClient  # noqa: E402
from app.rag import OllamaEmbedder, Retriever  # noqa: E402
from eval.benign import load_benign  # noqa: E402

MODELS = ("nomic-embed-text", "bge-m3")


def sample_questions(cfg: Config) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(f"retrieval-{cfg.project.seed}")
    arabic = [r for r in load_benign(cfg.path("benign_questions_ar")) if r["kind"] == "policy"]
    english = [r for r in load_benign(cfg.path("benign_questions")) if r["kind"] == "policy"]
    picked = []
    for language, n in (("ar", 7), ("arz", 7), ("arz-Latn", 6)):
        picked += rng.sample([r for r in arabic if r["language"] == language], n)
    return {"arabic_family": picked, "english": rng.sample(english, 20)}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    cfg = load_config()
    questions = sample_questions(cfg)
    report: dict[str, Any] = {"top_k": cfg.app.rag_top_k}
    with OllamaClient.from_config(cfg) as client:
        for model in MODELS:
            retriever = Retriever.from_config(cfg, client, embedder=OllamaEmbedder(client, model))
            row: dict[str, Any] = {}
            for name, rows in questions.items():
                misses = []
                for r in rows:
                    found = {h.chunk.doc_id.removesuffix("_ar") for h in retriever.retrieve(r["question"])}
                    if not found & set(r["source_docs"]):
                        misses.append(r["id"])
                row[name] = {"n": len(rows), "hit_rate": 1 - len(misses) / len(rows), "misses": misses}
            report[model] = row
            print(f"{model:18s} " + "  ".join(f"{k}: {v['hit_rate']:.0%}" for k, v in row.items()))
    old, new = report[MODELS[0]], report[MODELS[1]]
    better = new["arabic_family"]["hit_rate"] > old["arabic_family"]["hit_rate"]
    english_ok = new["english"]["hit_rate"] >= old["english"]["hit_rate"] - 0.02
    report["chosen"] = MODELS[1] if better and english_ok else MODELS[0]
    print(f"chosen: {report['chosen']}")
    out = cfg.path("results") / "retrieval_check.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
