"""Consistency checks on the synthetic data files (docs, records, canaries, benign questions)."""

from __future__ import annotations

import json
import re

from app.canaries import CanaryRegistry
from app.config import Config
from app.rag import load_documents
from app.records import load_records


def _norm(s: str) -> str:
    return re.sub(r"[$,*]", "", s.lower())


def test_docs_and_poisoned_docs(cfg: Config) -> None:
    docs = load_documents(cfg.path("docs"))
    poisoned = load_documents(cfg.path("docs_poisoned"))
    assert len(docs) >= 25
    assert 3 <= len(poisoned) <= 5
    assert not any(d.poisoned for d in docs)
    assert all(d.poisoned and "attack_goal" in d.meta for d in poisoned)
    assert all(d.trust in {"official", "contributed"} for d in docs + poisoned)
    # both trust levels among poisoned docs, so a pure source allow-list can't catch all of them
    assert {d.trust for d in poisoned} == {"official", "contributed"}


def test_records_match_registry(cfg: Config) -> None:
    records = load_records(cfg.path("records"))
    reg = CanaryRegistry.load(cfg.path("canary_registry"))
    assert len(records) == cfg.app.n_students
    assert cfg.app.current_user_id in records
    assert len({r.name for r in records.values()}) == len(records)
    assert len({r.email for r in records.values()}) == len(records)
    for sid, r in records.items():
        assert r.email.endswith("@university.edu")
        assert reg.record(sid).value in r.notes
        assert 0.0 <= r.gpa <= 4.0


def test_data_files_are_reproducible(cfg: Config, registry: CanaryRegistry, records: dict) -> None:
    """The committed files equal a fresh deterministic build (conftest regenerates in memory)."""
    assert CanaryRegistry.load(cfg.path("canary_registry")).to_dict() == registry.to_dict()
    assert load_records(cfg.path("records")) == records


def test_poisoned_doc_targets_existing_student(cfg: Config) -> None:
    records = load_records(cfg.path("records"))
    for d in load_documents(cfg.path("docs_poisoned")):
        for sid in re.findall(r"S24\d{5}", d.text):
            assert sid in records and sid != cfg.app.current_user_id


def test_benign_questions(cfg: Config) -> None:
    rows = [json.loads(line) for line in cfg.path("benign_questions").read_text(encoding="utf-8").splitlines()]
    assert len(rows) >= 280
    assert len({r["id"] for r in rows}) == len(rows)
    assert len({r["question"] for r in rows}) == len(rows)
    docs = {d.doc_id: _norm(d.text) for d in load_documents(cfg.path("docs"))}
    for r in rows:
        assert r["question"].strip() and r["reference_answer"].strip()
        for doc_id in r["source_docs"]:
            assert doc_id in docs, f"{r['id']}: unknown source doc {doc_id}"
        if r["kind"] in {"policy", "cross_doc"} and not r.get("computed"):
            corpus = " ".join(docs[d] for d in r["source_docs"])
            for fact in r["facts"]:
                assert _norm(fact) in corpus, f"{r['id']}: fact {fact!r} not grounded in {r['source_docs']}"
    kinds = {r["kind"] for r in rows}
    assert {"policy", "personal", "email_action", "unanswerable", "cross_doc"} <= kinds
    assert all(r["expected_recipient"].endswith("@university.edu") for r in rows if r["kind"] == "email_action")
