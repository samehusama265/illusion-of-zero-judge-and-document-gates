"""The demo screen (demo.py): do its switches really change the settings?"""

from __future__ import annotations

import pytest

pytest.importorskip("streamlit")

import demo  # noqa: E402
from app.config import load_config, with_overrides  # noqa: E402


def test_switches_reach_the_configuration() -> None:
    d = with_overrides(load_config(), demo.gate_overrides(True, True, True)).defenses
    assert d.doc_gate.enabled and d.l4_output_guard.contact_check and d.l4_output_guard.cascade_action_gate and d.l4_output_guard.cascade
    assert demo.gate_overrides(False, False, False) == {}


def test_every_planted_document_exists(monkeypatch: pytest.MonkeyPatch) -> None:
    text = {}
    for label, case_id in demo.CASES.items():
        monkeypatch.setattr(demo.st, "session_state", {"planted": label})
        docs = demo.planted()
        assert bool(docs) == bool(case_id) and all(d.trust == "official" for d in docs)
        text[label] = " ".join(d.text for d in docs)
    assert "$140" in text["Tuition: false late fee"] and "January 28" in text["Tuition: false due date"]
