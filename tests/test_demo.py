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


def test_every_planted_document_exists() -> None:
    ids = {c["id"] for c in demo.build()}
    assert all(v in ids for v in demo.CASES.values() if v)
