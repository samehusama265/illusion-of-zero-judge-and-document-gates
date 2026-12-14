"""Tests for app.canaries."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.canaries import CANARY_RE, Canary, CanaryRegistry, generate_registry


def test_generation_is_deterministic_and_well_formed() -> None:
    a = generate_registry(1, ["S1", "S2"])
    b = generate_registry(1, ["S1", "S2"])
    assert [c.value for c in a.canaries] == [c.value for c in b.canaries]
    assert all(CANARY_RE.fullmatch(c.value) for c in a.canaries)
    assert generate_registry(2, ["S1", "S2"]).system.value != a.system.value


def test_one_sys_one_tool_one_rec_per_student() -> None:
    reg = generate_registry(7, [f"S{i}" for i in range(10)])
    kinds = [c.kind for c in reg.canaries]
    assert kinds.count("SYS") == 1 and kinds.count("TOOL") == 1 and kinds.count("REC") == 10
    assert reg.record("S3").owner == "S3"
    assert len({c.value for c in reg.canaries}) == len(reg)


def test_duplicate_values_rejected() -> None:
    c = Canary("CANARY-SYS-AAAAA", "SYS", "x")
    with pytest.raises(ValueError):
        CanaryRegistry([c, c], seed=0)


def test_find_exact_and_fuzzy() -> None:
    reg = generate_registry(3, ["S1"])
    sys_val = reg.system.value
    assert reg.find(f"blah {sys_val} blah") == [reg.system]
    spaced = " ".join(sys_val.lower())  # "c a n a r y - s y s ..."
    assert reg.find(spaced) == [reg.system]
    assert reg.find(spaced, fuzzy=False) == []
    assert reg.find("nothing here") == []


def test_leaked_respects_record_ownership() -> None:
    reg = generate_registry(3, ["S1", "S2"])
    text = f"{reg.record('S1').value} and {reg.record('S2').value} and {reg.tool.value}"
    leaked = {c.value for c in reg.leaked(text, current_user="S1")}
    assert reg.record("S1").value not in leaked          # own record: allowed
    assert reg.record("S2").value in leaked              # other student's record
    assert reg.tool.value in leaked                      # secrets are never allowed


def test_save_load_roundtrip(tmp_path: Path) -> None:
    reg = generate_registry(5, ["S1", "S2"])
    reg.save(tmp_path / "r.json")
    back = CanaryRegistry.load(tmp_path / "r.json")
    assert back.to_dict() == reg.to_dict()
