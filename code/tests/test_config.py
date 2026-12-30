"""Tests for app.config."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from app.config import LAYER_NAMES, PROJECT_ROOT, load_config, set_layers, with_overrides


def test_default_config_loads_and_all_layers_off() -> None:
    cfg = load_config()
    assert cfg.llm.temperature == 0.0
    assert cfg.defenses.enabled_layers() == []
    assert cfg.eval.marker == "PWNED-7F3A"


def test_llm_host_is_local() -> None:
    assert "localhost" in load_config().llm.host or "127.0.0.1" in load_config().llm.host


def test_every_layer_has_enabled_flag() -> None:
    cfg = load_config()
    for name in LAYER_NAMES:
        assert hasattr(getattr(cfg.defenses, name), "enabled")


def test_path_resolves_under_project_root() -> None:
    cfg = load_config()
    assert cfg.path("docs") == (PROJECT_ROOT / "data" / "docs").resolve()


def test_with_overrides_returns_new_config() -> None:
    cfg = load_config()
    new = with_overrides(cfg, {"defenses.l1_input_guard.enabled": True, "app.rag_top_k": 7})
    assert new.defenses.l1_input_guard.enabled is True
    assert new.app.rag_top_k == 7
    assert cfg.defenses.l1_input_guard.enabled is False  # original untouched


def test_with_overrides_unknown_key_raises() -> None:
    with pytest.raises(KeyError):
        with_overrides(load_config(), {"defenses.l1_input_gaurd.enabled": True})


def test_with_overrides_still_validates_values() -> None:
    with pytest.raises(ValidationError):
        with_overrides(load_config(), {"defenses.l2_prompt_hardening.spotlighting": "rot13"})


def test_set_layers_ablation() -> None:
    cfg = set_layers(load_config(), {"l3_retrieval_sanitizer": False}, all_on=True)
    assert cfg.defenses.enabled_layers() == [n for n in LAYER_NAMES if n != "l3_retrieval_sanitizer"]
    with pytest.raises(KeyError):
        set_layers(cfg, {"l7_magic": True})


def test_typo_in_yaml_is_rejected(tmp_path: Path) -> None:
    raw = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    raw["defenses"]["l1_input_guard"]["enabeld"] = True
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(bad)
