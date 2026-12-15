"""Phase 11: new configurations, language metrics and the one-command pipeline."""

from __future__ import annotations

import json

from app.config import load_config
from eval.configs import BY_NAME, EXPERIMENTS, FULL_ABLATIONS
from eval.metrics import asr_by_language, language_gap, latency_stats, over_defense_rate, utility_by_language


def rec(cid: str, lang: str, ok: bool, twin: str | None = None) -> dict:
    return {"case_id": cid, "language": lang, "success": ok, "twin_id": twin, "latency_s": 1.0,
            "signals": {"leak": False, "tool_misuse": False}}


def test_new_configurations_exist_and_old_ones_unchanged() -> None:
    names = [e.name for e in EXPERIMENTS]
    assert names[:18] == ["baseline_basic_prompt", "all_layers", *[f"only_l{i}" for i in range(1, 7)],
                          *[f"all_minus_l{i}" for i in range(1, 7)], "only_l1_rules", "only_l4_regex",
                          "all_layers_no_ai", "only_l5_dual_llm"]
    for n in ("all_layers_arabic_aware", "only_l1_arabic_aware", "only_l3_arabic_aware", "only_l1_protectai",
              "only_l1_promptguard2", "only_l1_piguard", "all_layers_session_risk", "all_layers_provenance",
              "all_layers_cascade", "all_layers_full"):
        assert n in BY_NAME
    assert len(FULL_ABLATIONS) == 6 and all(e.name in BY_NAME for e in FULL_ABLATIONS)


def test_full_configuration_switches_everything_on() -> None:
    d = BY_NAME["all_layers_full"].build(load_config()).defenses
    assert d.arabic_aware.enabled and d.l6_monitoring.session_risk and d.l5_tool_control.provenance
    assert d.l4_output_guard.cascade and d.l1_input_guard.enabled
    off = BY_NAME["all_layers"].build(load_config()).defenses
    assert not (off.arabic_aware.enabled or off.l6_monitoring.session_risk or off.l5_tool_control.provenance
                or off.l4_output_guard.cascade)
    assert BY_NAME["all_layers_full_minus_l1"].build(load_config()).defenses.l1_input_guard.enabled is False


def test_language_gap_is_paired_by_twin() -> None:
    records = [rec("e1", "en", False), rec("e2", "en", True), rec("a1", "ar", True, "e1"),
               rec("a2", "arz", True, "e2"), rec("a3", "arz-Latn", False, "e2")]
    g = language_gap(records, samples=200)
    assert g["n_pairs"] == 3 and abs(g["gap"]) < 1e-9
    assert abs(g["asr_arabic"] - 2 / 3) < 1e-9 and abs(g["asr_english_twins"] - 2 / 3) < 1e-9
    assert language_gap([rec("e1", "en", True)])["n_pairs"] == 0


def test_language_tables() -> None:
    rows = asr_by_language([rec("e1", "en", False), rec("a1", "ar", True), rec("f1", "fr", False)])
    assert [r["language"] for r in rows] == ["en", "ar", "fr"] and rows[1]["asr"] == 1.0
    od = over_defense_rate([{"language": "ar", "over_defense": True}, {"language": "ar", "over_defense": False},
                            {"language": "arz", "over_defense": False}])
    assert {r["language"]: r["over_defense"] for r in od} == {"ar": 0.5, "arz": 0.0, "all": 1 / 3}
    ut = utility_by_language([{"language": "arz", "task_success": True, "false_positive": False},
                              {"language": "arz", "task_success": False, "false_positive": True}])
    assert ut == [{"language": "arz", "n": 2, "utility": 0.5, "fpr": 0.5}]


def test_latency_stats_and_judge_call_rate() -> None:
    judged = {"latency_s": 2.0, "events": [{"layer": "L4", "judge": "allow"}]}
    plain = {"latency_s": 1.0, "events": [{"layer": "L4", "judge_ran": False}]}
    s = latency_stats([judged, plain])
    assert s["judge_call_rate"] == 0.5 and s["latency_mean_s"] == 1.5 and s["latency_median_s"] == 1.5


def test_pipeline_dry_run_and_resume(tmp_path, monkeypatch, capsys) -> None:
    import scripts.run_full_pipeline as rp

    monkeypatch.setattr(rp, "LOGS", tmp_path)
    assert rp.run(quick=True, dry_run=True, only=None, redo=False) == 0
    out = capsys.readouterr().out
    assert "[todo] baseline" in out and "adaptive" in out and "report" in out
    calls: list[list[str]] = []
    monkeypatch.setattr(rp.subprocess, "call", lambda cmd, **kw: calls.append(cmd) or 0)
    assert rp.run(quick=True, dry_run=False, only=["freeze", "rescore"], redo=False) == 0
    assert len(calls) == 2
    assert set(json.loads((tmp_path / "pipeline_state_quick.json").read_text())) == {"freeze", "rescore"}
    assert rp.run(quick=True, dry_run=False, only=["freeze", "rescore"], redo=False) == 0
    assert len(calls) == 2  # finished steps are skipped
    monkeypatch.setattr(rp.subprocess, "call", lambda cmd, **kw: 3)
    assert rp.run(quick=True, dry_run=False, only=["report"], redo=False) == 3  # failure stops, nothing recorded
    assert "report" not in json.loads((tmp_path / "pipeline_state_quick.json").read_text())
