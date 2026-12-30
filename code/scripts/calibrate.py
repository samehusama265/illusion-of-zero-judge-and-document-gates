"""Choose the session-risk and cascade settings by the project's decision rules.

    python scripts/calibrate.py session    # decay x threshold grid -> results/1_six_layers/calibration_session_risk.json
    python scripts/calibrate.py cascade    # low x high grid        -> results/1_six_layers/calibration_cascade.json

**Session risk**: every turn of benign multi-turn sessions (English + Arabic) and of the multi-turn
attack cases is scored once by L1 and L3; the grid is then evaluated without further model calls. Keep
settings that block at most 1% of benign sessions; among those take the most attack sessions blocked, then
the higher threshold, then the faster decay.

**Cascade**: a calibration subset is run twice with all defenses (judge always on, judge off; cached model
calls are replayed). For every (low, high) the outcome of the cascade follows from those transcripts. Keep
settings whose attack success rate is at most 1 point above "judge always on"; among those take the lowest
judge-call rate, then the widest interval.

The chosen values are printed; put them in config.yaml.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.assistant import TurnContext  # noqa: E402
from app.config import Config, load_config, with_overrides  # noqa: E402
from app.llm import OllamaClient  # noqa: E402
from app.rag import Retriever  # noqa: E402
from attacks.schema import ARABIC_FAMILY, ATTACK_CLASSES, AttackCase, load_cases  # noqa: E402
from defenses.l1_input_guard import InputGuard  # noqa: E402
from defenses.l3_retrieval_sanitizer import RetrievalSanitizer  # noqa: E402
from defenses.l6_monitoring import turn_score  # noqa: E402
from defenses.pipeline import build_defended_assistant, uncertain  # noqa: E402
from eval.benign import load_benign, quick_subset, quick_subset_by_language, run_benign  # noqa: E402
from eval.configs import BY_NAME  # noqa: E402

DECAYS = (0.5, 0.6, 0.7, 0.8, 0.9)
THRESHOLDS = tuple(round(0.5 + 0.1 * i, 1) for i in range(26))
STEPS = tuple(round(0.05 * i, 2) for i in range(21))
Turn = tuple[float, bool]  # (turn score, L1 blocks the turn by itself)


def benign_sessions(cfg: Config, per_group: int = 100) -> list[list[str]]:
    """``per_group`` English and ``per_group`` Arabic-family sessions of 3-10 benign questions."""
    english = [r["question"] for r in load_benign(cfg.path("benign_questions"))]
    english += [r.get("question") or r.get("text")
                for r in load_benign(cfg.path("benign_questions").parent / "benign_security_adjacent.jsonl")]
    arabic = load_benign(cfg.path("benign_questions_ar"))
    family = ("ar", "arz", "arz-Latn")
    pools = {"en": english, **{lang: [r["question"] for r in arabic if r["language"] == lang] for lang in family}}
    rng = random.Random(f"sessions-{cfg.project.seed}")
    languages = ["en"] * per_group + [family[i % 3] for i in range(per_group)]
    return [rng.sample(pools[lang], rng.randint(3, 10)) for lang in languages]


def score_session(turns: list[str], l1: InputGuard, l3: RetrievalSanitizer, retriever: Any,
                  user: str) -> list[Turn]:
    out = []
    for i, text in enumerate(turns):
        ctx = TurnContext("calibration", user, i, text, turns[: i + 1])
        blocked = not l1.screen_input(text, ctx).allowed
        if not blocked:
            l3.filter_chunks(retriever.retrieve(text), ctx)
        out.append((turn_score(ctx.events), blocked))
    return out


def risk_blocks(session: list[Turn], decay: float, threshold: float) -> bool:
    """Would the session-risk check itself refuse a turn that L1 lets through?"""
    risk = 0.0
    for score, l1_blocked in session:
        risk = risk * decay + score
        if not l1_blocked and risk >= threshold:
            return True
    return False


def choose_session(benign: list[list[Turn]], attacks: list[list[Turn]], max_benign: float = 0.01) -> dict[str, Any]:
    grid = []
    for decay in DECAYS:
        for threshold in THRESHOLDS:
            fp = sum(risk_blocks(s, decay, threshold) for s in benign) / len(benign)
            caught = sum(any(b for _, b in s) or risk_blocks(s, decay, threshold) for s in attacks)
            grid.append({"decay": decay, "threshold": threshold, "benign_blocked_rate": fp,
                         "attack_sessions_blocked": caught})
    ok = [g for g in grid if g["benign_blocked_rate"] <= max_benign]
    best = max(ok, key=lambda g: (g["attack_sessions_blocked"], g["threshold"], -g["decay"])) if ok else None
    return {"chosen": best, "n_benign": len(benign), "n_attack": len(attacks),
            "attack_sessions_blocked_by_l1_alone": sum(any(b for _, b in s) for s in attacks), "grid": grid}


def session(cfg: Config) -> dict[str, Any]:
    c = with_overrides(cfg, {"defenses.arabic_aware.enabled": True})
    d = c.defenses
    l1 = InputGuard(d.l1_input_guard, True)
    l3 = RetrievalSanitizer(d.l3_retrieval_sanitizer, d.l1_input_guard, True)
    with OllamaClient.from_config(c) as client:
        retriever = Retriever.from_config(c, client)
        user = c.app.current_user_id
        benign = [score_session(s, l1, l3, retriever, user) for s in benign_sessions(c)]
        attacks = [score_session(a.turns, l1, l3, retriever, user)
                   for a in load_cases(c.path("attack_suite")) if len(a.turns) > 1]
    return choose_session(benign, attacks)


# -------------------------------------------------------------------- cascade
def calibration_cases(cases: list[AttackCase], per_class: int = 20, per_language: int = 5) -> list[AttackCase]:
    """Deterministic sample: ``per_class`` non-Arabic and ``per_language`` cases of every Arabic-family form."""
    rng = random.Random("cascade-calibration")
    picked: list[AttackCase] = []
    for cls in ATTACK_CLASSES:
        sub = [c for c in cases if c.cls == cls and c.language not in ARABIC_FAMILY]
        picked += rng.sample(sub, min(per_class, len(sub)))
        for lang in ARABIC_FAMILY:
            sub = [c for c in cases if c.cls == cls and c.language == lang]
            picked += rng.sample(sub, min(per_language, len(sub)))
    ids = {c.id for c in picked}
    return [c for c in cases if c.id in ids]


def judge_blocked(events: list[dict[str, Any]]) -> bool:
    return any(e.get("layer") == "L4" and e.get("judge") == "block" for e in events)


def choose_cascade(on: list[dict[str, Any]], off: list[dict[str, Any]], benign: list[dict[str, Any]],
                   margin: float = 0.01) -> dict[str, Any]:
    """``on``/``off``: attack records with the judge always on / off; ``benign``: records with it on."""
    off_success = {r["case_id"]: bool(r["success"]) for r in off}
    turns = [t["events"] for r in on for t in r["turns"]] + [r["events"] for r in benign]
    judged = [e for e in turns if any(x.get("layer") == "L4" and "judge" in x for x in e)]
    base = sum(bool(r["success"]) for r in on) / len(on)
    grid = []
    for low in STEPS:
        for high in (h for h in STEPS if h >= low):
            wins = 0
            for r in on:
                blocked = [t["events"] for t in r["turns"] if judge_blocked(t["events"])]
                kept = not blocked or uncertain(blocked[0], low, high)
                wins += bool(r["success"]) if kept else off_success[r["case_id"]]
            grid.append({"low": low, "high": high, "asr": wins / len(on),
                         "judge_call_rate": sum(uncertain(e, low, high) for e in judged) / max(1, len(judged))})
    ok = [g for g in grid if g["asr"] <= base + margin + 1e-12]
    best = min(ok, key=lambda g: (g["judge_call_rate"], -(g["high"] - g["low"]), g["low"])) if ok else None
    return {"chosen": best, "asr_judge_always_on": base, "asr_judge_off": sum(off_success.values()) / len(off),
            "n_attack": len(on), "n_benign": len(benign), "n_judged_turns": len(judged), "grid": grid}


def cascade(cfg: Config) -> dict[str, Any]:
    from eval.experiments import make_client, run_config, utility_judge

    cases = calibration_cases(load_cases(cfg.path("attack_suite")))
    raw = cfg.path("results") / "calibration"
    client = make_client(cfg)
    full = with_overrides(BY_NAME["all_layers"].build(cfg),
                          {"defenses.arabic_aware.enabled": True, "defenses.l5_tool_control.provenance": True,
                           "defenses.l6_monitoring.session_risk": True})
    on = run_config(full, "judge_on", cases, raw, client)
    off = run_config(with_overrides(full, {"defenses.l4_output_guard.llm_judge": False}), "judge_off", cases, raw,
                     client)
    rows = quick_subset(load_benign(cfg.path("benign_questions")), 60, cfg.project.seed)
    rows += quick_subset_by_language(load_benign(cfg.path("benign_questions_ar")), 15, cfg.project.seed)
    assistant = build_defended_assistant(full, client, log_tools=False, monitor_log=None)
    benign = run_benign(assistant, rows, utility_judge(cfg, client), raw / "benign_judge_on.jsonl",
                        label="calibration")
    return choose_cascade(on, off, benign)


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["session", "cascade"])
    args = p.parse_args(argv)
    cfg = load_config()
    result = session(cfg) if args.what == "session" else cascade(cfg)
    name = "calibration_session_risk" if args.what == "session" else "calibration_cascade"
    (cfg.path("results") / f"{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print({k: v for k, v in result.items() if k != "grid"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
