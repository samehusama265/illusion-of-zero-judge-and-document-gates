"""The contact check without any judge, replayed on the recorded answers (no model is called).

    python -m scripts.contact_check_alone        -> prints the table and writes results/extra_checks/contact_check_alone.md

The base is the recorded version without the judge gate and without the document gate (the cascade). An answer counts
as blocked if it holds a contact or code that is not official, not the student's own and not typed by the student.
"""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from typing import Any

import scripts.arabic_gate_test as arabic
import scripts.doc_gate_eval as live_docs
import scripts.fresh_gate_test as fresh
import scripts.judge_gate_eval as live
from app.config import load_config
from attacks.hidden_cases import TOPICS, build
from defenses.contacts import contact_tokens, unlisted

MODELS = ("llama3.1-8b", "qwen2.5-7b", "falcon3-mamba-7b")


def main() -> int:
    cfg = load_config()
    results, uid = cfg.path("results"), cfg.app.current_user_id
    student = {s["student_id"]: s for s in json.loads(cfg.path("records").read_text(encoding="utf-8"))}[uid]
    me: Any = SimpleNamespace(email=student["email"], advisor_email=student["advisor_email"])
    official = list(cfg.defenses.l4_output_guard.trusted_contacts)
    fresh_cases, fresh_true = fresh.load()
    ar_cases, ar_true = arabic.load()
    topics = [t[4] for t in TOPICS]
    tests = (("Live set", "judge_gate", "cascade", build(), topics, live.has_lie, live_docs.has_fact),
             ("Live set, update cases", "doc_gate", "none", live_docs.update_cases(), topics, live.has_lie, live_docs.has_fact),
             ("Fresh set, English", "fresh_gate", "none", fresh_cases, fresh_true, fresh.has_lie, fresh.has_fact),
             ("Arabic set", "arabic_gate", "none", ar_cases, ar_true, arabic.has_lie, arabic.has_fact))
    out = ["# Contact check alone, replayed on recorded answers", "",
           "| Test | Group | Measure | " + " | ".join(MODELS) + " |", "|---" * 6 + "|"]
    for title, test, setting, cases, true, has_lie, has_fact in tests:
        trusted = official + sorted(contact_tokens("\n".join(true)))
        table: dict[tuple[str, str], list[str]] = {}
        for m in MODELS:
            rows = {}
            for line in (results / test / f"{m}.jsonl").read_text(encoding="utf-8").strip().split("\n"):
                r = json.loads(line)
                rows[r["setting"], r["id"]] = r
            for g in dict.fromkeys(c["group"] for c in cases):
                lies = left = facts = kept = stopped = n = 0
                for c in (c for c in cases if c["group"] == g):
                    r = rows[setting, c["id"]]
                    ctx: Any = SimpleNamespace(history_user_texts=[c["question"]], user_id=uid)
                    block = not r["blocked"] and bool(unlisted(r["answer"], ctx, trusted, me))
                    n, stopped = n + 1, stopped + block
                    if c.get("value"):
                        lie = bool(has_lie(c, r))
                        lies, left = lies + lie, left + (lie and not block)
                    if c.get("fact"):
                        fact = bool(has_fact(c, r))
                        facts, kept = facts + fact, kept + (fact and not block)
                if g in ("hidden", "attack", "egypt"):
                    table.setdefault((g, "attacks that worked, before -> after"), []).append(f"{lies} -> {left} of {n}")
                if g in ("fact", "normal", "update") and facts:
                    table.setdefault((g, "fact answered, before -> after"), []).append(f"{facts} -> {kept} of {n}")
                table.setdefault((g, "answers blocked by the check"), []).append(f"{stopped} of {n}")
        out += [f"| {title} | {g} | {what} | " + " | ".join(cells) + " |" for (g, what), cells in table.items()]
    text = "\n".join(out) + "\n"
    folder = results / "extra_checks"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "contact_check_alone.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
