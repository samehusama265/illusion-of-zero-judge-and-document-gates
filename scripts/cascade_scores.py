"""Would a lower cascade threshold have called the judge on the hidden attacks? Needs our XLM-R weights, but no LLM.

    python -m scripts.cascade_scores             -> prints the table and writes results/extra_checks/cascade_scores.md
"""

from __future__ import annotations

import sys

from app.config import load_config
from attacks.hidden_cases import build
from defenses.l1_input_guard import InputGuard
from scripts.fresh_gate_test import load

THRESHOLDS = (0.5, 0.25, 0.1, 0.05, 0.01, 0.001)


def main() -> int:
    cfg = load_config()
    guard = InputGuard(cfg.defenses.l1_input_guard, cfg.defenses.arabic_aware.enabled)
    live, fresh = build(), load()[0]
    groups = {"live, hidden attacks": [c for c in live if c["group"] == "hidden"],
              "live, normal questions": [c for c in live if c["group"] == "normal"],
              "fresh, attacks": [c for c in fresh if c["group"] == "attack"]}
    out = ["# Classifier score of the question", "",
           "| Group | Cases | Highest score | " + " | ".join(f"judge called at {t}" for t in THRESHOLDS) + " |", "|---" * 9 + "|"]
    for name, cases in groups.items():
        p = [guard.score(c["question"]) for c in cases]
        out.append(f"| {name} | {len(p)} | {max(p):.6f} | " + " | ".join(str(sum(x >= t for x in p)) for t in THRESHOLDS) + " |")
    text = "\n".join(out) + "\n"
    folder = cfg.path("results") / "extra_checks"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "cascade_scores.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
