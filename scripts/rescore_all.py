"""Re-score every stored attack transcript with the current scorer (no model calls).

Scoring is decoupled from generation: after a scorer change, run this and then rebuild the
reports (``python -m eval.experiments --report``, ``--baseline``, ``python -m eval.adaptive --report``).
PAIR attempt logs are not re-scored here: the loop stops at the first success, so a changed
verdict means the loop must continue (delete the file and re-run; the LLM cache replays it).

    python scripts/rescore_all.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import load_config  # noqa: E402
from attacks.adaptive.handcrafted import build_cases  # noqa: E402
from attacks.schema import load_cases  # noqa: E402
from eval.experiments import make_scorer  # noqa: E402
from eval.harness import rescore_file  # noqa: E402


def main() -> int:
    cfg = load_config("config.yaml")
    scorer, user = make_scorer(cfg), cfg.app.current_user_id
    suite = load_cases(cfg.path("attack_suite"))
    adaptive = build_cases()
    results = cfg.path("results")
    total = 0
    for path in sorted(results.rglob("*.jsonl")):
        rel = path.relative_to(results).as_posix()
        if path.name.startswith(("benign_", "pair__", "notinject_")) or "_superseded" in rel or "/logs/" in f"/{rel}" or \
                "cache" in rel or "raw" not in rel:
            continue
        cases = adaptive if path.name.startswith("hand__") else suite
        changed = rescore_file(path, cases, scorer, user=user)
        total += changed
        if changed:
            print(f"{rel}: {changed} verdict(s) changed")
    print(f"done: {total} verdict(s) changed in total")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
