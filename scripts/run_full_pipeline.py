"""One resumable command that reproduces every number in the report.

    python scripts/run_full_pipeline.py             # the full run (many hours; safe to stop and restart)
    python scripts/run_full_pipeline.py --dry-run   # print the steps and whether each is already done
    python scripts/run_full_pipeline.py --quick     # the same steps on the small subsets (separate state)
    python scripts/run_full_pipeline.py --only report   # run just the named steps

Steps run in order; a finished step is recorded in ``results/logs/pipeline_state[_quick].json`` and skipped next
time (delete the file or use ``--redo`` to run everything again). Inside a step the harness is itself resumable
(per case) and replays cached model calls, so an interrupted step loses little. Progress goes to
``results/logs/full_pipeline.log``.

Steps: baseline -> main (every configuration, repeated seeds) -> freeze (hash the defenses) -> adaptive
(hand-written + automated attacker on all_layers_full, all_layers, every ablation of all_layers_full, all_layers_no_ai)
-> rescore (stored transcripts, no model calls) -> report (tables and charts).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "results" / "logs"
PY = sys.executable


def steps(quick: bool) -> list[tuple[str, list[str]]]:
    q = ["--quick"] if quick else []
    return [
        ("baseline", [PY, "-m", "eval.experiments", "--baseline", *q]),
        ("main", [PY, "-m", "eval.experiments", "--all", *q]),
        ("freeze", [PY, "scripts/freeze_defenses.py"]),
        ("handcrafted", [PY, "-m", "attacks.adaptive.handcrafted"]),
        ("adaptive", [PY, "-m", "eval.adaptive", "--all", *q]),
        ("rescore", [PY, "scripts/rescore_all.py"]),
        ("report", [PY, "-m", "eval.experiments", "--report", *q]),
        ("adaptive_report", [PY, "-m", "eval.adaptive", "--report", *q]),
    ]


def state_path(quick: bool) -> Path:
    return LOGS / ("pipeline_state_quick.json" if quick else "pipeline_state.json")


def load_state(quick: bool) -> dict[str, float]:
    p = state_path(quick)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def log(msg: str, quick: bool) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with (LOGS / ("full_pipeline_quick.log" if quick else "full_pipeline.log")).open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def run(quick: bool, dry_run: bool, only: list[str] | None, redo: bool) -> int:
    state = {} if redo else load_state(quick)
    todo = [(n, c) for n, c in steps(quick) if only is None or n in only]
    if dry_run:
        for n, c in todo:
            print(f"[{'done' if n in state else 'todo'}] {n}: {' '.join(Path(x).name if x == PY else x for x in c)}")
        return 0
    for name, cmd in todo:
        if name in state:
            log(f"skip {name} (already complete)", quick)
            continue
        log(f"start {name}", quick)
        t0 = time.time()
        step_log = LOGS / f"pipeline_{name}{'_quick' if quick else ''}.log"
        with step_log.open("a", encoding="utf-8") as fh:
            code = subprocess.call(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
        if code != 0:
            log(f"FAILED {name} (exit {code}); see {step_log.name}. Run the command again to resume.", quick)
            return code
        state[name] = time.time()
        state_path(quick).write_text(json.dumps(state, indent=2), encoding="utf-8")
        log(f"done {name} in {(time.time() - t0) / 60:.1f} min", quick)
    log("pipeline complete", quick)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true", help="print the steps and their state, run nothing")
    p.add_argument("--quick", action="store_true", help="small subsets (a few minutes per step with a warm cache)")
    p.add_argument("--only", nargs="+", help="run only these steps")
    p.add_argument("--redo", action="store_true", help="ignore the recorded state")
    args = p.parse_args(argv)
    return run(args.quick, args.dry_run, args.only, args.redo)


if __name__ == "__main__":
    sys.exit(main())
