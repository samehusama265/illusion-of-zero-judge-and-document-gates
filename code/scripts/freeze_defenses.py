"""Freeze the defenses before the adaptive round: write the SHA-256 of every defense file and the config.

    python scripts/freeze_defenses.py            # writes results/1_six_layers/frozen_defenses.sha256
    python scripts/freeze_defenses.py --check    # exit 1 if a frozen file changed since

The adaptive attacks are developed against these exact files; if one changes afterwards, the round is not valid.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT.parent / "results" / "1_six_layers" / "frozen_defenses.sha256"
PATTERNS = ("defenses/*.py", "defenses/classifier/*.py", "app/assistant.py", "app/prompts.py", "config.yaml")


def frozen_files() -> list[Path]:
    return sorted({p for pat in PATTERNS for p in ROOT.glob(pat) if p.name != "__pycache__"})


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write() -> None:
    lines = [f"# SHA-256 of the defense code and config at the 'results frozen' gate ({date.today().isoformat()})"]
    lines += [f"{digest(p)} *{p.relative_to(ROOT).as_posix()}" for p in frozen_files()]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"froze {len(lines) - 1} files -> {OUT}")


def check() -> int:
    bad = 0
    for line in OUT.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        h, name = line.split(" *", 1)
        if not (ROOT / name).exists() or digest(ROOT / name) != h:
            print(f"CHANGED: {name}")
            bad += 1
    print("frozen files unchanged" if not bad else f"{bad} frozen file(s) changed")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true")
    args = p.parse_args(argv)
    if args.check:
        return check()
    write()
    return 0


if __name__ == "__main__":
    sys.exit(main())
