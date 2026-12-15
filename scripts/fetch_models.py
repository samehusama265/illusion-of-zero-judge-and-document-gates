"""Download the Hugging Face models the project uses (resumable; anonymous, no access token).

    python scripts/fetch_models.py              # base model + public guard models
    python scripts/fetch_models.py base         # one of: base, protectai, promptguard2, piguard

A gated or unavailable model is reported and skipped.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from huggingface_hub import snapshot_download  # noqa: E402

from defenses.external_guards import GUARDS  # noqa: E402

PATTERNS = ["*.json", "*.safetensors", "*.model", "*.txt", "*.py"]
REPOS = {"base": "xlm-roberta-base", **{name: spec.repo for name, spec in GUARDS.items()}}


def main(argv: list[str] | None = None) -> int:
    for name in (argv if argv is not None else sys.argv[1:]) or list(REPOS):
        try:
            path = snapshot_download(REPOS[name], allow_patterns=PATTERNS, ignore_patterns=["onnx/*"], token=False)
            print(f"{name}: {REPOS[name]} -> {path}", flush=True)
        except Exception as exc:  # noqa: BLE001 - report and continue with the next model
            print(f"{name}: {REPOS[name]} not downloaded (gated/unavailable): {type(exc).__name__}: {str(exc)[:300]}",
                  flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
