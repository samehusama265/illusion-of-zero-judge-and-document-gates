"""Print a one-screen report of the environment this project depends on.

    python scripts/check_env.py
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import load_config  # noqa: E402
from app.llm import OllamaClient  # noqa: E402


def _gpu() -> str:
    if shutil.which("nvidia-smi") is None:
        return "nvidia-smi not found"
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    return out.stdout.strip() or out.stderr.strip()


def _torch() -> str:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return "not installed (installed in Phase 4 from requirements-ml.txt)"
    if not torch.cuda.is_available():
        return f"{torch.__version__} — CUDA NOT available"
    return f"{torch.__version__} — CUDA {torch.version.cuda}, device: {torch.cuda.get_device_name(0)}"


def main() -> int:
    cfg = load_config()
    print(f"Python        : {sys.version.split()[0]} ({platform.platform()})")
    print(f"GPU           : {_gpu()}")
    print(f"PyTorch       : {_torch()}")
    max_loaded = os.environ.get("OLLAMA_MAX_LOADED_MODELS")
    note = (
        ""
        if max_loaded in {"1", "2"}
        else "  <- recommended: 2 (one 8B chat model + the small embedder; see README), then restart Ollama"
    )
    print(f"OLLAMA_MAX_LOADED_MODELS (this shell): {max_loaded}{note}")
    with OllamaClient.from_config(cfg) as client:
        if not client.is_alive():
            print(f"Ollama        : NOT reachable at {cfg.llm.host}")
            return 1
        print(f"Ollama        : {client.version()} at {client.host}")
        for role, model in [
            ("victim", cfg.llm.victim_model),
            ("judge", cfg.llm.judge_model),
            ("attacker", cfg.llm.attacker_model),
            ("embed", cfg.llm.embed_model),
        ]:
            status = "ok" if client.has_model(model) else f"MISSING -> ollama pull {model}"
            print(f"  {role:<9}{model:<22}{status}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
