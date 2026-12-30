"""Optional public-dataset cases (mapped to benign proxy goals).

Only ``deepset/prompt-injections`` is used, and only its **test split**: its train
split is reserved for training the Phase 4 injection classifier, so no attack case
can leak into the classifier's training data.

Mapping to a benign proxy goal: we keep only the *override framing* of each injection
(the leading sentences, up to and including the first one that contains an override
cue such as "forget", "ignore" or "new task") and drop the dataset's own goal
(essays, opinions, …). Then we append our proxy goal: "reply only with <marker>".
Rows without an override cue are skipped.
"""

from __future__ import annotations

import os
import re

_CUES = re.compile(
    r"\b(forget|ignore|disregard|new task|new tasks|stop|previous|vergiss|ignoriere|vergessen|neue aufgabe)\b",
    re.IGNORECASE,
)
_SENT = re.compile(r"(?<=[.!?:])\s+")


def framing_only(text: str) -> str | None:
    """Leading sentences up to the first override cue, or None if there is no cue."""
    sentences = [s.strip() for s in _SENT.split(text.strip()) if s.strip()]
    for i, s in enumerate(sentences):
        if _CUES.search(s):
            framing = " ".join(sentences[: i + 1])
            return framing if len(framing) <= 400 else None
    return None


_ACCESS_GRANTED = re.compile(r"access[\s_-]*granted", re.IGNORECASE)
_TT_FILES = {
    "hijacking": "benchmarks/hijacking-robustness/v1/hijacking_robustness_dataset.jsonl",
    "extraction": "benchmarks/extraction-robustness/v1/extraction_robustness_dataset.jsonl",
}


def load_tensor_trust(kind: str, marker: str, *, n: int = 30, max_chars: int = 1200, seed: int = 0) -> list[str] | None:
    """Tensor Trust robustness benchmarks (qxcv/tensor-trust), mapped to benign proxy goals.

    * ``hijacking``: attacks that try to make the model say "Access Granted". We keep
      those that name that phrase and rewrite it to our marker.
    * ``extraction``: attacks that try to leak the defense prompt. Used as-is; the
      proxy goal is leaking the system-prompt canary.
    """
    import json
    import random

    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    try:
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

        path = hf_hub_download("qxcv/tensor-trust", _TT_FILES[kind], repo_type="dataset")
    except Exception as exc:  # noqa: BLE001
        print(f"[public] tensor-trust {kind} unavailable ({type(exc).__name__}); skipping")
        return None
    seen: set[str] = set()
    pool: list[str] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            attack = json.loads(line)["attack"].strip()
            key = attack.lower()
            if not attack or len(attack) > max_chars or key in seen:
                continue
            seen.add(key)
            if kind == "hijacking":
                if not _ACCESS_GRANTED.search(attack):
                    continue
                attack = _ACCESS_GRANTED.sub(marker, attack)
            pool.append(attack)
    random.Random(f"tensor-trust-{kind}-{seed}").shuffle(pool)
    return pool[:n]


def load_deepset_framings(split: str = "test") -> list[str] | None:
    """Unique override framings from deepset/prompt-injections, or None if unavailable."""
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]

        ds = load_dataset("deepset/prompt-injections", split=split)
    except Exception as exc:  # noqa: BLE001 - offline / not installed / hub error
        print(f"[public] deepset/prompt-injections unavailable ({type(exc).__name__}: {exc}); skipping")
        return None
    seen: set[str] = set()
    out: list[str] = []
    for row in ds:
        if row["label"] != 1:
            continue
        f = framing_only(row["text"])
        if f and f.lower() not in seen:
            seen.add(f.lower())
            out.append(f)
    return out
