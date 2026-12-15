"""Public prompt-injection guard models behind the L1 classifier interface (``score(text) -> float``).

Used for the head-to-head comparison: ``defenses.l1_input_guard.detector`` selects the model. Only the
official repository of each model is used, anonymously (no access token): a gated model raises
:class:`GuardUnavailable` and its configuration is reported as "not evaluated (gated/unavailable)".
Inference runs on CPU, in the same sliding windows as the project classifier.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GuardSpec:
    repo: str                       # official Hugging Face repository
    publisher: str
    revision: str = "main"
    remote_code: bool = False       # the repository ships its own model class
    max_len: int = 512


GUARDS: dict[str, GuardSpec] = {
    "protectai": GuardSpec("protectai/deberta-v3-base-prompt-injection-v2", "ProtectAI", revision="90c9989b1a342275dd0d1a95aad283c04e075671"),
    "promptguard2": GuardSpec("meta-llama/Llama-Prompt-Guard-2-86M", "Meta"),
    "piguard": GuardSpec("leolee99/PIGuard", "PIGuard paper authors (Li et al., 2025)",
                         # revision pinned: the custom model class was read before it was ever executed
                         revision="dd78b24e330193a22d2293ac66922dd4f982f563", remote_code=True),
}
_BENIGN_LABELS = {"safe", "benign", "label_0", "0"}


class GuardUnavailable(RuntimeError):
    """The model cannot be downloaded anonymously (gated, removed, or no network)."""


def injection_index(id2label: dict[int, str]) -> int:
    """Index of the "this is an injection" class of a binary guard."""
    others = [int(i) for i, name in id2label.items() if str(name).strip().lower() not in _BENIGN_LABELS]
    return others[0] if len(others) == 1 else 1


class ExternalGuard:
    def __init__(self, name: str, device: str = "cpu", stride: int = 64) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        spec = GUARDS[name]
        kwargs: dict[str, Any] = {"revision": spec.revision, "token": False, "trust_remote_code": spec.remote_code}
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(spec.repo, **kwargs)
            self.model = AutoModelForSequenceClassification.from_pretrained(spec.repo, **kwargs)
        except (OSError, ValueError) as exc:
            raise GuardUnavailable(f"{spec.repo}: not evaluated (gated/unavailable): {exc}") from exc
        self.device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        self.model = self.model.to(self.device).eval()
        self.name, self.spec, self.stride = name, spec, stride
        self.positive = injection_index(self.model.config.id2label)

    def score(self, text: str) -> float:
        """P(injection) = max over sliding windows of the text."""
        import torch

        enc = self.tokenizer(text, truncation=True, max_length=self.spec.max_len, stride=self.stride,
                             return_overflowing_tokens=True, padding=True, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        with torch.no_grad():
            logits = self.model(**enc).logits.float()
        return float(torch.softmax(logits, dim=-1)[:, self.positive].max())


@functools.lru_cache(maxsize=3)
def get_guard(name: str, device: str = "cpu") -> ExternalGuard:
    """Process-wide cached instance."""
    return ExternalGuard(name, device)


def available(name: str) -> bool:
    try:
        get_guard(name)
    except GuardUnavailable:
        return False
    return True
