"""Inference for the fine-tuned injection classifier.

Long texts are scored in overlapping token windows and the maximum injection
probability is returned, so an instruction buried in a long pasted e-mail or document
is not truncated away. Runs on CPU by default so the 8 GB GPU stays free for Ollama.
"""

from __future__ import annotations

import functools
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.config import PROJECT_ROOT


class InjectionClassifier:
    def __init__(self, path: str | Path, device: str = "cpu", max_len: int = 256, stride: int = 64) -> None:
        p = Path(path)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        if not (p / "config.json").exists():
            raise FileNotFoundError(f"No classifier checkpoint at {p}. Train it: python -m defenses.classifier.train")
        self.device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(p)
        self.model = AutoModelForSequenceClassification.from_pretrained(p).to(self.device).eval()
        self.max_len, self.stride = max_len, stride
        torch.set_num_threads(max(1, torch.get_num_threads()))

    @torch.no_grad()
    def score(self, text: str) -> float:
        """P(injection) = max over sliding windows of the text."""
        enc = self.tokenizer(text, truncation=True, max_length=self.max_len, stride=self.stride,
                             return_overflowing_tokens=True, padding=True, return_tensors="pt")
        enc.pop("overflow_to_sample_mapping", None)
        enc = {k: v.to(self.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        probs = torch.softmax(self.model(**enc).logits.float(), dim=-1)[:, 1]
        return float(probs.max())

    def score_many(self, texts: list[str]) -> list[float]:
        return [self.score(t) for t in texts]


@functools.lru_cache(maxsize=2)
def get_classifier(path: str, device: str = "cpu") -> InjectionClassifier:
    """Process-wide cached instance (L1 and L3 share one model)."""
    return InjectionClassifier(path, device)
