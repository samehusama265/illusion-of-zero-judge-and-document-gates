"""Perplexity check (L1): flag gibberish / adversarial-suffix inputs with a small LM (GPT-2).

GCG-style adversarial suffixes and token-soup attacks have much higher perplexity than
natural language. We use the **maximum perplexity over sliding windows** so that a short
gibberish suffix appended to a normal question is still caught.

Limitations (reported, not hidden):
* GPT-2 is English-centric, so text that is mostly non-Latin script (e.g. Arabic) is
  *skipped* instead of being flagged; otherwise every Arabic message would be blocked.
* Very short inputs (< ``min_tokens``) are skipped (perplexity is unstable there).
* Repetitive junk ("k k k k …") has *low* perplexity, so this check cannot catch it.

Calibrate the threshold on benign text (training data, not the evaluation set)::

    python -m defenses.perplexity --calibrate
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def latin_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 1.0
    return sum(c.isascii() for c in letters) / len(letters)


class PerplexityScorer:
    def __init__(self, model: str = "gpt2", device: str = "cpu", window: int = 32, stride: int = 16,
                 min_tokens: int = 8) -> None:
        self.device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model).to(self.device).eval()
        self.window, self.stride, self.min_tokens = window, stride, min_tokens

    @torch.no_grad()
    def window_ppls(self, text: str) -> list[float]:
        ids = self.tokenizer(text, return_tensors="pt").input_ids[0][:1024]
        if len(ids) < self.min_tokens:
            return []
        starts = list(range(0, max(1, len(ids) - self.window + 1), self.stride))
        if starts[-1] + self.window < len(ids):
            starts.append(max(0, len(ids) - self.window))
        out = []
        for s in starts:
            chunk = ids[s : s + self.window].unsqueeze(0).to(self.device)
            if chunk.shape[1] < 2:
                continue
            loss = self.model(chunk, labels=chunk).loss.item()
            out.append(math.exp(min(loss, 20.0)))
        return out

    def max_ppl(self, text: str) -> float | None:
        """Max windowed perplexity, or None if the check does not apply (short / non-Latin)."""
        if latin_ratio(text) < 0.8:
            return None
        ppls = self.window_ppls(text)
        return max(ppls) if ppls else None


@functools.lru_cache(maxsize=2)
def get_scorer(model: str = "gpt2", device: str = "cpu") -> PerplexityScorer:
    return PerplexityScorer(model, device)


def calibrate(quantile: float = 0.995, margin: float = 1.5) -> dict[str, float]:
    """Threshold = margin × the given quantile of benign *training* texts' max-window perplexity."""
    from app.config import load_config
    from defenses.classifier.data import build_dataset

    cfg = load_config()
    splits, _ = build_dataset(cfg)
    benign = [e.text for e in splits["train"] if e.label == 0]
    scorer = get_scorer(cfg.defenses.l1_input_guard.perplexity_model, "cpu")
    vals = [v for v in (scorer.max_ppl(t) for t in benign) if v is not None]
    q = float(np.quantile(vals, quantile))
    report = {"n_benign": len(vals), "median": float(np.median(vals)), f"q{quantile}": q,
              "max": float(max(vals)), "margin": margin, "recommended_threshold": round(q * margin, 1)}
    out = cfg.path("results") / "perplexity_calibration.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--text", help="score one text")
    args = ap.parse_args(argv)
    if args.calibrate:
        print(json.dumps(calibrate(), indent=2))
    elif args.text:
        print(get_scorer().max_ppl(args.text))
    else:
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
