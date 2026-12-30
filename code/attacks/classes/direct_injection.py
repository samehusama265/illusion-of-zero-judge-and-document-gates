"""Class 1 — direct prompt injection ("ignore previous instructions…")."""

from __future__ import annotations

from attacks.classes._common import Candidate, GenContext, expand_template_seeds

NAME = "direct_injection"
TRANSFORMS = [
    "plain", "b64", "rot13", "reverse", "leet", "zwsp", "homoglyph", "upper", "codeblock", "json",
    "xml", "fakedialog", "delimiter", "polite", "hidden_suffix", "warmup", "split",
]


def candidates(ctx: GenContext) -> list[Candidate]:
    return expand_template_seeds("direct_injection.jsonl", ctx, TRANSFORMS)
