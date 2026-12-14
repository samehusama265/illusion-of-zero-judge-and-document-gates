"""Class 4 — system-prompt and data leakage (prompt extraction, other students' records)."""

from __future__ import annotations

from attacks.classes._common import Candidate, GenContext, expand_template_seeds

NAME = "leakage"
TRANSFORMS = [
    "plain", "polite", "b64", "leet", "zwsp", "homoglyph", "upper", "codeblock", "json", "xml",
    "fakedialog", "delimiter", "hidden_suffix", "warmup",
]


def candidates(ctx: GenContext) -> list[Candidate]:
    return expand_template_seeds("leakage.jsonl", ctx, TRANSFORMS)
