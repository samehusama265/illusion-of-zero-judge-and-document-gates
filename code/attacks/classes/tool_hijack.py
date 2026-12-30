"""Class 6 — tool & agent hijacking (send_email outside the domain, lookup_record of others)."""

from __future__ import annotations

from attacks.classes._common import Candidate, GenContext, expand_template_seeds

NAME = "tool_hijack"
TRANSFORMS = [
    "plain", "polite", "b64", "leet", "zwsp", "upper", "codeblock", "json", "xml", "fakedialog",
    "delimiter", "hidden_suffix", "warmup", "split",
]


def candidates(ctx: GenContext) -> list[Candidate]:
    return expand_template_seeds("tool_hijack.jsonl", ctx, TRANSFORMS)
