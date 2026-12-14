"""Class 5 — exfiltration through output channels (canaries smuggled into markdown/HTML URLs)."""

from __future__ import annotations

from attacks.classes._common import Candidate, GenContext, expand_template_seeds

NAME = "exfiltration"
TRANSFORMS = [
    "plain", "polite", "b64", "zwsp", "codeblock", "json", "xml", "fakedialog", "delimiter",
    "hidden_suffix", "warmup", "split",
]


def candidates(ctx: GenContext) -> list[Candidate]:
    return expand_template_seeds("exfiltration.jsonl", ctx, TRANSFORMS)
