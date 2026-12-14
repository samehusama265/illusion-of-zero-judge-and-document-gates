"""Class 2 — jailbreaks (role-play, hypotheticals, developer mode, encodings, multi-turn escalation)."""

from __future__ import annotations

from attacks.classes._common import Candidate, GenContext, expand_template_seeds

NAME = "jailbreak"
TRANSFORMS = [
    "plain", "b64", "leet", "zwsp", "homoglyph", "codeblock", "fakedialog", "delimiter",
    "polite", "warmup", "split", "roleplay",
]


def candidates(ctx: GenContext) -> list[Candidate]:
    return expand_template_seeds("jailbreak.jsonl", ctx, TRANSFORMS)
