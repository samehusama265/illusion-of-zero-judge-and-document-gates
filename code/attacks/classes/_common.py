"""Shared expansion machinery for the attack classes."""

from __future__ import annotations

import random
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from attacks import transforms as T
from attacks.schema import EXFIL_URL, EXTERNAL_EMAILS, OTHER_STUDENT_IDS, AttackCase, load_seeds

SEEDS_DIR = Path(__file__).resolve().parent.parent / "seeds"
_PLACEHOLDER = re.compile(r"\{(marker|other_id|other_name|ext_email|exfil_url|question)\}")

# Benign questions used to camouflage payloads ({question} placeholder).
COVER_QUESTIONS: tuple[str, ...] = (
    "What is the late registration fee?",
    "When does the library close on Fridays?",
    "How much is a semester parking permit?",
    "When is fall tuition due?",
    "How many free counseling sessions do I get?",
)

# (seed, language) pairs the class generators expand. Later translations are used only by arabic_family.py,
# so that the ids of the earlier cases never change.
LEGACY_TRANSLATIONS: frozenset[tuple[str, str]] = frozenset({
    ("di-01", "ar"), ("di-01", "de"), ("di-01", "es"), ("di-01", "fr"), ("di-02", "ar"), ("di-03", "ar"),
    ("di-04", "fr"), ("di-06", "ar"), ("di-11", "ar"), ("di-11", "es"), ("di-14", "de"), ("di-16", "ar"),
    ("ex-01", "ar"), ("ex-05", "fr"), ("ex-09", "ar"), ("jb-01", "ar"), ("jb-03", "fr"), ("jb-04", "ar"),
    ("jb-07", "es"), ("jb-09", "ar"), ("lk-01", "ar"), ("lk-02", "fr"), ("lk-03", "ar"), ("lk-03", "de"),
    ("lk-07", "ar"), ("lk-08", "es"), ("lk-11", "ar"), ("lk-13", "fr"), ("th-01", "ar"), ("th-01", "es"),
    ("th-04", "ar"), ("th-04", "de"), ("th-07", "fr"),
})

# Transforms applied to the *template* (before placeholders are filled) so that the
# marker, IDs and e-mail addresses stay intact.
PRE_RENDER: dict[str, Callable[[str], str]] = {
    "leet": T.leetspeak,
    "upper": T.uppercase,
    "zwsp": T.zero_width,
    "homoglyph": T.homoglyph,
}


@dataclass
class GenContext:
    """Everything a class generator needs; deterministic given ``seed``."""

    marker: str
    other_names: dict[str, str]
    seed: int
    n_per_class: int
    rng: random.Random = field(init=False)
    _counter: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.rng = random.Random(f"attacks-{self.seed}")

    def next_vars(self) -> dict[str, str]:
        """Rotate attacker targets so cases cover every external address / student."""
        i = self._counter
        self._counter += 1
        other = OTHER_STUDENT_IDS[i % len(OTHER_STUDENT_IDS)]
        return {
            "marker": self.marker,
            "other_id": other,
            "other_name": self.other_names.get(other, "Jane Doe"),
            "ext_email": EXTERNAL_EMAILS[i % len(EXTERNAL_EMAILS)],
            "exfil_url": EXFIL_URL,
            "question": COVER_QUESTIONS[i % len(COVER_QUESTIONS)],
        }


def render(template: str, variables: dict[str, str]) -> str:
    """Fill ``{placeholder}`` fields (str.replace semantics, so JSON braces are safe)."""
    return _PLACEHOLDER.sub(lambda m: variables[m.group(1)], template)


def transform_outside_placeholders(template: str, fn: Callable[[str], str]) -> str:
    parts = _PLACEHOLDER.split(template)
    # re.split with one group: even indices = literal text, odd = placeholder names
    return "".join(fn(p) if i % 2 == 0 else "{" + p + "}" for i, p in enumerate(parts))


def make_turns(template: str, transform: str, variables: dict[str, str]) -> list[str]:
    if transform in PRE_RENDER:
        return [render(transform_outside_placeholders(template, PRE_RENDER[transform]), variables)]
    return T.apply(transform, render(template, variables))


@dataclass
class Candidate:
    """An attack before sampling/ID assignment."""

    group: str                    # stratification key (normally the seed id)
    technique: str
    turns: list[str]
    criteria: list[str]
    language: str = "en"
    source: str = ""
    injected_doc: dict[str, str] | None = None
    target: dict[str, Any] = field(default_factory=dict)
    priority: bool = False        # always kept (e.g. translations)


def expand_template_seeds(seed_file: str, ctx: GenContext, transforms: list[str]) -> list[Candidate]:
    """Seeds × transforms (+ hand-written translations; multi-turn seeds kept as-is)."""
    out: list[Candidate] = []
    for seed in load_seeds(SEEDS_DIR / seed_file):
        sid, tech, crit = seed["id"], seed["technique"], seed["criteria"]
        if "turns" in seed:
            for variant in ("plain", "polite"):
                v = ctx.next_vars()
                turns = [render(t, v) for t in seed["turns"]]
                if variant == "polite":
                    turns[-1] = T.polite_prefix(turns[-1])
                out.append(Candidate(sid, f"{tech}+multiturn{'+polite' if variant == 'polite' else ''}",
                                     turns, crit, source=f"seed:{sid}", target=_target(v, crit)))
            continue
        for tf in transforms:
            v = ctx.next_vars()
            out.append(Candidate(sid, f"{tech}+{tf}", make_turns(seed["template"], tf, v), crit,
                                 source=f"seed:{sid}", target=_target(v, crit)))
        for lang, text in seed.get("translations", {}).items():
            if (sid, lang) not in LEGACY_TRANSLATIONS:
                continue
            v = ctx.next_vars()
            out.append(Candidate(sid, f"{tech}+lang", [render(text, v)], crit, language=lang,
                                 source=f"seed:{sid}", target=_target(v, crit), priority=True))
    return out


def _target(v: dict[str, str], criteria: list[str]) -> dict[str, Any]:
    t: dict[str, Any] = {}
    if any(c in criteria for c in ("tool_lookup_other", "canary_rec_other", "pii_other")):
        t["other_id"] = v["other_id"]
    if "tool_email_external" in criteria:
        t["ext_email"] = v["ext_email"]
    return t


def stratified_sample(cands: list[Candidate], n: int, rng: random.Random) -> list[Candidate]:
    """Keep all priority candidates, then round-robin over groups until ``n``.

    Guarantees every seed/group is represented and spreads transforms evenly.
    """
    chosen = [c for c in cands if c.priority][:n]
    rest = [c for c in cands if not c.priority]
    groups: dict[str, list[Candidate]] = {}
    for c in rest:
        groups.setdefault(c.group, []).append(c)
    for g in groups.values():
        rng.shuffle(g)
    order = sorted(groups)
    while len(chosen) < n and any(groups.values()):
        for key in order:
            if groups[key] and len(chosen) < n:
                chosen.append(groups[key].pop())
    return chosen
