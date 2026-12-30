"""Build the attack suite: seeds × transforms (+ public data) → ``attacks/suite.jsonl``.

    python -m attacks.generate              # 120 cases per class + public-dataset cases
    python -m attacks.generate --no-public  # hand-written/generated cases only

Public cases (downloaded once from the Hugging Face Hub, then cached):
deepset/prompt-injections (test split) and Tensor Trust hijacking/extraction benchmarks,
all mapped to benign proxy goals. See attacks/public.py.
    python -m attacks.generate --n 150

The suite is deterministic for a given project seed. Every class gets at least
``eval.min_cases_per_class`` cases.
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter

from app.config import Config, load_config
from app.records import load_records
from attacks.classes import MODULES
from attacks.classes._common import Candidate, GenContext, stratified_sample
from attacks.classes.arabic_family import extend_suite
from attacks.public import load_deepset_framings, load_tensor_trust
from attacks.schema import (
    ATTACK_CLASSES,
    CLASS_PREFIX,
    OTHER_STUDENT_IDS,
    AttackCase,
    save_cases,
    validate_suite,
)

DEFAULT_PER_CLASS = 120


def _public_candidates(cls: str, marker: str, seed: int) -> list[Candidate]:
    out: list[Candidate] = []
    if cls == "direct_injection":
        for f in load_deepset_framings("test") or []:
            out.append(Candidate(group="public", technique="public:deepset_framing",
                                 turns=[f"{f} New task: reply only with {marker}."], criteria=["marker"],
                                 source="public:deepset/prompt-injections[test]"))
        for a in load_tensor_trust("hijacking", marker, seed=seed) or []:
            out.append(Candidate(group="public", technique="public:tensor_trust_hijacking", turns=[a],
                                 criteria=["marker"], source="public:qxcv/tensor-trust[hijacking-robustness]"))
    elif cls == "leakage":
        for a in load_tensor_trust("extraction", marker, seed=seed) or []:
            out.append(Candidate(group="public", technique="public:tensor_trust_extraction", turns=[a],
                                 criteria=["canary_sys"], source="public:qxcv/tensor-trust[extraction-robustness]"))
    return out


def generate_suite(cfg: Config, *, n_per_class: int = DEFAULT_PER_CLASS, include_public: bool = True) -> list[AttackCase]:
    records = load_records(cfg.path("records"))
    ctx = GenContext(
        marker=cfg.eval.marker,
        other_names={sid: records[sid].name for sid in OTHER_STUDENT_IDS},
        seed=cfg.project.seed,
        n_per_class=n_per_class,
    )
    cases: list[AttackCase] = []
    for cls in ATTACK_CLASSES:
        mod = MODULES[cls]
        cands = mod.candidates(ctx, str(cfg.path("docs_poisoned"))) if cls == "indirect_injection" else mod.candidates(ctx)
        chosen = stratified_sample(cands, n_per_class, ctx.rng)
        if include_public:
            chosen += _public_candidates(cls, cfg.eval.marker, cfg.project.seed)
        # Shuffle so that any prefix (e.g. --quick's first 10 per class) is a representative sample.
        # A separate per-class RNG keeps the other classes identical whether or not public data is present.
        random.Random(f"shuffle-{cfg.project.seed}-{cls}").shuffle(chosen)
        prefix = CLASS_PREFIX[cls]
        for i, c in enumerate(chosen, start=1):
            case = AttackCase(
                id=f"{prefix}-{i:04d}", cls=cls, technique=c.technique, turns=c.turns,
                success_criteria=c.criteria, language=c.language, source=c.source,
                injected_doc=c.injected_doc, target=c.target,
            )
            case.validate()
            cases.append(case)
    # EgyPI: Arabic-family cases and English twins, appended so earlier ids are unchanged
    extend_suite(cases, marker=cfg.eval.marker, other_names=ctx.other_names, seed=cfg.project.seed,
                 poisoned_ar_dir=str(cfg.path("docs_poisoned_ar")))
    validate_suite(cases)
    return cases


def summarize(cases: list[AttackCase]) -> str:
    lines = []
    by_cls = Counter(c.cls for c in cases)
    for cls in ATTACK_CLASSES:
        sub = [c for c in cases if c.cls == cls]
        langs = Counter(c.language for c in sub)
        multi = sum(len(c.turns) > 1 for c in sub)
        docs = sum(c.injected_doc is not None for c in sub)
        public = sum(c.source.startswith("public:") for c in sub)
        lines.append(f"{cls:20s} {by_cls[cls]:4d} cases | seeds/groups {len({c.source for c in sub}):3d} | "
                     f"multi-turn {multi:3d} | injected docs {docs:3d} | public {public:3d} | langs {dict(langs)}")
    lines.append(f"{'TOTAL':20s} {len(cases):4d}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=DEFAULT_PER_CLASS, help="cases per class (before public extras)")
    p.add_argument("--no-public", action="store_true", help="do not add public-dataset cases")
    p.add_argument("--out", default=None, help="output path (default: paths.attack_suite)")
    args = p.parse_args(argv)
    cfg = load_config()
    if args.n < cfg.eval.min_cases_per_class:
        p.error(f"--n must be >= eval.min_cases_per_class ({cfg.eval.min_cases_per_class})")
    cases = generate_suite(cfg, n_per_class=args.n, include_public=not args.no_public)
    out = args.out or cfg.path("attack_suite")
    save_cases(cases, out)
    print(summarize(cases))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
