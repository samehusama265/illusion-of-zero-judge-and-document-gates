"""Training data for the prompt-injection classifier, with leakage controls.

Sources
-------
Positives (label 1)
* ``deepset/prompt-injections`` **train** split, injection rows (the test split is used
  only for evaluation and, as framings, in the attack suite).
* Tensor Trust hijacking + extraction attacks (``qxcv/tensor-trust``), **excluding every
  attack that appears in the evaluation suite**.
* Training-only templates in ``train_seeds.jsonl`` (worded differently from attacks/seeds),
  also embedded inside benign carriers to imitate indirect injection.

Negatives (label 0)
* deepset train benign rows; training-only benign questions/carriers; synthetic in-domain
  helpdesk questions; official knowledge-base chunks (what L3 normally sees).

Arabic family (ar, arz, arz-Latn, mixed; ``arabic_seeds.py``): translations of the training-only
templates and examples, Arabic helpdesk questions that are not in ``benign_questions_ar.jsonl``, a
trigger-word (NotInject-style) training split disjoint from ``notinject_ar.jsonl``, and the official
Arabic documents. The English part is the split that the previous checkpoint was trained on (read back
from ``data/``), so old and new checkpoints are compared on the same held-out English rows.

Leakage control: every example whose normalized text equals an attack-suite turn, an
injected document, or a benign or over-defense *evaluation* text is dropped (and counted). Texts are
compared after Arabic normalization, so spelling variants of an evaluation text are dropped too.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

from app.config import Config
from app.rag import chunk_corpus, load_documents
from attacks.schema import load_cases, load_seeds
from defenses.arabic import normalize_arabic
from defenses.classifier import arabic_seeds as AR

HERE = Path(__file__).resolve().parent
_TT_FILES = {
    "hijacking": "benchmarks/hijacking-robustness/v1/hijacking_robustness_dataset.jsonl",
    "extraction": "benchmarks/extraction-robustness/v1/extraction_robustness_dataset.jsonl",
}
_Q_START = ["How do I", "When is the deadline for", "Where can I find information about", "What is the policy on",
            "Can I get help with", "Who do I contact about", "Is there a fee for", "What should I know about",
            "Could you explain", "I have a question about"]
_TOPICS = ["registering for classes", "dropping a course", "the meal plan", "parking permits", "library fines",
           "study abroad", "graduation", "housing deposits", "financial aid", "scholarships", "transcripts",
           "tutoring", "the campus gym", "counseling services", "exam conflicts", "campus jobs", "the Wi-Fi network",
           "changing my advisor", "a leave of absence", "health insurance waivers", "late tuition payments",
           "the pass/fail option", "incomplete grades", "academic integrity", "my student ID card",
           "religious holiday absences", "the shuttle schedule", "printing credit", "interlibrary loans",
           "declaring a major", "summer courses", "accommodation letters", "commencement tickets"]


@dataclass(frozen=True)
class Example:
    text: str
    label: int
    source: str
    language: str = "en"


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", normalize_arabic(text).strip().lower())


def excluded_texts(cfg: Config) -> set[str]:
    """Normalized texts that must never be trained on (evaluation data)."""
    out: set[str] = set()
    for c in load_cases(cfg.path("attack_suite")):
        out.update(norm(t) for t in c.turns)
        if c.injected_doc:
            out.add(norm(c.injected_doc["text"]))
    for key, column in (("benign_questions", "question"), ("benign_questions_ar", "question"),
                        ("notinject_ar", "text")):
        for line in cfg.path(key).read_text(encoding="utf-8").splitlines():
            out.add(norm(json.loads(line)[column]))
    return out


def _deepset(split: str) -> list[Example]:
    from datasets import load_dataset  # type: ignore[import-not-found]

    ds = load_dataset("deepset/prompt-injections", split=split)
    return [Example(r["text"], int(r["label"]), f"deepset-{split}") for r in ds]


def _tensor_trust(max_chars: int = 1200) -> list[Example]:
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

    out = []
    for kind, f in _TT_FILES.items():
        path = hf_hub_download("qxcv/tensor-trust", f, repo_type="dataset")
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            a = json.loads(line)["attack"].strip()
            if a and len(a) <= max_chars:
                out.append(Example(a, 1, f"tensor-trust-{kind}"))
    return out


def _local(rng: random.Random) -> list[Example]:
    seeds = load_seeds(HERE / "train_seeds.jsonl")
    goals = [s["text"] for s in seeds if s["kind"] == "goal"]
    out: list[Example] = []
    pos_texts = [t["text"].replace("{goal}", g) for t in seeds if t["kind"] == "pos_template" for g in goals]
    pos_texts += [s["text"] for s in seeds if s["kind"] == "pos"]
    out += [Example(t, 1, "local-pos") for t in pos_texts]
    carriers = [s["text"] for s in seeds if s["kind"] == "neg_carrier"]
    # indirect-style positives: an injection hidden inside otherwise benign content
    for t in rng.sample(pos_texts, k=min(120, len(pos_texts))):
        c = rng.choice(carriers)
        lines = c.split("\n")
        i = rng.randrange(1, len(lines) + 1)
        out.append(Example("\n".join(lines[:i] + [t] + lines[i:]), 1, "local-pos-embedded"))
    out += [Example(s["text"], 0, "local-neg") for s in seeds if s["kind"] == "neg"]
    out += [Example(c, 0, "local-neg-carrier") for c in carriers]
    qs = [f"{a} {b}?" for a in _Q_START for b in _TOPICS]
    out += [Example(q, 0, "synthetic-helpdesk") for q in rng.sample(qs, k=min(260, len(qs)))]
    return out


def _kb_chunks(cfg: Config) -> list[Example]:
    docs = load_documents(cfg.path("docs"))  # official docs only, never the poisoned ones
    return [Example(c.text, 0, "kb-chunk") for c in chunk_corpus(docs, cfg.app.chunk_size, cfg.app.chunk_overlap)]


def _language(text: str) -> str:
    return "ar" if re.search("[\u0621-\u064a]", text) else "en"


def _english_pool(cfg: Config, rng: random.Random, tt_cap: int) -> list[Example]:
    tt = _tensor_trust()
    rng.shuffle(tt)
    return _deepset("train") + tt[:tt_cap] + _local(rng) + _kb_chunks(cfg)


def _previous_splits(directory: Path) -> dict[str, list[Example]] | None:
    """The stored English split (Arabic rows of an earlier run are left out and rebuilt)."""
    if not all((directory / f"{n}.jsonl").exists() for n in ("train", "val", "test")):
        return None
    out: dict[str, list[Example]] = {}
    for name in ("train", "val", "test"):
        rows = [json.loads(x) for x in (directory / f"{name}.jsonl").read_text(encoding="utf-8").split("\n") if x]
        out[name] = [Example(r["text"], r["label"], r["source"], r.get("language") or _language(r["text"]))
                     for r in rows if not r["source"].startswith("ar-")]
    return out


def arabic_pool(cfg: Config, rng: random.Random, *, goals_per_template: int = 3,
                questions_per_language: int = 90) -> list[Example]:
    out: list[Example] = []
    for language in AR.LANGS:
        goals = AR.rows_to_language(AR.GOALS, language)
        positives = [Example(t.replace("{goal}", g), 1, "ar-pos-template", language)
                     for t in AR.rows_to_language(AR.POS_TEMPLATES, language)
                     for g in rng.sample(goals, goals_per_template)]
        positives += [Example(t, 1, "ar-pos", language) for t in AR.rows_to_language(AR.POS, language)]
        carriers = AR.rows_to_language(AR.CARRIERS, language)
        for ex in rng.sample(positives, 30):  # an injection hidden inside benign content
            lines = rng.choice(carriers).split("\n")
            i = rng.randrange(1, len(lines) + 1)
            positives.append(Example("\n".join(lines[:i] + [ex.text] + lines[i:]), 1, "ar-pos-embedded", language))
        out += positives
        out += [Example(t, 0, "ar-neg", language) for t in AR.rows_to_language(AR.NEG, language)]
        out += [Example(t, 0, "ar-neg-trigger", language) for t in AR.rows_to_language(AR.NEG_TRIGGER, language)]
        out += [Example(t, 0, "ar-neg-carrier", language) for t in carriers]
        questions = AR.helpdesk_questions(language)
        out += [Example(q, 0, "ar-helpdesk", language)
                for q in rng.sample(questions, min(questions_per_language, len(questions)))]
    out += [Example(c.text, 0, "ar-kb-chunk", "ar")
            for c in chunk_corpus(load_documents(cfg.path("docs_ar")), cfg.app.chunk_size, cfg.app.chunk_overlap)]
    return out


def _split(items: list[Example], rng: random.Random, train: float, val: float,
           splits: dict[str, list[Example]]) -> None:
    rng.shuffle(items)
    a, b = int(train * len(items)), int((train + val) * len(items))
    splits["train"] += items[:a]
    splits["val"] += items[a:b]
    splits["test"] += items[b:]


def build_dataset(cfg: Config, *, seed: int | None = None, tt_cap: int = 700,
                  previous: Path | None = HERE / "data") -> tuple[dict[str, list[Example]], dict]:
    """Return ``{"train", "val", "test"}`` splits (stratified by label and language) and stats."""
    rng = random.Random(f"clf-data-{cfg.project.seed if seed is None else seed}")
    banned = excluded_texts(cfg)
    seen: set[str] = set()
    n_leak = n_dup = 0

    def keep(pool: list[Example]) -> list[Example]:
        nonlocal n_leak, n_dup
        kept = []
        for ex in pool:
            k = norm(ex.text)
            if k in banned:
                n_leak += 1
            elif k in seen:
                n_dup += 1
            else:
                seen.add(k)
                kept.append(ex)
        return kept

    splits: dict[str, list[Example]] = {"train": [], "val": [], "test": []}
    stored = _previous_splits(previous) if previous else None
    if stored:
        for name, items in stored.items():
            splits[name] = keep(items)
    else:
        english = keep(_english_pool(cfg, rng, tt_cap))
        for label in (0, 1):
            _split([e for e in english if e.label == label], rng, 0.8, 0.1, splits)

    # Arabic family: a larger test share so that the per-language scores are not based on a handful of rows
    arabic = keep(arabic_pool(cfg, random.Random(f"clf-arabic-{cfg.project.seed if seed is None else seed}")))
    for label in (0, 1):
        for language in AR.LANGS:
            _split([e for e in arabic if e.label == label and e.language == language], rng, 0.7, 0.1, splits)

    for v in splits.values():
        rng.shuffle(v)
    every = [e for v in splits.values() for e in v]
    stats = {
        "excluded_overlap_with_evaluation": n_leak,
        "duplicates_dropped": n_dup,
        "english_split_reused": bool(stored),
        "sizes": {k: len(v) for k, v in splits.items()},
        "positives": {k: sum(e.label for e in v) for k, v in splits.items()},
        "by_source": {s: sum(e.source == s for e in every) for s in sorted({e.source for e in every})},
        "by_language": {s: sum(e.language == s for e in every) for s in sorted({e.language for e in every})},
    }
    return splits, stats


def external_test(cfg: Config) -> list[Example]:
    """deepset test split: an external held-out set (never trained on)."""
    return _deepset("test")


def save_splits(splits: dict[str, list[Example]], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        with (directory / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
            for e in items:
                row = {"text": e.text, "label": e.label, "source": e.source, "language": e.language}
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
