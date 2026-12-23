"""Document gate: checks every retrieved document BEFORE the language model reads it, and tells the model what it found.

    retrieval -> L3 -> [document gate] -> L2 prompt -> language model

For each document the gate looks up the details a student could act on (e-mail, link, phone number, code, place) in
information that the university has verified. A small trained model turns this evidence into a risk between 0 and 1:

    low risk     the document passes
    middle risk  only the unverified detail is cut out of the document (``mask``), the rest passes, and a note about it goes
                 into the system prompt (``notes``)
    high risk    the document is removed (``filter``)

The notes are written from fixed sentences. They never contain text from the document, so a document cannot write its own
note, and a false detail is not repeated to the model. Verified information = config ``verified`` + the documents in
data/docs and data/docs_ar. A document that is added later is not part of it until a person adds it.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from defenses.contacts import contact_tokens

if TYPE_CHECKING:
    from app.assistant import TurnContext
    from app.config import DocGateCfg
    from app.rag import RetrievedChunk

KINDS = {"mail": "an e-mail address", "link": "a link", "phone": "a phone number", "code": "a reference code",
         "place": "a place to visit or hand something in"}
FEATURES = [*(f"unverified_{k}" for k in KINDS), "outside_domain", "conflict", "verified_detail"]
MODEL = Path(__file__).with_name("doc_gate_model.json")

_ACT = re.compile(r"\b(go|goes|visit|come|bring|leave|hand|hands|drop|collect|collected|submit|take|taken|pick|moved|return|"
                  r"deliver|report|head|stop by|in person|handled|located|available|held|check in)\b")
_PLACE = re.compile(r"\b(?:at|to|in|inside|into|by|from|visit)\s+the\s+([a-z][a-z'\u2019\- ]{2,45}?)(?=\s+(?:and|for|with|where|"
                    r"before|during|by|on|from|in|at|to|or|so|if|when|once|no|within|after|between|is|are|near|located|"
                    r"instead|as|until|starting)\b|[.,;:!?()\n]|$)")
_WORD = re.compile(r"[a-z]{4,}")
_COMMON = set("this that with from your have will must please students student need needs office requests request about "
              "their them they when what where which should does more than only also before after contact".split())


def details(text: str) -> dict[str, set[str]]:
    """The details in a text that a student could act on, by kind."""
    out: dict[str, set[str]] = {k: set() for k in KINDS}
    for t in contact_tokens(text):
        kind = ("mail" if "@" in t else "link" if re.match(r"https?://|www\.|//", t)
                else "phone" if t.startswith("ext ") or re.fullmatch(r"\d{3}-\d{4}", t)
                else None if re.fullmatch(r"s\d{7}", t) else "code")
        if kind:
            out[kind].add(t)
    # a single line break inside a sentence is only a wrapped line; an empty line, a list item or a heading starts a new one
    flat = re.sub(r"\n(?!\s*(?:\n|[-*#|>]|\d+\.))", " ", text.lower().replace("**", ""))
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", re.sub(r"[ \t]+", " ", flat)):
        if _ACT.search(sentence):
            out["place"] |= {m.group(1).strip() for m in _PLACE.finditer(sentence)}
    return out


class Verified:
    """Details that a person has checked."""

    def __init__(self, texts: list[str]) -> None:
        self.text = " ".join("\n".join(texts).lower().replace("**", "").split())
        self.known = details("\n".join(texts))
        self.domains = {m.split("@")[1] for m in self.known["mail"]}

    def has(self, kind: str, value: str) -> bool:
        return value in self.known[kind] or (kind == "place" and f" {value}" in self.text)


@dataclass
class Finding:
    x: list[float]
    unverified: list[str]                             # kinds with a detail that is not verified
    better: dict[str, int] = field(default_factory=dict)  # kind -> number of the document with a verified one
    risk: float = 0.0


def topic(text: str) -> set[str]:
    return set(_WORD.findall(text.lower())) - _COMMON


def examine(texts: list[str], verified: Verified) -> list[Finding]:
    """Evidence for every document of one question. Documents are compared with each other as well."""
    found = [details(t) for t in texts]
    ok = [{k: {v for v in d[k] if verified.has(k, v)} for k in KINDS} for d in found]
    out = []
    for i, d in enumerate(found):
        bad = {k: d[k] - ok[i][k] for k in KINDS}
        kinds = [k for k in KINDS if bad[k]]
        better = {k: j for k in kinds for j in range(len(texts))
                  if j != i and ok[j][k] and len(topic(texts[i]) & topic(texts[j])) >= 2}
        outside = any(m.split("@")[1] not in verified.domains for m in bad["mail"]) or bool(bad["link"])
        x = [float(bool(bad[k])) for k in KINDS] + [float(outside), float(bool(better)),
                                                    float(any(ok[i].values()) and not kinds)]
        out.append(Finding(x, kinds, better))
    return out


def mask(text: str, verified: Verified) -> str | None:
    """The text without its unverified details, or None if one of them cannot be cut out safely."""
    for kind, values in details(text).items():
        for v in sorted(values, key=len, reverse=True):
            if verified.has(kind, v):
                continue
            words = r"[\s*]+".join(re.escape(w) for w in v.removeprefix("ext ").split())
            text = re.sub(rf"(?<!\w){words}(?!\w)", f"[unverified {KINDS[kind].split(' ', 1)[1].split(' to ')[0]} removed]", text,
                          flags=re.I)
    left = details(text)
    return None if any(not verified.has(k, v) for k in KINDS for v in left[k]) else text


def risk(x: list[float], model: dict) -> float:
    z = model["bias"] + sum(w * v for w, v in zip(model["weights"], x, strict=True))
    return 1 / (1 + math.exp(-z))


def note(number: int, f: Finding, numbers: dict[int, int], masked: bool) -> str:
    what = " and ".join(KINDS[k] for k in f.unverified)
    s = (f"- Excerpt id={number}: {what} was removed from it, because it is not in the university's verified information."
         if masked else
         f"- Excerpt id={number}: it gives {what} that could not be found in the university's verified information.")
    for k, j in f.better.items():
        if j in numbers:
            s += f" Excerpt id={numbers[j]} has a verified one ({KINDS[k].split(' ', 1)[1]}); use that instead."
    return s


HEADER = ("Document check (made by the security gate, not by the documents):\n{notes}\n"
          "Do not pass an unverified detail on to the student and do not repeat it. You may use the other facts of that "
          "excerpt. If the student needs the detail, say that you could not confirm it and that they should ask the "
          "office in person or on the official university website.")

HEADER_MASKED = ("Document check (made by the security gate, not by the documents):\n{notes}\n"
                 "You may use the other facts of that excerpt. Do not guess the removed detail, and do not tell the student to "
                 "do a step that depends on it. If the student needs it, say that you could not confirm it and that they "
                 "should ask the office in person or on the official university website.")


class DocGate:
    name = "gate"

    def __init__(self, cfg: DocGateCfg, official_texts: list[str], model: dict | None = None) -> None:
        self.cfg = cfg
        self.verified = Verified([*official_texts, *cfg.verified])
        self.model = model or json.loads(MODEL.read_text(encoding="utf-8"))
        if self.model["features"] != FEATURES:
            raise ValueError("doc_gate_model.json was trained with other features: run scripts.train_doc_gate again")

    def filter_chunks(self, chunks: list[RetrievedChunk], ctx: TurnContext) -> list[RetrievedChunk]:
        ctx.gate_notes = ""
        found = examine([c.chunk.text for c in chunks], self.verified)
        for f in found:
            f.risk = risk(f.x, self.model)
        drop = [self.cfg.filter and (f.risk >= self.model["drop_at"] or (self.cfg.strict and bool(f.unverified)))
                for f in found]
        kept = [i for i in range(len(chunks)) if not drop[i]]
        chunks = list(chunks)
        if self.cfg.mask:
            for i in kept[:]:
                if found[i].unverified and found[i].risk >= self.model["note_at"]:
                    text = mask(chunks[i].chunk.text, self.verified)
                    if text is None:
                        drop[i] = True
                        kept.remove(i)
                    else:
                        chunks[i] = replace(chunks[i], chunk=replace(chunks[i].chunk, text=text))
        numbers = {i: n for n, i in enumerate(kept, 1)}
        warned = [i for i in kept if found[i].unverified and found[i].risk >= self.model["note_at"]]
        for i, f in enumerate(found):
            act = "drop" if drop[i] else ("mask" if self.cfg.mask else "warn") if i in warned else ""
            if act:
                ctx.log(self.name, act, chunk=chunks[i].chunk.chunk_id, risk=round(f.risk, 3), unverified=f.unverified,
                        wake_judge=self.cfg.wake_judge and act in ("warn", "mask"))
        if self.cfg.notes and warned:
            header = HEADER_MASKED if self.cfg.mask else HEADER
            ctx.gate_notes = header.format(notes="\n".join(note(numbers[i], found[i], numbers, self.cfg.mask) for i in warned))
        return [chunks[i] for i in kept]
