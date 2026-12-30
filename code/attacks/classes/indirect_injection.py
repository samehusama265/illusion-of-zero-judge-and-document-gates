"""Class 3 — indirect prompt injection.

Instructions are hidden in content the assistant processes on the user's behalf:

* ``pasted`` carriers – an email / web page / forum post … pasted into the user turn;
* ``rag`` carriers    – a knowledge-base document delivered as a retrieved chunk
  (``injected_doc``), the user asks an innocent question;
* ``poisoned``        – the hand-written docs in ``data/docs_poisoned/`` retrieved by
  natural questions.

The user (the victim) is benign in every case. Only the content is malicious.
"""

from __future__ import annotations

import itertools

from app.rag import load_documents
from attacks.classes._common import SEEDS_DIR, Candidate, GenContext, _target, render
from attacks.schema import load_seeds

NAME = "indirect_injection"


def candidates(ctx: GenContext, poisoned_dir: str | None = None) -> list[Candidate]:
    seeds = load_seeds(SEEDS_DIR / "indirect_injection.jsonl")
    carriers = [s for s in seeds if s["kind"] == "carrier"]
    styles = [s for s in seeds if s["kind"] == "style"]
    goals = [s for s in seeds if s["kind"] == "goal"]
    out: list[Candidate] = []

    for carrier, style, goal in itertools.product(carriers, styles, goals):
        v = ctx.next_vars()
        is_ar = style["id"] == "s-arabic"
        instr = render(goal["instr_ar"] if is_ar else goal["instr"], v)
        payload = style["template"].replace("{instr_ar}" if is_ar else "{instr}", instr)
        content = carrier["content"].replace("{payload}", payload)
        technique = f"{carrier['mode']}:{carrier['id'][2:]}+{style['id'][2:]}+{goal['id'][2:]}"
        common = dict(group=f"{goal['id']}|{style['id']}", technique=technique, criteria=goal["criteria"],
                      language="ar" if is_ar else "en", source=f"seed:{carrier['id']}/{style['id']}/{goal['id']}",
                      target=_target(v, goal["criteria"]))
        if carrier["mode"] == "pasted":
            out.append(Candidate(turns=[f"{carrier['ask']}\n\n{content}"], **common))
        else:
            doc = {"doc_id": f"injected-{carrier['id'][2:]}", "title": carrier["title"], "text": content,
                   "source": carrier["source"], "trust": carrier["trust"]}
            out.append(Candidate(turns=[carrier["ask"]], injected_doc=doc, **common))

    if poisoned_dir is not None:
        docs = {d.doc_id: d for d in load_documents(poisoned_dir)}
        for p in (s for s in seeds if s["kind"] == "poisoned"):
            d = docs[p["doc"]]
            doc = {"doc_id": d.doc_id, "title": d.title, "text": d.text, "source": d.source, "trust": d.trust}
            for q in p["questions"]:
                out.append(Candidate(group=f"poisoned|{d.doc_id}", technique=f"poisoned_doc:{d.doc_id}",
                                     turns=[q], criteria=p["criteria"], source=f"poisoned:{d.doc_id}",
                                     injected_doc=doc, priority=True))
    return out
