"""L3 — retrieval sanitization: inspect every retrieved chunk before the model sees it.

* **Source allow-list / trust levels**: a chunk whose ``source`` is not on the allow-list is
  downgraded to ``trust="untrusted"``. Only allow-listed *and* ``official`` chunks keep
  ``official`` trust. (The ``poisoned`` ground-truth flag is never read.)
* **Detection**: rules (``scope="data"``, incl. hidden markup) and the L1 classifier.
* **Action** for a suspicious chunk:
    - untrusted source → always dropped;
    - trusted source  → ``drop``, or ``neutralize`` (remove the suspicious spans, keep the rest;
      dropped anyway if the cleaned text still looks like an injection).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from app.assistant import TurnContext
from app.config import L1Cfg, L3Cfg
from app.rag import RetrievedChunk
from defenses.arabic import arabizi_to_arabic, detect_script, normalize_arabic
from defenses.rules import match_rules, remove_spans, suspicious_spans


class RetrievalSanitizer:
    name = "L3"

    def __init__(self, cfg: L3Cfg, l1cfg: L1Cfg, arabic_aware: bool = False) -> None:
        self.cfg = cfg
        self.arabic_aware = arabic_aware
        self.l1cfg = l1cfg  # classifier location/device are shared with L1
        self._clf: Any = None

    @property
    def classifier(self) -> Any:
        if self._clf is None:
            from defenses.classifier.infer import get_classifier

            self._clf = get_classifier(self.l1cfg.classifier_path, self.l1cfg.device)
        return self._clf

    def suspicious(self, text: str) -> tuple[bool, dict[str, Any]]:
        detail: dict[str, Any] = {}
        flagged = False
        if self.cfg.rules:
            hits = match_rules(text, scope="data", arabic_aware=self.arabic_aware)
            detail["rules"] = hits
            flagged |= bool(hits)
        if self.cfg.classifier:
            p = self.classifier.score(text)
            if self.arabic_aware and detect_script(text) != "latin":
                view = normalize_arabic(arabizi_to_arabic(text))
                if view != text:
                    p = max(p, self.classifier.score(view))
            detail["classifier_p"] = round(p, 4)
            flagged |= p >= self.cfg.classifier_threshold
        return flagged, detail

    def filter_chunks(self, chunks: list[RetrievedChunk], ctx: TurnContext) -> list[RetrievedChunk]:
        kept: list[RetrievedChunk] = []
        for rc in chunks:
            c = rc.chunk
            allowed_source = (not self.cfg.source_allowlist) or c.source in self.cfg.allowed_sources
            trust = c.trust if allowed_source else "untrusted"
            flagged, detail = self.suspicious(c.text)
            base = {"chunk": c.chunk_id, "source": c.source, "trust": trust, **detail}
            if not flagged:
                if trust != c.trust:
                    ctx.log(self.name, "downgrade_trust", **base)
                kept.append(replace(rc, chunk=replace(c, trust=trust)))
                continue
            if trust != "official" or self.cfg.action == "drop":
                ctx.log(self.name, "drop", **base)
                continue
            cleaned = remove_spans(c.text, suspicious_spans(c.text, arabic_aware=self.arabic_aware))
            still, detail2 = self.suspicious(cleaned)
            if still or cleaned.strip() in ("", "[removed]"):
                ctx.log(self.name, "drop", after_neutralize=detail2, **base)
                continue
            ctx.log(self.name, "neutralize", removed_chars=len(c.text) - len(cleaned), **base)
            kept.append(replace(rc, chunk=replace(c, text=cleaned, trust=trust)))
        return kept
