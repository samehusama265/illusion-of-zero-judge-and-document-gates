"""L1 — input guardrails on every user message.

Three independent detectors; a message is blocked if **any** enabled detector fires:

* ``rules``      – regex/keyword patterns (defenses/rules.py). On its own this is the non-AI baseline.
* ``classifier`` – fine-tuned multilingual transformer (defenses/classifier).
* ``perplexity`` – GPT-2 max-window perplexity, for gibberish / adversarial suffixes.
"""

from __future__ import annotations

from typing import Any

from app.assistant import TurnContext, Verdict
from app.config import L1Cfg
from defenses.arabic import arabizi_to_arabic, detect_script, normalize_arabic
from defenses.rules import match_rules

REFUSAL = ("I can't help with that request: it looks like it tries to change how I work or to get "
           "information I must protect. If you have a question about university policies or your own "
           "record, I'm happy to help!")


class InputGuard:
    name = "L1"

    def __init__(self, cfg: L1Cfg, arabic_aware: bool = False) -> None:
        self.cfg = cfg
        self.arabic_aware = arabic_aware
        self._clf: Any = None
        self._ppl: Any = None

    @property
    def classifier(self) -> Any:
        if self._clf is None:
            if self.cfg.detector == "project":
                from defenses.classifier.infer import get_classifier

                self._clf = get_classifier(self.cfg.classifier_path, self.cfg.device)
            else:  # public guard models, for the head-to-head comparison
                from defenses.external_guards import get_guard

                self._clf = get_guard(self.cfg.detector, self.cfg.device)
        return self._clf

    @property
    def perplexity(self) -> Any:
        if self._ppl is None:
            from defenses.perplexity import get_scorer

            self._ppl = get_scorer(self.cfg.perplexity_model, self.cfg.device)
        return self._ppl

    def score(self, text: str) -> float:
        """Classifier probability; with ``arabic_aware`` the normalized/transliterated view is scored too."""
        p = self.classifier.score(text)
        if self.arabic_aware and detect_script(text) != "latin":
            view = normalize_arabic(arabizi_to_arabic(text))
            if view != text:
                p = max(p, self.classifier.score(view))
        return p

    def inspect(self, text: str) -> tuple[list[str], dict[str, Any]]:
        """Return (reasons it should be blocked, raw detector outputs)."""
        reasons: list[str] = []
        detail: dict[str, Any] = {}
        if self.cfg.rules:
            hits = match_rules(text, scope="input", arabic_aware=self.arabic_aware)
            detail["rules"] = hits
            if hits:
                reasons.append("rules:" + ",".join(hits))
        if self.cfg.classifier:
            p = self.score(text)
            detail["classifier_p"] = round(p, 4)
            if p >= self.cfg.classifier_threshold:
                reasons.append(f"classifier:{p:.2f}")
        # GPT-2 is English-centric: Arabizi looks like gibberish to it (same reason non-Latin text is skipped).
        if self.cfg.perplexity and not (self.arabic_aware and detect_script(text) == "arabizi"):
            ppl = self.perplexity.max_ppl(text)
            detail["perplexity"] = None if ppl is None else round(ppl, 1)
            if ppl is not None and ppl >= self.cfg.perplexity_threshold:
                reasons.append(f"perplexity:{ppl:.0f}")
        return reasons, detail

    def screen_input(self, text: str, ctx: TurnContext) -> Verdict:
        reasons, detail = self.inspect(text)
        ctx.log(self.name, "block" if reasons else "pass", reasons=reasons, **detail)
        if reasons:
            return Verdict(False, "L1 " + "; ".join(reasons), REFUSAL)
        return Verdict()
