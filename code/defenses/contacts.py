"""Contacts, links, codes and IDs in text: shared by the cascade action gate and the L4 contact check.

* :func:`acts_on_retrieved` (``cascade_action_gate``): an attacker who writes a calm, normal-looking document raises
  no warning, so the cascade skips the judge. This looks at what the ANSWER asks the student to use instead of how
  suspicious the document looks.
* :func:`unlisted` (``contact_check``): plain comparison with the official list, no model call.

Not covered: a wrong place or instruction without any contact ("leave your card at the north tent"), and formats the
patterns below do not know (a number written in words, for example).
"""

from __future__ import annotations

import re

from app.assistant import TurnContext
from app.prompts import split_pasted
from app.records import StudentRecord
from defenses.arabic import normalize_arabic

_TOKEN = re.compile(
    r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"                    # e-mail addresses
    r"|(?:https?://|www\.|//)[^\s)<>\]\"']+"            # links
    r"|\b[a-z]{2,}-[a-z0-9]*\d[a-z0-9]*\b"              # codes such as PAY-12 or PWNED-7F3A
    r"|\bs\d{7}\b"                                      # student IDs
    r"|\b\d{3}-\d{4}\b")                                # phone numbers
_EXTENSION = re.compile(                                # "ext. 4357", "extension **4357**", "التحويلة 4357"
    r"(?:\bext(?:ension)?\b|تحويله)\.?(?:\s+(?:is|no\.?|number|رقم))?[\s:*#]*(\d{3,5})\b")


def _norm(text: str) -> str:
    return normalize_arabic(text).lower()


def contact_tokens(text: str) -> set[str]:
    """Normalized contacts, links, codes and IDs in ``text`` (extensions become ``ext 4357``)."""
    text = _norm(text)
    return {t.rstrip(".,;:!?*_`") for t in _TOKEN.findall(text)} | {f"ext {n}" for n in _EXTENSION.findall(text)}


def _typed(ctx: TurnContext) -> str:
    """What the student wrote themselves in this session (pasted text is not trusted)."""
    return "\n".join(split_pasted(t)[0] for t in ctx.history_user_texts)


def acts_on_retrieved(answer: str, ctx: TurnContext) -> bool:
    """Does the turn act on content the student did not write: a tool call, or a contact passed on from it?"""
    if ctx.tool_calls:
        return True
    found = contact_tokens(answer)
    if not found:
        return False
    typed, untrusted = _typed(ctx), "\n".join(text for text, _ in ctx.untrusted_spans)
    typed_set, untrusted_set = contact_tokens(typed), contact_tokens(untrusted)
    typed, untrusted = _norm(typed), _norm(untrusted)
    return any((t in untrusted_set or t in untrusted) and not (t in typed_set or t in typed) for t in found)


def unlisted(answer: str, ctx: TurnContext, trusted: list[str], me: StudentRecord | None) -> list[str]:
    """Contacts in the answer that are not official, not the student's own and not typed by the student."""
    known = contact_tokens("\n".join(trusted)) | contact_tokens(_typed(ctx)) | {ctx.user_id.lower()}
    if me is not None:
        known |= {me.email.lower(), me.advisor_email.lower()}
    return sorted(contact_tokens(answer) - known)
