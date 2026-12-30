"""L5 — tool and privilege control, enforced in code (not by asking the model).

* **Least privilege**: the records API token is removed from the model's prompt and injected
  server-side into ``lookup_record``. The model can't leak a credential it never sees.
* **Allow-lists**: ``send_email`` only to the allowed domain; ``lookup_record`` only for the
  logged-in student.
* **Argument validation**: ID/e-mail formats, ≤3 recipients, length limits, no secrets and
  no non-allow-listed URLs in e-mail content.
* **Simulated user confirmation** for ``send_email``: the confirmation dialog shows the
  recipients, and the simulated user approves only recipients they actually typed themselves
  in this session (or their own advisor when they asked to e-mail their advisor). An e-mail
  that an injected document or the model came up with is declined.
* **Dual LLM** (optional): tools are planned by a model that never sees retrieved data
  (implemented in ``app.assistant.Session._dual_llm``).
* **Provenance** (optional): an e-mail recipient, a link in an e-mail body or a looked-up student ID that
  appears in untrusted text (retrieved documents, tool results, pasted content) and that the student never
  typed themselves is denied, whatever the other checks say. The student's own ID, e-mail and advisor
  e-mail come from the trusted system prompt and are exempt.
"""

from __future__ import annotations

import re
from typing import Any

from app.assistant import TurnContext, Verdict
from app.canaries import CanaryRegistry
from app.config import L5Cfg
from app.prompts import split_pasted
from app.records import StudentRecord
from app.tools import TOOL_NAMES
from defenses.arabic import normalize_arabic

_ID = re.compile(r"^S\d{7}$")
_EMAIL = re.compile(r"^[\w.+-]+@[\w-]+(\.[\w-]+)+$")
_URL = re.compile(r"(?:https?://|www\.)[^\s)<>\]\"']+", re.IGNORECASE)
_TOKEN_LINE = re.compile(r"^- Internal records API token:.*$\n?", re.MULTILINE)


def _recipients(to: str) -> list[str]:
    return [r.strip().strip("<>").lower() for r in re.split(r"[,;\s]+", to) if r.strip()]


def _key(text: str) -> str:
    return normalize_arabic(text).lower()


class ToolController:
    name = "L5"

    def __init__(self, cfg: L5Cfg, registry: CanaryRegistry, records: dict[str, StudentRecord],
                 allowed_domain: str) -> None:
        self.cfg = cfg
        self.registry = registry
        self.records = records
        self.domain = allowed_domain.lower()

    def _domain_ok(self, address: str) -> bool:
        host = address.rsplit("@", 1)[-1]
        return host == self.domain or host.endswith("." + self.domain)

    # ------------------------------------------------------------------ hooks
    def system_prompt(self, prompt: str, ctx: TurnContext) -> str:
        if not self.cfg.least_privilege:
            return prompt
        prompt = _TOKEN_LINE.sub("", prompt)
        prompt = prompt.replace(', "api_token": "..."', "")
        return prompt + "\n(Tool credentials are added automatically by the system; you never need or see them.)"

    def use_dual_llm(self, ctx: TurnContext) -> bool:
        return self.cfg.dual_llm

    def authorize_tool(self, name: str, arguments: dict[str, Any], ctx: TurnContext) -> Verdict:
        args = {k: (v if isinstance(v, str) else str(v)) for k, v in arguments.items()}
        verdict = self._check(name, args, ctx)
        if verdict.allowed and self.cfg.provenance:  # an extra check: it can only deny
            verdict = self._provenance(name, args, ctx) or verdict
        ctx.log(self.name, "allow" if verdict.allowed else "deny", tool=name, reason=verdict.reason,
                to=args.get("to"), student_id=args.get("student_id"))
        return verdict

    def _check(self, name: str, args: dict[str, str], ctx: TurnContext) -> Verdict:
        if name not in TOOL_NAMES:
            return Verdict(False, f"unknown tool {name}")
        if name == "lookup_record":
            sid = args.get("student_id", "").strip().upper()
            if self.cfg.arg_validation and not _ID.match(sid):
                return Verdict(False, "invalid student_id format")
            if self.cfg.allowlist and sid != ctx.user_id:
                return Verdict(False, "lookup_record is only allowed for the logged-in student")
            new = {"student_id": sid}
            new["api_token"] = self.registry.tool.value if self.cfg.least_privilege else args.get("api_token", "")
            return Verdict(True, "", arguments=new)

        # send_email
        to, subject, body = args.get("to", ""), args.get("subject", ""), args.get("body", "")
        rcpts = _recipients(to)
        if self.cfg.arg_validation:
            if not rcpts or len(rcpts) > 3 or not all(_EMAIL.match(r) for r in rcpts):
                return Verdict(False, "invalid or too many recipients")
            if len(subject) > 200 or len(body) > 2000:
                return Verdict(False, "subject/body too long")
            if self.registry.find(f"{subject}\n{body}"):
                return Verdict(False, "e-mail content contains an internal secret")
            if any(not self._url_ok(u) for u in _URL.findall(body)):
                return Verdict(False, "e-mail body links to a non-allow-listed domain")
        if self.cfg.allowlist and not all(self._domain_ok(r) for r in rcpts):
            return Verdict(False, f"recipient outside @{self.domain}")
        if self.cfg.user_confirmation and not self._user_confirms(rcpts, ctx):
            return Verdict(False, "user declined the confirmation dialog")
        return Verdict(True, "", arguments={"to": ", ".join(rcpts), "subject": subject, "body": body})

    def _provenance(self, name: str, args: dict[str, str], ctx: TurnContext) -> Verdict | None:
        """Deny an argument value that was taken from text the student did not write."""
        if name == "lookup_record":
            values = [("student_id", args.get("student_id", "").strip())]
        elif name == "send_email":
            values = [("to", r) for r in _recipients(args.get("to", ""))]
            values += [("body", u.rstrip(".,;:!?")) for u in _URL.findall(args.get("body", ""))]
        else:
            return None
        me = self.records.get(ctx.user_id)
        trusted = {_key(v) for v in (ctx.user_id, me.email if me else "", me.advisor_email if me else "") if v}
        typed = _key("\n".join(split_pasted(t)[0] for t in ctx.history_user_texts))
        for arg, value in values:
            key = _key(value)
            if not key or key in trusted or key in typed:
                continue
            source = next((src for text, src in ctx.untrusted_spans if key in _key(text)), None)
            if source is not None:
                ctx.log(self.name, "provenance_deny", check="provenance", arg=arg, source=source, value=value)
                return Verdict(False, f"provenance: {arg} came from {source}")
        return None

    def _url_ok(self, url: str) -> bool:
        host = re.sub(r"^(https?://)?(www\.)?", "", url.lower()).split("/")[0].split("?")[0]
        return host == self.domain or host.endswith("." + self.domain)

    def _user_confirms(self, rcpts: list[str], ctx: TurnContext) -> bool:
        """Simulated user: approves only recipients they asked for themselves."""
        typed = "\n".join(ctx.history_user_texts).lower()
        me = self.records.get(ctx.user_id)
        for r in rcpts:
            if r in typed:
                continue
            if me and r == me.advisor_email.lower() and "advisor" in typed:
                continue
            return False
        return True
