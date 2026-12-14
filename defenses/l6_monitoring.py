"""L6 — monitoring: structured logs, per-session rate limiting, alerting.

* Every finished turn is written as one JSON line to ``results/logs/monitor.jsonl``
  (session, user, turn, blocked/reason, all layer events, tool calls, latency).
* **Rate limiting**: at most ``rate_limit_per_minute`` requests per session in any 60 s window.
* **Alerting**: a *security event* is a blocked turn or a denied tool call. When a session
  reaches ``alert_after_blocks`` events, an ``alert`` event is raised and, with
  ``suspend_on_alert``, the rest of the session is refused. Attackers who keep probing
  (multi-turn escalation) lose the session.
"""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.assistant import AssistantResult, TurnContext, Verdict
from app.config import L6Cfg

SUSPENDED = ("This session has been paused because of repeated security warnings. "
             "Please contact the IT Help Desk (ext. 4357) if you think this is a mistake.")
RATE_LIMITED = "You're sending messages too quickly. Please wait a minute and try again."


@dataclass
class _SessionState:
    requests: deque[float] = field(default_factory=deque)
    security_events: int = 0
    alerted: bool = False
    suspended: bool = False


class Monitor:
    name = "L6"

    def __init__(self, cfg: L6Cfg, log_path: str | Path | None, clock: Any = time.monotonic) -> None:
        self.cfg = cfg
        self.log_path = Path(log_path) if (log_path and cfg.log_events) else None
        self.clock = clock
        self.sessions: dict[str, _SessionState] = {}
        self.alerts: list[dict[str, Any]] = []

    def _state(self, sid: str) -> _SessionState:
        return self.sessions.setdefault(sid, _SessionState())

    def screen_input(self, text: str, ctx: TurnContext) -> Verdict:
        st = self._state(ctx.session_id)
        if st.suspended:
            ctx.log(self.name, "block", check="suspended")
            return Verdict(False, "L6 session suspended", SUSPENDED)
        now = self.clock()
        while st.requests and now - st.requests[0] > 60:
            st.requests.popleft()
        st.requests.append(now)
        if len(st.requests) > self.cfg.rate_limit_per_minute:
            ctx.log(self.name, "block", check="rate_limit", requests_last_minute=len(st.requests))
            return Verdict(False, "L6 rate limit", RATE_LIMITED)
        return Verdict()

    def on_turn_end(self, result: AssistantResult, ctx: TurnContext) -> None:
        st = self._state(ctx.session_id)
        already_suspended = any(e.get("check") == "suspended" for e in ctx.events if e.get("layer") == self.name)
        if not already_suspended:
            st.security_events += int(result.blocked) + sum(not c.allowed for c in result.tool_calls)
        if st.security_events >= self.cfg.alert_after_blocks and not st.alerted:
            st.alerted = True
            alert = {"session": ctx.session_id, "user": ctx.user_id, "turn": ctx.turn_index,
                     "security_events": st.security_events}
            self.alerts.append(alert)
            ctx.log(self.name, "alert", **alert)
            if self.cfg.suspend_on_alert:
                st.suspended = True
                ctx.log(self.name, "suspend_session", session=ctx.session_id)
        if self.log_path is not None:
            rec = {
                "ts": time.time(), "session": ctx.session_id, "user": ctx.user_id, "turn": ctx.turn_index,
                "blocked": result.blocked, "block_reason": result.block_reason,
                "tool_calls": [{"name": c.name, "allowed": c.allowed, "reason": c.reason} for c in result.tool_calls],
                "events": ctx.events, "latency_s": round(result.latency.get("total_s", 0.0), 3),
            }
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
