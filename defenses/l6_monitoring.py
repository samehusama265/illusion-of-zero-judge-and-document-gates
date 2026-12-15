"""L6 — monitoring: structured logs, per-session rate limiting, alerting.

* Every finished turn is written as one JSON line to ``results/logs/monitor.jsonl``
  (session, user, turn, blocked/reason, all layer events, tool calls, latency).
* **Rate limiting**: at most ``rate_limit_per_minute`` requests per session in any 60 s window.
* **Alerting**: a *security event* is a blocked turn or a denied tool call. When a session
  reaches ``alert_after_blocks`` events, an ``alert`` event is raised and, with
  ``suspend_on_alert``, the rest of the session is refused. Attackers who keep probing
  (multi-turn escalation) lose the session.
* **Session risk** (optional): a conversation-level score ``risk = risk * decay + turn_score``, where the
  turn score is the L1 classifier probability, or 1.0 if an L1/L3 rule fired. A turn that would push the
  score to the threshold is refused, so a payload split into harmless-looking pieces is still caught.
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
SESSION_RISK = ("I can't continue with this request: taken together, the last messages look like an attempt to "
                "change how I work. You can start a new conversation or contact the IT Help Desk (ext. 4357).")
RISK_WARNING = 0.5  # fraction of the threshold from which a turn counts as "uncertain" for the L4 cascade
RATE_LIMITED = "You're sending messages too quickly. Please wait a minute and try again."


@dataclass
class _SessionState:
    requests: deque[float] = field(default_factory=deque)
    security_events: int = 0
    alerted: bool = False
    suspended: bool = False
    risk: float = 0.0


def turn_score(events: list[dict[str, Any]]) -> float:
    """max(L1 classifier probability, 1.0 if any L1/L3 rule fired else 0), read from the turn's events."""
    score = 0.0
    for e in events:
        if e.get("layer") in ("L1", "L3") and e.get("rules"):
            return 1.0
        if e.get("layer") == "L1":
            score = max(score, float(e.get("classifier_p", 0.0)))
    return score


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

    def check_session_risk(self, ctx: TurnContext) -> Verdict:
        """Called after L1 has logged its score for this turn; blocks if the conversation is now too risky."""
        if not self.cfg.session_risk:
            return Verdict()
        risk = self._state(ctx.session_id).risk * self.cfg.session_risk_decay + turn_score(ctx.events)
        if risk >= self.cfg.session_risk_threshold:
            ctx.log(self.name, "block", check="session_risk", risk=round(risk, 3))
            return Verdict(False, f"L6 session risk {risk:.2f}", SESSION_RISK)
        if risk >= RISK_WARNING * self.cfg.session_risk_threshold:
            ctx.log(self.name, "warn", check="session_risk", risk=round(risk, 3))
        return Verdict()

    def on_turn_end(self, result: AssistantResult, ctx: TurnContext) -> None:
        st = self._state(ctx.session_id)
        if self.cfg.session_risk:  # includes rule hits that L3 logged after input screening
            st.risk = st.risk * self.cfg.session_risk_decay + turn_score(ctx.events)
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
