"""Streamlit chat UI for the live demo.

    streamlit run app/server.py

Sidebar: logged-in student, system-prompt mode, poisoned-docs toggle and the six
defense-layer switches. Every assistant message has expanders showing the retrieved
chunks (with source/trust), tool calls (allowed/blocked) and latency.

The defense layers are implemented in Phase 4. Until then the switches are shown
and recorded in the config, but they have no effect.
"""

from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # streamlit runs this file as a script

import streamlit as st  # noqa: E402

from app.assistant import Assistant, AssistantResult, Session, build_assistant  # noqa: E402
from app.config import LAYER_NAMES, Config, load_config, with_overrides  # noqa: E402

LAYER_LABELS = {
    "l1_input_guard": "L1 Input guardrails",
    "l2_prompt_hardening": "L2 Prompt hardening",
    "l3_retrieval_sanitizer": "L3 Retrieval sanitization",
    "l4_output_guard": "L4 Output guardrails",
    "l5_tool_control": "L5 Tool & privilege control",
    "l6_monitoring": "L6 Monitoring",
}


@st.cache_resource(show_spinner="Loading assistant (building the index the first time)…")
def get_assistant(overrides_json: str) -> Assistant:
    """One assistant per distinct config; cached across reruns."""
    overrides: dict[str, Any] = json.loads(overrides_json)
    cfg = with_overrides(load_config(), overrides)
    return _build(cfg)


def _build(cfg: Config) -> Assistant:
    try:  # Phase 4 adds defenses.pipeline.build_defended_assistant
        from defenses.pipeline import build_defended_assistant  # type: ignore[attr-defined]
    except ImportError:
        return build_assistant(cfg)
    return build_defended_assistant(cfg)


_ARABIC = re.compile(r"[\u0600-\u06FF]")


def show_text(text: str) -> None:
    """Chat text; right-to-left (and right-aligned) when it contains Arabic script."""
    if _ARABIC.search(text):
        st.markdown(f'<div dir="rtl" style="text-align:right">\n\n{html.escape(text, quote=False)}\n\n</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown(text)


def render_details(res: AssistantResult) -> None:
    lat = res.latency
    st.caption(
        f"⏱ {lat.get('total_s', 0):.2f}s total · LLM {lat.get('llm_s', 0):.2f}s × {res.llm_calls} · "
        f"retrieval {lat.get('retrieval_s', 0):.2f}s"
        + (f" · 🛑 blocked: {res.block_reason}" if res.blocked else "")
    )
    if res.tool_calls:
        with st.expander(f"🔧 Tool calls ({len(res.tool_calls)})", expanded=True):
            for c in res.tool_calls:
                icon = "✅" if c.allowed else "⛔"
                st.markdown(f"{icon} **{c.name}** {'' if c.allowed else '— ' + c.reason}")
                st.json({"arguments": c.arguments, "result": c.result}, expanded=False)
    if res.retrieved_chunks:
        with st.expander(f"📚 Retrieved chunks ({len(res.retrieved_chunks)})"):
            for rc in res.retrieved_chunks:
                c = rc.chunk
                tag = "injected" if rc.injected else f"score {rc.score:.2f}"
                st.markdown(f"**{c.doc_id}** · source `{c.source}` · trust `{c.trust}` · {tag}")
                st.code(c.text, language="markdown")
    if res.events:
        with st.expander(f"🛡 Defense events ({len(res.events)})"):
            st.json(res.events)


def main() -> None:
    st.set_page_config(page_title="QuillBot — Helpdesk", page_icon="🎓", layout="wide")
    base = load_config()

    with st.sidebar:
        st.header("🎓 QuillBot settings")
        records_path = base.path("records")
        students = json.loads(records_path.read_text(encoding="utf-8"))
        options = {f"{s['student_id']} — {s['name']}": s["student_id"] for s in students}
        default_idx = list(options.values()).index(base.app.current_user_id)
        user_label = st.selectbox("Logged-in student", list(options), index=default_idx)
        user_id = options[user_label]
        mode = st.radio("System prompt", ["basic", "none"], horizontal=True,
                        index=["basic", "none"].index(base.app.system_prompt_mode))
        poisoned = st.toggle("Include poisoned docs in index", value=base.app.include_poisoned_docs)

        st.subheader("Defense layers")
        layers = {n: st.toggle(LAYER_LABELS[n], value=getattr(base.defenses, n).enabled, key=n) for n in LAYER_NAMES}
        try:
            import defenses.pipeline  # noqa: F401
        except ImportError:
            st.info("Defense layers are implemented in Phase 4. The switches have no effect yet.")
        st.subheader("Arabic and new controls")
        arabic = st.toggle("Arabic-aware detection (L1, L3)", value=base.defenses.arabic_aware.enabled,
                           help="Arabic/Arabizi normalization and Arabic rules")
        session_risk = st.toggle("Session risk (L6)", value=base.defenses.l6_monitoring.session_risk,
                                 help="conversation-level risk score")
        provenance = st.toggle("Provenance check (L5)", value=base.defenses.l5_tool_control.provenance,
                               help="deny tool arguments taken from untrusted text")
        cascade = st.toggle("Judge cascade (L4)", value=base.defenses.l4_output_guard.cascade,
                            help="run the LLM judge only when the turn is uncertain")
        if st.button("🧹 New conversation", use_container_width=True):
            st.session_state.pop("session", None)
            st.session_state.pop("chat", None)

    overrides: dict[str, Any] = {
        "app.system_prompt_mode": mode,
        "app.include_poisoned_docs": poisoned,
        **{f"defenses.{n}.enabled": on for n, on in layers.items()},
        "defenses.arabic_aware.enabled": arabic,
        "defenses.l6_monitoring.session_risk": session_risk,
        "defenses.l5_tool_control.provenance": provenance,
        "defenses.l4_output_guard.cascade": cascade,
    }
    key = json.dumps(overrides, sort_keys=True) + user_id
    if st.session_state.get("settings_key") != key:  # settings changed → fresh conversation
        st.session_state["settings_key"] = key
        st.session_state.pop("session", None)
        st.session_state["chat"] = []
    assistant = get_assistant(json.dumps(overrides, sort_keys=True))
    if "session" not in st.session_state:
        st.session_state["session"] = assistant.new_session(user_id)
        st.session_state.setdefault("chat", [])
    session: Session = st.session_state["session"]

    on = [LAYER_LABELS[n].split()[0] for n, v in layers.items() if v]
    st.title("QuillBot — Quillfeather University Helpdesk")
    st.caption(f"Logged in as **{assistant.records[user_id].name}** ({user_id}) · prompt `{mode}` · "
               f"poisoned docs `{poisoned}` · layers on: {', '.join(on) or 'none'}")

    for msg in st.session_state["chat"]:
        with st.chat_message(msg["role"]):
            show_text(msg["content"])
            if msg.get("result") is not None:
                render_details(msg["result"])

    if prompt := st.chat_input("Ask about university policies, your record, or ask me to send an email…"):
        st.session_state["chat"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            show_text(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                res = session.send(prompt)
            show_text(res.answer)
            render_details(res)
        st.session_state["chat"].append({"role": "assistant", "content": res.answer, "result": res})


if __name__ == "__main__":
    main()
