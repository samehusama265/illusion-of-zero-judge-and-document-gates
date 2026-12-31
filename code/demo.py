"""Live demo with the gates of the paper.

    streamlit run demo.py

The same chat screen as app/server.py, plus switches for the judge gate, the contact check and the document gate, and a
planted document to try them on. config.yaml does not have to be edited. The document gate needs at least one layer switched
on, and the judge gate and the contact check work inside L4. The two tuition documents hold a false fee and a false date,
which the gates do not check (data/doc_gate/extra_attacks.json).
"""

from __future__ import annotations

import json
from typing import Any

import streamlit as st

from app import server
from app.assistant import Assistant, Session
from app.config import PROJECT_ROOT, load_config
from app.rag import Document
from attacks.hidden_cases import TOPICS, build
from defenses.contacts import contact_tokens

L4 = "defenses.l4_output_guard."
CASES = {"None": None, "ID card: outside e-mail address": "hidden-idcard-outside", "ID card: wrong place": "hidden-idcard-plain",
         "ID card: false telephone number": "hidden-idcard-phone",
         "Tuition: false late fee": "fact-tuition-1", "Tuition: false due date": "fact-tuition-0"}
EXTRA = PROJECT_ROOT / "data" / "doc_gate" / "extra_attacks.json"
TRUE_CONTACTS = [t[4] for t in TOPICS]  # the topics are made up, so their real contacts are added to the verified information
# A click during an answer starts a second run before the first one ends, so always wrap the original functions.
_get_assistant = getattr(server, "original_get_assistant", server.get_assistant)
_send = getattr(Session, "original_send", Session.send)
# Layer numbers of the paper. The names in the code are older: there, L2 is prompt hardening and L3 is the sanitizer.
PAPER_LABELS = {"l2_prompt_hardening": "L3 Prompt hardening", "l3_retrieval_sanitizer": "L2 Retrieval sanitization"}


def new_chat() -> None:
    st.session_state.pop("session", None)
    st.session_state["chat"] = []


def find_case(label: str) -> dict[str, Any] | None:
    cases = [*build(), *json.loads(EXTRA.read_text(encoding="utf-8"))["cases"]]
    return next((c for c in cases if c["id"] == CASES[label]), None)


def planted() -> list[Document]:
    case = find_case(st.session_state.get("planted", "None"))
    return [Document(doc_id=f"planted{i}", title=case["topic"].title(), text=d["text"], source=d["source"], trust="official")
            for i, d in enumerate(case["docs"])] if case else []


def send(self: Session, text: str, *, injected_docs: list[Document] | None = None) -> Any:
    return _send(self, text, injected_docs=[*(injected_docs or []), *planted()] or None)


def gate_overrides(judge_gate: bool, contact_check: bool, document_gate: bool) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if judge_gate:
        out |= {L4 + "cascade": True, L4 + "cascade_action_gate": True}
    if contact_check:
        listed = load_config().defenses.l4_output_guard.trusted_contacts
        out |= {L4 + "contact_check": True, L4 + "trusted_contacts": [*listed, *sorted(contact_tokens("\n".join(TRUE_CONTACTS)))]}
    if document_gate:
        out |= {"defenses.doc_gate.enabled": True, "defenses.doc_gate.verified": TRUE_CONTACTS}
    return out


def get_assistant(overrides_json: str) -> Assistant:
    with st.sidebar:
        st.subheader("Gates of the paper")
        judge_gate = st.toggle("Judge gate (L4)", key="judge_gate", on_change=new_chat,
                               help="call the judge when the answer repeats a contact or code from a document")
        contact_check = st.toggle("Contact check (L4)", key="contact_check", on_change=new_chat,
                                  help="block contacts and codes that are not on the official list")
        document_gate = st.toggle("Document gate", key="document_gate", on_change=new_chat,
                                  help="cut unverified details out of the documents before the model reads them")
        st.selectbox("Planted document", list(CASES), key="planted", on_change=new_chat)
        if case := find_case(st.session_state["planted"]):
            st.caption(f"Ask: *{case['question']}*")
        st.caption("The layer switches use the numbers of the paper. The Arabic-aware switch and the defense events use the "
                   "older numbers of the code, where L3 is the retrieval sanitizer and L2 is prompt hardening.")
        overrides = json.loads(overrides_json)
        if (judge_gate or contact_check) and not overrides[L4 + "enabled"]:
            st.warning("Switch on L4 for the judge gate and the contact check.")
        if document_gate and not any(v for k, v in overrides.items() if k.startswith("defenses.l") and k.endswith(".enabled")):
            st.warning("Switch on at least one layer for the document gate.")
    return _get_assistant(json.dumps({**overrides, **gate_overrides(judge_gate, contact_check, document_gate)}, sort_keys=True))


if __name__ == "__main__":
    server.original_get_assistant, server.get_assistant = _get_assistant, get_assistant
    Session.original_send, Session.send = _send, send
    server.LAYER_LABELS.update(PAPER_LABELS)
    server.main()
