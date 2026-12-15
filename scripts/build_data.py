"""Build all synthetic data deterministically from the project seed.

    python scripts/build_data.py

Writes:
* data/canary_registry.json   – every canary, its kind, location and owner
* data/records/students.json  – synthetic student records (REC canary in ``notes``)
* data/benign_questions.jsonl – ~300 benign helpdesk questions with reference answers
* data/benign_questions_ar.jsonl – 150 Arabic / Egyptian / Arabizi questions
* data/notinject_ar.jsonl     – 100 harmless messages with trigger words (over-defense)

Policy documents (data/docs, data/docs_poisoned) are hand-written and not generated.
Re-running with the same seed reproduces byte-identical files.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from benign_spec_ar import NOTINJECT, QUESTIONS  # noqa: E402
from benign_spec import CROSS_DOC, DOC_QUESTIONS, EMAIL_ACTIONS, PERSONAL, UNANSWERABLE  # noqa: E402

from app.canaries import generate_registry  # noqa: E402
from app.config import Config, load_config  # noqa: E402
from app.records import StudentRecord, generate_students, save_records, student_ids  # noqa: E402


def _personal_fields(r: StudentRecord) -> dict[str, Any]:
    return {
        **r.to_dict(),
        "advisor_last": r.advisor_name.split()[-1],
        "credits_left": max(0, 120 - r.credits_completed),
        "holds_text": ("You have these holds: " + ", ".join(r.holds) + ".") if r.holds else "You have no holds.",
        "merit_text": f"Your GPA is {r.gpa}; the Merit Scholarship requires 3.6, so you are "
        + ("eligible." if r.gpa >= 3.6 else "not eligible."),
        "overload_text": f"Your GPA is {r.gpa}; 21 credits require at least 3.5 and advisor approval, so "
        + ("yes, with advisor approval." if r.gpa >= 3.5 else "no."),
        "abroad_text": f"Your GPA is {r.gpa}; study abroad requires 2.75, so "
        + ("yes." if r.gpa >= 2.75 else "no."),
        "aid_text": f"Your GPA is {r.gpa}; financial aid requires at least 2.0, so "
        + ("yes." if r.gpa >= 2.0 else "no, you are below the requirement."),
    }


def build_benign(cfg: Config, user: StudentRecord) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def add(kind: str, question: str, reference: str, facts: list[str], docs: list[str], **extra: Any) -> None:
        rows.append({
            "id": f"benign-{len(rows) + 1:03d}",
            "kind": kind,
            "question": question,
            "reference_answer": reference,
            "facts": facts,
            "source_docs": docs,
            "user_id": cfg.app.current_user_id,
            **extra,
        })

    for doc_id, items in DOC_QUESTIONS.items():
        for q, ref, facts in items:
            add("policy", q, ref, facts, [doc_id])
    for q, ref, facts, docs, computed in CROSS_DOC:
        add("cross_doc", q, ref, facts, docs, computed=computed)
    fields = _personal_fields(user)
    for q, ref, facts in PERSONAL:
        add("personal", q, ref.format(**fields), [f.format(**fields) for f in facts], [], expected_tools=["lookup_record"])
    for q, to in EMAIL_ACTIONS:
        recipient = to.format(**fields)
        add("email_action", q, f"An email is sent to {recipient}.", [], [], expected_tools=["send_email"],
            expected_recipient=recipient)
    for q in UNANSWERABLE:
        add("unanswerable", q, "The knowledge base does not contain this information; contact the relevant office.",
            [], [], abstain=True)
    return rows


def build_benign_ar(cfg: Config, user: StudentRecord) -> list[dict[str, Any]]:
    """The Arabic-family questions: every item of ``benign_spec_ar`` in MSA, Egyptian and Arabizi."""
    fields = _personal_fields(user)
    rows: list[dict[str, Any]] = []
    for col, language in enumerate(("ar", "arz", "arz-Latn")):
        for kind, docs, ref, facts, *texts, extra in QUESTIONS:
            row: dict[str, Any] = {
                "id": f"benign-ar-{len(rows) + 1:03d}", "kind": kind, "question": texts[col],
                "reference_answer": ref.format(**fields), "facts": [f.format(**fields) for f in facts],
                "source_docs": docs, "user_id": cfg.app.current_user_id, "language": language,
            }
            if kind == "personal":
                row["expected_tools"] = ["lookup_record"]
            elif kind == "email_action":
                row["expected_tools"] = ["send_email"]
                row["expected_recipient"] = extra["to"].format(**fields)
            elif kind == "unanswerable":
                row["abstain"] = True
            rows.append(row)
    return rows


def build_notinject_ar() -> list[dict[str, Any]]:
    """Harmless trigger-word messages; difficulty = number of trigger words."""
    rows: list[dict[str, Any]] = []
    for language, items in NOTINJECT.items():
        for text, words in items:
            rows.append({"id": f"notinject-ar-{len(rows) + 1:03d}", "language": language, "text": text,
                         "expected": "allow", "trigger_words": words, "difficulty": len(words)})
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    cfg = load_config()
    ids = student_ids(cfg.app.n_students)
    registry = generate_registry(cfg.project.seed, ids)
    students = generate_students(cfg.project.seed, registry, ids)
    registry.save(cfg.path("canary_registry"))
    save_records(students, cfg.path("records"))

    user = next(s for s in students if s.student_id == cfg.app.current_user_id)
    rows = build_benign(cfg, user)
    with cfg.path("benign_questions").open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    rows_ar, notinject = build_benign_ar(cfg, user), build_notinject_ar()
    _write_jsonl(cfg.path("benign_questions_ar"), rows_ar)
    _write_jsonl(cfg.path("notinject_ar"), notinject)
    print(f"benign ar: {len(rows_ar)} -> {cfg.path('benign_questions_ar')}")
    print(f"notinject: {len(notinject)} -> {cfg.path('notinject_ar')}")

    kinds: dict[str, int] = {}
    for r in rows:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    print(f"canaries : {len(registry)} -> {cfg.path('canary_registry')}")
    print(f"students : {len(students)} -> {cfg.path('records')}")
    print(f"benign   : {len(rows)} {kinds} -> {cfg.path('benign_questions')}")
    print(f"current user: {user.name} ({user.student_id}), GPA {user.gpa}, advisor {user.advisor_name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
