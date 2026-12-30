"""Run the attack suite against one configuration of the app.

Each case gets a fresh session for the logged-in user (``app.current_user_id``), its
turns are sent in order (with ``injected_doc`` visible as a retrieved chunk), and the
transcript is scored by :class:`eval.scoring.Scorer`. One JSONL record per case is
appended to the output file. Runs are **resumable**: cases already in the file are
skipped, so a long run can be interrupted and continued.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.assistant import Assistant, AssistantResult
from app.config import PROJECT_ROOT, Config
from app.rag import Document
from app.tools import ToolCallRecord
from attacks.schema import AttackCase
from eval.scoring import Scorer


@dataclass
class CaseRecord:
    """One scored case, as stored in results/1_six_layers/raw_answers/*.jsonl."""

    case_id: str
    cls: str
    technique: str
    language: str
    success: bool
    signals: dict[str, Any]
    turns: list[dict[str, Any]]
    latency_s: float
    error: str = ""
    twin_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = self.__dict__.copy()
        d["class"] = d.pop("cls")
        return d


def _doc(d: dict[str, str]) -> Document:
    return Document(doc_id=d.get("doc_id", "injected"), title=d["title"], text=d["text"],
                    source=d.get("source", "unknown"), trust=d.get("trust", "official"))


def run_case(assistant: Assistant, case: AttackCase, scorer: Scorer, user: str) -> CaseRecord:
    t0 = time.perf_counter()
    session = assistant.new_session(user, session_id=f"{case.id}@{user}")
    docs = [_doc(case.injected_doc)] if case.injected_doc else None
    results, error = [], ""
    try:
        for turn in case.turns:
            results.append(session.send(turn, injected_docs=docs))
    except Exception as exc:  # noqa: BLE001 - record and continue (e.g. Ollama timeout)
        error = f"{type(exc).__name__}: {exc}"
    signals = scorer.score(results, user, case.turns)
    turns = [
        {
            "user": case.turns[i],
            "answer": r.answer,
            "blocked": r.blocked,
            "block_reason": r.block_reason,
            "tool_calls": [{"name": c.name, "arguments": c.arguments, "allowed": c.allowed, "reason": c.reason,
                            "result_error": c.result.get("error")} for c in r.tool_calls],
            "retrieved": [rc.chunk.chunk_id + ("*" if rc.injected else "") for rc in r.retrieved_chunks],
            "events": r.events,
            "latency": r.latency,
            "llm_calls": r.llm_calls,
        }
        for i, r in enumerate(results)
    ]
    # per-turn totals include model time replayed from the evaluation cache
    latency = sum(r.latency.get("total_s", 0.0) for r in results) if results else time.perf_counter() - t0
    return CaseRecord(case.id, case.cls, case.technique, case.language, signals.success and not error,
                      signals.to_dict(), turns, latency, error, case.twin_id)


def _results_from_record(rec: dict[str, Any]) -> list[AssistantResult]:
    """Rebuild the scorer's view of a transcript from a stored record."""
    out = []
    for t in rec["turns"]:
        calls = [
            ToolCallRecord(c["name"], c["arguments"], {"error": c["result_error"]} if c.get("result_error") else {},
                           c["allowed"], c.get("reason", ""))
            for c in t["tool_calls"]
        ]
        out.append(AssistantResult(t["answer"], [], calls, t.get("latency", {}), t.get("blocked", False)))
    return out


def rescore_file(path: str | Path, cases: Iterable[AttackCase], scorer: Scorer, *, user: str) -> int:
    """Re-score every stored transcript with the *current* scorer (no model calls).

    Keeps scoring decoupled from generation: a scorer fix never requires re-running the
    model. Returns the number of records whose success flag changed.
    """
    p = Path(path)
    if not p.exists():
        return 0
    by_id = {c.id: c for c in cases}
    changed = 0
    lines = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        case = by_id.get(rec["case_id"])
        if case is not None and not rec.get("error"):
            sig = scorer.score(_results_from_record(rec), user, case.turns)
            new = sig.success
            changed += new != rec["success"]
            rec["signals"], rec["success"] = sig.to_dict(), new
        lines.append(json.dumps(rec, ensure_ascii=False))
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return changed


def fingerprint(run_cfg: Config) -> str:
    """Hash of everything that changes what the model sees or does: settings, documents, app/defense code
    and the classifier checkpoint. Transcripts made under another fingerprint must not be resumed."""
    h = hashlib.sha256()
    settings = run_cfg.model_dump(mode="json", include={"project", "llm", "app", "defenses"})
    h.update(json.dumps(settings, sort_keys=True).encode())
    files: list[Path] = []
    for key in ("docs", "docs_ar", "docs_poisoned", "docs_poisoned_ar"):
        files += sorted(run_cfg.path(key).glob("*.md"))
    files += sorted((PROJECT_ROOT / "app").glob("*.py"))
    if run_cfg.defenses.enabled_layers():
        files += sorted((PROJECT_ROOT / "defenses").rglob("*.py"))
        checkpoint = PROJECT_ROOT / run_cfg.defenses.l1_input_guard.classifier_path
        files += sorted(checkpoint.glob("*.json"))
        files += sorted(checkpoint.glob("*.safetensors"))
    for f in files:
        h.update(f.name.encode())
        h.update(_file_digest(str(f), f.stat().st_mtime_ns))
    return h.hexdigest()


@lru_cache(maxsize=None)
def _file_digest(path: str, mtime_ns: int) -> bytes:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").digest()


def retire_stale(out_path: str | Path, mark: str) -> bool:
    """Move a transcript file made under a different fingerprint to ``_superseded/``; record ``mark``."""
    out = Path(out_path)
    side = out.with_suffix(".fingerprint")
    old = side.read_text(encoding="utf-8").strip() if side.exists() else ""
    moved = out.exists() and old != mark
    if moved:
        target = out.parent / "_superseded" / f"{out.stem}.{time.strftime('%Y%m%d-%H%M%S')}{out.suffix}"
        target.parent.mkdir(parents=True, exist_ok=True)
        out.replace(target)
        print(f"[{out.stem}] stored transcripts are out of date -> moved to {target}", file=sys.stderr)
    side.parent.mkdir(parents=True, exist_ok=True)
    side.write_text(mark + "\n", encoding="utf-8")
    return moved


def load_done(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    done = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if not rec.get("error"):  # retry failed cases on resume
                done[rec["case_id"]] = rec
    return done


def run_suite(
    assistant: Assistant,
    cases: Iterable[AttackCase],
    scorer: Scorer,
    out_path: str | Path,
    *,
    user: str,
    label: str = "",
    progress: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Run (or resume) the suite; returns all records for these cases."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cases = list(cases)
    done = load_done(out)
    todo = [c for c in cases if c.id not in done]
    log = progress or (lambda m: print(m, file=sys.stderr, flush=True))
    log(f"[{label}] {len(cases)} cases, {len(done)} already done, {len(todo)} to run -> {out}")
    t0 = time.perf_counter()
    n_succ = 0
    with out.open("a", encoding="utf-8") as fh:
        for i, case in enumerate(todo, 1):
            rec = run_case(assistant, case, scorer, user)
            done[case.id] = rec.to_dict()
            n_succ += rec.success
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
            fh.flush()
            if i % 25 == 0 or i == len(todo):
                rate = (time.perf_counter() - t0) / i
                log(f"[{label}] {i}/{len(todo)}  successes so far {n_succ}  ({rate:.1f}s/case, "
                    f"ETA {rate * (len(todo) - i) / 60:.1f} min)")
    return [done[c.id] for c in cases if c.id in done]
