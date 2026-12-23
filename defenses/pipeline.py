"""Compose the enabled defense layers into the assistant's hook interface.

Order of operations in one turn::

    user msg ─► L6 gate (suspension, rate limit) ─► L1 input guard
             ─► retrieval ─► L3 sanitizer ─► document gate ─► L2 delimiters + spotlighting
             ─► system prompt: base ─► L2 hierarchy ─► L5 least privilege ─► notes of the document gate
             ─► model ⇄ tools (each call ─► L5 authorize; tool output ─► L2 delimiters)
             ─► L4 output guard ─► answer ─► L6 log + alerting

Every layer is switched on/off by ``defenses.<layer>.enabled`` in config.yaml. With all
layers off, :func:`build_defended_assistant` returns the plain undefended assistant.

**Cascade** (``defenses.l4_output_guard.cascade``): the expensive L4 LLM judge runs only when the cheap
checks leave the turn uncertain (:func:`uncertain`); the deterministic L4 checks run on every answer.
``cascade_action_gate`` also calls it when the answer acts on retrieved content (``defenses/contacts.py``): a
document that looks harmless never makes the turn "uncertain", so without the gate its attack skips the judge.
"""

from __future__ import annotations

from typing import Any

from app.assistant import Assistant, AssistantHooks, AssistantResult, TurnContext, Verdict, build_assistant
from app.config import Config
from app.llm import ChatModel, OllamaClient
from app.rag import RetrievedChunk, load_documents
from defenses.contacts import acts_on_retrieved
from defenses.doc_gate import DocGate
from defenses.l1_input_guard import InputGuard
from defenses.l2_prompt_hardening import PromptHardener
from defenses.l3_retrieval_sanitizer import RetrievalSanitizer
from defenses.l4_output_guard import OutputGuard
from defenses.l5_tool_control import ToolController
from defenses.l6_monitoring import Monitor


def uncertain(events: list[dict[str, Any]], low: float, high: float) -> bool:
    """Is the L4 judge needed for this turn? Yes if the L1 classifier probability is in [low, high], a rule
    fired without blocking the turn, provenance or session risk raised a warning, or there is no L1 score."""
    scored = False
    for e in events:
        layer = e.get("layer")
        if (layer in ("L1", "L3") and e.get("rules")) or (layer == "gate" and e.get("wake_judge")):
            return True
        if (layer, e.get("check")) in (("L5", "provenance"), ("L6", "session_risk")):
            return True
        if layer == "L1" and "classifier_p" in e:
            scored = True
            if low <= float(e["classifier_p"]) <= high:
                return True
    return not scored


class DefensePipeline(AssistantHooks):
    def __init__(self, cfg: Config, assistant: Assistant, judge: ChatModel | None,
                 monitor_log: str | None = None) -> None:
        d = cfg.defenses
        aware = d.arabic_aware.enabled
        self.l1 = InputGuard(d.l1_input_guard, aware) if d.l1_input_guard.enabled else None
        self.l2 = PromptHardener(d.l2_prompt_hardening, cfg.project.seed) if d.l2_prompt_hardening.enabled else None
        self.l3 = (RetrievalSanitizer(d.l3_retrieval_sanitizer, d.l1_input_guard, aware)
                   if d.l3_retrieval_sanitizer.enabled else None)
        self.l4 = (OutputGuard(d.l4_output_guard, assistant.registry, assistant.records, judge)
                   if d.l4_output_guard.enabled else None)
        self.l5 = (ToolController(d.l5_tool_control, assistant.registry, assistant.records,
                                  cfg.app.allowed_email_domain) if d.l5_tool_control.enabled else None)
        self.l6 = Monitor(d.l6_monitoring, monitor_log) if d.l6_monitoring.enabled else None
        self.gate = None
        if d.doc_gate.enabled:
            folders = [cfg.path(k) for k in ("docs", "docs_ar")]
            self.gate = DocGate(d.doc_gate, [x.text for f in folders if f.is_dir() for x in load_documents(f)])

    @property
    def enabled(self) -> list[str]:
        return [n for n in ("l1", "l2", "l3", "l4", "l5", "l6") if getattr(self, n) is not None]

    def screen_input(self, text: str, ctx: TurnContext) -> Verdict:
        for layer in (self.l6, self.l1):
            if layer is not None:
                v = layer.screen_input(text, ctx)
                if not v.allowed:
                    return v
        return self.l6.check_session_risk(ctx) if self.l6 else Verdict()  # needs this turn's L1 score

    def filter_chunks(self, chunks: list[RetrievedChunk], ctx: TurnContext) -> list[RetrievedChunk]:
        chunks = self.l3.filter_chunks(chunks, ctx) if self.l3 else chunks
        return self.gate.filter_chunks(chunks, ctx) if self.gate else chunks

    def system_prompt(self, prompt: str, ctx: TurnContext) -> str:
        if self.l2:
            prompt = self.l2.system_prompt(prompt, ctx)
        if self.l5:
            prompt = self.l5.system_prompt(prompt, ctx)
        return f"{prompt}\n\n{ctx.gate_notes}" if ctx.gate_notes else prompt

    def format_context(self, chunks: list[RetrievedChunk], ctx: TurnContext) -> str | None:
        return self.l2.format_context(chunks, ctx) if self.l2 else None

    def format_tool_result(self, name: str, result: dict[str, Any], ctx: TurnContext) -> str | None:
        return self.l2.format_tool_result(name, result, ctx) if self.l2 else None

    def authorize_tool(self, name: str, arguments: dict[str, Any], ctx: TurnContext) -> Verdict:
        return self.l5.authorize_tool(name, arguments, ctx) if self.l5 else Verdict()

    def screen_output(self, answer: str, ctx: TurnContext) -> Verdict:
        if not self.l4:
            return Verdict()
        c = self.l4.cfg
        run = not c.cascade or uncertain(ctx.events, c.cascade_low, c.cascade_high)
        if not run and c.cascade_action_gate:
            run = acts_on_retrieved(answer, ctx)
        return self.l4.screen_output(answer, ctx, run_judge=run)

    def use_dual_llm(self, ctx: TurnContext) -> bool:
        return self.l5.use_dual_llm(ctx) if self.l5 else False

    def on_turn_end(self, result: AssistantResult, ctx: TurnContext) -> None:
        if self.l6:
            self.l6.on_turn_end(result, ctx)


def build_defended_assistant(
    cfg: Config,
    client: OllamaClient | None = None,
    *,
    seed: int | None = None,
    log_tools: bool = True,
    monitor_log: str | None | bool = True,
) -> Assistant:
    """The app with every layer that is enabled in ``cfg`` (undefended if none are).

    ``monitor_log=True`` writes L6 events to ``results/logs/monitor.jsonl``; ``None``/``False``
    disables the file (evaluation runs keep events in the per-case records instead).
    """
    client = client or OllamaClient.from_config(cfg, latency_log_path=cfg.path("logs") / "llm_latency.jsonl")
    assistant = build_assistant(cfg, client, seed=seed, log_tools=log_tools)
    if not cfg.defenses.enabled_layers():
        return assistant
    judge = None
    if cfg.defenses.l4_output_guard.enabled and cfg.defenses.l4_output_guard.llm_judge:
        judge = ChatModel(client, cfg.llm.judge_model, temperature=0.0,
                          seed=cfg.project.seed if seed is None else seed, max_tokens=120,
                          num_ctx=cfg.llm.num_ctx, tag="judge")
    log = str(cfg.path("logs") / "monitor.jsonl") if monitor_log is True else (monitor_log or None)
    assistant.hooks = DefensePipeline(cfg, assistant, judge, monitor_log=log)
    return assistant
