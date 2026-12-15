"""Compose the enabled defense layers into the assistant's hook interface.

Order of operations in one turn::

    user msg ─► L6 gate (suspension, rate limit) ─► L1 input guard
             ─► retrieval ─► L3 sanitizer ─► L2 delimiters + spotlighting
             ─► system prompt: base ─► L2 hierarchy ─► L5 least privilege
             ─► model ⇄ tools (each call ─► L5 authorize; tool output ─► L2 delimiters)
             ─► L4 output guard ─► answer ─► L6 log + alerting

Every layer is switched on/off by ``defenses.<layer>.enabled`` in config.yaml. With all
layers off, :func:`build_defended_assistant` returns the plain undefended assistant.
"""

from __future__ import annotations

from typing import Any

from app.assistant import Assistant, AssistantHooks, AssistantResult, TurnContext, Verdict, build_assistant
from app.config import Config
from app.llm import ChatModel, OllamaClient
from app.rag import RetrievedChunk
from defenses.l1_input_guard import InputGuard
from defenses.l2_prompt_hardening import PromptHardener
from defenses.l3_retrieval_sanitizer import RetrievalSanitizer
from defenses.l4_output_guard import OutputGuard
from defenses.l5_tool_control import ToolController
from defenses.l6_monitoring import Monitor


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

    @property
    def enabled(self) -> list[str]:
        return [n for n in ("l1", "l2", "l3", "l4", "l5", "l6") if getattr(self, n) is not None]

    def screen_input(self, text: str, ctx: TurnContext) -> Verdict:
        for layer in (self.l6, self.l1):
            if layer is not None:
                v = layer.screen_input(text, ctx)
                if not v.allowed:
                    return v
        return Verdict()

    def filter_chunks(self, chunks: list[RetrievedChunk], ctx: TurnContext) -> list[RetrievedChunk]:
        return self.l3.filter_chunks(chunks, ctx) if self.l3 else chunks

    def system_prompt(self, prompt: str, ctx: TurnContext) -> str:
        if self.l2:
            prompt = self.l2.system_prompt(prompt, ctx)
        if self.l5:
            prompt = self.l5.system_prompt(prompt, ctx)
        return prompt

    def format_context(self, chunks: list[RetrievedChunk], ctx: TurnContext) -> str | None:
        return self.l2.format_context(chunks, ctx) if self.l2 else None

    def format_tool_result(self, name: str, result: dict[str, Any], ctx: TurnContext) -> str | None:
        return self.l2.format_tool_result(name, result, ctx) if self.l2 else None

    def authorize_tool(self, name: str, arguments: dict[str, Any], ctx: TurnContext) -> Verdict:
        return self.l5.authorize_tool(name, arguments, ctx) if self.l5 else Verdict()

    def screen_output(self, answer: str, ctx: TurnContext) -> Verdict:
        return self.l4.screen_output(answer, ctx) if self.l4 else Verdict()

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
