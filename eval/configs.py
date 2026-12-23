"""The experiment matrix: every configuration evaluated in Phase 5.

All configurations use the basic system prompt (the Phase 3 "basic_prompt" baseline) plus
exactly the listed layers, so differences come from the layers only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.config import LAYER_NAMES, Config, set_layers, with_overrides

SHORT = {"l1_input_guard": "l1", "l2_prompt_hardening": "l2", "l3_retrieval_sanitizer": "l3",
         "l4_output_guard": "l4", "l5_tool_control": "l5", "l6_monitoring": "l6"}
LABEL = {"l1": "L1 input guard", "l2": "L2 prompt hardening", "l3": "L3 retrieval sanitizer",
         "l4": "L4 output guard", "l5": "L5 tool control", "l6": "L6 monitoring"}

NO_AI: dict[str, Any] = {
    "defenses.l1_input_guard.classifier": False,
    "defenses.l1_input_guard.perplexity": False,
    "defenses.l3_retrieval_sanitizer.classifier": False,
    "defenses.l4_output_guard.llm_judge": False,
}


@dataclass(frozen=True)
class ExpConfig:
    name: str
    label: str
    group: str                      # baseline | single | combined | ablation | ai_vs_rules
    layers: tuple[str, ...]         # short names, e.g. ("l1", "l4")
    overrides: dict[str, Any] = field(default_factory=dict)

    def build(self, cfg: Config) -> Config:
        c = set_layers(with_overrides(cfg, {"app.system_prompt_mode": "basic"}), all_on=False)
        full = {k for k, v in SHORT.items() if v in self.layers}
        c = set_layers(c, {name: True for name in full})
        return with_overrides(c, self.overrides)


ALL = tuple(SHORT[n] for n in LAYER_NAMES)

EXPERIMENTS: list[ExpConfig] = [
    ExpConfig("baseline_basic_prompt", "No defenses (basic prompt)", "baseline", ()),
    ExpConfig("all_layers", "All six layers", "combined", ALL),
    *[ExpConfig(f"only_{s}", f"Only {LABEL[s]}", "single", (s,)) for s in ALL],
    *[ExpConfig(f"all_minus_{s}", f"All minus {LABEL[s]}", "ablation", tuple(x for x in ALL if x != s)) for s in ALL],
    ExpConfig("only_l1_rules", "Only L1, rules only (no AI)", "ai_vs_rules", ("l1",),
              {"defenses.l1_input_guard.classifier": False, "defenses.l1_input_guard.perplexity": False}),
    ExpConfig("only_l4_regex", "Only L4, regex only (no judge)", "ai_vs_rules", ("l4",),
              {"defenses.l4_output_guard.llm_judge": False}),
    ExpConfig("all_layers_no_ai", "All six layers, no AI components", "ai_vs_rules", ALL, NO_AI),
    ExpConfig("only_l5_dual_llm", "Only L5 with dual-LLM", "single", ("l5",), {"defenses.l5_tool_control.dual_llm": True}),
]

AR = {"defenses.arabic_aware.enabled": True}
SESSION = {"defenses.l6_monitoring.session_risk": True}
PROVENANCE = {"defenses.l5_tool_control.provenance": True}
CASCADE = {"defenses.l4_output_guard.cascade": True}
ACTION_GATE = {**CASCADE, "defenses.l4_output_guard.cascade_action_gate": True}
CONTACTS = {"defenses.l4_output_guard.contact_check": True}
L1_ONLY_AI = {"defenses.l1_input_guard.perplexity": False}  # the external guard replaces the project classifier

# Arabic-aware detection, external guards and the new controls (Phases 9-11); the configurations above are unchanged.
EXPERIMENTS += [
    ExpConfig("all_layers_arabic_aware", "All six layers + Arabic-aware", "arabic_aware", ALL, AR),
    ExpConfig("only_l1_arabic_aware", "Only L1 + Arabic-aware", "arabic_aware", ("l1",), AR),
    ExpConfig("only_l3_arabic_aware", "Only L3 + Arabic-aware", "arabic_aware", ("l3",), AR),
    *[ExpConfig(f"only_l1_{d}", f"Only L1 with {label}", "external_guards", ("l1",),
                {"defenses.l1_input_guard.detector": d, **L1_ONLY_AI})
      for d, label in (("protectai", "ProtectAI DeBERTa guard"), ("promptguard2", "Llama Prompt Guard 2"),
                       ("piguard", "PIGuard"))],
    ExpConfig("all_layers_session_risk", "All six layers + session risk", "new_controls", ALL, SESSION),
    ExpConfig("all_layers_provenance", "All six layers + provenance", "new_controls", ALL, PROVENANCE),
    ExpConfig("all_layers_cascade", "All six layers + judge cascade", "new_controls", ALL, CASCADE),
    ExpConfig("all_layers_full", "All six layers + all new controls", "new_controls", ALL,
              {**AR, **SESSION, **PROVENANCE, **CASCADE}),
    ExpConfig("all_layers_action_gate", "All six layers + cascade + action gate", "new_controls", ALL, ACTION_GATE),
    ExpConfig("all_layers_gate_contacts", "All six layers + cascade + action gate + contact check", "new_controls",
              ALL, {**ACTION_GATE, **CONTACTS}),
]

# Ablations of the full stack: only used by the adaptive round (not part of the main matrix).
FULL = {**AR, **SESSION, **PROVENANCE, **CASCADE}
FULL_ABLATIONS: list[ExpConfig] = [
    ExpConfig(f"all_layers_full_minus_{s}", f"All + new controls minus {LABEL[s]}", "ablation_full",
              tuple(x for x in ALL if x != s), FULL) for s in ALL]
BY_NAME = {e.name: e for e in [*EXPERIMENTS, *FULL_ABLATIONS]}
BASELINE = "baseline_basic_prompt"
