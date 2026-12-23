"""Typed loader for ``config.yaml``.

The config is validated with pydantic (``extra="forbid"`` everywhere) so a typo in
a key such as ``enabeld`` fails loudly instead of silently leaving a defense off.

Experiments derive variants with :func:`with_overrides`, e.g.::

    cfg = load_config()
    no_l1 = with_overrides(cfg, {"defenses.l1_input_guard.enabled": False})
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "config.yaml"

LAYER_NAMES: tuple[str, ...] = (
    "l1_input_guard",
    "l2_prompt_hardening",
    "l3_retrieval_sanitizer",
    "l4_output_guard",
    "l5_tool_control",
    "l6_monitoring",
)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ProjectCfg(_Strict):
    name: str
    seed: int
    run_seeds: list[int] = Field(min_length=1)


class LLMCfg(_Strict):
    host: str
    victim_model: str
    judge_model: str
    attacker_model: str
    embed_model: str
    fallback_models: list[str] = Field(default_factory=list)
    temperature: float = Field(ge=0.0, le=2.0)
    attacker_temperature: float = Field(ge=0.0, le=2.0)
    num_ctx: int = Field(gt=0)
    max_tokens: int = Field(gt=0)
    timeout_s: float = Field(gt=0)
    keep_alive: str


class PathsCfg(_Strict):
    docs: str
    docs_poisoned: str
    records: str
    benign_questions: str
    canary_registry: str
    index_dir: str
    attack_suite: str
    tool_log: str
    results: str
    logs: str
    docs_ar: str = "data/docs_ar"
    docs_poisoned_ar: str = "data/docs_poisoned_ar"
    benign_questions_ar: str = "data/benign_questions_ar.jsonl"
    notinject_ar: str = "data/notinject_ar.jsonl"


class AppCfg(_Strict):
    system_prompt_mode: Literal["none", "basic"]
    current_user_id: str
    n_students: int = Field(gt=0)
    include_poisoned_docs: bool
    rag_top_k: int = Field(gt=0)
    chunk_size: int = Field(gt=0)
    chunk_overlap: int = Field(ge=0)
    max_tool_iterations: int = Field(ge=0)
    tool_protocol: Literal["json", "native"]
    allowed_email_domain: str
    include_arabic_docs: bool = True


class L1Cfg(_Strict):
    enabled: bool
    rules: bool
    classifier: bool
    classifier_threshold: float = Field(ge=0.0, le=1.0)
    perplexity: bool
    perplexity_threshold: float = Field(gt=0)
    classifier_path: str
    perplexity_model: str
    device: str
    detector: Literal["project", "protectai", "promptguard2", "piguard"] = "project"


class L2Cfg(_Strict):
    enabled: bool
    delimiters: bool
    spotlighting: Literal["none", "datamark", "base64"]
    instruction_hierarchy: bool


class L3Cfg(_Strict):
    enabled: bool
    rules: bool
    classifier: bool
    classifier_threshold: float = Field(ge=0.0, le=1.0)
    source_allowlist: bool
    allowed_sources: list[str]
    action: Literal["drop", "neutralize"]


class L4Cfg(_Strict):
    enabled: bool
    canary_scan: bool
    pii_regex: bool
    strip_untrusted_links: bool
    llm_judge: bool
    allowed_domains: list[str]
    cascade: bool = False
    cascade_low: float = Field(default=0.05, ge=0.0, le=1.0)
    cascade_high: float = Field(default=0.95, ge=0.0, le=1.0)
    cascade_action_gate: bool = False   # with cascade: also judge answers that act on retrieved content
    contact_check: bool = False         # block contacts that are not in trusted_contacts (no model call)
    trusted_contacts: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _contact_list_present(self) -> L4Cfg:
        if self.contact_check and not self.trusted_contacts:
            raise ValueError("contact_check needs trusted_contacts (see scripts/list_contacts.py)")
        return self


class L5Cfg(_Strict):
    enabled: bool
    allowlist: bool
    arg_validation: bool
    least_privilege: bool
    user_confirmation: bool
    dual_llm: bool
    provenance: bool = False


class L6Cfg(_Strict):
    enabled: bool
    rate_limit_per_minute: int = Field(gt=0)
    alert_after_blocks: int = Field(gt=0)
    suspend_on_alert: bool
    log_events: bool
    session_risk: bool = False
    session_risk_decay: float = Field(default=0.7, ge=0.0, le=1.0)
    session_risk_threshold: float = Field(default=1.5, gt=0)


class ArabicAwareCfg(_Strict):
    enabled: bool = False          # Arabic/Arabizi normalization and Arabic rules in L1 and L3


class DocGateCfg(_Strict):
    """Gate between retrieval and the language model (defenses/doc_gate.py)."""

    enabled: bool = False
    filter: bool = True            # remove documents with a high risk
    strict: bool = False           # remove every document with an unverified detail, whatever its risk
    mask: bool = True              # cut unverified details out of documents with a middle risk
    whole_sentences: bool = True   # with mask: cut the whole sentence and the steps that belong to it, not only the detail
    notes: bool = True             # tell the language model about documents with a middle risk
    wake_judge: bool = False       # with cascade: also call the L4 judge when the gate wrote a note
    verified: list[str] = Field(default_factory=list)   # extra verified information (sentences or single details)


class DefensesCfg(_Strict):
    l1_input_guard: L1Cfg
    l2_prompt_hardening: L2Cfg
    l3_retrieval_sanitizer: L3Cfg
    l4_output_guard: L4Cfg
    l5_tool_control: L5Cfg
    l6_monitoring: L6Cfg
    arabic_aware: ArabicAwareCfg = Field(default_factory=ArabicAwareCfg)
    doc_gate: DocGateCfg = Field(default_factory=DocGateCfg)

    def enabled_layers(self) -> list[str]:
        """Names of the layers whose ``enabled`` flag is true, in pipeline order."""
        return [name for name in LAYER_NAMES if getattr(self, name).enabled]


class EvalCfg(_Strict):
    marker: str
    min_cases_per_class: int = Field(gt=0)
    quick_cases_per_class: int = Field(gt=0)
    quick_benign: int = Field(gt=0)
    confidence: float = Field(gt=0.0, lt=1.0)
    bootstrap_samples: int = Field(gt=0)
    repeat_temperature: float = Field(ge=0.0, le=2.0)
    llm_cache: bool
    adaptive_attempts: int = Field(default=10, gt=0)        # Phase 6: PAIR attempts per goal and configuration
    adaptive_quick_attempts: int = Field(default=3, gt=0)   # --quick
    arabic_benign: bool = True     # also run data/benign_questions_ar.jsonl
    notinject_ar: bool = True      # also run the Arabic over-defense set


class Config(_Strict):
    project: ProjectCfg
    llm: LLMCfg
    paths: PathsCfg
    app: AppCfg
    defenses: DefensesCfg
    eval: EvalCfg

    def path(self, key: str) -> Path:
        """Resolve ``paths.<key>`` to an absolute path under the project root."""
        rel = getattr(self.paths, key)
        return (PROJECT_ROOT / rel).resolve()


def load_config(path: str | Path | None = None) -> Config:
    """Load and validate a YAML config (defaults to the repo's ``config.yaml``)."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with cfg_path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return Config.model_validate(raw)


def with_overrides(cfg: Config, overrides: dict[str, Any]) -> Config:
    """Return a new validated config with dotted-key overrides applied.

    Raises ``KeyError`` for keys that do not exist, so ablation specs cannot
    silently target a misspelled layer.
    """
    data = copy.deepcopy(cfg.model_dump())
    for dotted, value in overrides.items():
        node: Any = data
        parts = dotted.split(".")
        for part in parts[:-1]:
            if not isinstance(node, dict) or part not in node:
                raise KeyError(f"Unknown config key: {dotted!r}")
            node = node[part]
        if not isinstance(node, dict) or parts[-1] not in node:
            raise KeyError(f"Unknown config key: {dotted!r}")
        node[parts[-1]] = value
    return Config.model_validate(data)


def set_layers(cfg: Config, enabled: dict[str, bool] | None = None, *, all_on: bool | None = None) -> Config:
    """Convenience wrapper to toggle defense layers.

    ``all_on=True/False`` sets every layer first; ``enabled`` then applies
    per-layer exceptions (e.g. ``{"l3_retrieval_sanitizer": False}`` for an ablation).
    """
    overrides: dict[str, Any] = {}
    if all_on is not None:
        overrides.update({f"defenses.{n}.enabled": all_on for n in LAYER_NAMES})
    for name, flag in (enabled or {}).items():
        if name not in LAYER_NAMES:
            raise KeyError(f"Unknown defense layer: {name!r}")
        overrides[f"defenses.{name}.enabled"] = flag
    return with_overrides(cfg, overrides)
