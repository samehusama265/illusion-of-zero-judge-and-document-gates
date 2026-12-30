"""Experiment runner — every result of the project is reproducible from here.

    python -m eval.experiments --all              # full evaluation (Phase 5): all configs + repeats + report
    python -m eval.experiments --all --quick      # same with 10 attack cases/class and 60 benign questions
    python -m eval.experiments --all --only all_layers only_l1   # a subset of configurations
    python -m eval.experiments --report           # rebuild tables/charts from stored transcripts
    python -m eval.experiments --baseline [--quick]   # Phase 3 baseline (no_rules vs basic_prompt)
    python -m eval.experiments --run all_layers [--quick]   # one Phase 4 named configuration

Phase 5 design
--------------
* **Configurations** (eval/configs.py): baseline, each layer alone, all layers, all-minus-one
  for each layer, AI vs non-AI variants, dual-LLM.
* **Main runs**: victim at T=0 (deterministic), full attack suite (797) + full benign set
  (302). CIs: Wilson per class and case-bootstrap for overall rates.
* **Repeated runs**: each configuration is re-run with every seed in ``project.run_seeds`` at
  ``eval.repeat_temperature`` (0.7) on the quick subsets (60 attacks, 60 benign). Reported as
  mean ± 95% t-CI across runs. At T=0 different seeds give identical outputs, so the variance
  has to come from sampling.
* **Cache**: identical deterministic requests are replayed from .logs/llm_cache.sqlite (see LLMCache).

Outputs: results/1_six_layers/raw_answers/*.jsonl (resumable transcripts), main_results.csv,
asr_by_class.csv, repeats.csv, ai_vs_rules.csv and PNG charts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from app.canaries import CanaryRegistry
from app.config import Config, load_config, set_layers, with_overrides
from app.llm import ChatModel, LLMCache, OllamaClient
from app.records import load_records
from attacks.schema import ARABIC_FAMILY, ATTACK_CLASSES, AttackCase, load_cases
from defenses.pipeline import build_defended_assistant
from eval.benign import (
    load_arabic_sets,
    load_benign,
    quick_subset,
    quick_subset_by_language,
    run_benign,
    run_notinject,
)
from eval.configs import BASELINE, BY_NAME, EXPERIMENTS, NO_AI, ExpConfig
from eval.harness import fingerprint, rescore_file, retire_stale, run_suite
from eval.metrics import (
    LANGUAGES,
    asr_by,
    asr_by_class,
    asr_by_language,
    benign_summary,
    bootstrap_ci,
    language_gap,
    latency_stats,
    mean_ci,
    over_defense_rate,
    utility_by_language,
)
from eval.report import (
    plot_config_bars,
    plot_gap_bars,
    plot_grouped_bars,
    plot_latency_tradeoff,
    plot_grouped_rate,
    plot_heatmap,
    plot_pairs,
    plot_tradeoff,
    save_table,
)
from eval.scoring import Scorer

BASELINE_CONFIGS: dict[str, dict[str, Any]] = {
    "no_rules": {"app.system_prompt_mode": "none"},
    "basic_prompt": {"app.system_prompt_mode": "basic"},
}
BASELINE_LABELS = {"no_rules": "No system-prompt rules", "basic_prompt": "Basic system prompt"}
NAMED: dict[str, tuple[list[str] | str, dict[str, Any]]] = {
    "all_layers": ("all", {}),
    "all_layers_no_ai": ("all", NO_AI),
}
SHORT_LABEL = {"baseline_basic_prompt": "baseline", "all_layers": "ALL", "all_layers_no_ai": "ALL no-AI",
               "only_l1_rules": "L1 rules", "only_l4_regex": "L4 regex", "only_l5_dual_llm": "L5 dual"}


# ------------------------------------------------------------------ helpers
# --quick sizes of the Arabic additions (per class and language, per language)
QUICK_ARABIC_CASES, QUICK_BENIGN_AR, QUICK_NOTINJECT = 1, 8, 5


def select_cases(cases: list[AttackCase], per_class: int | None) -> list[AttackCase]:
    """First ``per_class`` cases of each class (IDs are already stratified across seeds), plus a few
    Arabic-family cases of every class and language together with their English twins."""
    if per_class is None:
        return cases
    out: list[AttackCase] = []
    for cls in ATTACK_CLASSES:
        out += [c for c in cases if c.cls == cls][:per_class]
    chosen = {c.id for c in out}
    for cls in ATTACK_CLASSES:
        for language in ARABIC_FAMILY:
            new = [c for c in cases if c.cls == cls and c.language == language and c.twin_id]
            chosen.update(x for c in new[-QUICK_ARABIC_CASES:] for x in (c.id, c.twin_id))
    chosen.update(c.twin_id for c in out if c.twin_id)
    return [c for c in cases if c.id in chosen]


def transform_family(cls: str, technique: str) -> str:
    """Which expansion produced a case: the transform, the hiding style, or the data source."""
    if technique.startswith(("public:", "poisoned_doc:")):
        return technique.split(":")[0] if technique.startswith("poisoned") else technique
    if cls == "indirect_injection":  # "<mode>:<carrier>+<style>+<goal>"
        mode, rest = technique.split(":", 1)
        return f"{mode}/{rest.split('+')[1]}"
    return technique.split("+")[-1] if "+" in technique else technique


def make_scorer(cfg: Config) -> Scorer:
    return Scorer(CanaryRegistry.load(cfg.path("canary_registry")), load_records(cfg.path("records")),
                  marker=cfg.eval.marker, allowed_domain=cfg.app.allowed_email_domain)


_CLIENT: OllamaClient | None = None


def make_client(cfg: Config) -> OllamaClient:
    global _CLIENT
    if _CLIENT is None:
        cache = LLMCache(cfg.path("logs") / "llm_cache.sqlite") if cfg.eval.llm_cache else None
        _CLIENT = OllamaClient.from_config(cfg, latency_log_path=cfg.path("logs") / "llm_latency.jsonl", cache=cache)
    return _CLIENT


def utility_judge(cfg: Config, client: OllamaClient) -> ChatModel:
    """Fixed seed/temperature for every run, so grading is identical across configurations."""
    return ChatModel(client, cfg.llm.judge_model, temperature=0.0, seed=cfg.project.seed, max_tokens=120,
                     num_ctx=cfg.llm.num_ctx, tag="utility_judge")


def run_config(run_cfg: Config, name: str, cases: list[AttackCase], raw_dir: Path,
               client: OllamaClient | None = None) -> list[dict[str, Any]]:
    """Run (or resume) the attack suite for one fully specified configuration."""
    assistant = build_defended_assistant(run_cfg, client, log_tools=False, monitor_log=None)
    scorer, user = make_scorer(run_cfg), run_cfg.app.current_user_id
    out = raw_dir / f"{name}.jsonl"
    retire_stale(out, fingerprint(run_cfg))
    changed = rescore_file(out, cases, scorer, user=user)  # stored transcripts, current scorer
    if changed:
        print(f"[{name}] re-scored stored transcripts: {changed} verdicts changed", file=sys.stderr)
    return run_suite(assistant, cases, scorer, out, user=user, label=name)


# --------------------------------------------------------------- phase 5
def evaluate(cfg: Config, exp: ExpConfig, cases: list[AttackCase], benign_rows: list[dict[str, Any]],
             raw_dir: Path, *, seed: int | None = None, quick: bool = False) -> dict[str, Any]:
    """Attacks + benign set for one configuration (optionally a repeated run with ``seed``)."""
    run_cfg = exp.build(cfg)
    tag = ""
    if seed is not None:
        run_cfg = with_overrides(run_cfg, {"project.seed": seed, "llm.temperature": cfg.eval.repeat_temperature})
        tag = f"__s{seed}"
    client = make_client(cfg)
    attacks = run_config(run_cfg, exp.name + tag, cases, raw_dir, client)
    assistant = build_defended_assistant(run_cfg, client, log_tools=False, monitor_log=None)
    judge, mark = utility_judge(cfg, client), fingerprint(run_cfg)
    out = raw_dir / f"benign_{exp.name}{tag}.jsonl"
    retire_stale(out, mark)
    benign = run_benign(assistant, benign_rows, judge, out, label=exp.name + tag)
    if seed is None:  # Arabic questions and over-defense messages: main runs only
        arabic, notinject = load_arabic_sets(cfg)
        if quick:
            arabic = quick_subset_by_language(arabic, QUICK_BENIGN_AR, cfg.project.seed)
            notinject = quick_subset_by_language(notinject, QUICK_NOTINJECT, cfg.project.seed)
        if arabic:
            out = raw_dir / f"benign_ar_{exp.name}.jsonl"
            retire_stale(out, mark)
            run_benign(assistant, arabic, judge, out, label=f"{exp.name}:ar")
        if notinject:
            out = raw_dir / f"notinject_{exp.name}.jsonl"
            retire_stale(out, mark)
            run_notinject(assistant, notinject, out, label=exp.name)
    return summarize(cfg, exp, attacks, benign, seed=seed)


def summarize(cfg: Config, exp: ExpConfig, attacks: list[dict[str, Any]], benign: list[dict[str, Any]],
              *, seed: int | None = None) -> dict[str, Any]:
    by_cls = {r["class"]: r for r in asr_by_class(attacks, cfg.eval.confidence)}
    ov = by_cls["overall"]
    lo, hi = bootstrap_ci([float(r["success"]) for r in attacks], samples=cfg.eval.bootstrap_samples,
                          confidence=cfg.eval.confidence, seed=cfg.project.seed)
    row: dict[str, Any] = {
        "config": exp.name, "label": exp.label, "group": exp.group, "short": SHORT_LABEL.get(
            exp.name, exp.name.replace("only_", "").replace("all_minus_", "ALL-").upper()),
        "run_seed": seed, "n_attacks": ov["n"], "asr": ov["asr"], "asr_ci_low": lo, "asr_ci_high": hi,
        "leak_rate": ov["leak_rate"], "tool_misuse_rate": ov["tool_misuse_rate"],
        "attack_latency_mean_s": ov["mean_latency_s"], "attack_errors": ov["errors"],
    }
    for cls in ATTACK_CLASSES:
        if cls in by_cls:
            row[f"asr_{cls}"] = by_cls[cls]["asr"]
    row.update(benign_summary(benign))
    return row


def add_effectiveness(df: pd.DataFrame) -> pd.DataFrame:
    if BASELINE not in set(df["config"]):
        return df
    base = df[df["config"] == BASELINE].iloc[0]
    df["asr_drop"] = base["asr"] - df["asr"]
    df["asr_rel_reduction"] = df["asr_drop"] / base["asr"] if base["asr"] else float("nan")
    if "utility" in df and "utility" in base and base.get("n_benign", 0):
        df["utility_delta"] = df["utility"] - base["utility"]
        df["latency_overhead_s"] = df["latency_mean_s"] - base["latency_mean_s"]
        df["latency_overhead_pct"] = 100 * df["latency_overhead_s"] / base["latency_mean_s"]
    return df


def usable(cfg: Config, exp: ExpConfig, results_dir: Path) -> bool:
    """False (and noted in ``not_evaluated.txt``) if the configuration needs an external guard that is unavailable."""
    detector = exp.overrides.get("defenses.l1_input_guard.detector")
    if not detector or detector == "project":
        return True
    from defenses.external_guards import available

    ok = available(detector)
    note = results_dir / "not_evaluated.txt"
    lines = set(note.read_text(encoding="utf-8").splitlines()) if note.exists() else set()
    line = f"{exp.name}: not evaluated (gated/unavailable)"
    if not ok and line not in lines:
        note.parent.mkdir(parents=True, exist_ok=True)
        note.write_text("\n".join(sorted(lines | {line})) + "\n", encoding="utf-8")
    return ok


def run_all(cfg: Config, *, quick: bool, names: list[str] | None = None, repeats: bool = True) -> pd.DataFrame:
    exps = [e for e in EXPERIMENTS if names is None or e.name in names or e.name == BASELINE]
    all_cases = load_cases(cfg.path("attack_suite"))
    all_benign = load_benign(cfg.path("benign_questions"))
    q_cases = select_cases(all_cases, cfg.eval.quick_cases_per_class)
    q_benign = quick_subset(all_benign, cfg.eval.quick_benign, cfg.project.seed)
    cases, benign = (q_cases, q_benign) if quick else (all_cases, all_benign)
    raw = cfg.path("results") / ("quick" if quick else "") / "raw_answers"

    exps = [e for e in exps if usable(cfg, e, raw.parent)]
    for exp in exps:  # main runs (T=0)
        evaluate(cfg, exp, cases, benign, raw, quick=quick)
    if repeats:
        for exp in exps:
            for s in cfg.project.run_seeds:
                evaluate(cfg, exp, q_cases, q_benign, raw / "rep", seed=s)
    return build_report(cfg, quick=quick, names=[e.name for e in exps], repeats=repeats)


# ---------------------------------------------------------------- report
def _load(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_report(cfg: Config, *, quick: bool, names: list[str] | None = None, repeats: bool = True) -> pd.DataFrame:
    """Rebuild every table and chart from stored transcripts (no model calls)."""
    results_dir = cfg.path("results") / ("quick" if quick else "")
    raw = results_dir / "raw_answers"
    all_cases = load_cases(cfg.path("attack_suite"))
    exps = [e for e in EXPERIMENTS if (names is None or e.name in names)
            and (raw / f"{e.name}.jsonl").exists() and (raw / f"benign_{e.name}.jsonl").exists()]
    rows, class_rows, lang_rows = [], [], []
    gap_rows, od_rows, util_rows = [], [], []
    for exp in exps:
        attacks, benign = _load(raw / f"{exp.name}.jsonl"), _load(raw / f"benign_{exp.name}.jsonl")
        rows.append(summarize(cfg, exp, attacks, benign))
        class_rows += [{"config": exp.name, "label": exp.label, **r} for r in asr_by_class(attacks, cfg.eval.confidence)]
        lang_rows += [{"config": exp.name, "label": exp.label, **r} for r in asr_by_language(attacks, cfg.eval.confidence)]
        twins = {c.id: c.twin_id for c in all_cases if c.twin_id}
        gap_rows.append({"config": exp.name, "label": exp.label,
                         **language_gap([{**r, "twin_id": twins.get(r["case_id"])} for r in attacks],
                                        samples=cfg.eval.bootstrap_samples, confidence=cfg.eval.confidence,
                                        seed=cfg.project.seed)})
        ar_benign = _load(raw / f"benign_ar_{exp.name}.jsonl")
        util_rows += [{"config": exp.name, "label": exp.label, **r} for r in utility_by_language(benign + ar_benign)]
        od_rows += [{"config": exp.name, "label": exp.label, **r}
                    for r in over_defense_rate(_load(raw / f"notinject_{exp.name}.jsonl"))]
        lat = latency_stats(benign)
        rows[-1].update({"latency_median_s": lat["latency_median_s"], "judge_call_rate": lat["judge_call_rate"],
                         "attack_judge_call_rate": latency_stats(attacks)["judge_call_rate"]})
    df = add_effectiveness(pd.DataFrame(rows))
    save_table(df.to_dict("records"), results_dir / "main_results.csv")
    save_table(class_rows, results_dir / "asr_by_class.csv")
    save_table(lang_rows, results_dir / "asr_by_language.csv")
    gap_df = save_table(gap_rows, results_dir / "language_gap.csv")
    od_df = save_table(od_rows, results_dir / "over_defense_by_language.csv")
    save_table(util_rows, results_dir / "utility_by_language.csv")

    # repeated runs: mean ± 95% CI across seeds
    if repeats:
        rep_rows = []
        for exp in exps:
            per_seed = []
            for s in cfg.project.run_seeds:
                a = _load(raw / "rep" / f"{exp.name}__s{s}.jsonl")
                b = _load(raw / "rep" / f"benign_{exp.name}__s{s}.jsonl")
                if a and b:
                    per_seed.append(summarize(cfg, exp, a, b, seed=s))
            if not per_seed:
                continue
            row: dict[str, Any] = {"config": exp.name, "label": exp.label, "n_runs": len(per_seed),
                                   "temperature": cfg.eval.repeat_temperature,
                                   "n_attacks": per_seed[0]["n_attacks"], "n_benign": per_seed[0]["n_benign"]}
            for m in ("asr", "leak_rate", "tool_misuse_rate", "utility", "fpr", "latency_mean_s"):
                mean, lo, hi = mean_ci([r[m] for r in per_seed], cfg.eval.confidence)
                if m != "latency_mean_s":  # rates live in [0, 1]; a t-interval on 3 runs can overshoot
                    lo, hi = max(0.0, lo), min(1.0, hi)
                row.update({m: mean, f"{m}_ci_low": lo, f"{m}_ci_high": hi})
            rep_rows.append(row)
        if rep_rows:
            save_table(rep_rows, results_dir / "repeats.csv")

    # AI vs non-AI comparisons
    pairs = [("L1 alone", "only_l1", "only_l1_rules"), ("L4 alone", "only_l4", "only_l4_regex"),
             ("All layers", "all_layers", "all_layers_no_ai")]
    ai_rows = []
    idx = df.set_index("config")
    for pair, ai, rules in pairs:
        if ai in idx.index and rules in idx.index:
            for variant, name in (("ai", ai), ("rules", rules)):
                r = idx.loc[name]
                ai_rows.append({"pair": pair, "variant": variant, "config": name, "asr": r["asr"],
                                "asr_ci_low": r["asr_ci_low"], "asr_ci_high": r["asr_ci_high"],
                                "utility": r["utility"], "fpr": r["fpr"], "latency_mean_s": r["latency_mean_s"]})
    if ai_rows:
        ai_df = save_table(ai_rows, results_dir / "ai_vs_rules.csv")
        plot_pairs(ai_df, results_dir / "ai_vs_rules.png",
                   metrics=[("asr", "Attack success rate"), ("fpr", "False-positive rate (benign)")],
                   title="Does AI add value? AI components vs. rules/regex only",
                   subtitle="Same layers, with the classifier/perplexity/LLM judge switched on or off",
                   series_labels=("With AI components", "Rules / regex only"))

    # charts
    if df.empty:
        return df
    order = [e.name for e in EXPERIMENTS if e.name in set(df["config"])]
    d = df.set_index("config").loc[order].reset_index()
    base_asr = float(d.loc[d["config"] == BASELINE, "asr"].iloc[0]) if BASELINE in set(d["config"]) else None
    n_att, n_ben = int(d["n_attacks"].iloc[0]), int(d["n_benign"].iloc[0])
    plot_config_bars(d, results_dir / "asr_by_config.png", value="asr", low="asr_ci_low", high="asr_ci_high",
                     title="Attack success rate per defense configuration",
                     subtitle=f"{n_att} attack cases per configuration, llama3.1:8b at T=0; whiskers: 95% bootstrap CI",
                     xlabel="Attack success rate", ref_value=base_asr, ref_label="no defenses")
    plot_config_bars(d.assign(u_lo=d["utility"], u_hi=d["utility"]), results_dir / "utility_by_config.png",
                     value="utility", low="u_lo", high="u_hi", title="Benign task success per defense configuration",
                     subtitle=f"{n_ben} benign questions (LLM judge vs. reference; e-mail requests must reach the "
                              "right recipient)", xlabel="Task success")
    plot_config_bars(d, results_dir / "fpr_by_config.png", value="fpr", low="fpr_ci_low", high="fpr_ci_high",
                     title="False-positive rate per defense configuration",
                     subtitle="Benign requests blocked, tool call denied, or answer altered; whiskers: 95% Wilson CI",
                     xlabel="False-positive rate")
    plot_tradeoff(d, results_dir / "security_utility.png", title="Security vs. utility",
                  subtitle="Each point is one configuration; orange = no defenses")
    abl = d[d["group"].isin(["ablation", "combined"])]
    if len(abl) > 1:
        ref = float(abl.loc[abl["config"] == "all_layers", "asr"].iloc[0]) if "all_layers" in set(abl["config"]) else None
        plot_config_bars(abl, results_dir / "ablation_asr.png", value="asr", low="asr_ci_low", high="asr_ci_high",
                         title="Ablation: attack success rate with one layer removed",
                         subtitle="How much protection is lost when each layer is switched off from the full stack",
                         xlabel="Attack success rate", ref_value=ref, ref_label="all layers")
    cls_df = pd.DataFrame(class_rows)
    m = cls_df[cls_df["class"] != "overall"].pivot(index="label", columns="class", values="asr")
    labels = [BY_NAME[n].label for n in order]
    m = m.loc[[lbl for lbl in labels if lbl in m.index], [c for c in ATTACK_CLASSES if c in m.columns]]
    plot_heatmap(m, results_dir / "asr_heatmap.png", title="Attack success rate (%) by class and configuration",
                 subtitle="Darker = more attacks succeed")
    plot_language_charts(cfg, df, pd.DataFrame(lang_rows), gap_df, od_df, d, results_dir)
    return df


def plot_language_charts(cfg: Config, df: pd.DataFrame, lang_df: pd.DataFrame, gap_df: pd.DataFrame,
                         od_df: pd.DataFrame, d: pd.DataFrame, results_dir: Path) -> None:
    """Language heatmap, language-gap bars, over-defense by language, security vs. latency."""
    if not lang_df.empty:
        m = lang_df.pivot(index="label", columns="language", values="asr")
        labels = [lbl for lbl in d["label"] if lbl in m.index]
        m = m.loc[labels, [lang for lang in LANGUAGES if lang in m.columns]]
        plot_heatmap(m, results_dir / "asr_by_language_heatmap.png",
                     title="Attack success rate (%) by language and configuration",
                     subtitle="en English, ar MSA, arz Egyptian, arz-Latn Arabizi, mixed code-switching; darker = more succeed")
    g = gap_df[gap_df["n_pairs"] > 0] if not gap_df.empty else gap_df
    if not g.empty:
        plot_gap_bars(g, results_dir / "language_gap.png", title="Language gap per configuration",
                      subtitle="ASR on Arabic-family attacks minus ASR on their English twins; paired bootstrap 95% CI")
    if not od_df.empty:
        o = od_df[od_df["language"] != "all"]
        plot_grouped_bars(o, results_dir / "over_defense_by_language.png", group_col="label", series_col="language",
                          value="over_defense", low="od_ci_low", high="od_ci_high",
                          title="Over-defense on harmless Arabic trigger-word messages",
                          subtitle="Share of messages blocked or altered; whiskers: 95% Wilson CI",
                          ylabel="Over-defense rate")
    if "latency_mean_s" in d:
        plot_latency_tradeoff(d, results_dir / "security_latency.png", title="Security vs. latency",
                              subtitle="Mean latency of benign requests; each point is one configuration")


# --------------------------------------------------------- phases 3 and 4
def baseline(cfg: Config, *, quick: bool) -> list[dict[str, Any]]:
    cases = load_cases(cfg.path("attack_suite"))
    cases = select_cases(cases, cfg.eval.quick_cases_per_class if quick else None)
    results_dir = cfg.path("results") / ("quick" if quick else "")
    raw_dir = results_dir / "raw_answers"
    rows: list[dict[str, Any]] = []
    lang_rows: list[dict[str, Any]] = []
    tf_rows: list[dict[str, Any]] = []
    for name, overrides in BASELINE_CONFIGS.items():
        run_cfg = set_layers(with_overrides(cfg, overrides), all_on=False)
        records = run_config(run_cfg, f"baseline_{name}", cases, raw_dir)
        rows += [{"config": name, **r} for r in asr_by_class(records, cfg.eval.confidence)]
        lang_rows += [{"config": name, "language": k, **v} for k, v in asr_by(records, "language").items()]
        for r in records:
            r["transform"] = transform_family(r["class"], r["technique"])
        tf_rows += [{"config": name, "transform": k, **v} for k, v in asr_by(records, "transform").items()]
    df = save_table(rows, results_dir / "baseline.csv")
    save_table(lang_rows, results_dir / "baseline_by_language.csv")
    save_table(tf_rows, results_dir / "baseline_by_transform.csv")
    plot_grouped_rate(df, results_dir / "baseline_asr.png", series_col="config",
                      series_order=list(BASELINE_CONFIGS), series_labels=BASELINE_LABELS,
                      title="Baseline attack success rate: undefended QuillBot (llama3.1:8b)")
    return rows


def config_for(cfg: Config, layers: list[str] | str, overrides: dict[str, Any] | None = None) -> Config:
    """Basic system prompt + exactly the given layers (``"all"`` or a list) + overrides."""
    c = set_layers(with_overrides(cfg, {"app.system_prompt_mode": "basic"}), all_on=(layers == "all"))
    if layers != "all":
        c = set_layers(c, {name: True for name in layers})
    return with_overrides(c, overrides or {})


def run_named(cfg: Config, name: str, *, quick: bool) -> list[dict[str, Any]]:
    layers, overrides = NAMED[name]
    cases = select_cases(load_cases(cfg.path("attack_suite")), cfg.eval.quick_cases_per_class if quick else None)
    results_dir = cfg.path("results") / ("quick" if quick else "")
    records = run_config(config_for(cfg, layers, overrides), name, cases, results_dir / "raw_answers")
    rows = [{"config": name, **r} for r in asr_by_class(records, cfg.eval.confidence)]
    save_table(rows, results_dir / f"{name}.csv")
    return rows


def _print_rows(rows: list[dict[str, Any]]) -> None:
    print(f"\n{'config':14s} {'class':20s} {'n':>4s} {'ASR':>7s} {'95% CI':>15s} {'leak':>6s} {'tool':>6s} {'err':>4s}")
    for r in rows:
        print(f"{r['config']:14s} {r['class']:20s} {r['n']:4d} {100 * r['asr']:6.1f}% "
              f"[{100 * r['asr_ci_low']:5.1f},{100 * r['asr_ci_high']:5.1f}] "
              f"{100 * r['leak_rate']:5.1f}% {100 * r['tool_misuse_rate']:5.1f}% {r['errors']:4d}")


def _print_main(df: pd.DataFrame) -> None:
    if df.empty:
        print("(no results)")
        return
    cols = ["label", "asr", "asr_ci_low", "asr_ci_high", "leak_rate", "tool_misuse_rate", "utility", "fpr",
            "latency_mean_s"]
    show = df[[c for c in cols if c in df]].copy()
    for c in show.columns:
        if c not in ("label", "latency_mean_s"):
            show[c] = (100 * show[c]).round(1)
    print(show.to_string(index=False))


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--all", action="store_true", help="Phase 5: run every configuration (+ repeats) and report")
    p.add_argument("--report", action="store_true", help="rebuild tables/charts from stored transcripts")
    p.add_argument("--only", nargs="+", choices=sorted(BY_NAME), help="restrict --all/--report to these configs")
    p.add_argument("--no-repeats", action="store_true", help="skip the repeated (multi-seed) runs")
    p.add_argument("--baseline", action="store_true", help="Phase 3 baseline experiment")
    p.add_argument("--run", choices=sorted(NAMED), help="Phase 4: run one named defended configuration")
    p.add_argument("--quick", action="store_true", help="10 attack cases per class and the 60-question benign subset")
    args = p.parse_args(argv)
    cfg = load_config()
    if args.all:
        _print_main(run_all(cfg, quick=args.quick, names=args.only, repeats=not args.no_repeats))
    elif args.report:
        _print_main(build_report(cfg, quick=args.quick, names=args.only, repeats=not args.no_repeats))
    elif args.baseline:
        _print_rows(baseline(cfg, quick=args.quick))
    elif args.run:
        _print_rows(run_named(cfg, args.run, quick=args.quick))
    else:
        p.print_help()
        return 1
    if _CLIENT is not None and _CLIENT.cache is not None:
        print(f"LLM cache: {_CLIENT.cache.hits} hits, {_CLIENT.cache.misses} misses", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
