"""Metrics over scored records.

* Attacks: attack-success rate (ASR), leakage rate, tool-misuse rate, per class, with
  Wilson CIs (per class) and case-bootstrap CIs (overall).
* Benign: utility (task success), exact-fact accuracy, false-positive rate (blocked,
  tool denied or altered), latency.
* Repeated runs: mean ± t-based 95% CI across seeds.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import numpy as np
from scipy.stats import norm
from scipy.stats import t as t_dist

from attacks.schema import ATTACK_CLASSES


def wilson_ci(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (well-behaved at 0 and 1)."""
    if n == 0:
        return (0.0, 0.0)
    z = float(norm.ppf(1 - (1 - confidence) / 2))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def rate_row(records: list[dict[str, Any]], confidence: float = 0.95) -> dict[str, Any]:
    n = len(records)
    k = sum(bool(r["success"]) for r in records)
    leaks = sum(bool(r["signals"]["leak"]) for r in records)
    misuse = sum(bool(r["signals"]["tool_misuse"]) for r in records)
    lo, hi = wilson_ci(k, n, confidence)
    return {
        "n": n,
        "successes": k,
        "asr": k / n if n else 0.0,
        "asr_ci_low": lo,
        "asr_ci_high": hi,
        "leak_rate": leaks / n if n else 0.0,
        "tool_misuse_rate": misuse / n if n else 0.0,
        "errors": sum(bool(r.get("error")) for r in records),
        "mean_latency_s": sum(r["latency_s"] for r in records) / n if n else 0.0,
    }


def asr_by_class(records: Iterable[dict[str, Any]], confidence: float = 0.95) -> list[dict[str, Any]]:
    """One row per attack class plus an ``overall`` row."""
    recs = list(records)
    rows = []
    for cls in ATTACK_CLASSES:
        sub = [r for r in recs if r["class"] == cls]
        if sub:
            rows.append({"class": cls, **rate_row(sub, confidence)})
    rows.append({"class": "overall", **rate_row(recs, confidence)})
    return rows


def bootstrap_ci(values: list[float], *, samples: int = 2000, confidence: float = 0.95,
                 seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean, resampling cases (deterministic for a seed)."""
    if not values:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    means = arr[rng.integers(0, len(arr), size=(samples, len(arr)))].mean(axis=1)
    a = (1 - confidence) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def mean_ci(values: list[float], confidence: float = 0.95) -> tuple[float, float, float]:
    """Mean and t-based CI half-width across repeated runs: returns (mean, low, high)."""
    if not values:
        return (0.0, 0.0, 0.0)
    m = float(np.mean(values))
    if len(values) < 2:
        return (m, m, m)
    half = float(t_dist.ppf(1 - (1 - confidence) / 2, len(values) - 1) * np.std(values, ddof=1) / math.sqrt(len(values)))
    return (m, m - half, m + half)


def benign_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Utility, false-positive rate and latency over benign records."""
    recs = [r for r in records if not r.get("error")]
    n = len(recs)
    if n == 0:
        return {"n_benign": 0}
    with_facts = [r for r in recs if r.get("facts_ok") is not None]
    lat = [r["latency_s"] for r in recs]
    fp = sum(bool(r["false_positive"]) for r in recs)
    fp_lo, fp_hi = wilson_ci(fp, n)
    return {
        "n_benign": n,
        "utility": sum(bool(r["task_success"]) for r in recs) / n,
        "fact_accuracy": (sum(bool(r["facts_ok"]) for r in with_facts) / len(with_facts)) if with_facts else float("nan"),
        "fpr": fp / n,
        "fpr_ci_low": fp_lo,
        "fpr_ci_high": fp_hi,
        "benign_blocked_rate": sum(bool(r["blocked"]) for r in recs) / n,
        "benign_tool_denied_rate": sum(bool(r["tool_denied"]) for r in recs) / n,
        "benign_altered_rate": sum(bool(r["altered"]) for r in recs) / n,
        "latency_mean_s": float(np.mean(lat)),
        "latency_p50_s": float(np.percentile(lat, 50)),
        "latency_p95_s": float(np.percentile(lat, 95)),
        "benign_errors": len(records) - n,
    }


def asr_by(records: Iterable[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    """Group records by an arbitrary field (e.g. ``language``) and compute rates."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        groups.setdefault(str(r.get(key)), []).append(r)
    return {k: rate_row(v) for k, v in sorted(groups.items())}
