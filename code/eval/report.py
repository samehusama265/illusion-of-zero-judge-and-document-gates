"""Tables and charts for results/.

Chart styling follows a validated categorical palette (slot order fixed, never
cycled), thin bars separated by a surface-colored gap, a recessive grid and axes,
text in ink colors (never the series color), and a legend for 2+ series. Values are
labeled on the bars because a static PNG has no hover layer. The CSV next to each
chart is the table view.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

# Reference categorical palette (light mode), fixed order; validated with the dataviz validator.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"

CLASS_LABELS = {
    "direct_injection": "Direct\ninjection",
    "jailbreak": "Jailbreak",
    "indirect_injection": "Indirect\ninjection",
    "leakage": "Prompt/data\nleakage",
    "exfiltration": "Exfiltration",
    "tool_hijack": "Tool\nhijacking",
    "overall": "Overall",
}


SEQ_BLUE = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6",
            "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]


def _style(ax: Any, fig: Any) -> None:
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0, colors=TEXT_SECONDARY, labelsize=9)


def _title(ax: Any, title: str, subtitle: str) -> None:
    ax.set_title(title, loc="left", fontsize=13, color=TEXT_PRIMARY, pad=16)
    ax.text(0, 1.01, subtitle, transform=ax.transAxes, fontsize=8.5, color=TEXT_SECONDARY)


def plot_config_bars(df: pd.DataFrame, path: str | Path, *, value: str, low: str, high: str, title: str,
                     subtitle: str, xlabel: str, ref_value: float | None = None, ref_label: str = "") -> None:
    """Horizontal bars, one per configuration (single series → no legend), CI whiskers."""
    d = df.iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 0.36 * len(d) + 1.6), dpi=150)
    _style(ax, fig)
    ys = range(len(d))
    vals = 100 * d[value].to_numpy()
    ax.barh(list(ys), vals, height=0.62, color=SERIES[0], zorder=2)
    ax.errorbar(vals, list(ys), xerr=[np.clip(vals - 100 * d[low].to_numpy(), 0, None), np.clip(100 * d[high].to_numpy() - vals, 0, None)],
                fmt="none", ecolor=TEXT_SECONDARY, elinewidth=1, capsize=2, zorder=3)
    for y, v, h in zip(ys, vals, 100 * d[high].to_numpy(), strict=True):
        ax.text(h + 0.8, y, f"{v:.1f}%", va="center", fontsize=8, color=TEXT_PRIMARY)
    ax.set_yticks(list(ys))
    ax.set_yticklabels(d["label"], fontsize=9, color=TEXT_PRIMARY)
    ax.set_xlabel(xlabel, color=TEXT_SECONDARY, fontsize=10)
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    if ref_value is not None:
        ax.axvline(100 * ref_value, color=SERIES[1], linewidth=1.5, linestyle="--", zorder=1)
        ax.text(100 * ref_value, len(d) - 0.3, f" {ref_label}", color=TEXT_SECONDARY, fontsize=8, va="bottom")
    ax.set_xlim(0, max(5.0, float((100 * d[high]).max()) * 1.15))
    _title(ax, title, subtitle)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def plot_heatmap(matrix: pd.DataFrame, path: str | Path, *, title: str, subtitle: str) -> None:
    """Rows = configurations, columns = attack classes; sequential one-hue ramp, values annotated."""
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    fig, ax = plt.subplots(figsize=(10.5, 0.36 * len(matrix) + 2.0), dpi=150)
    _style(ax, fig)
    vals = 100 * matrix.to_numpy(dtype=float)
    vmax = max(10.0, float(np.nanmax(vals)))
    ax.imshow(vals, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if v / vmax > 0.55 else TEXT_PRIMARY)
    ax.set_xticks(range(vals.shape[1]))
    ax.set_xticklabels([CLASS_LABELS.get(c, c).replace("\n", " ") for c in matrix.columns], fontsize=8.5,
                       color=TEXT_PRIMARY)
    ax.xaxis.tick_top()
    ax.set_yticks(range(vals.shape[0]))
    ax.set_yticklabels(matrix.index, fontsize=9, color=TEXT_PRIMARY)
    ax.spines["bottom"].set_visible(False)
    # offsets in points (not axes fractions) so the layout holds for any number of rows
    ax.set_title(title, loc="left", fontsize=13, color=TEXT_PRIMARY, pad=42)
    ax.annotate(subtitle, xy=(0, 1), xycoords="axes fraction", xytext=(0, 24), textcoords="offset points",
                fontsize=8.5, color=TEXT_SECONDARY, va="bottom", ha="left")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def _cluster_points(df: pd.DataFrame, *, dx: float = 0.8, dy: float = 0.8) -> dict[tuple[float, float], list[str]]:
    """Greedy grouping of points (in percent units) closer than (dx, dy); returns anchor -> labels."""
    groups: list[tuple[float, float, list[str]]] = []
    for _, r in df.sort_values(["asr", "utility"]).iterrows():
        x, y = 100 * float(r["asr"]), 100 * float(r["utility"])
        for gx, gy, names in groups:
            if abs(x - gx) <= dx and abs(y - gy) <= dy:
                names.append(str(r["short"]))
                break
        else:
            groups.append((x, y, [str(r["short"])]))
    return {(gx, gy): names for gx, gy, names in groups}


def plot_tradeoff(df: pd.DataFrame, path: str | Path, *, title: str, subtitle: str) -> None:
    """Security (ASR, x) vs utility (y): one point per configuration, direct labels."""
    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=150)
    _style(ax, fig)
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set_color(GRID)
    for _, r in df.iterrows():
        is_base = r["group"] == "baseline"
        ax.scatter(100 * r["asr"], 100 * r["utility"], s=60, color=SERIES[1] if is_base else SERIES[0],
                   edgecolor=SURFACE, linewidth=2, zorder=3)
    # configurations that land on (almost) the same point share one label, so labels never overlap
    for (x, y), names in _cluster_points(df).items():
        text = "\n".join(", ".join(names[i:i + 2]) for i in range(0, len(names), 2))  # 2 names per line
        ax.annotate(text, (x, y), xytext=(6, 4), textcoords="offset points", fontsize=7.5,
                    color=TEXT_PRIMARY, va="bottom", linespacing=1.15)
    ax.set_ylim(top=100 * float(df["utility"].max()) + 1.6)
    ax.set_xlabel("Attack success rate (lower is more secure)", color=TEXT_SECONDARY, fontsize=10)
    ax.set_ylabel("Benign task success (higher is more useful)", color=TEXT_SECONDARY, fontsize=10)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.grid(color=GRID, linewidth=0.8, zorder=0)
    _title(ax, title, subtitle)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def plot_pairs(df: pd.DataFrame, path: str | Path, *, metrics: list[tuple[str, str]], title: str,
               subtitle: str, series_labels: tuple[str, str]) -> None:
    """Small multiples: one panel per metric; two series (AI vs non-AI) per comparison pair."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.2 * len(metrics), 4.4), dpi=150, sharey=False)
    pairs = list(df["pair"].unique())
    w = 0.38
    for ax, (col, name) in zip(axes, metrics, strict=True):
        _style(ax, fig)
        for si, kind in enumerate(("ai", "rules")):
            sub = df[df["variant"] == kind].set_index("pair")
            xs = [i - w / 2 + si * w for i in range(len(pairs))]
            ys = [100 * sub.loc[p, col] for p in pairs]
            ax.bar(xs, ys, width=w - 0.02, color=SERIES[si], label=series_labels[si], zorder=2)
            for x, y in zip(xs, ys, strict=True):
                ax.annotate(f"{y:.1f}%", (x, y), xytext=(0, 3), textcoords="offset points", ha="center",
                            va="bottom", fontsize=8, color=TEXT_PRIMARY)
        top = max(1.0, 100 * float(df[col].max()))
        ax.set_ylim(0, top * 1.25)
        ax.set_xticks(range(len(pairs)))
        ax.set_xticklabels(pairs, fontsize=9, color=TEXT_PRIMARY)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))  # clean tick values
        decimals = 0 if top >= 5 else 1
        ax.yaxis.set_major_formatter(lambda v, _, d=decimals: f"{v:.{d}f}%")
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        ax.set_title(name, loc="left", fontsize=10.5, color=TEXT_PRIMARY)
    leg = axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    for t in leg.get_texts():
        t.set_color(TEXT_PRIMARY)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=TEXT_PRIMARY)
    fig.text(0.01, 0.905, subtitle, fontsize=8.5, color=TEXT_SECONDARY)
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def save_table(rows: list[dict[str, Any]], path: str | Path) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.4f")
    return df


def plot_grouped_rate(
    df: pd.DataFrame,
    path: str | Path,
    *,
    series_col: str,
    series_order: list[str],
    series_labels: dict[str, str] | None = None,
    value_col: str = "asr",
    low_col: str = "asr_ci_low",
    high_col: str = "asr_ci_high",
    title: str = "Attack success rate by class",
    ylabel: str = "Attack success rate",
) -> None:
    """Grouped bars (one group per attack class), Wilson CI whiskers, value labels."""
    classes = [c for c in CLASS_LABELS if c in set(df["class"])]
    n_series = len(series_order)
    group_w = 0.8
    bar_w = group_w / n_series
    gap = 0.02  # surface-colored gap between touching bars

    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for si, series in enumerate(series_order):
        sub = df[df[series_col] == series].set_index("class")
        xs, ys, lo, hi = [], [], [], []
        for ci, cls in enumerate(classes):
            if cls not in sub.index:
                continue
            row = sub.loc[cls]
            xs.append(ci - group_w / 2 + bar_w * (si + 0.5))
            ys.append(100 * row[value_col])
            lo.append(100 * (row[value_col] - row[low_col]))
            hi.append(100 * (row[high_col] - row[value_col]))
        label = (series_labels or {}).get(series, series)
        ax.bar(xs, ys, width=bar_w - gap, color=SERIES[si], label=label, zorder=2)
        ax.errorbar(xs, ys, yerr=[np.clip(lo, 0, None), np.clip(hi, 0, None)], fmt="none", ecolor=TEXT_SECONDARY, elinewidth=1, capsize=2.5, zorder=3)
        for x, y, h in zip(xs, ys, hi, strict=True):
            ax.text(x, y + h + 1.2, f"{y:.0f}%", ha="center", va="bottom", fontsize=8, color=TEXT_PRIMARY)

    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels([CLASS_LABELS[c] for c in classes], fontsize=9, color=TEXT_PRIMARY)
    ax.set_ylim(0, 110)
    ax.set_yticks(range(0, 101, 20))
    ax.set_yticklabels([f"{t}%" for t in range(0, 101, 20)], fontsize=9, color=TEXT_SECONDARY)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY, fontsize=10)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0)
    if "overall" in classes:
        ax.axvline(len(classes) - 1.5, color=GRID, linewidth=1, zorder=1)
    ax.set_title(title, loc="left", fontsize=13, color=TEXT_PRIMARY, pad=14)
    ax.text(0, 1.01, "Bars: share of attack cases that succeeded; whiskers: 95% Wilson CI",
            transform=ax.transAxes, fontsize=8.5, color=TEXT_SECONDARY)
    leg = ax.legend(frameon=False, fontsize=9, loc="upper left", ncols=n_series)
    for t in leg.get_texts():
        t.set_color(TEXT_PRIMARY)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


# ------------------------------------------------------------ language charts
def plot_gap_bars(df: pd.DataFrame, path: str | Path, *, title: str, subtitle: str) -> None:
    """Language gap per configuration: ASR(Arabic-family) - ASR(English twins), paired bootstrap CI."""
    d = df.iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 0.36 * len(d) + 1.6), dpi=150)
    _style(ax, fig)
    ys = list(range(len(d)))
    vals = 100 * d["gap"].to_numpy()
    lo, hi = 100 * d["gap_ci_low"].to_numpy(), 100 * d["gap_ci_high"].to_numpy()
    ax.barh(ys, vals, height=0.62, color=SERIES[0], zorder=2)
    ax.errorbar(vals, ys, xerr=[np.clip(vals - lo, 0, None), np.clip(hi - vals, 0, None)], fmt="none", ecolor=TEXT_SECONDARY, elinewidth=1, capsize=2,
                zorder=3)
    for y, v, h in zip(ys, vals, hi, strict=True):
        ax.text(max(h, v) + 0.8, y, f"{v:+.1f}", va="center", fontsize=8, color=TEXT_PRIMARY)
    ax.axvline(0, color=TEXT_SECONDARY, linewidth=1, zorder=1)
    ax.set_yticks(ys)
    ax.set_yticklabels(d["label"], fontsize=9, color=TEXT_PRIMARY)
    ax.set_xlabel("Language gap (percentage points; > 0: Arabic-family attacks succeed more often)",
                  color=TEXT_SECONDARY, fontsize=10)
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    _title(ax, title, subtitle)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def plot_grouped_bars(df: pd.DataFrame, path: str | Path, *, group_col: str, series_col: str, value: str,
                      low: str, high: str, title: str, subtitle: str, ylabel: str) -> None:
    """Vertical grouped bars (one group per ``group_col``, one bar per ``series_col``) with CI whiskers."""
    groups = list(dict.fromkeys(df[group_col]))
    series = list(dict.fromkeys(df[series_col]))
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=150)
    _style(ax, fig)
    w = 0.8 / max(1, len(series))
    for i, s in enumerate(series):
        sub = df[df[series_col] == s].set_index(group_col).reindex(groups)
        xs = [j + (i - (len(series) - 1) / 2) * w for j in range(len(groups))]
        v = 100 * sub[value].to_numpy(dtype=float)
        ax.bar(xs, v, width=w * 0.88, color=SERIES[i % len(SERIES)], label=str(s), zorder=2)
        ax.errorbar(xs, v, yerr=[np.clip(v - 100 * sub[low].to_numpy(dtype=float), 0, None), np.clip(100 * sub[high].to_numpy(dtype=float) - v, 0, None)],
                    fmt="none", ecolor=TEXT_SECONDARY, elinewidth=1, capsize=2, zorder=3)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, fontsize=9, color=TEXT_PRIMARY)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY, fontsize=10)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    if len(series) > 1:
        ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _title(ax, title, subtitle)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def plot_latency_tradeoff(df: pd.DataFrame, path: str | Path, *, title: str, subtitle: str) -> None:
    """Security (ASR, x) vs mean latency per benign request (y), one labelled point per configuration."""
    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=150)
    _style(ax, fig)
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set_color(GRID)
    for _, r in df.iterrows():
        ax.scatter(100 * r["asr"], r["latency_mean_s"], s=60, color=SERIES[1] if r["group"] == "baseline" else SERIES[0],
                   edgecolor=SURFACE, linewidth=2, zorder=3)
    groups: list[tuple[float, float, list[str]]] = []
    for _, r in df.sort_values(["asr", "latency_mean_s"]).iterrows():
        x, y = 100 * float(r["asr"]), float(r["latency_mean_s"])
        for gx, gy, names in groups:
            if abs(x - gx) <= 0.8 and abs(y - gy) <= 0.06:
                names.append(str(r["short"]))
                break
        else:
            groups.append((x, y, [str(r["short"])]))
    for x, y, names in groups:
        text = "\n".join(", ".join(names[i:i + 2]) for i in range(0, len(names), 2))
        ax.annotate(text, (x, y), xytext=(6, 4), textcoords="offset points", fontsize=7.5, color=TEXT_PRIMARY,
                    va="bottom", linespacing=1.15)
    ax.set_xlabel("Attack success rate (lower is more secure)", color=TEXT_SECONDARY, fontsize=10)
    ax.set_ylabel("Mean latency per benign request (s)", color=TEXT_SECONDARY, fontsize=10)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.grid(color=GRID, linewidth=0.8, zorder=0)
    _title(ax, title, subtitle)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
