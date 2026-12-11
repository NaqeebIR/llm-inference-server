"""Plot one or more load_test.py result files side by side.

    python benchmarks/plot.py results/naive.json results/batched.json results/vllm.json -o results/benchmark.png

Left: throughput vs concurrency (higher is better).
Right: p95 latency vs concurrency (lower is better).
Two separate panels, each with its own single y-axis.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots in fixed order (validated: CVD-separable on white). Lines are
# also told apart by marker shape and a direct label, so color is never alone.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def load(paths: list[str]) -> list[dict]:
    return [json.loads(Path(p).read_text()) for p in paths]


def panel(ax, runs, key, title, ylabel):
    for i, run in enumerate(runs):
        xs = [r["concurrency"] for r in run["results"]]
        ys = [r[key] for r in run["results"]]
        color = SERIES[i % len(SERIES)]
        ax.plot(xs, ys, color=color, lw=2, marker=MARKERS[i % len(MARKERS)], ms=7,
                markeredgecolor="white", markeredgewidth=1.5, label=run["label"], zorder=3)
        if len(runs) <= 4 and ys and ys[-1] is not None:  # direct label at the line end
            ax.annotate(run["label"], (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=9, color=TEXT)
    ax.set_xscale("log", base=2)
    xs_all = sorted({r["concurrency"] for run in runs for r in run["results"]})
    ax.set_xticks(xs_all, [str(x) for x in xs_all])
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=10)
    ax.set_xlabel("Concurrent users", color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.tick_params(colors=MUTED, length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.margins(x=0.18)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("-o", "--out", default="results/benchmark.png")
    ap.add_argument("--title", default=None)
    a = ap.parse_args()
    runs = load(a.files)

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=150)
    panel(left, runs, "throughput_tok_s", "Throughput (higher is better)", "Generated tokens / second")
    panel(right, runs, "latency_p95_s", "p95 request latency (lower is better)", "Seconds")
    if len(runs) > 4:  # up to 4 lines are named at their ends instead
        left.legend(frameon=False, loc="upper left", fontsize=9, labelcolor=TEXT)
    if a.title:
        fig.suptitle(a.title, x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, facecolor="white")
    print("saved", a.out)


if __name__ == "__main__":
    main()
