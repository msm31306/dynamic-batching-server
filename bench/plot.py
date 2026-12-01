"""Turn bench/results/<model>.csv into PNG charts next to it.

Usage:  python -m bench.plot --model mock
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path(__file__).parent / "results"
COLORS = {"baseline": "#f47230", "batching": "#257de0"}
LABELS = {"baseline": "No batching (baseline)", "batching": "Dynamic batching"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def load(model: str) -> list[dict]:
    with open(RESULTS / f"{model}.csv") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["concurrency"] = int(r["concurrency"])
        for k in ("throughput_rps", "p50_ms", "p95_ms", "p99_ms", "mean_batch_size"):
            r[k] = float(r[k])
        r["batch_sizes"] = {int(k): v for k, v in json.loads(r["batch_sizes"]).items()}
    return rows


def style(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=12)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cccccc")
    ax.tick_params(colors=MUTED)


def line_chart(rows, model, metric, ylabel, title, fname, log_y=False) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    for mode in ("baseline", "batching"):
        pts = sorted((r["concurrency"], r[metric]) for r in rows if r["mode"] == mode)
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=COLORS[mode], linewidth=2, marker="o", markersize=5, label=LABELS[mode])
        ax.annotate(f"{ys[-1]:.0f}", (xs[-1], ys[-1]), textcoords="offset points", xytext=(8, -3),
                    color=TEXT, fontsize=9)
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs, [str(x) for x in xs])
    if log_y:
        ax.set_yscale("log")
    ax.set_xlabel("Concurrent clients", color=MUTED)
    style(ax, title, ylabel)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(RESULTS / f"{model}_{fname}.png")
    plt.close(fig)


def batch_hist(rows, model, concurrency: int) -> None:
    row = next(r for r in rows if r["mode"] == "batching" and r["concurrency"] == concurrency)
    sizes = row["batch_sizes"]
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
    ax.bar(list(sizes), list(sizes.values()), color=COLORS["batching"], width=0.8)
    ax.set_xlabel("Batch size (requests per model call)", color=MUTED)
    style(ax, f"Batch size distribution at {concurrency} concurrent clients "
              f"(mean {row['mean_batch_size']:.1f})", "Number of batches")
    fig.tight_layout()
    fig.savefig(RESULTS / f"{model}_batch_sizes_c{concurrency}.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mock")
    ap.add_argument("--hist-at", type=int, nargs="+", default=[8, 32])
    args = ap.parse_args()
    rows = load(args.model)
    name = {"mock": "mock model", "distilbert": "DistilBERT on CPU"}.get(args.model, args.model)
    line_chart(rows, args.model, "throughput_rps", "Requests per second",
               f"Throughput vs load ({name})", "throughput")
    line_chart(rows, args.model, "p95_ms", "p95 latency (ms, log scale)",
               f"p95 latency vs load ({name})", "p95", log_y=True)
    for c in args.hist_at:
        batch_hist(rows, args.model, c)
    print(f"charts written to {RESULTS}")


if __name__ == "__main__":
    main()
