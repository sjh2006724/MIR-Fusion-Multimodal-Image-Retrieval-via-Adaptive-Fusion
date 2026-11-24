"""Export publication-sized Pareto figures from existing measured reports."""

import argparse
import json
from pathlib import Path


def pareto(xs, ys):
    points, best = [], float("-inf")
    for x, y in sorted(zip(xs, ys, strict=True), key=lambda pair: (pair[0], -pair[1])):
        if y > best:
            points.append((x, y))
            best = y
    return list(zip(*points)) if points else ([], [])


def ann(plt, report):
    size = max(row["size"] for row in report["rows"])
    rows = [row for row in report["rows"] if row["size"] == size and "skipped" not in row]
    algorithms = ("Flat", "IVF-Flat", "HNSW", "IVF-PQ")
    colors = ("#183660", "#127793", "#28826b", "#a64a20")
    metrics = {"Per-query index latency (ms)": lambda row: row["timing"]["mean_ms"],
               "Serialized index size (MB)": lambda row: row["storage_bytes"] / 1e6}
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.7), sharey=True, constrained_layout=True)
    for ax, (name, get) in zip(axes, metrics.items(), strict=True):
        for algorithm, color in zip(algorithms, colors, strict=True):
            points = [row for row in rows if row["algorithm"] == algorithm]
            ax.scatter([get(row) for row in points], [row["ann_r10"] * 100 for row in points],
                       label=algorithm, s=34, color=color, alpha=.92, zorder=3)
        xs, ys = pareto([get(row) for row in rows], [row["ann_r10"] * 100 for row in rows])
        ax.plot(xs, ys, "--", color="#263642", alpha=.65, lw=1)
        ax.set(xlabel=name, xscale="log", ylim=(0, 104))
    axes[0].set_ylabel("ANN Recall@10 (%)")
    axes[1].legend(loc="lower right", frameon=False)
    fig.suptitle(f"Flickr30K retrieval · {size:,} gallery images · {report['sample_count']:,} queries", x=.02, ha="left")
    return fig


def router(plt, report):
    fig, ax = plt.subplots(figsize=(7.6, 4.4), constrained_layout=True)
    families = {"Fixed": ("#183660", "s"), "Rule": ("#127793", "D"), "Learned Base": ("#a64a20", "o"),
                "Learned Base+D": ("#28826b", "P"), "Oracle": ("#55585f", "^")}
    for family, (color, marker) in families.items():
        keys = [name for name in report["methods"] if name.startswith(family + "/") or name.startswith(family + " ")]
        if family == "Learned Base":
            keys = [key for key in keys if key.startswith("Learned Base/")]
        points = sorted({(report["methods"][key]["timing"]["mean_ms"], report["methods"][key]["mrr"]) for key in keys})
        if not points:
            continue
        xs, ys = zip(*points)
        ax.plot(xs, ys, marker=marker, ms=6, lw=1, label=family, color=color, alpha=.88)
    ax.set(xlabel="Measured average action latency (ms)", ylabel="Mean reciprocal rank")
    ax.legend(loc="lower right", frameon=False)
    fig.suptitle(f"Image-only routing · {report['sample_count']} held-out test queries", x=.03, ha="left")
    return fig


def reranking(plt, report):
    summary = report["summaries"]["test"]
    rows = summary["methods"]
    depths = report["config"]["depths"]
    selected = report.get("selected_fusion_weights", {})
    branches = {"CLIP + BLIP": ("CLIP+BLIP", "#183660", "o")}
    if "Hybrid" in rows:
        branches["Hybrid + BLIP"] = ("Hybrid+BLIP", "#127793", "s")
    if selected:
        branches["Hybrid + score fusion"] = ("Hybrid+Fusion", "#a64a20", "D")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), constrained_layout=True)
    for metric, title, ax in zip(("r1", "r10"), ("Recall@1 (%)", "Recall@10 (%)"), axes, strict=True):
        for baseline, color in (("CLIP", "#183660"), ("Hybrid", "#127793")):
            if baseline in rows:
                ax.axhline(100 * rows[baseline][metric], color=color, ls="--", lw=1, alpha=.46, label=baseline)
        for label, (method, color, marker) in branches.items():
            values = []
            for depth in depths:
                name = f"{method}@{depth}"
                if method == "Hybrid+Fusion" and str(depth) in selected:
                    name += f"/w={selected[str(depth)]:.2f}"
                if name in rows:
                    values.append((depth, 100 * rows[name][metric]))
            if values:
                xs, ys = zip(*values, strict=True)
                ax.plot(xs, ys, marker=marker, lw=1.5, color=color, label=label)
        ax.set(xlabel="Reranking candidates", ylabel=title, xticks=depths)
    axes[-1].legend(loc="best", frameon=False)
    fig.suptitle(f"BLIP · {report['protocol']} · {summary['sample_count']:,} paired test queries", x=.03, ha="left")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = json.loads(args.report.read_text(encoding="utf-8"))
    if args.output.exists():
        raise FileExistsError(args.output)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": .18})
    figure = {"ann": ann, "router-eval": router, "base": reranking}[report["kind"]](plt, report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180)
    plt.close(figure)
    print(f"Figure {args.output}", flush=True)


if __name__ == "__main__":
    main()
