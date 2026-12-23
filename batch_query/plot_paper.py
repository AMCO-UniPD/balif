"""Plot interest scores, batch learning curves and individual vs mean feedback."""
import argparse
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import whosmat
from scipy.stats import t

from .eval import BASE, results

PLOTS = ("interest", "curves", "confidence")
LEGEND_TITLES = {"interest": "Interest scores", "curves": "BatchBALIF strategies",
                 "confidence": "Individual vs mean confidence"}
STYLES = {
    "worstcase_bald": ("BALD (RWC)", "#0072B2", "-"),
    "independent_bald": ("BALD (top-k)", "#0072B2", "--"),
    "worstcase_margin": ("MARGIN (RWC)", "#CC79A7", "-"),
    "independent_margin": ("MARGIN (top-k)", "#CC79A7", "--"),
    "batchbald": ("BatchBALD", "#009E73", "-."),
    "random": ("Random", "#222222", ":"),
}


@lru_cache(maxsize=None)
def dataset_size(name):
    """Read only the MAT header. Unknown datasets follow the ODDS datasets."""
    path = BASE.parent / "balif" / "odds_datasets" / f"{name}.mat"
    if not path.is_file():
        return math.inf
    return next((shape[0] for key, shape, _ in whosmat(str(path)) if key == "X"), math.inf)


def find_results(args):
    """Group aggregate NPZs by repetitions, batch size and dataset."""
    groups = defaultdict(lambda: defaultdict(dict))
    for (dataset, d, k, acc, budget, mode, strategy), path in results(args.results):
        if budget != args.budget or strategy not in STYLES:
            continue
        if args.expert_accuracy is not None and acc != args.expert_accuracy:
            continue
        kind = "interest" if k == 1 else "curves"
        if kind in args.plots and mode == args.feedback_mode and acc == (args.expert_accuracy or 1.0):
            groups[kind, d, k, acc][dataset][strategy] = path
        if "confidence" in args.plots and acc < 1 and mode in ("individual", "mean"):
            groups["confidence", d, k, acc][dataset][strategy, mode] = path
    return groups


def series(paths, k, confidence):
    for strategy, (label, color, style) in STYLES.items():
        rwc = strategy.replace("independent", "worstcase")
        if confidence:
            if not all((strategy, mode) in paths for mode in ("individual", "mean")):
                continue
            if rwc != strategy and all((rwc, mode) in paths for mode in ("individual", "mean")):
                continue
            for mode, line in (("individual", "-"), ("mean", "--")):
                yield paths[strategy, mode], f"{label} · {mode}", color, line
        elif strategy in paths:
            if k == 1 and rwc != strategy and rwc in paths:
                continue
            yield paths[strategy], label.split(" (")[0] if k == 1 else label, color, style


def draw_curve(ax, path, label, color, style):
    with np.load(path) as data:
        x, ap = data["labels_queried"], data["avp_test"]
    if x[-1] == 0:
        raise ValueError(f"No queries in {path}")
    x = 1 + 100 * x / x[-1]
    mean = ap.mean(axis=1)
    ax.step(x, mean, where="post", label=label, color=color, linestyle=style)
    n = ap.shape[1]
    if n > 1:
        ci = t.ppf(.975, n - 1) * ap.std(axis=1, ddof=1) / np.sqrt(n)
        ax.fill_between(x, (mean-ci).clip(0, 1), (mean+ci).clip(0, 1),
                        step="post", color=color, alpha=.1)


@matplotlib.rc_context({"axes.titlesize": 20, "axes.labelsize": 18,
                        "xtick.labelsize": 15, "ytick.labelsize": 15})
def plot_grid(datasets, kind, d, k, acc, args):
    panels = {name: list(series(paths, k, kind == "confidence")) for name, paths in datasets.items()}
    datasets = {name: lines for name, lines in panels.items() if lines}
    if not datasets:
        print(f"Skipping {kind}: no paired curves for d={d}, k={k}, accuracy={acc:g}")
        return False
    cols = min(3, len(datasets))
    rows = math.ceil(len(datasets) / cols)
    spare = rows * cols > len(datasets)
    fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 3.3*rows), squeeze=False)
    legend = {}
    ordered = sorted(datasets, key=lambda name: (dataset_size(name), name))
    for i, dataset in enumerate(ordered):
        ax = axes.flat[i]
        for line in datasets[dataset]:
            draw_curve(ax, *line)
        ax.set(title=dataset, xscale="log")
        if i + cols >= len(ordered):  # Last data panel, even above a legend cell.
            ax.set_xlabel("Labelling budget")
        if i % cols == 0:
            ax.set_ylabel("Average precision")
        ax.set_xticks([1, 2, 4, 11, 31, 101], ["0%", "1%", "3%", "10%", "30%", "100%"])
        ax.set_xticks([], minor=True)
        ax.grid(alpha=.22)
        handles, labels = ax.get_legend_handles_labels()
        legend.update(zip(labels, handles))
    options = dict(title=LEGEND_TITLES[kind], frameon=False, title_fontsize=17,
                   fontsize=15, labelspacing=.18, handlelength=1.5, columnspacing=.9)
    if spare:
        for ax in list(axes.flat)[len(datasets):]:
            ax.set_axis_off()
        axes.flat[len(datasets)].legend(legend.values(), legend.keys(), loc="center", **options)
        fig.tight_layout(pad=.7, w_pad=.9)
    else:
        ncols = cols if kind == "confidence" else min(cols + 1, 3)
        fig.legend(legend.values(), legend.keys(), loc="lower center", ncol=ncols, **options)
        margin = .75 + .35 * math.ceil(len(legend) / ncols)
        fig.set_figheight(fig.get_figheight() + margin)
        fig.tight_layout(rect=(0, margin/fig.get_figheight(), 1, 1))
    mode = "confidence" if kind == "confidence" else args.feedback_mode
    prefix = "batchbalif" if kind == "curves" else kind
    out = args.out / f"{mode}_acc={acc:g}_budget={args.budget:g}"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{prefix}_d={d}_k={k}.pdf"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(path)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plots", nargs="+", choices=PLOTS, default=PLOTS)
    parser.add_argument("--results", type=Path, default=BASE / "results")
    parser.add_argument("--out", type=Path, default=BASE / "figures" / "paper")
    parser.add_argument("--feedback-mode", choices=["mean", "individual", "unit"], default="mean")
    parser.add_argument("--expert-accuracy", type=float, help="Default: 1 for interest/curves, all below 1 for confidence")
    parser.add_argument("--budget", type=float, default=1.0)
    args = parser.parse_args()
    groups = find_results(args)
    if not groups:
        parser.error(f"No matching aggregate NPZs in {args.results}. Check feedback, accuracy and budget.")
    generated = set()
    for (kind, d, k, acc), datasets in sorted(groups.items()):
        if plot_grid(datasets, kind, d, k, acc, args):
            generated.add(kind)
    if not generated:
        parser.error("No figures generated. Confidence requires individual and mean at accuracy < 1.")
    for kind in sorted(set(args.plots) - generated):
        print(f"No matching results for {kind}.")


if __name__ == "__main__":
    main()
