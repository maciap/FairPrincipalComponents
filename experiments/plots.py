"""
Figures and runtime table, from the results of experiments.losses and experiments.duality_gap.

    python -m experiments.plots --results results --figures figures

Only the datasets with available results are plotted. If LaTeX is installed, it is used to typeset the labels.
"""

import argparse
import shutil
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from fairpc.datasets import MULTIPLE_GROUPS, SYNTHETIC, TWO_GROUPS

MARKERS = ["o", "s", "^", "v"]  # groups
COLORS = {"fair_pcs": "mediumblue", "fair_pca_sdp": "orange", "bicriteria": "darkolivegreen"}
# Bicriteria targets the reconstruction loss and is only shown for that metric
METHODS_SHOWN = {
    "incremental": ["fair_pcs", "fair_pca_sdp"],
    "marginal": ["fair_pcs", "fair_pca_sdp"],
    "reconstruction": ["fair_pcs", "fair_pca_sdp", "bicriteria"],
}

plt.rc("axes", linewidth=1.1)
plt.rc("font", weight="bold")
if shutil.which("latex"):
    plt.rc("text", usetex=True)
    plt.rcParams["text.latex.preamble"] = r"\usepackage{sfmath} \boldmath"


def bold(text):
    return rf"\textbf{{{text}}}" if plt.rcParams["text.usetex"] else text


def load(directory, pattern):
    """Stack the results of all repetitions."""
    return [np.loadtxt(f, ndmin=2) for f in sorted(directory.glob(pattern))]


def plot_losses(directory, figures, dataset):
    """Losses by rank, averaged over the repetitions. Different markers indicate different groups."""
    results = {}
    for method in COLORS:
        tables = load(directory, f"{dataset}_[0-9]*_{method}.txt")
        if tables:
            mean = np.mean(tables, axis=0)
            k = (mean.shape[1] - 1) // 3
            results[method] = {"incremental": mean[:, 1:1 + k], "marginal": mean[:, 1 + k:1 + 2 * k],
                               "reconstruction": mean[:, 1 + 2 * k:]}
    if not results:
        return

    for loss, methods in METHODS_SHOWN.items():
        methods = [m for m in methods if m in results]
        fig, ax = plt.subplots(figsize=(5.5, 3.32))
        for i in range(k):
            for m in methods:
                y = results[m][loss][:, i]
                ax.plot(np.arange(1, len(y) + 1), y, marker=MARKERS[i], color=COLORS[m], linewidth=1.5,
                        markersize=10, alpha=0.6)
        ax.set_xlabel(bold("Rank"), fontsize=24)
        ax.set_ylabel(bold(f"{loss.capitalize()} Loss"), fontsize=24)
        ax.grid()
        ax.minorticks_off()
        ax.tick_params(axis="both", labelsize=22 if loss == "reconstruction" else 20)
        formatter = ticker.ScalarFormatter(useMathText=True)
        formatter.set_powerlimits((-1, 1))
        ax.yaxis.set_major_formatter(formatter)
        ax.yaxis.offsetText.set_size(19)
        ax.yaxis.set_label_coords(-0.17, 0.35)
        plt.tight_layout()
        fig.canvas.draw()
        decimals = any("." in t.get_text() for t in ax.get_yticklabels())
        ax.yaxis.set_label_coords(-0.17 if decimals else -0.085, 0.35)
        plt.savefig(figures / f"{directory.name}_{dataset}_{loss}_loss.pdf", bbox_inches="tight")
        plt.close(fig)


def plot_two_curves(curves, label, path):
    """Mean over the repetitions. The shaded region indicates one standard deviation from the mean."""
    fig, ax = plt.subplots(figsize=(5.5, 3.32))
    for values, marker, color in zip(curves, ["v", "^"], ["mediumblue", "orange"]):
        ranks, mean = np.arange(1, values.shape[1] + 1), values.mean(axis=0)
        ax.plot(ranks, mean, marker=marker, color=color, linewidth=1.5, markersize=10, alpha=0.4)
        if len(values) > 1:
            std = values.std(axis=0, ddof=1)
            ax.fill_between(ranks, mean - std, mean + std, color=color, alpha=0.2)
    ax.set_xlabel(bold("Rank"), fontsize=24)
    ax.set_ylabel(label, fontsize=24, labelpad=14 if "\n" in label else 4)
    ax.grid()
    ax.minorticks_off()
    ax.tick_params(axis="both", labelsize=20)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_duality(directory, figures, dataset):
    """Primal and dual objectives of Frank-Wolfe, and duality gaps of Frank-Wolfe and the SDP recovery."""
    frank_wolfe = load(directory, f"{dataset}_[0-9]*_frank_wolfe.txt")
    sdp = load(directory, f"{dataset}_[0-9]*_sdp.txt")
    if not frank_wolfe:
        return
    frank_wolfe = np.array(frank_wolfe)
    plot_two_curves([frank_wolfe[:, :, 1], frank_wolfe[:, :, 2]], bold("Objectives"),
                    figures / f"{dataset}_primal_and_dual.pdf")
    gaps = [frank_wolfe[:, :, 3]] + ([np.array(sdp)[:, :, 3]] if sdp else [])
    plot_two_curves(gaps, bold("Empirical") + "\n" + bold("Duality Gap"), figures / f"{dataset}_duality_gap.pdf")


def write_runtimes(results, figures):
    with open(figures / "runtimes.txt", "w") as f:
        f.write("setting\tdataset\tmethod\tmean_seconds\tstd_seconds\trepetitions\n")
        for setting, datasets in (("two_groups", TWO_GROUPS), ("multiple_groups", MULTIPLE_GROUPS)):
            for dataset in datasets:
                for method in COLORS:
                    times = load(results / setting, f"{dataset}_[0-9]*_{method}_time.txt")
                    if times:
                        f.write(f"{setting}\t{dataset}\t{method}\t{np.mean(times):.3f}\t{np.std(times):.3f}\t{len(times)}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default="results", help="directory with the results (default: %(default)s)")
    parser.add_argument("--figures", default="figures", help="output directory (default: %(default)s)")
    args = parser.parse_args()

    results, figures = Path(args.results), Path(args.figures)
    figures.mkdir(parents=True, exist_ok=True)
    for dataset in TWO_GROUPS:
        plot_losses(results / "two_groups", figures, dataset)
    for dataset in MULTIPLE_GROUPS:
        plot_losses(results / "multiple_groups", figures, dataset)
    for dataset in MULTIPLE_GROUPS + SYNTHETIC:
        plot_duality(results / "duality_gap", figures, dataset)
    write_runtimes(results, figures)


if __name__ == "__main__":
    main()
