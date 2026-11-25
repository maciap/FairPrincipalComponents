"""
Losses by rank and runtimes of Fair PCs and the baselines, for two or more groups.

    python -m experiments.losses two_groups heart
    python -m experiments.losses multiple_groups compas --methods fair_pcs bicriteria

For each dataset, repetition and method, the group-wise losses are stored in
<output>/<setting>/<dataset>_<repetition>_<method>.txt and the runtime in the corresponding _time.txt file.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from fairpc import evaluate_basis, fair_pcs
from fairpc.baselines import bicriteria, fair_pca_sdp
from fairpc.datasets import MULTIPLE_GROUPS, TWO_GROUPS, load_multiple_groups, load_two_groups, standardize

METHODS = {"fair_pcs": fair_pcs, "fair_pca_sdp": fair_pca_sdp, "bicriteria": bicriteria}
LOSSES = ["incremental", "marginal", "reconstruction"]


def run(method, groups, d, path):
    """Run a method, and store the losses and the runtime."""
    start = time.perf_counter()
    V = METHODS[method](groups, d)
    runtime = time.perf_counter() - start

    losses = evaluate_basis(groups, V)
    ranks = np.arange(1, d + 1)[:, None]
    header = "\t".join(["rank"] + [f"{loss}_{i + 1}" for loss in LOSSES for i in range(len(groups))])
    np.savetxt(f"{path}_{method}.txt", np.hstack([ranks] + [losses[loss] for loss in LOSSES]),
               delimiter="\t", header=header)
    np.savetxt(f"{path}_{method}_time.txt", [runtime])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("setting", choices=["two_groups", "multiple_groups"])
    parser.add_argument("dataset", choices=TWO_GROUPS, help="multiple_groups supports compas and communities")
    parser.add_argument("--output", default="results", help="output directory (default: %(default)s)")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--rank", type=int, default=8, help="target rank (default: %(default)s)")
    parser.add_argument("--repetitions", type=int, default=10, help="(default: %(default)s)")
    args = parser.parse_args()

    if args.setting == "multiple_groups" and args.dataset not in MULTIPLE_GROUPS:
        parser.error(f"multiple_groups supports {' and '.join(MULTIPLE_GROUPS)}")
    load = load_two_groups if args.setting == "two_groups" else load_multiple_groups
    groups = standardize(load(args.dataset))
    print(f"{args.dataset}: groups of size {[A.shape for A in groups]}")

    output = Path(args.output) / args.setting
    output.mkdir(parents=True, exist_ok=True)
    for repetition in range(args.repetitions):
        np.random.seed(repetition)  # only bicriteria is randomized
        for method in args.methods:
            run(method, groups, args.rank, output / f"{args.dataset}_{repetition}")


if __name__ == "__main__":
    main()
