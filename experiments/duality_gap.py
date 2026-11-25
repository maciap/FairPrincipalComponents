"""
Primal and dual objectives of the successive residual rank-1 problems, for more than two groups.

    python -m experiments.duality_gap compas
    python -m experiments.duality_gap random3

The results are stored in <output>/duality_gap/<dataset>_<repetition>_<solver>.txt.
"""

import argparse
from pathlib import Path

import numpy as np

from fairpc import fair_pcs_frank_wolfe, fair_pcs_sdp, residual_objectives
from fairpc.datasets import MULTIPLE_GROUPS, SYNTHETIC, load_multiple_groups, standardize

SOLVERS = {"frank_wolfe": fair_pcs_frank_wolfe, "sdp": fair_pcs_sdp}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=MULTIPLE_GROUPS + SYNTHETIC)
    parser.add_argument("--output", default="results", help="output directory (default: %(default)s)")
    parser.add_argument("--solvers", nargs="+", choices=SOLVERS, default=list(SOLVERS))
    parser.add_argument("--rank", type=int, default=8, help="target rank (default: %(default)s)")
    parser.add_argument("--repetitions", type=int, default=10,
                        help="number of synthetic datasets (default: %(default)s); real data are only used once")
    args = parser.parse_args()

    output = Path(args.output) / "duality_gap"
    output.mkdir(parents=True, exist_ok=True)
    for repetition in range(args.repetitions if args.dataset in SYNTHETIC else 1):
        np.random.seed(repetition)  # synthetic data are generated anew in each repetition
        groups = standardize(load_multiple_groups(args.dataset))
        for solver in args.solvers:
            V, dual = SOLVERS[solver](groups, args.rank, return_bounds=True)
            primal = residual_objectives(groups, V)
            table = np.column_stack([np.arange(1, args.rank + 1), primal, dual, primal - np.array(dual)])
            np.savetxt(output / f"{args.dataset}_{repetition}_{solver}.txt", table,
                       delimiter="\t", header="rank\tprimal\tdual\tgap")


if __name__ == "__main__":
    main()
