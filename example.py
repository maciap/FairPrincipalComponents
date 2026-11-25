"""Minimal example: fair principal components of the heart disease dataset, with groups defined by sex."""

from fairpc import evaluate_basis, fair_pcs
from fairpc.datasets import load_two_groups, standardize

groups = standardize(load_two_groups("heart"))
V = fair_pcs(groups, d=8)  # the first r columns are the solution of rank r

losses = evaluate_basis(groups, V)
print("rank   incremental loss of each group")
for r, (loss_1, loss_2) in enumerate(losses["incremental"], start=1):
    print(f"{r:4d}   {loss_1:8.3f}   {loss_2:8.3f}")
