<h1 align="center">Fair PCA, One Component at a Time</h1>

<p align="center">
  Antonis Matakos &nbsp;·&nbsp; Martino Ciaperoni &nbsp;·&nbsp; Heikki Mannila
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2503.21563"><img src="https://img.shields.io/badge/arXiv-2503.21563-b31b1b.svg" alt="arXiv"></a>
  <img src="https://img.shields.io/badge/python-3.9%2B-blue.svg" alt="Python 3.9+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="MIT license"></a>
</p>

<p align="center">
  <img src="assets/overview.png" width="800" alt="Overview of the method: fair components are computed one at a time, giving nested subspaces">
</p>

Fair PCA seeks a shared low-dimensional representation of data partitioned into groups that does not favor some groups over others. Existing min–max formulations optimize a separate subspace for each rank, with no relation between the solutions at different ranks.

**Fair PCs** computes *fair principal components* one at a time. Each component minimizes the largest loss over the groups, where the loss of a group is the variance it loses with respect to its own best direction. The component is then projected out of the data of each group, and the procedure is repeated on the residual data. The resulting subspaces are **nested**, as in ordinary PCA: a single run gives a solution for every rank, obtained by truncation. With a single group, the method coincides with PCA.

This repository contains the implementation of the method, the baselines, the data, and the scripts to reproduce the experiments of the paper.

## Installation

```bash
git clone https://github.com/maciap/FairPrincipalComponents.git
cd FairPrincipalComponents
pip install -e .
```

Alternatively, create a conda environment with `conda env create -f environment.yml` and activate it with `conda activate fairpc`.

Semidefinite programs are solved through [CVXPY](https://www.cvxpy.org). The experiments in the paper use [MOSEK](https://www.mosek.com), which requires a licence (free for academic use) and can be installed with `pip install -e ".[mosek]"`. CVXPY selects it automatically if available. The open-source solvers included in CVXPY can also be used, but the runtimes of Fair-PCA-SDP and its losses at ranks lower than the target rank depend on the solver. The SDP for `recidivism` requires more than 30 GB of memory.

## Quick start

```python
from fairpc import fair_pcs, evaluate_basis
from fairpc.datasets import load_two_groups, standardize

groups = standardize(load_two_groups("heart"))  # list with one matrix per group

V = fair_pcs(groups, d=8)   # orthonormal basis
V_3 = V[:, :3]              # solution of rank 3: no need to run the method again

losses = evaluate_basis(groups, V)  # incremental, marginal and reconstruction loss, by rank and group
```

`fair_pcs` accepts any number of groups, and selects the solver of the rank-1 problems:

| `method` | Groups | Solver |
| --- | --- | --- |
| `"two_groups"` (default for two groups) | 2 | Brent's method on the one-dimensional dual (Algorithm 4). The losses of the two groups are equal for each component. |
| `"frank_wolfe"` (default for more groups) | any | Frank–Wolfe on the spectral dual (Algorithm 2). |
| `"sdp"` | any | Semidefinite relaxation and recovery of a direction (Algorithm 3). |

With `return_bounds=True`, `fair_pcs_frank_wolfe` and `fair_pcs_sdp` also return a lower bound on the optimal value of each rank-1 problem, which bounds the distance of the computed component from the optimum.

A minimal example is in [`example.py`](example.py). Two notebooks illustrate [the containment property](notebooks/containment.ipynb) and [the behavior with many groups](notebooks/many_groups.ipynb).

## Reproducing the experiments

```bash
# losses and runtimes, two groups
for dataset in heart german credit student adult compas communities recidivism; do
    python -m experiments.losses two_groups $dataset
done

# losses and runtimes, more than two groups
for dataset in compas communities; do
    python -m experiments.losses multiple_groups $dataset
done

# duality gap
for dataset in compas communities random3; do
    python -m experiments.duality_gap $dataset
done

# figures and runtime table
python -m experiments.plots
```

The results are stored in `results/` and the figures in `figures/`. Use `--methods` to select the methods (e.g., `--methods fair_pcs bicriteria` skips the SDP-based baseline, which is slow on the largest datasets), and `--help` for all the options.

### Baselines

* **Fair-PCA-SDP**: semidefinite relaxation of fair PCA with the marginal loss ([Samadi et al., 2018](https://arxiv.org/abs/1811.00103); Tantipongpipat et al., 2019).
* **Bicriteria**: bicriteria approximation of socially fair low-rank approximation (Song et al., 2024), based on the code provided by the authors.

### Data

| Dataset | Groups | Rows per group |
| --- | --- | --- |
| `heart` | sex | 201, 96 |
| `german` | sex | 690, 310 |
| `credit` | sex | 18,112, 11,888 |
| `student` | sex | 266, 383 |
| `adult` | sex | 21,790, 10,771 |
| `compas` | sex | 619, 100 |
| | age (three groups) | 241, 240, 238 |
| `communities` | ethnicity-based | 1,685, 309 |
| | ethnicity-based (four groups) | 90, 1,571, 218, 115 |
| `recidivism` | sex | 1,923, 310 |

Categorical features are one-hot encoded, and the columns of each group are standardized. The datasets are in [`data/`](data) and are loaded by [`fairpc/datasets.py`](fairpc/datasets.py).

## Repository structure

```
FairPrincipalComponents/
├── fairpc/                  method, baselines and datasets
│   ├── solvers.py           Fair PCs: two-group, Frank-Wolfe and SDP solvers
│   ├── root_finders.py      dual search and recovery for two groups
│   ├── evaluation.py        group-wise losses
│   ├── datasets.py          loading and preprocessing of the data
│   └── baselines/           Fair-PCA-SDP and Bicriteria
├── experiments/             scripts to reproduce the experiments
│   ├── losses.py            losses by rank and runtimes
│   ├── duality_gap.py       primal and dual objectives
│   └── plots.py             figures and runtime table
├── notebooks/               illustrative notebooks
├── tests/                   tests (run with pytest)
├── data/                    datasets
└── example.py               minimal example
```

## Citation

```bibtex
@article{matakos2025fair,
  title   = {Fair {PCA}, One Component at a Time},
  author  = {Matakos, Antonis and Ciaperoni, Martino and Mannila, Heikki},
  journal = {arXiv preprint arXiv:2503.21563},
  year    = {2025}
}
```

## License

The code is released under the [MIT license](LICENSE). The datasets are subject to the terms of their original sources.
