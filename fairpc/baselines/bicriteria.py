"""
Bicriteria: bicriteria approximation of socially fair low-rank approximation, based on the code provided by
the authors of

    Song et al. On Socially Fair Low-Rank Approximation and Column Subset Selection. NeurIPS 2024.
"""

import numpy as np

SKETCH_SIZE = 30  # rows and columns of the sketch


def _leverage_iterate(A, w, p):
    weights = [x ** (1 - 2 / p) for x in w]
    M = np.linalg.pinv(A.T @ np.diag(weights) @ A)
    return [(a @ M @ a) ** (p / 2) for a in A]


def _lewis_weights(A, p, iterations=100):
    w = [1 for _ in A]
    for _ in range(iterations):
        w = _leverage_iterate(A, w, p)
    return w


def _sample_row(A, w):
    if np.sum(w) == 0:
        return A[np.random.choice(len(w))]
    return A[np.random.choice(len(w), p=w / np.sum(w))]


def _lewis_sample(A, p, n_samples):
    w = _lewis_weights(A, p)
    return [_sample_row(A, w) / n_samples for _ in range(n_samples)]


def bicriteria(groups, d):
    """
    Parameters
    ----------
    groups : list of numpy.ndarray
        Group matrices.
    d : int
        Target rank.

    Returns
    -------
    V : numpy.ndarray of shape (n, d)
        Right singular vectors of the bicriteria solution.
    """
    A = np.vstack(groups)
    G = np.random.normal(0, 1 / SKETCH_SIZE, (SKETCH_SIZE, A.shape[0]))
    H = np.random.normal(0, 1 / SKETCH_SIZE, (A.shape[1], SKETCH_SIZE))
    solution = _lewis_sample(G @ A @ H, p=1, n_samples=d) @ np.linalg.pinv(H)
    return np.linalg.svd(solution, full_matrices=False)[2][:d, :].T
