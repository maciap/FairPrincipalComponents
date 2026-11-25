"""Group-wise losses of an orthonormal basis."""

import numpy as np


def evaluate_basis(groups, V):
    """
    Group-wise losses of the prefixes of a basis.

    Parameters
    ----------
    groups : list of numpy.ndarray
        Group matrices.
    V : numpy.ndarray of shape (n, d)
        Orthonormal basis.

    Returns
    -------
    losses : dict
        Arrays of shape (d, number of groups) with keys
        "incremental" (sum of the deficits over the successive residual problems),
        "marginal" (excess reconstruction error over the best approximation of each group of the same rank) and
        "reconstruction" (squared Frobenius norm of the reconstruction error).
        Row r-1 refers to the first r columns of V.
    """
    d, k = V.shape[1], len(groups)
    losses = {name: np.zeros((d, k)) for name in ("incremental", "marginal", "reconstruction")}
    for i, A in enumerate(groups):
        best_variance = np.cumsum(np.linalg.svd(A, compute_uv=False) ** 2)
        residual, incremental = A, 0
        for r in range(1, d + 1):
            v = V[:, r - 1]
            incremental += np.linalg.norm(residual, 2) ** 2 - np.linalg.norm(residual @ v) ** 2
            residual = residual - np.outer(residual @ v, v)
            V_r = V[:, :r]
            losses["incremental"][r - 1, i] = incremental
            losses["marginal"][r - 1, i] = best_variance[r - 1] - np.linalg.norm(A @ V_r) ** 2
            losses["reconstruction"][r - 1, i] = np.linalg.norm(A - A @ V_r @ V_r.T) ** 2
    return losses


def residual_objectives(groups, V):
    """
    Worst-group loss of each column of V in the corresponding residual rank-1 problem.

    Returns
    -------
    objectives : numpy.ndarray of shape (d,)
    """
    objectives = []
    for v in V.T:
        objectives.append(max(np.linalg.norm(A, 2) ** 2 - np.linalg.norm(A @ v) ** 2 for A in groups))
        groups = [A - np.outer(A @ v, v) for A in groups]
    return np.array(objectives)
