"""
Fair-PCA-SDP: semidefinite relaxation of rank-d Fair PCA with the marginal loss.

    Samadi et al. The Price of Fair PCA: One Extra Dimension. NeurIPS 2018.
    Tantipongpipat et al. Multi-Criteria Dimensionality Reduction with Applications to Fairness. NeurIPS 2019.
"""

import cvxpy as cp
import numpy as np


def fair_pca_sdp(groups, d, solver=None):
    """
    Parameters
    ----------
    groups : list of numpy.ndarray
        Group matrices.
    d : int
        Target rank.
    solver : str, optional
        cvxpy solver. By default, the one selected by cvxpy (MOSEK, if available).

    Returns
    -------
    V : numpy.ndarray of shape (n, d)
        Leading singular vectors of the solution of the relaxation.
    """
    n = groups[0].shape[1]
    X = cp.Variable((n, n), PSD=True)
    z = cp.Variable()
    constraints = [cp.trace(X) <= d, X >> 0, np.eye(n) - X >> 0]
    for A in groups:
        target = np.sum(np.linalg.svd(A, compute_uv=False)[:d] ** 2)  # variance of the best rank-d approximation
        constraints.append(target - cp.trace(A.T @ A @ X) <= z)
    cp.Problem(cp.Minimize(z), constraints).solve(solver=solver)
    return np.linalg.svd(X.value, full_matrices=False)[0][:, :d]
