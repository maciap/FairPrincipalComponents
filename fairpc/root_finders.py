"""
Scalar dual search and recovery of the direction for the two-group problem (Algorithm 4).

The dual weight mu equalizes the losses of the two groups at the leading eigenvector of
mu * M_A + (1 - mu) * M_B. If the leading eigenvalue is repeated at the optimal weight, the direction
equalizing the losses is recovered from the leading eigenspace.
"""

import numpy as np
from scipy.optimize import brentq

EIGENSPACE_TOL = 1e-9  # relative tolerance to identify a repeated leading eigenvalue


def _leading_eigenvector(M):
    return np.linalg.svd(M, full_matrices=True)[2][0, :]


def loss_difference(mu, M_A, M_B, s_A, s_B):
    """
    Difference h_B(v) - h_A(v) between the losses of the two groups, where v is the leading eigenvector
    of mu * M_A + (1 - mu) * M_B. It is nondecreasing in mu.
    """
    v = _leading_eigenvector(mu * M_A + (1 - mu) * M_B)
    return v.T @ M_A @ v - v.T @ M_B @ v - s_A + s_B


def balance(E, M_A, M_B, s_A, s_B):
    """
    Unit vector in the span of the orthonormal columns of E that equalizes the losses of the two groups
    or, if there is none, makes them as close as possible.
    """
    eigenvalues, Y = np.linalg.eigh(E.T @ (M_A - M_B) @ E)
    alpha, beta = eigenvalues[0], eigenvalues[-1]
    target = min(beta, max(alpha, s_A - s_B))
    if beta - alpha <= 1e-12 * max(s_A, s_B):
        y = Y[:, 0]
    else:
        y = (np.sqrt((beta - target) / (beta - alpha)) * Y[:, 0]
             + np.sqrt((target - alpha) / (beta - alpha)) * Y[:, -1])
    return E @ y


def _recover(mu, M_A, M_B, s_A, s_B):
    """Fair component at the optimal weight."""
    _, eigenvalues, Vt = np.linalg.svd(mu * M_A + (1 - mu) * M_B, full_matrices=True)
    multiplicity = int(np.sum(eigenvalues >= eigenvalues[0] * (1 - EIGENSPACE_TOL)))
    if multiplicity == 1:
        return Vt[0, :]
    return balance(Vt[:multiplicity, :].T, M_A, M_B, s_A, s_B)


def brent_method(M_A, M_B, s_A, s_B):
    """
    Fair component for two groups, with Brent's method.

    Parameters
    ----------
    M_A, M_B : numpy.ndarray
        Group scatter matrices A^T A and B^T B.
    s_A, s_B : float
        Largest eigenvalues of M_A and M_B.

    Returns
    -------
    v : numpy.ndarray
        Fair component.
    mu : float
        Optimal weight of the first group.
    """
    args = (M_A, M_B, s_A, s_B)
    if loss_difference(0, *args) >= 0:  # the groups share a leading direction
        mu = 0.0
    elif loss_difference(1, *args) <= 0:
        mu = 1.0
    else:
        mu = brentq(loss_difference, 0, 1, args=args)
    return _recover(mu, *args), mu


def bisection_method(M_A, M_B, s_A, s_B, max_iter=100, tol=1e-9):
    """
    Fair component for two groups, by bisection. Parameters and return values are those of brent_method.
    The search stops when the loss difference is at most tol * max(s_A, s_B).
    """
    args = (M_A, M_B, s_A, s_B)
    low, high = 0.0, 1.0
    for _ in range(max_iter):
        mu = (low + high) / 2
        difference = loss_difference(mu, *args)
        if abs(difference) <= tol * max(s_A, s_B):
            break
        if difference < 0:
            low = mu
        else:
            high = mu
    return _recover(mu, *args), mu
