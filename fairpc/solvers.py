"""
Solvers for fair principal components.

All functions take a list of group matrices A_1, ..., A_k (one row per data point, the same columns in
each group) and build an orthonormal basis one component at a time (Algorithm 1): a rank-1 Fair-PC
problem is solved on the residual data, and the resulting direction is then projected out of each group.

The rank-1 problem, for s_i = lambda_max(A_i^T A_i), is

    min_{||v|| = 1}  max_i  h_i(v),     h_i(v) = s_i - v^T A_i^T A_i v.

It is solved with
    * Brent's method on the one-dimensional dual, for two groups (Algorithm 4);
    * Frank-Wolfe on the spectral dual, for any number of groups (Algorithm 2);
    * a semidefinite relaxation followed by a recovery step, for any number of groups (Algorithm 3).
"""

import cvxpy as cp
import numpy as np
from scipy.linalg import eigh, null_space

from .root_finders import balance, bisection_method, brent_method

FW_MAX_ITER = 100        # Frank-Wolfe iteration limit T
FW_TOL = 1e-6            # Frank-Wolfe target gap epsilon
SDP_REFINE_ITER = 100    # projected subgradient steps per seed in the SDP recovery


def fair_pcs(groups, d, method="auto"):
    """
    Compute d fair principal components.

    Parameters
    ----------
    groups : list of numpy.ndarray
        Group matrices, with the same number of columns n.
    d : int
        Number of components.
    method : {"auto", "two_groups", "frank_wolfe", "sdp"}
        Solver of the rank-1 problems. By default, the two-group solver if there are two groups and
        Frank-Wolfe otherwise.

    Returns
    -------
    V : numpy.ndarray of shape (n, d)
        Orthonormal fair components. The first r columns are the solution of rank r, for each r <= d.
    """
    if method == "auto":
        method = "two_groups" if len(groups) == 2 else "frank_wolfe"
    if method == "two_groups":
        return fair_pcs_two_groups(*groups, d)
    if method == "frank_wolfe":
        return fair_pcs_frank_wolfe(groups, d)
    if method == "sdp":
        return fair_pcs_sdp(groups, d)
    raise ValueError(f"Unknown method: {method}")


def _deflate(groups, v):
    return [A - A @ np.outer(v, v) for A in groups]


def _scatters(groups):
    """Scatter matrices M_i = A_i^T A_i and their largest eigenvalues s_i."""
    scatters = [A.T @ A for A in groups]
    s = np.array([np.linalg.norm(A, 2) ** 2 for A in groups])
    return scatters, s


def _leading_eigenpair(M):
    n = M.shape[0]
    eigenvalues, eigenvectors = eigh(M, subset_by_index=[n - 1, n - 1])
    return eigenvalues[0], eigenvectors[:, 0]


# Two groups


def fair_pcs_two_groups(A, B, d, root_finder="brent"):
    """
    Fair principal components for two groups. Each component equalizes the losses of the two groups.

    Parameters
    ----------
    A, B : numpy.ndarray
        Group matrices.
    d : int
        Number of components.
    root_finder : {"brent", "bisection"}
        Root-finding method for the dual variable.

    Returns
    -------
    V : numpy.ndarray of shape (n, d)
    """
    find_component = {"brent": brent_method, "bisection": bisection_method}[root_finder]
    components = []
    for _ in range(d):
        s_A = np.linalg.svd(A, compute_uv=False)[0] ** 2
        s_B = np.linalg.svd(B, compute_uv=False)[0] ** 2
        v, _ = find_component(A.T @ A, B.T @ B, s_A, s_B)
        components.append(v)
        A, B = _deflate([A, B], v)
    return np.array(components).T


# Frank-Wolfe


def fair_pcs_frank_wolfe(groups, d, max_iter=FW_MAX_ITER, tol=FW_TOL, return_bounds=False):
    """
    Fair principal components for any number of groups, with Frank-Wolfe.

    Parameters
    ----------
    groups : list of numpy.ndarray
        Group matrices.
    d : int
        Number of components.
    max_iter, tol :
        Iteration limit and target gap for each rank-1 problem (see frank_wolfe).
    return_bounds : bool
        Whether to also return, for each component, the lower bound on the optimal value of its rank-1 problem.

    Returns
    -------
    V : numpy.ndarray of shape (n, d)
    lower_bounds : list of float, only if return_bounds is True
    """
    components, lower_bounds = [], []
    for _ in range(d):
        _, v, _, lower = frank_wolfe(groups, max_iter, tol)
        components.append(v)
        lower_bounds.append(lower)
        groups = _deflate(groups, v)
    V = np.array(components).T
    return (V, lower_bounds) if return_bounds else V


def frank_wolfe(groups, max_iter=FW_MAX_ITER, tol=FW_TOL):
    """
    Frank-Wolfe for the dual of the rank-1 Fair-PC problem (Algorithm 2).

    Starting from uniform group weights, each iteration takes the leading eigenvector of the weighted
    combination of the group scatter matrices, and moves the weights towards the group with the largest
    loss. The direction with the smallest worst-group loss and the weights with the largest dual value are
    retained. The method stops when the gap between the two values is at most tol.

    Returns
    -------
    mu : numpy.ndarray
        Weights with the best dual value.
    v : numpy.ndarray
        Direction with the smallest worst-group loss.
    upper : float
        Worst-group loss of v, an upper bound on the optimal value.
    lower : float
        Dual value of mu, a lower bound on the optimal value.
    """
    k = len(groups)
    scatters, s = _scatters(groups)
    mu = np.ones(k) / k
    lower, upper = -np.inf, np.inf
    mu_best, v_best = mu, None

    for t in range(max_iter):
        eigenvalue, v = _leading_eigenpair(sum(mu[i] * scatters[i] for i in range(k)))
        losses = np.array([s[i] - v @ scatters[i] @ v for i in range(k)])
        dual_value = mu @ s - eigenvalue

        if dual_value > lower:
            lower, mu_best = dual_value, mu.copy()
        if losses.max() < upper:
            upper, v_best = losses.max(), v
        if upper - lower <= tol:
            break

        vertex = np.zeros(k)
        vertex[np.argmax(losses)] = 1
        gamma = 2 / (t + 2)
        mu = (1 - gamma) * mu + gamma * vertex

    return mu_best, v_best, upper, lower


# Semidefinite relaxation


def fair_pcs_sdp(groups, d, return_bounds=False):
    """
    Fair principal components for any number of groups, with the semidefinite relaxation.

    Each residual problem is solved in coordinates of the orthogonal complement of the previous components.

    Parameters and return values are those of fair_pcs_frank_wolfe.
    """
    n = groups[0].shape[1]
    V = np.zeros((n, 0))
    lower_bounds = []
    for _ in range(d):
        W = np.eye(n) if V.shape[1] == 0 else null_space(V.T)  # basis of the residual space
        y, lower = sdp_recovery([A @ W for A in groups])
        V = np.column_stack((V, W @ y))
        lower_bounds.append(lower)
    return (V, lower_bounds) if return_bounds else V


def sdp_recovery(groups, refine_iter=SDP_REFINE_ITER, solver=None):
    """
    Semidefinite relaxation of the rank-1 Fair-PC problem and recovery of a direction (Algorithm 3).

    The relaxation is  min z  s.t.  s_i - Tr(A_i^T A_i X) <= z for all i,  Tr(X) = 1,  X PSD.
    For two groups, a direction equalizing the two losses is recovered in the range of X. For more groups,
    the eigenvectors of X are refined with projected subgradient steps on the unit sphere, and the best
    direction evaluated is returned.

    Returns
    -------
    v : numpy.ndarray
        Recovered direction.
    lower : float
        Dual value at the multipliers of the relaxation, a lower bound on the optimal value.
    """
    n = groups[0].shape[1]
    scatters, s = _scatters(groups)
    scale = s.max()  # the problem is scaled for numerical stability

    X = cp.Variable((n, n), PSD=True)
    z = cp.Variable()
    loss_constraints = [s_i / scale - cp.sum(cp.multiply(M / scale, X)) <= z for s_i, M in zip(s, scatters)]
    problem = cp.Problem(cp.Minimize(z), loss_constraints + [cp.trace(X) == 1])
    problem.solve(solver=solver)

    mu = np.array([max(float(c.dual_value), 0) for c in loss_constraints])
    mu = mu / mu.sum()
    lower = mu @ s - _leading_eigenpair(sum(m * M for m, M in zip(mu, scatters)))[0]

    theta, U = np.linalg.eigh(X.value)
    seeds = U[:, theta > 1e-6 * theta.max()][:, ::-1]

    if len(groups) == 2:
        v = _balance_two_groups(seeds, scatters, s)
    else:
        v = _refine(seeds, scatters, s, lower, refine_iter)
    return v, lower


def _balance_two_groups(E, scatters, s):
    """
    Unit vector in the span of the columns of E balancing the losses of two groups. The numerical rank of
    the solution depends on the accuracy of the solver: the balanced direction is computed in the span
    of the first r columns, for each r, and the best one is returned.
    """
    best, v_best = np.inf, None
    for r in range(1, E.shape[1] + 1):
        v = balance(E[:, :r], *scatters, *s)
        loss = max(s[i] - v @ scatters[i] @ v for i in range(2))
        if loss < best:
            best, v_best = loss, v
    return v_best


def _refine(seeds, scatters, s, lower, refine_iter):
    """
    Projected subgradient steps on the unit sphere from each column of seeds, with Polyak step sizes
    targeting the lower bound. Returns the best direction evaluated.
    """
    scale = s.max()
    best, v_best = np.inf, None
    for v in seeds.T:
        for _ in range(refine_iter + 1):
            Mv = [M @ v for M in scatters]
            losses = np.array([s_i - v @ w for s_i, w in zip(s, Mv)])
            i = np.argmax(losses)
            if losses[i] < best:
                best, v_best = losses[i], v
            direction = 2 * (Mv[i] - (v @ Mv[i]) * v)
            squared_norm = direction @ direction
            if losses[i] - lower <= 1e-9 * scale or squared_norm <= 1e-18 * scale ** 2:
                break
            v = v + (losses[i] - lower) / squared_norm * direction
            v = v / np.linalg.norm(v)
    return v_best
