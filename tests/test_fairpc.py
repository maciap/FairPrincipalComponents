import numpy as np
import pytest

from fairpc import (evaluate_basis, fair_pcs, fair_pcs_frank_wolfe, fair_pcs_sdp, fair_pcs_two_groups, frank_wolfe,
                    residual_objectives, sdp_recovery)
from fairpc.baselines import bicriteria, fair_pca_sdp
from fairpc.datasets import standardize


def make_groups(k, m=40, n=8, seed=0):
    rng = np.random.default_rng(seed)
    return standardize([rng.standard_normal((m, n)) @ rng.standard_normal((n, n)) for _ in range(k)])


@pytest.mark.parametrize("k, method", [(2, "two_groups"), (2, "frank_wolfe"), (2, "sdp"), (3, "frank_wolfe"), (3, "sdp")])
def test_orthonormal_and_nested(k, method):
    groups = make_groups(k)
    V = fair_pcs(groups, 4, method)
    assert np.allclose(V.T @ V, np.eye(4), atol=1e-6)
    V_2 = fair_pcs(groups, 2, method)
    assert np.allclose(V[:, :2] @ V[:, :2].T, V_2 @ V_2.T, atol=1e-3)


def test_one_group_is_pca():
    A = make_groups(1)[0]
    V = fair_pcs_frank_wolfe([A], 3)
    U = np.linalg.svd(A)[2][:3].T
    assert np.allclose(V @ V.T, U @ U.T, atol=1e-6)


@pytest.mark.parametrize("root_finder", ["brent", "bisection"])
def test_two_groups_equal_losses(root_finder):
    A, B = make_groups(2)
    losses = evaluate_basis([A, B], fair_pcs_two_groups(A, B, 4, root_finder))["incremental"]
    assert np.allclose(losses[:, 0], losses[:, 1], rtol=1e-3)


def test_two_groups_solvers_agree():
    A, B = make_groups(2)
    exact = residual_objectives([A, B], fair_pcs_two_groups(A, B, 1))[0]
    assert np.isclose(residual_objectives([A, B], fair_pcs_sdp([A, B], 1))[0], exact, rtol=1e-2)
    _, _, upper, lower = frank_wolfe([A, B], max_iter=2000)
    assert lower <= exact * (1 + 1e-6) <= upper * (1 + 1e-3)


@pytest.mark.parametrize("seed", range(3))
def test_bounds_for_multiple_groups(seed):
    groups = make_groups(4, seed=seed)
    mu, v, upper, lower = frank_wolfe(groups, max_iter=500)
    assert np.isclose(mu.sum(), 1) and np.isclose(np.linalg.norm(v), 1)
    assert np.isclose(upper, residual_objectives(groups, v[:, None])[0])
    assert 0 <= lower <= upper <= len(groups) * upper
    v_sdp, lower_sdp = sdp_recovery(groups)
    upper_sdp = residual_objectives(groups, v_sdp[:, None])[0]
    assert lower_sdp <= upper * (1 + 1e-6) and lower <= upper_sdp * (1 + 1e-6)
    assert upper_sdp <= len(groups) * lower_sdp * (1 + 1e-2)


@pytest.mark.parametrize("k", [2, 3])
def test_fair_pca_sdp_minimizes_marginal_loss(k):
    groups, d = make_groups(k), 3
    worst = evaluate_basis(groups, fair_pca_sdp(groups, d))["marginal"][-1].max()
    ours = evaluate_basis(groups, fair_pcs(groups, d))["marginal"][-1].max()
    assert worst <= ours * 1.02  # it optimizes the marginal loss at rank d, our method does not


def test_losses():
    groups = make_groups(3)
    np.random.seed(0)
    V = bicriteria(groups, 4)
    losses = evaluate_basis(groups, V)
    assert np.allclose(np.cumsum(residual_objectives(groups, V[:, :1])), losses["incremental"][0].max())
    for i, A in enumerate(groups):
        tail = np.sum(np.linalg.svd(A, compute_uv=False)[4:] ** 2)
        assert np.isclose(losses["reconstruction"][-1, i] - losses["marginal"][-1, i], tail)
        assert np.all(losses["incremental"][:, i] >= losses["marginal"][:, i] - 1e-6)


@pytest.mark.parametrize("method", ["brent", "bisection", "sdp"])
def test_two_groups_repeated_leading_eigenvalue(method):
    # the leading eigenvalue is repeated at the optimal weight 4/9, and the optimal value is 8/3
    groups = [np.diag(np.sqrt([6, 0, 5])), np.diag(np.sqrt([0, 6, 2]))]
    V = fair_pcs_sdp(groups, 1) if method == "sdp" else fair_pcs_two_groups(*groups, 1, method)
    assert np.isclose(residual_objectives(groups, V)[0], 8 / 3, rtol=1e-2 if method == "sdp" else 1e-6)


def test_two_groups_shared_leading_direction():
    A, B = np.diag([3.0, 2.0, 1.0]), np.diag([5.0, 1.0, 0.5])
    assert np.allclose(residual_objectives([A, B], fair_pcs_two_groups(A, B, 1)), 0, atol=1e-9)
