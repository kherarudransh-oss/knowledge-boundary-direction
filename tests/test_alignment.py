import numpy as np

from kbd.alignment import transfer, subspace
from kbd.probes.probes import DifferenceOfMeansProbe


def test_linear_map_recovers_planted_transformation():
    rng = np.random.default_rng(0)
    n, d_src, d_tgt = 200, 32, 48
    X_src = rng.standard_normal((n, d_src)).astype(np.float32)
    # X_tgt is a known linear transformation of X_src plus small noise.
    M = rng.standard_normal((d_src, d_tgt)).astype(np.float32)
    X_tgt = X_src @ M + 0.01 * rng.standard_normal((n, d_tgt)).astype(np.float32)
    W = transfer.fit_linear_map(X_src, X_tgt, alpha=0.01)
    pred = X_tgt @ W
    err = float(np.linalg.norm(pred - X_src) / np.linalg.norm(X_src))
    assert err < 0.05


def test_transfer_preserves_separation():
    rng = np.random.default_rng(0)
    n, d_src, d_tgt = 200, 32, 48
    direction_src = rng.standard_normal(d_src)
    direction_src /= np.linalg.norm(direction_src)
    pos = rng.standard_normal((n // 2, d_src)) + 3 * direction_src
    neg = rng.standard_normal((n // 2, d_src)) - 3 * direction_src
    X_src = np.concatenate([pos, neg], axis=0).astype(np.float32)
    y = np.concatenate([np.ones(n // 2), np.zeros(n // 2)]).astype(np.int64)
    M = rng.standard_normal((d_src, d_tgt)).astype(np.float32)
    X_tgt = X_src @ M
    W = transfer.fit_linear_map(X_src, X_tgt, alpha=0.01)
    probe = DifferenceOfMeansProbe().fit(X_src, y)
    acc = transfer.transfer_accuracy(probe, X_tgt, W, y)
    assert acc > 0.95


def test_principal_angles_zero_for_identical_subspaces():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((20, 5))
    angles = subspace.principal_angles(A, A)
    assert np.allclose(angles, 0, atol=1e-6)


def test_principal_angles_max_for_orthogonal_subspaces():
    A = np.zeros((10, 2))
    A[0, 0] = 1.0
    A[1, 1] = 1.0
    B = np.zeros((10, 2))
    B[2, 0] = 1.0
    B[3, 1] = 1.0
    angles = subspace.principal_angles(A, B)
    assert np.allclose(angles, np.pi / 2, atol=1e-6)


def test_grassmannian_distance_symmetric():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((20, 4))
    B = rng.standard_normal((20, 4))
    d1 = subspace.grassmannian_distance(A, B)
    d2 = subspace.grassmannian_distance(B, A)
    assert abs(d1 - d2) < 1e-9


def test_discriminative_basis_shape():
    rng = np.random.default_rng(0)
    n, d = 200, 32
    X = rng.standard_normal((n, d)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.int64)
    B = subspace.discriminative_basis(X, y, n_dirs=3)
    assert B.shape == (d, 3)


def test_permutation_test_returns_expected_keys():
    from kbd.alignment import significance
    rng = np.random.default_rng(0)
    n, d_src, d_tgt = 80, 16, 20
    direction = rng.standard_normal(d_src); direction /= np.linalg.norm(direction)
    pos = rng.standard_normal((n // 2, d_src)) + 3 * direction
    neg = rng.standard_normal((n // 2, d_src)) - 3 * direction
    X_src = np.concatenate([pos, neg], axis=0).astype(np.float32)
    y = np.concatenate([np.ones(n // 2), np.zeros(n // 2)]).astype(np.int64)
    M = rng.standard_normal((d_src, d_tgt)).astype(np.float32)
    X_tgt = X_src @ M
    from kbd.alignment.transfer import fit_linear_map
    W = fit_linear_map(X_src, X_tgt, alpha=0.01)
    res = significance.permutation_test_first_angle(X_src, X_tgt, y, W, n_permutations=50, n_dirs=3, seed=0)
    assert "observed_angle_deg" in res
    assert "p_value_one_sided" in res
    assert 0 <= res["p_value_one_sided"] <= 1
    # On strongly separable synthetic data the observed angle should be far below the null mean.
    assert res["observed_angle_deg"] < res["null_mean_deg"]
