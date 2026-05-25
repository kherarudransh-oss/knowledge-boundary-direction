"""Discriminative-subspace bases and Grassmannian-geometry utilities.

The phase 3 robustness check showed that the difference-of-means and logistic
regression probes find related-but-distinct directions, suggesting the
knowledge boundary lives in a low-dimensional subspace rather than along a
single axis. These tools let us compare those subspaces across models.
"""
from typing import Optional

import numpy as np

from kbd.probes.probes import DifferenceOfMeansProbe, LogisticProbe


def discriminative_basis(
    X: np.ndarray, y: np.ndarray, n_dirs: int = 5
) -> np.ndarray:
    """Build a basis of separating directions for binary classification.

    Combines the difference-of-means direction with logistic regression
    directions at several regularization strengths, then returns a matrix of
    shape (d, n_dirs) whose columns are unit vectors. These columns are not
    necessarily orthogonal; downstream code orthonormalizes via QR.
    """
    if n_dirs < 1:
        raise ValueError("n_dirs must be at least 1")
    Cs = [0.01, 0.1, 1.0, 10.0]
    directions = [DifferenceOfMeansProbe().fit(X, y).direction]
    for c in Cs:
        if len(directions) >= n_dirs:
            break
        directions.append(LogisticProbe(C=c, max_iter=4000).fit(X, y).direction)
    return np.column_stack(directions[:n_dirs])


def principal_angles(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Principal angles in radians between subspaces spanned by columns of A and B.

    A: (d, k_a), B: (d, k_b). Requires shared ambient dimension. Angles are
    returned in ascending order (smallest first), length min(k_a, k_b).
    """
    if A.shape[0] != B.shape[0]:
        raise ValueError(
            f"ambient dimension mismatch: A is {A.shape[0]}, B is {B.shape[0]}"
        )
    Qa, _ = np.linalg.qr(A)
    Qb, _ = np.linalg.qr(B)
    sigmas = np.linalg.svd(Qa.T @ Qb, compute_uv=False)
    sigmas = np.clip(sigmas, -1.0, 1.0)
    return np.arccos(sigmas)


def grassmannian_distance(A: np.ndarray, B: np.ndarray) -> float:
    """Chord distance on the Grassmannian: sqrt of sum of sin-squared angles."""
    angles = principal_angles(A, B)
    return float(np.sqrt(np.sum(np.sin(angles) ** 2)))


def mean_principal_angle(A: np.ndarray, B: np.ndarray) -> float:
    """Mean of all principal angles (in radians). Easy summary statistic."""
    return float(np.mean(principal_angles(A, B)))
