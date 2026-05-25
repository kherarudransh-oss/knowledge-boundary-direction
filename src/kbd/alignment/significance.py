"""Permutation tests for the cross-model alignment finding.

The headline result from phase 4 is that the first principal angle between
the discriminative subspaces of any two models, after a learned linear map,
is near zero. To rule out chance, we permute class labels and recompute the
angle. Under the null (the alignment is not driven by class structure), the
permuted angle should be much larger than the real one.
"""
from typing import Dict, List, Sequence, Tuple

import numpy as np

from kbd.alignment.subspace import discriminative_basis, principal_angles
from kbd.alignment.transfer import fit_linear_map


def permutation_test_first_angle(
    X_src: np.ndarray,
    X_tgt: np.ndarray,
    y: np.ndarray,
    W: np.ndarray,
    n_permutations: int = 1000,
    n_dirs: int = 5,
    seed: int = 0,
) -> Dict:
    """Permute y, recompute discriminative bases on both sides, recompute first
    principal angle. Returns the observed angle plus the null distribution and
    a one-sided p-value (probability that a random permutation gives an angle
    as small as or smaller than the observed one).

    W is the linear map from target space to source space, fit on the real
    paired activations. It does not depend on y, so we hold it fixed.
    """
    rng = np.random.default_rng(seed)

    B_src = discriminative_basis(X_src, y, n_dirs=n_dirs)
    B_tgt = discriminative_basis(X_tgt, y, n_dirs=n_dirs)
    B_tgt_in_src = W.T @ B_tgt
    observed_angle = float(np.degrees(principal_angles(B_src, B_tgt_in_src)[0]))

    null_angles: List[float] = []
    for _ in range(n_permutations):
        y_perm = rng.permutation(y)
        Bs = discriminative_basis(X_src, y_perm, n_dirs=n_dirs)
        Bt = discriminative_basis(X_tgt, y_perm, n_dirs=n_dirs)
        Bt_in_src = W.T @ Bt
        null_angles.append(float(np.degrees(principal_angles(Bs, Bt_in_src)[0])))

    nulls = np.asarray(null_angles)
    p_value = float((nulls <= observed_angle).mean())
    return {
        "observed_angle_deg": observed_angle,
        "null_mean_deg": float(nulls.mean()),
        "null_std_deg": float(nulls.std()),
        "null_min_deg": float(nulls.min()),
        "null_max_deg": float(nulls.max()),
        "null_p10_deg": float(np.percentile(nulls, 10)),
        "p_value_one_sided": p_value,
        "n_permutations": n_permutations,
        "null_distribution": null_angles,
    }
