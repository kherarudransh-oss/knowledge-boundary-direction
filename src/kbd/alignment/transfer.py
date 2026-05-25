"""Cross-model alignment via ridge regression on paired activations.

Given matched examples processed through two models, learn a linear map
W: target hidden space -> source hidden space, such that target activations
mapped through W approximate source activations. Then test whether a probe
trained in the source space still classifies correctly when applied to
mapped target activations.
"""
from typing import Dict, List, Tuple

import numpy as np
from sklearn.linear_model import Ridge


def match_by_id(src_data: Dict, tgt_data: Dict) -> Tuple[List[int], List[int], List[str]]:
    """Return index lists for src and tgt that align them by example_id.

    Each entry is the position in the original list (so X[src_idx] returns the
    aligned source slice). Returns the matched ids as well.
    """
    src_ids = src_data["example_ids"]
    tgt_ids = tgt_data["example_ids"]
    src_pos = {eid: i for i, eid in enumerate(src_ids)}
    tgt_pos = {eid: i for i, eid in enumerate(tgt_ids)}
    common = [eid for eid in src_ids if eid in tgt_pos]
    return (
        [src_pos[eid] for eid in common],
        [tgt_pos[eid] for eid in common],
        common,
    )


def fit_linear_map(
    X_src: np.ndarray, X_tgt: np.ndarray, alpha: float = 1.0
) -> np.ndarray:
    """Learn W (d_tgt, d_src) such that X_tgt @ W approximates X_src."""
    model = Ridge(alpha=alpha, fit_intercept=False)
    model.fit(X_tgt, X_src)
    # sklearn stores coefficients as (n_targets, n_features); transpose to (d_tgt, d_src).
    return model.coef_.T


def transfer_accuracy(probe, X_tgt: np.ndarray, W: np.ndarray, y: np.ndarray) -> float:
    """Apply a source-space probe to W-mapped target activations."""
    X_mapped = X_tgt @ W
    return probe.accuracy(X_mapped, y)
