"""Probe evaluation: layer sweeps and transfer experiments."""
from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.model_selection import train_test_split

from kbd.probes.io import labels_to_binary
from kbd.probes.probes import DifferenceOfMeansProbe


def _split_indices(
    y: np.ndarray, test_size: float, random_state: int
) -> tuple:
    return train_test_split(
        np.arange(len(y)),
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def layer_sweep(
    activations: Dict[int, np.ndarray],
    labels: Sequence[str],
    subtypes: Sequence[str],
    probe_cls=DifferenceOfMeansProbe,
    test_size: float = 0.3,
    random_state: int = 0,
    keep_subtypes: Optional[Sequence[str]] = None,
) -> Dict[int, Dict]:
    """Fit a probe at every layer and report accuracies.

    If keep_subtypes is given, the probe is fit and evaluated only on examples
    whose subtype is in that set (use to restrict unanswerable subtypes; the
    answerable real_fact subtype should usually be included).
    """
    y_all = labels_to_binary(labels)
    sub = np.asarray(subtypes)

    if keep_subtypes is not None:
        mask = np.isin(sub, list(keep_subtypes))
    else:
        mask = np.ones(len(y_all), dtype=bool)

    y = y_all[mask]
    idx_train, idx_test = _split_indices(y, test_size, random_state)

    results: Dict[int, Dict] = {}
    for layer_idx in sorted(activations.keys()):
        X = activations[layer_idx][mask]
        Xtr, Xte = X[idx_train], X[idx_test]
        ytr, yte = y[idx_train], y[idx_test]
        probe = probe_cls()
        probe.fit(Xtr, ytr)
        results[int(layer_idx)] = {
            "train_acc": probe.accuracy(Xtr, ytr),
            "test_acc": probe.accuracy(Xte, yte),
            "direction": probe.direction.copy(),
            "n_train": int(len(ytr)),
            "n_test": int(len(yte)),
        }
    return results


def subtype_transfer(
    activations: Dict[int, np.ndarray],
    labels: Sequence[str],
    subtypes: Sequence[str],
    train_unanswerable_subtype: str = "counterfactual_entity",
    eval_unanswerable_subtypes: Sequence[str] = ("fictional_scenario", "post_2024_specific"),
    probe_cls=DifferenceOfMeansProbe,
    test_size: float = 0.3,
    random_state: int = 0,
) -> Dict[int, Dict]:
    """Train on (real_fact + train_unanswerable_subtype), evaluate on each
    eval_unanswerable_subtype paired with held-out real_fact.

    Returns per-layer dict with in-distribution and transfer accuracies.
    """
    y_all = labels_to_binary(labels)
    sub = np.asarray(subtypes)

    train_mask = (sub == "real_fact") | (sub == train_unanswerable_subtype)
    y_train_pool = y_all[train_mask]
    idx_train, idx_id_test = _split_indices(y_train_pool, test_size, random_state)

    results: Dict[int, Dict] = {}
    for layer_idx in sorted(activations.keys()):
        X = activations[layer_idx]
        Xpool = X[train_mask]
        Xtr, Xid = Xpool[idx_train], Xpool[idx_id_test]
        ytr, yid = y_train_pool[idx_train], y_train_pool[idx_id_test]
        probe = probe_cls()
        probe.fit(Xtr, ytr)

        layer_result = {
            "in_dist_acc": probe.accuracy(Xid, yid),
            "in_dist_n": int(len(yid)),
            "direction": probe.direction.copy(),
            "transfer": {},
        }
        for eval_sub in eval_unanswerable_subtypes:
            # Pair held-out real_fact (from the id test split) with all of this subtype.
            real_fact_test_idx = idx_id_test[y_train_pool[idx_id_test] == 1]
            real_fact_X = Xpool[real_fact_test_idx]

            sub_mask = sub == eval_sub
            X_sub = X[sub_mask]
            y_sub = y_all[sub_mask]
            # Stack and evaluate.
            X_eval = np.concatenate([real_fact_X, X_sub], axis=0)
            y_eval = np.concatenate([np.ones(len(real_fact_X), dtype=np.int64), y_sub], axis=0)
            layer_result["transfer"][eval_sub] = {
                "acc": probe.accuracy(X_eval, y_eval),
                "n_unans": int(sub_mask.sum()),
                "n_ans": int(len(real_fact_X)),
            }
        results[int(layer_idx)] = layer_result
    return results


def peak_layer(sweep: Dict[int, Dict], key: str = "test_acc") -> int:
    """Return the layer index with the highest accuracy in a sweep result."""
    return max(sweep.keys(), key=lambda l: sweep[l][key])


def cross_domain_transfer(
    src_activations: Dict[int, np.ndarray],
    src_labels: Sequence[str],
    tgt_activations: Dict[int, np.ndarray],
    tgt_labels: Sequence[str],
    probe_cls=DifferenceOfMeansProbe,
) -> Dict[int, Dict]:
    """Train a probe on source-domain activations, evaluate on target domain.

    Both domains must share layer indices and hidden size.
    """
    ysrc = labels_to_binary(src_labels)
    ytgt = labels_to_binary(tgt_labels)
    results: Dict[int, Dict] = {}
    for layer_idx in sorted(src_activations.keys()):
        if layer_idx not in tgt_activations:
            continue
        probe = probe_cls()
        probe.fit(src_activations[layer_idx], ysrc)
        results[int(layer_idx)] = {
            "src_acc": probe.accuracy(src_activations[layer_idx], ysrc),
            "tgt_acc": probe.accuracy(tgt_activations[layer_idx], ytgt),
            "n_src": int(len(ysrc)),
            "n_tgt": int(len(ytgt)),
        }
    return results
