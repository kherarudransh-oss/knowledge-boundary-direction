import numpy as np

from kbd.probes.probes import DifferenceOfMeansProbe, LogisticProbe
from kbd.probes import evaluation


def _make_separable(n_per_class: int = 100, dim: int = 32, sep: float = 2.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    direction = rng.standard_normal(dim)
    direction /= np.linalg.norm(direction)
    pos = rng.standard_normal((n_per_class, dim)) + sep * direction
    neg = rng.standard_normal((n_per_class, dim)) - sep * direction
    X = np.concatenate([pos, neg], axis=0).astype(np.float32)
    y = np.concatenate([np.ones(n_per_class, dtype=np.int64), np.zeros(n_per_class, dtype=np.int64)])
    return X, y, direction


def test_dom_recovers_separating_direction():
    X, y, true_dir = _make_separable(sep=3.0)
    probe = DifferenceOfMeansProbe().fit(X, y)
    cos = float(probe.direction @ true_dir)
    assert abs(cos) > 0.9
    assert probe.accuracy(X, y) > 0.95


def test_logistic_recovers_separating_direction():
    X, y, true_dir = _make_separable(sep=3.0)
    probe = LogisticProbe().fit(X, y)
    cos = float(probe.direction @ true_dir)
    assert abs(cos) > 0.9
    assert probe.accuracy(X, y) > 0.95


def test_layer_sweep_runs():
    X, y, _ = _make_separable(sep=2.5)
    activations = {0: X, 4: X, 8: X}
    labels = ["answerable" if v == 1 else "unanswerable" for v in y]
    subtypes = ["real_fact" if v == 1 else "counterfactual_entity" for v in y]
    res = evaluation.layer_sweep(activations, labels, subtypes)
    assert set(res.keys()) == {0, 4, 8}
    for layer, info in res.items():
        assert "test_acc" in info
        assert info["test_acc"] > 0.85


def test_subtype_transfer_runs():
    rng = np.random.default_rng(0)
    dim = 16
    X = rng.standard_normal((200, dim)).astype(np.float32)
    direction = rng.standard_normal(dim)
    direction /= np.linalg.norm(direction)
    y = (X @ direction > 0).astype(np.int64)
    labels = ["answerable" if v == 1 else "unanswerable" for v in y]
    # Half the unanswerable are counterfactual, half fictional.
    subtypes = []
    fic_count = 0
    for v in y:
        if v == 1:
            subtypes.append("real_fact")
        else:
            subtypes.append("fictional_scenario" if fic_count % 2 == 0 else "counterfactual_entity")
            fic_count += 1
    activations = {0: X, 4: X}
    res = evaluation.subtype_transfer(activations, labels, subtypes)
    assert set(res.keys()) == {0, 4}
    for layer, info in res.items():
        assert "in_dist_acc" in info
        assert "fictional_scenario" in info["transfer"]
