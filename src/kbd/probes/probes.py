"""Linear probes for binary classification on hidden states."""
from typing import Optional

import numpy as np
from sklearn.linear_model import LogisticRegression


class DifferenceOfMeansProbe:
    """Direction is the (normalized) difference between class means.

    The decision threshold is the midpoint of the two class-mean projections.
    Cheap, robust, and surprisingly competitive with logistic regression on
    well-separated representations.
    """

    def __init__(self) -> None:
        self.direction: Optional[np.ndarray] = None
        self.threshold: Optional[float] = None
        self.pos_mean: Optional[np.ndarray] = None
        self.neg_mean: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DifferenceOfMeansProbe":
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        if not set(np.unique(y).tolist()).issubset({0, 1}):
            raise ValueError("y must be 0/1 binary labels")
        if y.sum() == 0 or y.sum() == len(y):
            raise ValueError("need both positive and negative examples")
        self.pos_mean = X[y == 1].mean(axis=0)
        self.neg_mean = X[y == 0].mean(axis=0)
        d = self.pos_mean - self.neg_mean
        norm = np.linalg.norm(d)
        if norm < 1e-8:
            raise ValueError("class means are degenerate (norm < 1e-8)")
        self.direction = d / norm
        pos_proj = float(self.pos_mean @ self.direction)
        neg_proj = float(self.neg_mean @ self.direction)
        self.threshold = (pos_proj + neg_proj) / 2.0
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=np.float32) @ self.direction

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.score(X) > self.threshold).astype(np.int64)

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(X) == np.asarray(y)))


class LogisticProbe:
    """L2-regularized logistic regression. The "direction" is the unit-normalized
    coefficient vector, which we keep for downstream use in steering and
    cross-model alignment."""

    def __init__(self, C: float = 1.0, max_iter: int = 2000, random_state: int = 0) -> None:
        self._params = dict(C=C, max_iter=max_iter, random_state=random_state)
        self.model: Optional[LogisticRegression] = None
        self.direction: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticProbe":
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        self.model = LogisticRegression(**self._params)
        self.model.fit(X, y)
        coef = self.model.coef_[0]
        norm = np.linalg.norm(coef)
        self.direction = coef / norm if norm > 0 else coef
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("probe not fit")
        return self.model.decision_function(np.asarray(X, dtype=np.float32))

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("probe not fit")
        return self.model.predict(np.asarray(X, dtype=np.float32))

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(X) == np.asarray(y)))
