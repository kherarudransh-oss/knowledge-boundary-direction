"""Loading helpers for activation files saved during phase 2."""
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from kbd.models.activations import load_activations
from kbd.paths import ACTIVATIONS


def activations_path(model_key: str, domain: str, base: Optional[Path] = None) -> Path:
    """Path to the saved activation file for a (model, domain) pair."""
    if base is None:
        base = ACTIVATIONS
    return Path(base) / model_key / f"{domain}.pt"


def load_domain(model_key: str, domain: str, base: Optional[Path] = None) -> Dict:
    """Load a (model, domain) activation file and return a dict with numpy arrays.

    Returns:
      example_ids (List[str]),
      labels (List[str]),
      subtypes (List[str]),
      activations (Dict[int, np.ndarray] of shape (n, hidden)),
      meta (dict).
    """
    p = activations_path(model_key, domain, base)
    payload = load_activations(p)
    acts = {
        int(l): a.numpy().astype(np.float32, copy=False)
        for l, a in payload["activations"].items()
    }
    return {
        "example_ids": list(payload["example_ids"]),
        "labels": list(payload["labels"]),
        "subtypes": list(payload["subtypes"]),
        "activations": acts,
        "meta": dict(payload["meta"]),
    }


def labels_to_binary(labels: List[str]) -> np.ndarray:
    """answerable -> 1, unanswerable -> 0."""
    return np.array([1 if l == "answerable" else 0 for l in labels], dtype=np.int64)
