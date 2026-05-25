import tempfile
from pathlib import Path

import torch

from kbd.models import activations as act


def test_save_load_roundtrip():
    layer_acts = {
        0: torch.randn(5, 16, dtype=torch.float16),
        4: torch.randn(5, 16, dtype=torch.float16),
    }
    ids = [f"id{i}" for i in range(5)]
    labels = ["answerable", "answerable", "unanswerable", "unanswerable", "answerable"]
    subtypes = ["real_fact"] * 2 + ["counterfactual_entity"] * 2 + ["real_fact"]

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "test.pt"
        act.save_activations(p, layer_acts, ids, labels, subtypes, meta={"k": "v"})
        loaded = act.load_activations(p)

    assert loaded["example_ids"] == ids
    assert loaded["labels"] == labels
    assert loaded["subtypes"] == subtypes
    assert loaded["layer_indices"] == [0, 4]
    assert loaded["meta"]["k"] == "v"
    assert torch.allclose(loaded["activations"][0], layer_acts[0])
    assert loaded["activations"][0].dtype == torch.float16
