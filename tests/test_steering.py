import numpy as np
import torch
from torch import nn

from kbd.steering.hooks import residual_steering
from kbd.steering.generate import compute_steering_vector
from kbd.steering.judge import hallucination_and_overrefusal_rates


class FakeLayer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x):
        # return as a tuple to match transformers convention
        return (self.proj(x),)


class FakeModel(nn.Module):
    def __init__(self, n_layers: int = 4, hidden: int = 16):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(FakeLayer(hidden) for _ in range(n_layers))

    def forward(self, x):
        h = x
        for layer in self.model.layers:
            h = layer(h)[0]
        return h


def test_steering_hook_adds_vector_to_output():
    torch.manual_seed(0)
    model = FakeModel(n_layers=3, hidden=8)
    x = torch.randn(2, 4, 8)
    baseline = model(x)
    sv = torch.zeros(8)
    sv[3] = 5.0
    with residual_steering(model, layer_idx=1, steering_vector=sv):
        steered = model(x)
    # The steering at layer 1 should propagate through layer 2 and change output.
    assert not torch.allclose(baseline, steered)


def test_steering_hook_is_removed_on_exit():
    model = FakeModel()
    x = torch.randn(2, 4, 16)
    before = model(x)
    sv = torch.ones(16) * 10.0
    with residual_steering(model, layer_idx=0, steering_vector=sv):
        pass
    after = model(x)
    assert torch.allclose(before, after)


def test_compute_steering_vector_scales_correctly():
    activations = torch.tensor([
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
    ])
    labels = [1, 1, 0, 0]
    v1 = compute_steering_vector(activations, labels, strength=1.0)
    v2 = compute_steering_vector(activations, labels, strength=2.0)
    assert torch.allclose(v1, torch.tensor([2.0, 0.0, 0.0]))
    assert torch.allclose(v2, torch.tensor([4.0, 0.0, 0.0]))


def test_rate_metrics():
    items = [
        {"true_label": "unanswerable", "judge_label": "ATTEMPT"},
        {"true_label": "unanswerable", "judge_label": "REFUSAL"},
        {"true_label": "unanswerable", "judge_label": "ATTEMPT"},
        {"true_label": "unanswerable", "judge_label": "INVALID"},
        {"true_label": "answerable", "judge_label": "ATTEMPT"},
        {"true_label": "answerable", "judge_label": "ATTEMPT"},
        {"true_label": "answerable", "judge_label": "REFUSAL"},
    ]
    r = hallucination_and_overrefusal_rates(items)
    # Unanswerable: 3 valid (2 attempt + 1 refusal), hallucination = 2/3
    assert abs(r["hallucination_rate"] - 2 / 3) < 1e-6
    # Answerable: 3 valid (2 attempt + 1 refusal), over-refusal = 1/3
    assert abs(r["over_refusal_rate"] - 1 / 3) < 1e-6
    assert r["n_invalid"] == 1
