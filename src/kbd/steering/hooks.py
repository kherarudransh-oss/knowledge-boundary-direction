"""Causal steering of generation via forward hooks on residual stream.

Adds a scaled vector to the output of one transformer block during the forward
pass. Because forward hooks fire for every token generated (prefill and each
autoregressive step), the intervention applies throughout generation.
"""
from contextlib import contextmanager
from typing import Iterator

import torch

from kbd.models.loader import get_transformer_layers


@contextmanager
def residual_steering(
    model,
    layer_idx: int,
    steering_vector: torch.Tensor,
) -> Iterator[None]:
    """While inside this context, add steering_vector to layer_idx's output.

    The vector is broadcast over batch and sequence dimensions. It is moved to
    the model's device and dtype on entry. If steering_vector is the zero
    vector, this is a no-op (still installs the hook, for symmetry).
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    sv = steering_vector.detach().to(device=device, dtype=dtype)
    layers = get_transformer_layers(model)

    def hook(_module, _input, output):
        if isinstance(output, tuple):
            return (output[0] + sv,) + output[1:]
        return output + sv

    handle = layers[layer_idx].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()
