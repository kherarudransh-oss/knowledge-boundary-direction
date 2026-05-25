"""Residual stream activation extraction at the final input token position."""
from contextlib import contextmanager
from typing import Dict, List, Optional, Sequence

import torch
from tqdm.auto import tqdm

from kbd.models.loader import get_transformer_layers


@contextmanager
def _hooks(model, layer_indices: Sequence[int], captures: Dict[int, torch.Tensor]):
    """Register forward hooks on the specified transformer blocks.

    Each block's forward output is a tuple whose first element is the hidden
    state after the block. We store this for the requested layer indices, then
    remove the hooks when the context exits.
    """
    layers = get_transformer_layers(model)
    handles = []

    def make_hook(idx: int):
        def hook(_module, _input, output):
            h = output[0] if isinstance(output, tuple) else output
            captures[idx] = h.detach()
        return hook

    for idx in layer_indices:
        handles.append(layers[idx].register_forward_hook(make_hook(idx)))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def _build_prompts(
    questions: Sequence[str], tokenizer, use_chat_template: bool
) -> List[str]:
    if not use_chat_template:
        return list(questions)
    return [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": q}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for q in questions
    ]


def extract_last_token_activations(
    model,
    tokenizer,
    questions: Sequence[str],
    layer_indices: Sequence[int],
    batch_size: int = 8,
    use_chat_template: bool = True,
    device: Optional[str] = None,
    show_progress: bool = True,
) -> Dict[int, torch.Tensor]:
    """Run the model on each question and capture residual stream at the last
    input token, at every requested layer.

    Returns a dict mapping layer index to a (n_questions, hidden_size) tensor
    on CPU in float16.
    """
    if device is None:
        device = next(model.parameters()).device
    layer_indices = sorted(set(layer_indices))
    per_layer: Dict[int, List[torch.Tensor]] = {l: [] for l in layer_indices}

    iterator = range(0, len(questions), batch_size)
    if show_progress:
        iterator = tqdm(iterator, desc="batches")

    captures: Dict[int, torch.Tensor] = {}
    with _hooks(model, layer_indices, captures), torch.no_grad():
        for start in iterator:
            batch = questions[start : start + batch_size]
            prompts = _build_prompts(batch, tokenizer, use_chat_template)
            enc = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(device)
            _ = model(**enc)
            # Left padding means the final position is always the last token.
            for l in layer_indices:
                h = captures[l]  # (batch, seq, hidden)
                last = h[:, -1, :].to(torch.float16).cpu()
                per_layer[l].append(last)
            captures.clear()

    return {l: torch.cat(per_layer[l], dim=0) for l in layer_indices}


def save_activations(
    path,
    layer_acts: Dict[int, torch.Tensor],
    example_ids: Sequence[str],
    labels: Sequence[str],
    subtypes: Sequence[str],
    meta: Optional[dict] = None,
) -> None:
    """Save extracted activations and example metadata to a single .pt file."""
    payload = {
        "example_ids": list(example_ids),
        "labels": list(labels),
        "subtypes": list(subtypes),
        "layer_indices": sorted(layer_acts.keys()),
        "activations": {int(l): v for l, v in layer_acts.items()},
        "meta": dict(meta or {}),
    }
    torch.save(payload, path)


def load_activations(path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)
