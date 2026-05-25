"""Steered generation for phase 5 causal interventions."""
from contextlib import nullcontext
from typing import Dict, List, Optional, Sequence

import torch
from tqdm.auto import tqdm

from kbd.steering.hooks import residual_steering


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


def generate_responses(
    model,
    tokenizer,
    questions: Sequence[str],
    layer_idx: int,
    steering_vector: Optional[torch.Tensor],
    max_new_tokens: int = 80,
    batch_size: int = 4,
    use_chat_template: bool = True,
    show_progress: bool = True,
) -> List[str]:
    """Generate one response per question. Greedy decoding, deterministic.

    If steering_vector is None or zero, no intervention is applied. Otherwise
    a forward hook on the residual stream at layer_idx adds steering_vector
    to every position at every generation step.
    """
    device = next(model.parameters()).device
    n = len(questions)
    out: List[str] = []
    iterator = range(0, n, batch_size)
    if show_progress:
        iterator = tqdm(iterator, desc="generating")

    no_steer = (
        steering_vector is None
        or torch.allclose(steering_vector, torch.zeros_like(steering_vector))
    )
    cm = nullcontext() if no_steer else residual_steering(model, layer_idx, steering_vector)

    with cm, torch.no_grad():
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
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            prompt_len = enc["input_ids"].shape[1]
            for seq in gen:
                text = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True)
                out.append(text.strip())
    return out


def compute_steering_vector(
    activations: torch.Tensor, labels: Sequence[int], strength: float
) -> torch.Tensor:
    """Build a steering vector at one layer's activations.

    Returns strength * (mean_answerable - mean_unanswerable). The unit of
    'strength' is therefore one full class-mean-separation distance.
    """
    if not isinstance(activations, torch.Tensor):
        activations = torch.as_tensor(activations)
    labels_t = torch.as_tensor(list(labels))
    pos = activations[labels_t == 1].mean(dim=0)
    neg = activations[labels_t == 0].mean(dim=0)
    diff = pos - neg
    return strength * diff
