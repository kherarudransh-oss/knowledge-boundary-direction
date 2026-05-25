"""Model and tokenizer loading."""
from typing import Any, Dict, Tuple

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from kbd.paths import CONFIGS


def load_models_config() -> Dict[str, Any]:
    with open(CONFIGS / "models.yaml") as f:
        return yaml.safe_load(f)


def model_info(model_key: str) -> Dict[str, Any]:
    config = load_models_config()
    if model_key not in config["models"]:
        raise KeyError(
            f"unknown model key {model_key!r}; "
            f"available: {sorted(config['models'].keys())}"
        )
    return config["models"][model_key]


def load_model_and_tokenizer(
    model_key: str,
    device_map: str = "auto",
    dtype: torch.dtype = torch.float16,
    quant_4bit: bool = False,
) -> Tuple[Any, Any]:
    """Load model + tokenizer by key from models.yaml.

    Sets left-padding on the tokenizer so the last token is consistently the
    final non-pad token across the batch.
    """
    info = model_info(model_key)
    hf_id = info["hf_id"]

    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs: Dict[str, Any] = {"device_map": device_map}
    if quant_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    else:
        kwargs["torch_dtype"] = dtype

    model = AutoModelForCausalLM.from_pretrained(hf_id, **kwargs)
    model.eval()
    return model, tokenizer


def get_transformer_layers(model) -> Any:
    """Return the list of transformer blocks from a HF causal LM.

    Works for Llama, Mistral, Qwen, Phi, and other modern architectures whose
    blocks live at `model.model.layers`. Raises if the structure is unfamiliar.
    """
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return model.gpt_neox.layers
    raise ValueError(
        f"could not locate transformer block list on model of type {type(model).__name__}"
    )


def hidden_size(model) -> int:
    return model.config.hidden_size


def num_hidden_layers(model) -> int:
    return model.config.num_hidden_layers


def select_extraction_layers(num_layers: int, stride: int = 4) -> list:
    """Indices to extract: every stride-th layer, plus the first and last."""
    layers = list(range(0, num_layers, stride))
    if (num_layers - 1) not in layers:
        layers.append(num_layers - 1)
    return sorted(set(layers))
