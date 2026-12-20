"""Utilities for importing MatNet encoder parameters from Analysis1."""

from pathlib import Path
from collections.abc import Mapping

import torch
import torch.nn as nn


def _looks_like_state_dict(obj):
    return (
        isinstance(obj, Mapping)
        and len(obj) > 0
        and all(isinstance(k, str) for k in obj)
        and all(torch.is_tensor(v) for v in obj.values())
    )


def extract_state_dict(checkpoint, map_location="cpu"):
    """Accept a checkpoint path, checkpoint dict, or raw state_dict."""
    if isinstance(checkpoint, (str, Path)):
        checkpoint = torch.load(checkpoint, map_location=map_location)

    if _looks_like_state_dict(checkpoint):
        return dict(checkpoint)

    if not isinstance(checkpoint, Mapping):
        raise TypeError("Checkpoint must be a path or mapping.")

    for key in ("model_state_dict", "state_dict"):
        state = checkpoint.get(key)
        if _looks_like_state_dict(state):
            return dict(state)

    raise ValueError(
        "Could not find a state_dict. Expected a raw state_dict or "
        "a checkpoint containing 'model_state_dict' or 'state_dict'."
    )


def _clean_outer_prefixes(state_dict):
    cleaned = {}
    for key, value in state_dict.items():
        for prefix in ("module.", "model."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        cleaned[key] = value
    return cleaned


def extract_encoder_state_dict(
    checkpoint,
    source_prefix="encoder.",
    map_location="cpu",
):
    """Extract Analysis1 encoder keys and strip the 'encoder.' prefix."""
    state = extract_state_dict(checkpoint, map_location=map_location)
    state = _clean_outer_prefixes(state)

    encoder_state = {
        key[len(source_prefix):]: value
        for key, value in state.items()
        if key.startswith(source_prefix)
    }

    if not encoder_state:
        raise ValueError(
            f"No keys starting with {source_prefix!r} were found. "
            f"Example keys: {list(state)[:10]}"
        )

    return encoder_state


def load_pretrained_encoder(
    model: nn.Module,
    checkpoint,
    source_prefix="encoder.",
    strict=True,
    map_location="cpu",
):
    """
    Load only the old supervised MatNet encoder into model.encoder.

    With strict=True, the new encoder architecture must match the old one.
    This is recommended for controlled experiments.
    """
    if not hasattr(model, "encoder"):
        raise AttributeError(
            f"{type(model).__name__} has no 'encoder' attribute."
        )

    encoder_state = extract_encoder_state_dict(
        checkpoint,
        source_prefix=source_prefix,
        map_location=map_location,
    )

    try:
        result = model.encoder.load_state_dict(
            encoder_state,
            strict=strict,
        )
    except RuntimeError as exc:
        raise RuntimeError(
            "Pretrained encoder is incompatible with the target encoder. "
            "For strict loading, embed_dim, encoder layers, heads, FFN size, "
            "normalization, bias and embedding setup must match Analysis1.\n\n"
            f"Original error:\n{exc}"
        ) from exc

    return {
        "loaded_tensors": len(encoder_state),
        "missing_keys": list(result.missing_keys),
        "unexpected_keys": list(result.unexpected_keys),
    }


def set_encoder_trainable(model: nn.Module, trainable: bool):
    """Freeze or unfreeze model.encoder."""
    if not hasattr(model, "encoder"):
        raise AttributeError(
            f"{type(model).__name__} has no 'encoder' attribute."
        )

    for parameter in model.encoder.parameters():
        parameter.requires_grad = trainable
