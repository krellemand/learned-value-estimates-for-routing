"""Construct ONLY Gaussian value-function models, load compatible checkpoints."""

from .critic import GaussianPartialTourValueCritic, MatNetGaussianValue
from .pretrained import extract_state_dict, load_pretrained_encoder, set_encoder_trainable

MODEL_CLASSES = {
    "MatNetGaussianValue": MatNetGaussianValue,
    "GaussianPartialTourValueCritic": GaussianPartialTourValueCritic,
}


def create_model(model_config):
    name = model_config["class_name"]
    if name not in MODEL_CLASSES:
        raise ValueError(f"Unknown value model {name!r}; available: {sorted(MODEL_CLASSES)}")
    return MODEL_CLASSES[name](**model_config.get("kwargs", {}))


def initialize_from_pretraining(model, config):
    """Pretraining: scratch, encoder, or full Gaussian/mean-only checkpoint.

    Full pretrained Gaussian uncertainty requires exact matching
    ``log_std_head.*`` tensors. A mean-only checkpoint is supported only if
    ``allow_mean_only=True``; its std head starts random and needs training.
    Incompatible architectures error even if the caller sets strict=False.
    """
    config = config or {"mode": "scratch"}
    mode = config.get("mode", "scratch")
    if mode == "scratch":
        return {"mode": mode, "std_pretrained": False}
    if mode not in {"encoder", "full"}:
        raise ValueError("pretraining.mode must be scratch, encoder, or full.")
    checkpoint = config.get("checkpoint")
    if not checkpoint:
        raise ValueError(f"Mode {mode!r} requires 'checkpoint'.")
    strict = config.get("strict", True)
    if mode == "encoder":
        report = load_pretrained_encoder(model, checkpoint, strict=strict)
        std_pretrained = False
    else:
        state = extract_state_dict(checkpoint)
        # Only remove outer wrappers, never alter any internal layer names.
        cleaned = {}
        for key, value in state.items():
            while key.startswith(("module.", "model.")):
                key = key.split(".", 1)[1]
            cleaned[key] = value
        own = model.state_dict()
        if isinstance(model, GaussianPartialTourValueCritic):
            mismatched = [
                key for key in cleaned.keys() & own.keys()
                if tuple(cleaned[key].shape) != tuple(own[key].shape)
            ]
            unexpected = sorted(set(cleaned) - set(own))
            missing = sorted(set(own) - set(cleaned))
            if mismatched or missing or unexpected:
                raise ValueError(
                    "Checkpoint is not compatible with GaussianPartialTourValueCritic. "
                    f"Mismatched shapes: {mismatched[:8]}; "
                    f"missing tensors: {missing[:8]}; "
                    f"unexpected tensors: {unexpected[:8]}."
                )
            if strict:
                model.load_state_dict(cleaned, strict=True)
            else:
                model.load_state_dict(cleaned, strict=False)
            report = {
                "loaded_tensors": len(cleaned),
                "std_pretrained": True,
                "missing_std_tensors": [],
            }
            std_pretrained = True
            if config.get("freeze", False):
                for param in model.parameters():
                    param.requires_grad_(False)
            return {
                "mode": mode,
                "checkpoint": checkpoint,
                "std_pretrained": std_pretrained,
                "report": report,
            }

        unexpected = sorted(set(cleaned) - set(own))
        missing = sorted(set(own) - set(cleaned))
        mismatched = [
            key for key in cleaned.keys() & own.keys()
            if tuple(cleaned[key].shape) != tuple(own[key].shape)
        ]
        # We must never silently load a new mean head in place of a pretrained one.
        missing_essential = [k for k in missing if not k.startswith("log_std_head.")]
        missing_std = [k for k in missing if k.startswith("log_std_head.")]
        if mismatched or missing_essential or unexpected:
            raise ValueError(
                "Checkpoint is not compatible with this Gaussian architecture. "
                f"Mismatched shapes: {mismatched[:8]}; "
                f"missing essential tensors: {missing_essential[:8]}; "
                f"unexpected tensors: {unexpected[:8]}. "
                "Use a matching architecture or encoder-only loading."
            )
        if missing_std and not config.get("allow_mean_only", False):
            raise ValueError(
                "Checkpoint has no Gaussian log_std_head. To initialize from a "
                "mean-only critic explicitly set allow_mean_only=True, and "
                "warm up the variance head before using its uncertainty in search."
            )
        if strict and missing_std and len(missing_std) != len(model.log_std_head.state_dict()):
            raise ValueError("Partial Gaussian std head in checkpoint; refusing partial load.")
        model.load_state_dict(cleaned, strict=not bool(missing_std))
        std_pretrained = not bool(missing_std)
        report = {"loaded_tensors": len(cleaned), "std_pretrained": std_pretrained,
                  "missing_std_tensors": missing_std}
    if config.get("freeze", False):
        for param in model.parameters():
            param.requires_grad_(False)
    return {"mode": mode, "checkpoint": checkpoint, "std_pretrained": std_pretrained,
            "report": report}
