"""Model-class selection shared by the agent and the fine-tuning code.

A QLoRA adapter stores the names of the layers it modifies. Those names depend on the class
used to load the base model: a multimodal checkpoint loaded with its multimodal class has layers
like ``model.language_model.layers.0...``, while a text-only class names them differently. If
training and the agent load the same checkpoint with different classes, PEFT only warns about
missing keys and the agent silently runs without the fine-tuning. Both sides therefore decide
the class here.

Only depends on transformers (no agent imports), so fine-tuning/src can import it.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from transformers import AutoConfig, AutoModelForCausalLM

logger = logging.getLogger("CombustionAgent")

# Config attributes that only exist on checkpoints with non-text encoders.
MULTIMODAL_CONFIG_KEYS = ("vision_config", "audio_config", "visual")


def is_multimodal(config: Any) -> bool:
    """Detect a multimodal checkpoint from its config rather than its name."""
    if any(getattr(config, key, None) is not None for key in MULTIMODAL_CONFIG_KEYS):
        return True
    try:
        from transformers.models.auto.modeling_auto import MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES
    except ImportError:
        return False
    return getattr(config, "model_type", None) in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES


def resolve_multimodal(config: Any, setting: Any = None) -> bool:
    """setting: True/False forces the choice; None or "auto" detects it from the config."""
    if setting is None or (isinstance(setting, str) and setting.strip().lower() == "auto"):
        return is_multimodal(config)
    if isinstance(setting, str):
        return setting.strip().lower() in {"true", "yes", "1", "on"}
    return bool(setting)


def _multimodal_auto_classes() -> list[Any]:
    classes = []
    for name in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText"):
        try:
            import transformers
            classes.append(getattr(transformers, name))
        except AttributeError:
            continue
    return classes


def load_pretrained_model(model_id: str, *, multimodal_setting: Any = None,
                          trust_remote_code: bool = False, **kwargs) -> tuple[Any, bool]:
    """Load model_id with the class chosen by resolve_multimodal; returns (model, multimodal).

    A multimodal checkpoint is loaded with its multimodal class even when only text is used,
    so the layer names match between training and inference. If detection said multimodal but
    no multimodal class accepts the checkpoint, fall back to the text-only class (unless
    multimodal was forced) and log a warning.
    """
    config = AutoConfig.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    multimodal = resolve_multimodal(config, multimodal_setting)
    forced = not (multimodal_setting is None or (isinstance(multimodal_setting, str)
                                                 and multimodal_setting.strip().lower() == "auto"))
    if multimodal:
        errors = []
        for auto_class in _multimodal_auto_classes():
            try:
                model = auto_class.from_pretrained(model_id, trust_remote_code=trust_remote_code, **kwargs)
                return model, True
            except ValueError as exc:  # architecture not registered for this auto class
                errors.append(f"{auto_class.__name__}: {exc}")
        if forced:
            raise ValueError(f"Could not load {model_id} as multimodal: {'; '.join(errors) or 'no class'}")
        logger.warning("Multimodal loading of %s failed (%s); falling back to the text-only class. "
                       "Adapters trained with one class do not fit the other.", model_id, "; ".join(errors))
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=trust_remote_code, **kwargs)
    return model, False


def disable_cache(model: Any) -> None:
    """Turn off the KV cache for training; multimodal configs keep it in text_config too."""
    model.config.use_cache = False
    text_config = getattr(model.config, "text_config", None)
    if text_config is not None:
        text_config.use_cache = False


def adapter_base_model(adapter_dir: str | Path) -> str | None:
    """Base model recorded by PEFT in adapter_config.json (None if unknown)."""
    try:
        data = json.loads((Path(adapter_dir) / "adapter_config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data.get("base_model_name_or_path")


def same_model(a: str | None, b: str | None) -> bool:
    """Compare model identifiers by their last path component, case-insensitively, so a cluster
    path (/home/.../models/Qwen3-8B), a relative path (models/Qwen3-8B) and a Hub ID
    (Qwen/Qwen3-8B) count as the same model."""
    if not a or not b:
        return False
    return Path(str(a).rstrip("/\\")).name.lower() == Path(str(b).rstrip("/\\")).name.lower()
