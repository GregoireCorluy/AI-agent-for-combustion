from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoProcessor, AutoTokenizer, BitsAndBytesConfig

# The model-class choice is shared with the agent (src/CombustionAgent/model_loading.py), so an
# adapter trained here has the same layer names as the model the agent loads.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
from CombustionAgent.model_loading import disable_cache, load_pretrained_model  # noqa: E402

# This module provides utilities for loading and configuring models for fine-tuning.
# Text-only and multimodal checkpoints are both supported; multimodal ones are used for text only.

# Module-name parts of non-language components (vision/audio encoders, projectors). LoRA is not
# applied there: the training data is text, so these layers would never receive a gradient.
NON_LANGUAGE_MODULE_PARTS = {
    "visual", "vision", "vision_tower", "vision_model", "image_encoder",
    "audio", "audio_tower", "audio_model",
    "merger", "multi_modal_projector", "mm_projector",
}


def torch_dtype(name: str):
    supported = {"bfloat16": torch.bfloat16, "float16": torch.float16}
    if name not in supported:
        raise ValueError(f"Unsupported compute dtype {name!r}")
    return supported[name]


def load_tokenizer(model_name: str, trust_remote_code: bool = False):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
        clean_up_tokenization_spaces=False, # could add a "add_special_tokens=False" option to avoid problems with other models which add speical tokens with the tokenizer
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_processor(model_name: str, trust_remote_code: bool = False):
    """Processor of a multimodal checkpoint (None if the checkpoint has none)."""
    try:
        return AutoProcessor.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    except ImportError as exc:  # e.g. Qwen3.5's video processor needs torchvision, even for text
        print(f"WARNING: processor of {model_name} needs a missing package: {exc}")
        return None
    except (OSError, ValueError):
        return None


def _quantization(quant_config: dict):
    return BitsAndBytesConfig(
        load_in_4bit=bool(quant_config.get("load_in_4bit", True)),
        bnb_4bit_quant_type=quant_config.get("quant_type", "nf4"),
        bnb_4bit_use_double_quant=bool(quant_config.get("double_quant", True)),
        bnb_4bit_compute_dtype=torch_dtype(quant_config.get("compute_dtype", "bfloat16")),
    )


def load_model(model_config: dict, **kwargs):
    """Load the base model with the class the agent will also use; returns (model, multimodal).

    model_config["multimodal"]: "auto" (default, detected from the checkpoint config), true or false.
    """
    model, multimodal = load_pretrained_model(
        model_config["name_or_path"],
        multimodal_setting=model_config.get("multimodal", "auto"),
        trust_remote_code=bool(model_config.get("trust_remote_code", False)),
        **kwargs,
    )
    print(f"Loaded {model_config['name_or_path']} as {'multimodal' if multimodal else 'text-only'} "
          f"({type(model).__name__})")
    return model, multimodal


def language_linear_targets(model) -> list[str]:
    """Names of all linear layers of the language model, for LoRA.

    Same set as PEFT's "all-linear" for a text-only model (every linear layer except the output
    head), but without the vision/audio encoders and projectors of a multimodal model. Works for
    any architecture, e.g. the linear-attention layers of Qwen3.5, without hard-coded names.
    """
    output_layer = model.get_output_embeddings()
    targets = []
    for name, module in model.named_modules():
        # bitsandbytes' Linear4bit subclasses torch.nn.Linear, so quantized layers are included.
        if not isinstance(module, torch.nn.Linear) or module is output_layer:
            continue
        if any(part in NON_LANGUAGE_MODULE_PARTS for part in name.split(".")):
            continue
        targets.append(name)
    if not targets:
        raise ValueError("No language-model linear layers found for LoRA")
    return targets


def _lora_targets(model, lora_config: dict, multimodal: bool):
    setting = lora_config.get("target_modules", "language-linear")
    if setting == "language-linear":
        targets = language_linear_targets(model)
        print(f"LoRA targets: {len(targets)} language-model linear layers")
        return targets
    if setting == "all-linear" and multimodal:
        print("WARNING: target_modules 'all-linear' also adds LoRA to the vision encoder and "
              "projector, which text-only training never updates; 'language-linear' avoids this.")
    return setting


def load_train_model(model_config: dict, quant_config: dict, lora_config: dict):
    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA requires CUDA and a CUDA-enabled PyTorch installation")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    dtype = torch_dtype(quant_config.get("compute_dtype", "bfloat16"))
    model, multimodal = load_model(
        model_config,
        quantization_config=_quantization(quant_config),
        dtype=dtype,
        device_map={"": local_rank},
    )
    disable_cache(model)
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=int(lora_config.get("r", 16)),
            lora_alpha=int(lora_config.get("alpha", 32)),
            lora_dropout=float(lora_config.get("dropout", 0.05)),
            target_modules=_lora_targets(model, lora_config, multimodal),
            bias=lora_config.get("bias", "none"),
            task_type=lora_config.get("task_type", "CAUSAL_LM"),
        ),
    )
    model.print_trainable_parameters()
    return model, multimodal


def load_base_model(model_config: dict, quant_config: dict):
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    dtype = torch_dtype(quant_config.get("compute_dtype", "bfloat16"))
    model, _ = load_model(
        model_config,
        quantization_config=_quantization(quant_config),
        dtype=dtype,
        device_map={"": local_rank},
    )
    return model
