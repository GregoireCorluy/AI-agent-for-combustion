"""Load and serve role-specific local Hugging Face models."""
from __future__ import annotations

import contextlib
import gc
from dataclasses import dataclass
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor, AutoTokenizer, BitsAndBytesConfig

from .console import logger

# Config attributes that only exist on checkpoints with non-text encoders.
_MULTIMODAL_CONFIG_KEYS = ("vision_config", "audio_config", "visual")


def _is_multimodal(config: Any) -> bool:
    """Detect a multimodal checkpoint from its config rather than its name."""
    if any(getattr(config, key, None) is not None for key in _MULTIMODAL_CONFIG_KEYS):
        return True
    try:
        from transformers.models.auto.modeling_auto import MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES
    except ImportError:
        return False
    return getattr(config, "model_type", None) in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES


@dataclass
class LoadedModel:
    model: Any
    processor: Any
    multimodal: bool


class ModelManager:
    """Registry of model roles. Models in the initial configuration load eagerly."""

    def __init__(self, models: dict[str, dict[str, Any]] | None = None):
        self.specs: dict[str, dict[str, Any]] = {}
        self.loaded: dict[str, LoadedModel] = {}
        for name, spec in (models or {}).items():
            self.register_model(name, spec, load=True)

    def register_model(self, name: str, spec: dict[str, Any], load: bool = False) -> None:
        """Register another role and optionally load it immediately."""
        self.specs[name] = dict(spec)
        if load:
            self.load_model(name)

    def load_model(self, name: str) -> LoadedModel:
        if name in self.loaded:
            return self.loaded[name]
        if name not in self.specs:
            raise KeyError(f"No model configuration registered for role {name!r}")

        spec = self.specs[name]
        alias_of = spec.get("alias_of")
        if alias_of:
            self.loaded[name] = self.load_model(alias_of)
            return self.loaded[name]
        model_id = spec["model"]
        trust_remote_code = bool(spec.get("trust_remote_code", False))
        config = AutoConfig.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        # spec["multimodal"] may force True/False; None (or absent) means detect from the config.
        forced = spec.get("multimodal")
        multimodal = bool(forced) if forced is not None else _is_multimodal(config)

        quantization = spec.get("quantization", "4bit")
        kwargs: dict[str, Any] = {"device_map": spec.get("device_map", "auto"),
                                  "trust_remote_code": trust_remote_code}
        if quantization == "4bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=spec.get("quant_type", "nf4"),
                bnb_4bit_use_double_quant=bool(spec.get("double_quant", True)),
                bnb_4bit_compute_dtype=self._dtype(spec.get("compute_dtype", "bfloat16")),
            )
        elif quantization in {"bfloat16", "float16", "float32"}:
            kwargs["dtype"] = self._dtype(quantization)
        elif quantization != "none":
            raise ValueError(f"Unsupported quantization {quantization!r} for model {name!r}")

        model = None
        if multimodal:
            try:
                from transformers import AutoModelForMultimodalLM
                model = AutoModelForMultimodalLM.from_pretrained(model_id, **kwargs)
            except (ImportError, ValueError) as exc:
                # ValueError: this architecture is not registered as multimodal.
                if forced:
                    raise
                logger.warning("Role %r: multimodal loading of %s failed (%s); "
                               "falling back to the text-only loader.", name, model_id, exc)
                multimodal = False
        if model is None:
            model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)

        processor = (
            AutoProcessor.from_pretrained(model_id, trust_remote_code=trust_remote_code)
            if multimodal
            else AutoTokenizer.from_pretrained(model_id, clean_up_tokenization_spaces=False,
                                               trust_remote_code=trust_remote_code)
        )
        logger.info("Role %r: loaded %s as %s (model_type=%s)", name, model_id,
                    "multimodal" if multimodal else "text-only", getattr(config, "model_type", "?"))

        adapter = spec.get("adapter")
        if adapter:
            logger.info(f"Role {name}: loading PEFT adapter {adapter} for model {model_id}")
            model = PeftModel.from_pretrained(model, adapter) # combination of base model and adapter
        model.eval()
        if hasattr(processor, "pad_token") and processor.pad_token is None:
            processor.pad_token = processor.eos_token

        loaded = LoadedModel(model=model, processor=processor, multimodal=multimodal)
        self.loaded[name] = loaded
        return loaded

    @staticmethod
    def _dtype(name: str) -> torch.dtype:
        try:
            return {"bfloat16": torch.bfloat16, "float16": torch.float16,
                    "float32": torch.float32}[name]
        except KeyError as exc:
            raise ValueError(f"Unsupported torch dtype {name!r}") from exc

    def generate(self, role: str, messages: list[dict[str, str]], *, max_new_tokens: int = 1024,
                 do_sample: bool = False, enable_thinking: bool = False) -> str:
        loaded = self.loaded.get(role) or self.load_model(role)
        processor, model = loaded.processor, loaded.model
        tokenizer = getattr(processor, "tokenizer", processor)
        # tokenize=True is required: processors (multimodal) default to tokenize=False and
        # would return the formatted prompt as a plain string instead of tensors.
        template_kwargs = {"add_generation_prompt": True, "tokenize": True, "return_tensors": "pt"}
        if loaded.multimodal:
            template_kwargs["return_dict"] = True
            # Multimodal chat templates expect content as a list of typed parts.
            messages = [
                {**message, "content": [{"type": "text", "text": message["content"]}]}
                if isinstance(message.get("content"), str) else message
                for message in messages
            ]
        try:
            inputs = processor.apply_chat_template(
                messages, enable_thinking=enable_thinking, **template_kwargs
            )
        except TypeError:
            inputs = processor.apply_chat_template(messages, **template_kwargs)
        if isinstance(inputs, str):
            raise TypeError(f"Chat template for role {role!r} returned text instead of token ids; "
                            f"processor type: {type(processor).__name__}")
        if isinstance(inputs, torch.Tensor):
            inputs = {"input_ids": inputs}
        if hasattr(inputs, "to"):
            inputs = inputs.to(model.device)
        else:
            inputs = {key: value.to(model.device) if hasattr(value, "to") else value
                      for key, value in inputs.items()}
        # A role aliasing an adapter-wrapped model can run on the bare base weights
        # (spec "disable_adapter": True) without loading a second copy of the model.
        adapter_off = (bool(self.specs.get(role, {}).get("disable_adapter"))
                       and isinstance(model, PeftModel))
        with torch.inference_mode(), (model.disable_adapter() if adapter_off else contextlib.nullcontext()):
            output = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                    do_sample=do_sample,
                                    pad_token_id=getattr(tokenizer, "pad_token_id", None),
                                    eos_token_id=getattr(tokenizer, "eos_token_id", None))
        input_ids = inputs["input_ids"]
        new_ids = output[0][input_ids.shape[-1]:]
        raw = tokenizer.decode(new_ids, skip_special_tokens=False)
        if "</think>" in raw:
            raw = raw.rsplit("</think>", 1)[1]
            return tokenizer.decode(tokenizer.encode(raw, add_special_tokens=False),
                                     skip_special_tokens=True).strip()
        if enable_thinking and new_ids.shape[-1] >= max_new_tokens:
            # Stopped by the token limit before </think>: this is unfinished reasoning, not an
            # answer. Returning it would let callers parse JSON quoted inside the reasoning
            # (e.g. an earlier tool call recalled by the model) as if it were the decision.
            logger.warning("Role %r: reply hit max_new_tokens=%d while still thinking; "
                           "the unfinished reasoning was discarded.", role, max_new_tokens)
            return ""
        return tokenizer.decode(new_ids, skip_special_tokens=True).strip()

    def unload_model(self, name: str | None = None) -> None:
        names = [name] if name else list(self.loaded)
        for role in names:
            self.loaded.pop(role, None)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
