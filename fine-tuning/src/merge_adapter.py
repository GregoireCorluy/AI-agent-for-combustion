from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer

from config import DEFAULT_CONFIG_PATH, load_config
from model import load_model, load_processor

# Save the base model with the adapter merged in, as a standalone checkpoint. It is loaded with
# the same class as the base model (text-only or multimodal), so the agent can use it like any
# other model. For a multimodal model, the processor files are saved too, otherwise the merged
# folder would no longer be a complete multimodal checkpoint.

def main():
    parser = argparse.ArgumentParser(description="Optional: merge a LoRA adapter into the base model")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--run-name", default=None, help="Merge a named training run; defaults to latest")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    model_cfg = dict(config.section("model"))
    model_cfg["name_or_path"] = config.model_name_or_path()
    trust_remote_code = bool(model_cfg.get("trust_remote_code", False))
    base, multimodal = load_model(model_cfg, dtype=torch.bfloat16, device_map="cpu")
    run_name, adapter_dir = config.resolve_adapter(args.run_name)
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    if args.output:
        output = config.path(args.output)
    elif run_name:
        output = adapter_dir.parent / "merged"
    else:
        output = config.path(f"outputs/{Path(model_cfg['name_or_path']).name.lower()}-merged")
    output.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(output, safe_serialization=True)
    processor = load_processor(model_cfg["name_or_path"], trust_remote_code) if multimodal else None
    if processor is not None:
        processor.save_pretrained(output)  # includes the tokenizer
    else:
        AutoTokenizer.from_pretrained(
            model_cfg["name_or_path"], trust_remote_code=trust_remote_code
        ).save_pretrained(output)
    print(f"Merged {'multimodal' if multimodal else 'text-only'} model written to {output}")


if __name__ == "__main__":
    main()
