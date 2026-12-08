#!/usr/bin/env python3
"""Load a packaged SFT adapter for inference or continued LoRA training."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_ADAPTER = ROOT / "adapters/Qwen2.5-3B-Instruct_neutral_sft"


def load_sft_model(adapter=DEFAULT_ADAPTER, *, base_model=None, device="cuda:0",
                   is_trainable=False, dtype=None, offline=False):
    """Return (PeftModel, tokenizer); only LoRA parameters train when requested.

    The base defaults to the public ID and pinned revision in adapter_config.json.
    Pass base_model='/path/to/downloaded/model' for a local base instead.
    """
    import torch
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    adapter = Path(adapter).resolve()
    config_path = adapter / "adapter_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing adapter config: {config_path}")
    weights = adapter / "adapter_model.safetensors"
    if not weights.is_file():
        raise FileNotFoundError(f"Missing weights: {weights}. Run git lfs pull.")
    with weights.open("rb") as source:
        if source.read(128).startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError("Weights are a Git LFS pointer. Run git lfs install && git lfs pull.")
    saved = json.loads(config_path.read_text(encoding="utf-8"))
    base = str(base_model or saved["base_model_name_or_path"])
    local = Path(base).is_dir()
    kwargs = {"local_files_only": local or offline}
    if not local and base == saved["base_model_name_or_path"] and saved.get("revision"):
        kwargs["revision"] = saved["revision"]
    config = AutoConfig.from_pretrained(base, **kwargs)
    model_class = AutoModelForCausalLM
    if config.model_type in {"qwen3_5", "qwen3_5_text"}:
        from transformers import Qwen3_5ForCausalLM
        model_class = Qwen3_5ForCausalLM
    device = torch.device(device)
    if dtype is None:
        dtype = torch.float32
        if device.type == "cuda":
            with torch.cuda.device(device):
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = model_class.from_pretrained(base, dtype=dtype, **kwargs)
    model = PeftModel.from_pretrained(
        model, str(adapter), is_trainable=is_trainable, local_files_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(str(adapter), local_files_only=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "left"
    model.to(device)
    model.config.use_cache = not is_trainable
    if is_trainable:
        model.train()
    else:
        model.requires_grad_(False)
        model.eval()
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--base-model", help="Local base directory; otherwise download the pinned public base")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--offline", action="store_true", help="Only use local Hugging Face cache/files")
    parser.add_argument("--context", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    args = parser.parse_args()
    import torch
    from train_sft import parse_prediction, prompt

    model, tokenizer = load_sft_model(
        args.adapter, base_model=args.base_model, device=args.device, offline=args.offline,
    )
    row = {"context": args.context, "question": args.question}
    inputs = tokenizer(prompt(row, tokenizer), return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        result = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    raw = tokenizer.decode(result[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    print(json.dumps({"raw_output": raw, **parse_prediction(raw)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
