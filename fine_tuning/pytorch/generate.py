"""Generate .xosc or .xodr files from scenario descriptions with the base model or a LoRA adapter.

  python -m fine_tuning.pytorch.generate --model <base_dir> [--adapter <lora_dir>] \\
      --target xosc --inputs data/annotated-dataset/description --out outputs/xosc
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from fine_tuning.pytorch.dataset import prompt_for

# adapter_config.json keys written by newer PEFT versions that older ones reject.
NEWER_PEFT_KEYS = ("eva_config", "exclude_modules", "lora_bias")


def strip_newer_peft_keys(adapter_dir):
    path = Path(adapter_dir) / "adapter_config.json"
    config = json.loads(path.read_text())
    if any(key in config for key in NEWER_PEFT_KEYS):
        path.write_text(json.dumps({k: v for k, v in config.items() if k not in NEWER_PEFT_KEYS}, indent=4))


def load(args):
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.bfloat16 if args.device != "cpu" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, device_map=args.device)
    if args.adapter:
        from peft import PeftModel

        if args.fix_adapter_config:
            strip_newer_peft_keys(args.adapter)
        model = PeftModel.from_pretrained(model, args.adapter)
    return tokenizer, model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", help="LoRA adapter directory; omit to run the base model")
    parser.add_argument("--target", choices=["xosc", "xodr"], required=True)
    parser.add_argument("--inputs", required=True, help="folder of .txt descriptions")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--device", default="auto", help="auto, cuda or cpu")
    parser.add_argument("--fix-adapter-config", action="store_true", help=f"drop {', '.join(NEWER_PEFT_KEYS)}")
    args = parser.parse_args()

    tokenizer, model = load(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for description in sorted(Path(args.inputs).glob("*.txt")):
        prompt = prompt_for(description.read_text(encoding="utf-8").strip(), args.target)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        # Keep only the new tokens, not the prompt.
        text = tokenizer.decode(generated[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        (out / f"{description.stem}.{args.target}").write_text(text, encoding="utf-8")
        print(f"{description.name} -> {out / description.stem}.{args.target}")


if __name__ == "__main__":
    main()
