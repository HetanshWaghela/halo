"""Generate fixed greedy outputs for an adapter or merged checkpoint."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

MODEL = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16"
REVISION = "a72c56a64fbff24246ca8ffb44e7e445c1d08631"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()

    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    kwargs = {"revision": REVISION, "dtype": torch.bfloat16, "device_map": "cuda"}
    if args.adapter:
        from peft import PeftModel  # noqa: PLC0415 - needed only with --adapter

        base = AutoModelForImageTextToText.from_pretrained(MODEL, **kwargs)
        model = PeftModel.from_pretrained(base, str(args.adapter))
    else:
        kwargs.pop("revision") if args.model != MODEL else None
        model = AutoModelForImageTextToText.from_pretrained(args.model, **kwargs)
    model.eval()
    rows = [json.loads(line) for line in args.rows.read_text().splitlines()]
    out = []
    with torch.inference_mode():
        for row in rows:
            text = tokenizer.apply_chat_template(
                row["messages"][:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").to(model.device)
            generated = model.generate(
                **ids, max_new_tokens=40, do_sample=False, eos_token_id=[1, 106], pad_token_id=0
            )
            completion = generated[0][ids["input_ids"].shape[1] :]
            out.append({"id": row["id"], "output": tokenizer.decode(completion, skip_special_tokens=True)})
    args.output.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"wrote={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
