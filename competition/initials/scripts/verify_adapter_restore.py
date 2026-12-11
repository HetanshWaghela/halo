"""Verify that a fresh stage-two adapter restore reproduces the parent logits."""

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from competition.initials.scripts.train_chain import read_adapter_metadata


@dataclass(frozen=True)
class LogitComparison:
    passed: bool
    shape: tuple[int, ...]
    max_abs_diff: float
    max_excess: float
    atol: float
    rtol: float

    def as_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "shape": list(self.shape),
            "max_abs_diff": self.max_abs_diff,
            "max_excess": self.max_excess,
            "atol": self.atol,
            "rtol": self.rtol,
        }


def scalar_float(value: object) -> float:
    if hasattr(value, "item"):
        return float(value.item())  # type: ignore[union-attr]
    return float(value)  # type: ignore[arg-type]


def compare_logits(reference: Any, candidate: Any, *, atol: float, rtol: float) -> LogitComparison:
    reference_shape = tuple(reference.shape)
    candidate_shape = tuple(candidate.shape)
    if reference_shape != candidate_shape:
        raise ValueError(f"logit shapes differ: reference {reference_shape}, restored {candidate_shape}")
    difference = (reference - candidate).abs()
    tolerance = reference.abs() * rtol + atol
    excess = (difference - tolerance).max()
    max_excess = scalar_float(excess)
    max_abs_diff = scalar_float(difference.max())
    return LogitComparison(
        passed=max_excess <= 0.0,
        shape=reference_shape,
        max_abs_diff=max_abs_diff,
        max_excess=max_excess,
        atol=atol,
        rtol=rtol,
    )


def regex_target_paths(model: object, pattern: str) -> list[str]:
    compiled = re.compile(pattern)
    return sorted(name for name, _module in model.named_modules() if compiled.fullmatch(name))  # type: ignore[attr-defined]


def fixture_prompt(tokenizer: object, fixture: Path) -> str:
    row = json.loads(fixture.read_text(encoding="utf-8").splitlines()[0])
    return tokenizer.apply_chat_template(  # type: ignore[attr-defined]
        row["messages"][:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def forward_logits(model: object, tokenizer: object, prompt: str) -> object:
    import torch  # noqa: PLC0415 - this check is intentionally GPU-only

    encoded = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)  # type: ignore[attr-defined]
    with torch.inference_mode():
        output = model(**encoded)
    return output.logits.detach().cpu()


def load_reference_logits(adapter: Path, recipe: dict[str, Any], prompt: str, tokenizer: object) -> object:
    import torch  # noqa: PLC0415 - this check is intentionally GPU-only
    from peft import PeftModel  # noqa: PLC0415 - this check is intentionally GPU-only
    from transformers import AutoModelForImageTextToText  # noqa: PLC0415

    base = AutoModelForImageTextToText.from_pretrained(
        recipe["model_name_or_path"],
        revision=recipe["model_revision"],
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    model = PeftModel.from_pretrained(base, str(adapter))
    model.eval()
    logits = forward_logits(model, tokenizer, prompt)
    del model, base
    torch.cuda.empty_cache()
    return logits


def load_restored_logits(adapter: Path, recipe: dict[str, Any], prompt: str, tokenizer: object) -> object:
    import torch  # noqa: PLC0415 - this check is intentionally GPU-only
    from peft import LoraConfig, get_peft_model  # noqa: PLC0415 - this check is intentionally GPU-only
    from transformers import AutoModelForImageTextToText  # noqa: PLC0415

    from halo.checkpoint.parallel.adapters import restore_adapters  # noqa: PLC0415 - training-image module

    base = AutoModelForImageTextToText.from_pretrained(
        recipe["model_name_or_path"],
        revision=recipe["model_revision"],
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    target_modules = regex_target_paths(base, recipe["lora_target_modules"])
    if not target_modules:
        raise RuntimeError("tail recipe target regex matches no module of the base model")
    config = LoraConfig(
        r=recipe["lora_r"],
        lora_alpha=recipe["lora_alpha"],
        lora_dropout=recipe.get("lora_dropout", 0.0),
        target_modules=target_modules,
        use_rslora=recipe.get("use_rslora", False),
        use_dora=recipe.get("use_dora", False),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, config)
    restored = restore_adapters(str(adapter), model, is_cp_mode=False)
    if restored is None:
        raise RuntimeError(f"no adapter weights found in {adapter}")
    model.eval()
    logits = forward_logits(model, tokenizer, prompt)
    del model, base
    torch.cuda.empty_cache()
    return logits


def verify(adapter: Path, recipe_path: Path, fixture: Path, *, atol: float, rtol: float) -> dict[str, object]:
    import torch  # noqa: PLC0415 - this check is intentionally GPU-only
    from transformers import AutoTokenizer  # noqa: PLC0415 - this check is intentionally GPU-only

    if not torch.cuda.is_available():
        raise RuntimeError("the adapter restore logits check requires CUDA")
    recipe = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    metadata = read_adapter_metadata(adapter)
    tokenizer = AutoTokenizer.from_pretrained(recipe["model_name_or_path"], revision=recipe["model_revision"])
    prompt = fixture_prompt(tokenizer, fixture)
    reference = load_reference_logits(adapter, recipe, prompt, tokenizer)
    restored = load_restored_logits(adapter, recipe, prompt, tokenizer)
    comparison = compare_logits(reference, restored, atol=atol, rtol=rtol)
    result = comparison.as_dict()
    result.update(
        {
            "adapter": str(adapter),
            "recipe": str(recipe_path),
            "fixture": str(fixture),
            "weights_sha256": metadata.weights_sha256,
            "config_sha256": metadata.config_sha256,
            "tensor_count": len(metadata.tensors),
        }
    )
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=1e-3)
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument("--output", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = verify(args.adapter, args.recipe, args.fixture, atol=args.atol, rtol=args.rtol)
    payload = json.dumps(result, sort_keys=True)
    if args.output is not None:
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload, flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
