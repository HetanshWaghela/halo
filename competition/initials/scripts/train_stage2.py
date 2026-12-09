"""Start a fresh short SFT run from an existing LoRA adapter."""

# ruff: noqa: T201
import argparse
import sys
from pathlib import Path

ADAPTER_WEIGHT_NAMES = ("adapter_model.safetensors", "adapter_model.bin")


def validate_adapter_dir(path: Path) -> None:
    if not path.is_dir():
        raise ValueError(f"initial adapter directory does not exist: {path}")
    if not (path / "adapter_config.json").is_file():
        raise ValueError(f"initial adapter has no adapter_config.json: {path}")
    if not any((path / name).is_file() for name in ADAPTER_WEIGHT_NAMES):
        raise ValueError(f"initial adapter has none of {ADAPTER_WEIGHT_NAMES}: {path}")


def install_adapter_restore(sft_module, restore_adapters, adapter_dir: Path):
    original_run_trainer = sft_module.run_trainer

    def run_with_adapter_restore(trainer, context, *, method_name, extra_start_log=None):
        restored = restore_adapters(str(adapter_dir), trainer.model, is_cp_mode=context.parallelism_config.is_cp_mode)
        if restored is None:
            raise RuntimeError(f"no adapter weights found in {adapter_dir}")
        print(f"initial_adapter_restored={restored}", flush=True)
        return original_run_trainer(trainer, context, method_name=method_name, extra_start_log=extra_start_log)

    sft_module.run_trainer = run_with_adapter_restore
    return original_run_trainer


def run_stage2(recipe: Path, adapter_dir: Path) -> None:
    from halo.checkpoint.parallel.adapters import restore_adapters  # noqa: PLC0415 - training image only
    from scripts.training import sft  # noqa: PLC0415 - the Halo checkout root is on sys.path at runtime

    install_adapter_restore(sft, restore_adapters, adapter_dir)
    old_argv = sys.argv
    sys.argv = ["scripts/training/sft.py", str(recipe)]
    try:
        sft.with_distributed_teardown(sft.main)()
    finally:
        sys.argv = old_argv


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--initial-adapter", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    validate_adapter_dir(args.initial_adapter)
    run_stage2(args.recipe, args.initial_adapter)


if __name__ == "__main__":
    main()
