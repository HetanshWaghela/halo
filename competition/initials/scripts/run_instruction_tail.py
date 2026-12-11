"""Validate, assemble, hash and train the instruction-preserving continuation tail."""

import argparse
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from competition.initials.data.tail_assembler import (
    PINNED_EXISTING_REPLAY_SHA256,
    PINNED_TYPING_SHA256,
    assemble_tail,
    validate_answer_manifest,
)
from competition.initials.evaluation.jsonl import sha256_file, write_json
from competition.initials.scripts import train_stage2

DEFAULT_TYPING = Path("/data/home/build/r10/longdata/out2/friday-typing-14336-u.jsonl")
DEFAULT_EXISTING_REPLAY = Path("/mnt/halo/distill/sd-v1/general-sd.jsonl")
DEFAULT_GENERAL_CHECK = Path("/workspace/competition/initials/data/general_prompts.jsonl")
DEFAULT_RECIPE = Path("/workspace/competition/initials/recipes/initials-v3-instruction-tail.yaml")
DEFAULT_OUTPUT_DIR = Path("/tmp/initials-data/instruction-tail")

Trainer = Callable[[Path, Path], Any]


def default_trainer(recipe: Path, initial_adapter: Path) -> None:
    train_stage2.main([str(recipe), "--initial-adapter", str(initial_adapter)])


def validate_tail_outputs(manifest: dict[str, Any]) -> dict[str, Any]:
    results = {}
    for key in ("tail", "replay", "loop_review"):
        info = manifest["outputs"][key]
        path = Path(info["path"])
        actual = sha256_file(path)
        if actual != info["sha256"]:
            raise ValueError(f"{key} output hash mismatch after assembly")
        results[key] = {"path": str(path), "sha256": actual, "rows": info["rows"], "valid": True}
    if not manifest.get("layout", {}).get("valid"):
        raise ValueError("assembled tail layout is invalid")
    if manifest.get("counts", {}).get("over1024") != 0:
        raise ValueError("assembled tail manifest does not prove over1024=0")
    manifest_info = manifest.get("manifest") or {}
    if manifest_info:
        manifest_path = Path(manifest_info["path"])
        manifest_hash = sha256_file(manifest_path)
        if manifest_hash != manifest_info["sha256"]:
            raise ValueError("ordered tail manifest hash mismatch after assembly")
        results["ordered_manifest"] = {"path": str(manifest_path), "sha256": manifest_hash, "valid": True}
    results["layout_valid"] = True
    results["over1024"] = 0
    return results


def tokenizer_file_hashes(tokenizer_dir: Path) -> dict[str, str]:
    return {
        name: sha256_file(tokenizer_dir / name)
        for name in ("tokenizer.json", "chat_template.jinja")
        if (tokenizer_dir / name).is_file()
    }


def adapter_hashes(adapter_dir: Path) -> dict[str, str]:
    hashes = {}
    for name in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"):
        path = adapter_dir / name
        if path.is_file():
            hashes[name] = sha256_file(path)
    return hashes


def run_integrated_tail(
    answer_manifest_path: Path,
    answers_path: Path,
    typing_path: Path,
    existing_replay_path: Path,
    general_check_path: Path,
    tokenizer_dir: Path,
    output_dir: Path,
    recipe_path: Path,
    initial_adapter: Path,
    expected_prompt_sha256: str,
    expected_typing_sha256: str = PINNED_TYPING_SHA256,
    expected_existing_replay_sha256: str = PINNED_EXISTING_REPLAY_SHA256,
    expected_answer_sha256: str | None = None,
    expected_tail_sha256: str | None = None,
    expected_answer_rows: int | None = 1_528,
    volume_input_root: Path | None = None,
    trainer: Trainer | None = None,
    renderer: Any = None,
    assembler_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    started = time.time()
    train_stage2.validate_adapter_dir(initial_adapter)
    answer_validation = validate_answer_manifest(
        answer_manifest_path,
        answers_path,
        expected_prompt_sha256,
        expected_rows=expected_answer_rows,
        expected_answer_sha256=expected_answer_sha256,
        volume_input_root=volume_input_root,
    )
    assemble_arguments = {
        "answer_manifest_path": answer_manifest_path,
        "general_check_path": general_check_path,
        "expected_prompt_sha256": expected_prompt_sha256,
        "tokenizer_dir": tokenizer_dir,
        "expected_typing_sha256": expected_typing_sha256,
        "expected_existing_replay_sha256": expected_existing_replay_sha256,
        "expected_answer_rows": expected_answer_rows,
        "expected_answer_sha256": expected_answer_sha256,
        "volume_input_root": volume_input_root,
        "renderer": renderer,
    }
    if assembler_options:
        assemble_arguments.update(assembler_options)
    manifest = assemble_tail(
        typing_path,
        answers_path,
        existing_replay_path,
        output_dir,
        **assemble_arguments,
    )
    output_validation = validate_tail_outputs(manifest)
    actual_tail_sha256 = manifest["outputs"]["tail"]["sha256"]
    if expected_tail_sha256 is not None and actual_tail_sha256 != expected_tail_sha256:
        raise ValueError(f"tail sha256 mismatch: expected {expected_tail_sha256}, got {actual_tail_sha256}")
    trainer = trainer or default_trainer

    receipt = {
        "schema": 1,
        "kind": "instruction-tail-integrated-run",
        "elapsed_seconds": round(time.time() - started, 3),
        "inputs": {
            "answer_manifest": {"path": str(answer_manifest_path), "sha256": sha256_file(answer_manifest_path)},
            "answers": {"path": str(answers_path), "sha256": sha256_file(answers_path)},
            "answer_drops": {"path": answer_validation["drops_path"], "sha256": answer_validation["drops_sha256"]},
            "prompts": {"path": answer_validation["prompt_path"], "sha256": expected_prompt_sha256},
            "typing": {"path": str(typing_path), "sha256": sha256_file(typing_path)},
            "existing_replay": {"path": str(existing_replay_path), "sha256": sha256_file(existing_replay_path)},
            "general_check": {"path": str(general_check_path), "sha256": sha256_file(general_check_path)},
            "recipe": {"path": str(recipe_path), "sha256": sha256_file(recipe_path)},
            "tokenizer_files": tokenizer_file_hashes(tokenizer_dir),
            "initial_adapter_files": adapter_hashes(initial_adapter),
            "expected_prompt_sha256": expected_prompt_sha256,
            "expected_answer_sha256": expected_answer_sha256,
            "expected_typing_sha256": expected_typing_sha256,
            "expected_existing_replay_sha256": expected_existing_replay_sha256,
            "expected_tail_sha256": expected_tail_sha256,
        },
        "answer_validation": answer_validation,
        "tail_manifest": manifest["manifest"],
        "outputs": manifest["outputs"],
        "output_validation": output_validation,
        "counts": manifest["counts"],
        "trainer": {
            "entry": "competition.initials.scripts.train_stage2",
            "recipe": str(recipe_path),
            "initial_adapter": str(initial_adapter),
            "called": False,
            "completed": False,
        },
    }
    receipt_path = output_dir / "tail-run-receipt.json"
    write_json(receipt_path, receipt)
    trainer(recipe_path, initial_adapter)
    receipt["trainer"]["called"] = True
    receipt["trainer"]["completed"] = True
    write_json(receipt_path, receipt)
    receipt["receipt"] = {"path": str(receipt_path), "sha256": sha256_file(receipt_path)}
    return receipt


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answer-manifest", type=Path, required=True)
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--typing", type=Path, default=DEFAULT_TYPING)
    parser.add_argument("--existing-replay", type=Path, default=DEFAULT_EXISTING_REPLAY)
    parser.add_argument("--general-check", type=Path, default=DEFAULT_GENERAL_CHECK)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE)
    parser.add_argument("--initial-adapter", type=Path, required=True)
    parser.add_argument("--expected-prompt-sha256", required=True)
    parser.add_argument("--expected-typing-sha256", default=PINNED_TYPING_SHA256)
    parser.add_argument("--expected-existing-replay-sha256", default=PINNED_EXISTING_REPLAY_SHA256)
    parser.add_argument("--expected-answer-sha256")
    parser.add_argument("--expected-tail-sha256")
    parser.add_argument("--expected-answer-rows", type=int, default=1_528)
    parser.add_argument("--volume-input-root", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    receipt = run_integrated_tail(
        args.answer_manifest,
        args.answers,
        args.typing,
        args.existing_replay,
        args.general_check,
        args.tokenizer_dir,
        args.output_dir,
        args.recipe,
        args.initial_adapter,
        args.expected_prompt_sha256,
        expected_typing_sha256=args.expected_typing_sha256,
        expected_existing_replay_sha256=args.expected_existing_replay_sha256,
        expected_answer_sha256=args.expected_answer_sha256,
        expected_tail_sha256=args.expected_tail_sha256,
        expected_answer_rows=args.expected_answer_rows,
        volume_input_root=args.volume_input_root,
    )
    print(f"tail_sha256={receipt['outputs']['tail']['sha256']}")
    print(f"receipt={receipt['receipt']['path']}")


if __name__ == "__main__":
    main()
