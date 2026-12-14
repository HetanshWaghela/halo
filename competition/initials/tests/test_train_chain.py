import contextlib
import io
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from competition.initials.scripts.train_chain import (
    ChainError,
    compare_adapter_metadata,
    newest_complete_adapter,
    ordered_manifest,
    parse_args,
    read_adapter_metadata,
    run_chain,
    sha256_file,
    sha256_json,
    validate_args,
    validate_stage3_recipe,
    validate_tail_recipe,
    verify_code_checkout,
    verify_ordered_data,
)
from competition.initials.scripts.verify_adapter_restore import compare_logits, regex_target_paths

ROOT = Path(__file__).resolve().parents[3]
SCRATCH = Path("/var/tmp/r10-chain")
TARGET_MODULES = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
MODEL = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16"
REVISION = "a72c56a64fbff24246ca8ffb44e7e445c1d08631"


def temporary_directory():
    scratch = SCRATCH.resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=scratch)


def write_jsonl(path: Path, rows: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"id": index}) + "\n" for index in range(rows)), encoding="utf-8")


def write_safetensors(path: Path, tensors: dict[str, tuple[tuple[int, ...], str]]) -> None:
    header = {}
    payload = bytearray()
    offset = 0
    for name, (shape, dtype) in tensors.items():
        size = 1
        for dimension in shape:
            size *= dimension
        size *= 4 if dtype in {"F32", "I32"} else 2
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + size]}
        payload.extend(bytes(size))
        offset += size
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(len(encoded).to_bytes(8, "little") + encoded + bytes(payload))


def write_adapter(path: Path, *, step: int = 3, rank: int = 16) -> None:
    path.mkdir(parents=True, exist_ok=True)
    config = {
        "r": rank,
        "lora_alpha": 32,
        "lora_dropout": 0.0,
        "target_modules": TARGET_MODULES,
        "use_rslora": False,
        "use_dora": False,
    }
    (path / "adapter_config.json").write_text(json.dumps(config, sort_keys=True), encoding="utf-8")
    write_safetensors(
        path / "adapter_model.safetensors",
        {
            "model.layers.0.q_proj.lora_A.weight": ((rank, 4), "F32"),
            "model.layers.0.q_proj.lora_B.weight": ((4, rank), "F32"),
        },
    )
    (path / "trainer_state.json").write_text(json.dumps({"global_step": step}), encoding="utf-8")


def base_recipe(datasets: list[str], output_dir: Path) -> dict:
    return {
        "model_name_or_path": MODEL,
        "model_revision": REVISION,
        "dataset": datasets,
        "conversation_field": "messages",
        "train_on_completions_only": True,
        "assistant_message_template": "<|turn>model\n",
        "use_peft": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.0,
        "lora_target_modules": TARGET_MODULES,
        "packing": False,
        "padding_free": False,
        "max_length": 1024,
        "per_device_train_batch_size": 8,
        "gradient_accumulation_steps": 2,
        "learning_rate": 1.0e-4,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 2,
        "seed": 42,
        "data_seed": 42,
        "save_strategy": "steps",
        "save_steps": 3,
        "output_dir": str(output_dir),
        "eval_strategy": "no",
        "report_to": "none",
    }


def tail_recipe(datasets: list[str], output_dir: Path) -> dict:
    recipe = base_recipe(datasets, output_dir)
    recipe.update(
        {
            "train_on_last_assistant_only": True,
            "max_steps": 1024,
            "learning_rate": 3.5e-5,
            "warmup_steps": 32,
            "save_steps": 512,
            "train_sampling_strategy": "sequential",
        }
    )
    return recipe


def write_recipe(path: Path, data: dict) -> None:
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def pin_recipe_data(recipe_path: Path) -> None:
    data = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    hashes = {}
    entries = []
    for dataset in data["dataset"]:
        path = Path(dataset)
        digest = sha256_file(path)
        hashes[path.name] = digest
        entries.append({"path": dataset, "sha256": digest})
    recipe_path.with_name(recipe_path.name.removesuffix(".yaml") + ".data-sha256.json").write_text(
        json.dumps(hashes, sort_keys=True), encoding="utf-8"
    )
    recipe_path.with_name(recipe_path.name.removesuffix(".yaml") + ".data-manifest-sha256").write_text(
        sha256_json(ordered_manifest(entries)) + "\n", encoding="utf-8"
    )


def make_parent_fixture(root: Path) -> tuple[Path, Path]:
    processed = root / "data" / "processed-v3"
    train = processed / "train.jsonl"
    replay = processed / "general-sd.jsonl"
    write_jsonl(train)
    write_jsonl(replay)
    recipe = root / "parent.yaml"
    write_recipe(recipe, base_recipe([str(train), str(replay)], root / "unused-parent-output"))
    pin_recipe_data(recipe)
    return recipe, processed


def write_round10_tail(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for update in range(1024):
            for index in range(14):
                row = {
                    "id": f"typing-{update}-{index}",
                    "messages": [
                        {"role": "user", "content": "Letters: h i\n\nhi"},
                        {"role": "assistant", "content": "hi"},
                    ],
                    "meta": {"split": "train", "letters": "h i"},
                }
                handle.write(json.dumps(row) + "\n")
            for index in range(2):
                row = {
                    "id": f"replay-{update}-{index}",
                    "messages": [
                        {"role": "user", "content": "Write a note."},
                        {"role": "assistant", "content": "A note."},
                    ],
                    "meta": {"split": "train", "panel": "general", "distilled": True},
                }
                handle.write(json.dumps(row) + "\n")


def make_tail_fixture(root: Path) -> Path:
    tail = root / "tail-data" / "tail.jsonl"
    write_round10_tail(tail)
    recipe = root / "tail.yaml"
    write_recipe(recipe, tail_recipe([str(tail)], root / "unused-tail-output"))
    pin_recipe_data(recipe)
    return recipe


class FakeRunner:
    def __init__(self):
        self.commands = []

    def __call__(self, command, *, cwd, env):
        self.commands.append(list(command))
        if command[:3] == ["python", "-m", "competition.initials.data.cooldown"]:
            output = Path(command[command.index("--output") + 1])
            write_jsonl(output)
        elif command[0] == "bash" and command[1] == "competition/initials/scripts/train.sh":
            for index, recipe_name in enumerate(command[2:]):
                recipe = yaml.safe_load(Path(recipe_name).read_text(encoding="utf-8"))
                step = 3 + index * 4
                write_adapter(Path(recipe["output_dir"]) / f"checkpoint-{step}", step=step)
        elif len(command) > 2 and command[1] == "competition/initials/scripts/verify_adapter_restore.py":
            output = Path(command[command.index("--output") + 1])
            output.write_text(
                json.dumps({"passed": True, "shape": [1, 4], "max_abs_diff": 0.0, "max_excess": -0.001}) + "\n",
                encoding="utf-8",
            )
        elif len(command) > 2 and command[1] == "competition/initials/scripts/train_stage2.py":
            recipe_name = next(item for item in command if item.endswith(".yaml"))
            recipe = yaml.safe_load(Path(recipe_name).read_text(encoding="utf-8"))
            write_adapter(Path(recipe["output_dir"]) / "checkpoint-7", step=7)
        return types.SimpleNamespace(returncode=0)


class FailingStage3Runner(FakeRunner):
    def __call__(self, command, *, cwd, env):
        if len(command) > 2 and command[1] == "competition/initials/scripts/train_stage2.py":
            recipe_name = next(item for item in command if item.endswith(".yaml"))
            recipe = yaml.safe_load(Path(recipe_name).read_text(encoding="utf-8"))
            if Path(recipe["output_dir"]).name == "stage3":
                self.commands.append(list(command))
                return types.SimpleNamespace(returncode=9)
        return super().__call__(command, cwd=cwd, env=env)


def patched_code():
    return patch(
        "competition.initials.scripts.train_chain.verify_code_checkout",
        return_value={"commit": "c" * 40, "expected_commit": None, "clean": True, "commit_verified": True},
    )


class TrainChainTest(unittest.TestCase):
    def test_argument_validation_rejects_incomplete_modes(self):
        with self.assertRaisesRegex(ChainError, "requires --initial-adapter"):
            validate_args(parse_args(["--mode", "tail", "--tail-recipe", "tail.yaml", "--output-dir", "out"]))
        with self.assertRaisesRegex(ChainError, "requires --parent-had-cooldown"):
            validate_args(
                parse_args(
                    [
                        "--mode",
                        "chain",
                        "--parent-recipe",
                        "parent.yaml",
                        "--tail-recipe",
                        "tail.yaml",
                        "--parent-cooldown-recipe",
                        "cooldown.yaml",
                        "--output-dir",
                        "out",
                    ]
                )
            )
        with self.assertRaisesRegex(ChainError, "does not take --tail-recipe"):
            validate_args(
                parse_args(
                    [
                        "--mode",
                        "parent",
                        "--parent-recipe",
                        "parent.yaml",
                        "--tail-recipe",
                        "tail.yaml",
                        "--output-dir",
                        "out",
                    ]
                )
            )

    def test_parent_only_writes_receipt_with_hashes_steps_and_timing(self):
        with temporary_directory() as directory:
            root = Path(directory)
            parent, _processed = make_parent_fixture(root)
            output = root / "out"
            args = parse_args(
                [
                    "--mode",
                    "parent",
                    "--parent-recipe",
                    str(parent),
                    "--output-dir",
                    str(output),
                    "--repo-root",
                    str(ROOT),
                ]
            )
            runner = FakeRunner()
            with patched_code():
                receipt = run_chain(args, runner=runner)
            self.assertEqual("success", receipt["status"])
            self.assertEqual("parent", receipt["mode"])
            self.assertIn("parent", receipt["adapters"])
            self.assertNotIn("final", receipt["adapters"])
            self.assertEqual(3, receipt["stages"]["parent_training"]["main"]["step_count"])
            self.assertGreaterEqual(receipt["elapsed_seconds"], 0)
            self.assertTrue(receipt["verification"]["data"]["parent"]["ordered_manifest_verified"])
            self.assertEqual(2, len(receipt["verification"]["data"]["parent"]["files"]))
            self.assertTrue((output / "receipt.json").is_file())
            train_commands = [command for command in runner.commands if command[0] == "bash"]
            self.assertEqual(1, len(train_commands))
            self.assertEqual("competition/initials/scripts/train.sh", train_commands[0][1])
            self.assertFalse(any("train_stage2.py" in " ".join(command) for command in runner.commands))

    def test_parent_only_can_use_already_staged_data_without_source_rebuild(self):
        with temporary_directory() as directory:
            root = Path(directory)
            parent, _processed = make_parent_fixture(root)
            output = root / "out"
            args = parse_args(
                [
                    "--mode",
                    "parent",
                    "--parent-recipe",
                    str(parent),
                    "--output-dir",
                    str(output),
                    "--repo-root",
                    str(ROOT),
                    "--skip-parent-data-build",
                ]
            )
            runner = FakeRunner()
            with patched_code():
                receipt = run_chain(args, runner=runner)
            self.assertTrue(receipt["stages"]["parent_data_build"]["skipped"])
            self.assertFalse(
                any("competition.initials.data.build_v2" in " ".join(command) for command in runner.commands)
            )
            train_commands = [command for command in runner.commands if command[0] == "bash"]
            self.assertEqual(1, len(train_commands))

    def test_tail_only_starts_from_existing_parent_and_writes_final_adapter(self):
        with temporary_directory() as directory:
            root = Path(directory)
            tail = make_tail_fixture(root)
            initial = root / "tonights-parent"
            write_adapter(initial, step=99)
            output = root / "out"
            args = parse_args(
                [
                    "--mode",
                    "tail",
                    "--tail-recipe",
                    str(tail),
                    "--initial-adapter",
                    str(initial),
                    "--output-dir",
                    str(output),
                    "--repo-root",
                    str(ROOT),
                ]
            )
            runner = FakeRunner()
            with patched_code():
                receipt = run_chain(args, runner=runner)
            self.assertEqual("success", receipt["status"])
            parent_state = json.loads((output / "parent-adapter" / "trainer_state.json").read_text(encoding="utf-8"))
            self.assertEqual(99, parent_state["global_step"])
            self.assertEqual(7, receipt["stages"]["tail_training"]["step_count"])
            self.assertTrue(receipt["stages"]["adapter_restore_check"]["result"]["passed"])
            self.assertIn("final", receipt["adapters"])
            restore_index = next(
                index for index, command in enumerate(runner.commands) if "verify_adapter_restore.py" in command[1]
            )
            tail_index = next(
                index for index, command in enumerate(runner.commands) if "train_stage2.py" in command[1]
            )
            self.assertLess(restore_index, tail_index)
            tail_command = runner.commands[tail_index]
            self.assertEqual(str(output / "parent-adapter"), tail_command[tail_command.index("--initial-adapter") + 1])
            self.assertFalse(any(command[0] == "bash" for command in runner.commands))
            self.assertNotIn("stage3", receipt["adapters"])
            self.assertNotIn("stage3_training", receipt["stages"])
            final_weights = output / "final-adapter" / "adapter_model.safetensors"
            self.assertEqual(sha256_file(final_weights), receipt["adapters"]["final"]["weights_sha256"])
            self.assertIn("final_adapter_copy_file_hashes", receipt["verification"]["checks"])

    def test_chain_with_cooldown_selects_the_cooldown_adapter_as_parent(self):
        with temporary_directory() as directory:
            root = Path(directory)
            parent, processed = make_parent_fixture(root)
            cooldown_data = processed / "cooldown-mix.jsonl"
            cooldown = root / "cooldown.yaml"
            write_recipe(cooldown, base_recipe([str(cooldown_data)], root / "unused-cooldown-output"))
            tail = make_tail_fixture(root)
            output = root / "out"
            args = parse_args(
                [
                    "--mode",
                    "chain",
                    "--parent-recipe",
                    str(parent),
                    "--parent-had-cooldown",
                    "--parent-cooldown-recipe",
                    str(cooldown),
                    "--tail-recipe",
                    str(tail),
                    "--output-dir",
                    str(output),
                    "--repo-root",
                    str(ROOT),
                    "--skip-restore-check",
                ]
            )
            runner = FakeRunner()
            with (
                patched_code(),
                patch("competition.initials.scripts.train_chain.processed_dir_for_layout", return_value=processed),
            ):
                receipt = run_chain(args, runner=runner)
            self.assertEqual("success", receipt["status"])
            self.assertEqual(7, receipt["stages"]["parent_training"]["cooldown"]["step_count"])
            self.assertIn("parent_adapter_copy_keys_shapes_scaling", receipt["verification"]["checks"])
            train_command = next(command for command in runner.commands if command[0] == "bash")
            self.assertEqual(4, len(train_command))
            self.assertIn("cooldown.yaml", train_command[-1])
            self.assertEqual(
                sha256_file(output / "parent-adapter" / "adapter_model.safetensors"),
                receipt["adapters"]["parent"]["weights_sha256"],
            )

    def test_tail_chain_optionally_trains_and_verifies_a_third_stage(self):
        with temporary_directory() as directory:
            root = Path(directory)
            tail = make_tail_fixture(root)
            initial = root / "tonights-parent"
            write_adapter(initial, step=99)
            stage3_data = root / "stage3-data" / "proposed.jsonl"
            write_jsonl(stage3_data)
            stage3 = root / "stage3.yaml"
            recipe = tail_recipe([str(stage3_data)], root / "unused-stage3-output")
            recipe["learning_rate"] = 1.5e-5
            recipe["loss_mode"] = "ce"
            write_recipe(stage3, recipe)
            pin_recipe_data(stage3)
            output = root / "out"
            args = parse_args(
                [
                    "--mode",
                    "tail",
                    "--tail-recipe",
                    str(tail),
                    "--stage3-recipe",
                    str(stage3),
                    "--initial-adapter",
                    str(initial),
                    "--output-dir",
                    str(output),
                    "--repo-root",
                    str(ROOT),
                ]
            )
            runner = FakeRunner()
            with patched_code():
                receipt = run_chain(args, runner=runner)
            self.assertEqual("success", receipt["status"])
            train_commands = [command for command in runner.commands if "train_stage2.py" in command[1]]
            self.assertEqual(2, len(train_commands))
            stage3_command = train_commands[1]
            self.assertEqual(
                str(output / "final-adapter"), stage3_command[stage3_command.index("--initial-adapter") + 1]
            )
            self.assertIn("stage3", receipt["adapters"])
            self.assertIn("stage3", receipt["recipes"])
            self.assertTrue(receipt["verification"]["data"]["stage3"]["ordered_manifest_verified"])
            self.assertIn("stage3_data_rechecked_before_training", receipt["verification"]["checks"])
            self.assertIn("stage3_adapter_config_and_layout_equal_tail", receipt["verification"]["checks"])
            self.assertEqual(7, receipt["stages"]["stage3_training"]["step_count"])
            self.assertTrue((output / "stage3-adapter" / "adapter_config.json").is_file())
            final_weights = output / "final-adapter" / "adapter_model.safetensors"
            final_digest = sha256_file(final_weights)
            self.assertEqual(final_digest, receipt["adapters"]["final"]["weights_sha256"])
            final_weight_file = next(
                item for item in receipt["adapters"]["final"]["files"] if item["name"] == "adapter_model.safetensors"
            )
            self.assertEqual(final_digest, final_weight_file["sha256"])
            self.assertEqual(final_digest, final_weight_file["destination_sha256"])
            self.assertEqual(2, receipt["adapters"]["final"]["tensor_count"])
            self.assertEqual(16, receipt["adapters"]["final"]["scaling"]["r"])
            self.assertEqual(32, receipt["adapters"]["final"]["scaling"]["lora_alpha"])
            self.assertEqual(2.0, receipt["adapters"]["final"]["scaling"]["scaling"])
            self.assertIn("final_adapter_copy_file_hashes", receipt["verification"]["checks"])
            self.assertIn("restored_tail_logits_match_before_stage3", receipt["verification"]["checks"])
            restore_commands = [
                command for command in runner.commands if "verify_adapter_restore.py" in command[1]
            ]
            self.assertEqual(2, len(restore_commands))
            tail_restore = restore_commands[1]
            self.assertEqual(
                str(output / "final-adapter"), tail_restore[tail_restore.index("--adapter") + 1]
            )
            tail_restore_index = runner.commands.index(tail_restore)
            stage3_index = runner.commands.index(stage3_command)
            self.assertLess(tail_restore_index, stage3_index)

    def test_stage3_failure_leaves_the_verified_tail_adapter_in_place(self):
        with temporary_directory() as directory:
            root = Path(directory)
            tail = make_tail_fixture(root)
            initial = root / "tonights-parent"
            write_adapter(initial, step=99)
            stage3_data = root / "stage3-data" / "proposed.jsonl"
            write_jsonl(stage3_data)
            stage3 = root / "stage3.yaml"
            recipe = tail_recipe([str(stage3_data)], root / "unused-stage3-output")
            recipe["learning_rate"] = 1.5e-5
            recipe["loss_mode"] = "ce"
            write_recipe(stage3, recipe)
            pin_recipe_data(stage3)
            output = root / "out"
            args = parse_args(
                [
                    "--mode",
                    "tail",
                    "--tail-recipe",
                    str(tail),
                    "--stage3-recipe",
                    str(stage3),
                    "--initial-adapter",
                    str(initial),
                    "--output-dir",
                    str(output),
                    "--repo-root",
                    str(ROOT),
                ]
            )
            runner = FailingStage3Runner()
            with patched_code(), self.assertRaisesRegex(ChainError, "stage-3 training exited 9"):
                run_chain(args, runner=runner)
            receipt = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
            self.assertEqual("failed", receipt["status"])
            self.assertIn("final", receipt["adapters"])
            self.assertNotIn("stage3", receipt["adapters"])
            final_weights = output / "final-adapter" / "adapter_model.safetensors"
            self.assertTrue(final_weights.is_file())
            self.assertEqual(sha256_file(final_weights), receipt["adapters"]["final"]["weights_sha256"])
            self.assertEqual(2, receipt["adapters"]["final"]["tensor_count"])
            self.assertEqual(2.0, receipt["adapters"]["final"]["scaling"]["scaling"])
            self.assertIn("final_adapter_copy_file_hashes", receipt["verification"]["checks"])
            self.assertIn("restored_tail_logits_match_before_stage3", receipt["verification"]["checks"])
            self.assertNotIn("stage3_training", receipt["stages"])
            self.assertTrue((output / "final-adapter" / "adapter_config.json").is_file())

    def test_prepare_only_prints_exact_plan_and_invokes_no_training_commands(self):
        with temporary_directory() as directory:
            root = Path(directory)
            tail = make_tail_fixture(root)
            initial = root / "tonights-parent"
            write_adapter(initial, step=99)
            stage3_data = root / "stage3-data" / "proposed.jsonl"
            write_jsonl(stage3_data)
            stage3 = root / "stage3.yaml"
            recipe = tail_recipe([str(stage3_data)], root / "unused-stage3-output")
            recipe["learning_rate"] = 1.5e-5
            recipe["loss_mode"] = "ce"
            write_recipe(stage3, recipe)
            pin_recipe_data(stage3)
            output = root / "out"
            args = parse_args(
                [
                    "--mode",
                    "tail",
                    "--tail-recipe",
                    str(tail),
                    "--stage3-recipe",
                    str(stage3),
                    "--initial-adapter",
                    str(initial),
                    "--output-dir",
                    str(output),
                    "--repo-root",
                    str(ROOT),
                    "--prepare-only",
                ]
            )
            runner = FakeRunner()
            stdout = io.StringIO()
            with patched_code(), contextlib.redirect_stdout(stdout):
                receipt = run_chain(args, runner=runner)
            self.assertEqual("prepared", receipt["status"])
            self.assertEqual([], runner.commands)
            self.assertIn("chain_plan=", stdout.getvalue())
            plan_path = output / "chain-plan.json"
            self.assertTrue(plan_path.is_file())
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            self.assertEqual(plan, receipt["chain_plan"])
            self.assertEqual(
                [
                    "parent_adapter_copy",
                    "parent_adapter_restore_check",
                    "tail_training",
                    "tail_adapter_copy",
                    "stage3_data_recheck",
                    "tail_adapter_restore_check_before_stage3",
                    "stage3_training",
                    "stage3_adapter_copy",
                ],
                [stage["name"] for stage in plan["stages"]],
            )
            self.assertEqual(
                sha256_file(initial / "adapter_model.safetensors"), plan["initial_adapter"]["weights_sha256"]
            )
            self.assertEqual(2, plan["initial_adapter"]["tensor_count"])
            self.assertEqual(2.0, plan["initial_adapter"]["scaling"]["scaling"])
            tail_plan = plan["data"]["tail"]
            self.assertTrue(tail_plan["ordered_manifest_verified"])
            self.assertTrue(tail_plan["complete"])
            self.assertEqual(sha256_file(root / "tail-data" / "tail.jsonl"), tail_plan["files"][0]["sha256"])
            stage3_plan = plan["data"]["stage3"]
            self.assertTrue(stage3_plan["ordered_manifest_verified"])
            self.assertEqual(sha256_file(stage3_data), stage3_plan["files"][0]["sha256"])
            stage3_training = next(stage for stage in plan["stages"] if stage["name"] == "stage3_training")
            self.assertEqual(
                str(output / "final-adapter"),
                stage3_training["command"][stage3_training["command"].index("--initial-adapter") + 1],
            )
            tail_restore = next(
                stage for stage in plan["stages"] if stage["name"] == "tail_adapter_restore_check_before_stage3"
            )
            self.assertEqual(
                str(output / "final-adapter"), tail_restore["command"][tail_restore["command"].index("--adapter") + 1]
            )
            self.assertFalse((output / "final-adapter").exists())

    def test_adapter_metadata_rejects_a_truncated_safetensors_payload(self):
        with temporary_directory() as directory:
            adapter = Path(directory) / "adapter"
            write_adapter(adapter)
            weights = adapter / "adapter_model.safetensors"
            weights.write_bytes(weights.read_bytes()[:-1])
            with self.assertRaisesRegex(ChainError, "truncated or mis-sized"):
                read_adapter_metadata(adapter)

    def test_stage3_contract_is_optional_and_rejects_nonordinary_or_parent_only_use(self):
        with temporary_directory() as directory:
            root = Path(directory)
            stage3 = root / "stage3.yaml"
            recipe = tail_recipe([str(root / "missing.jsonl")], root / "unused-stage3-output")
            validate_stage3_recipe(recipe, stage3)
            recipe["loss_mode"] = "token_weights"
            with self.assertRaisesRegex(ChainError, "ordinary ce"):
                validate_stage3_recipe(recipe, stage3)
            with self.assertRaisesRegex(ChainError, "requires a mode that trains the tail"):
                validate_args(
                    parse_args(
                        [
                            "--mode",
                            "parent",
                            "--parent-recipe",
                            "parent.yaml",
                            "--stage3-recipe",
                            str(stage3),
                            "--output-dir",
                            "out",
                        ]
                    )
                )

    def test_round10_instruction_tail_recipe_passes_the_chain_contract(self):
        recipe_path = ROOT / "competition" / "initials" / "recipes" / "initials-v3-instruction-tail.yaml"
        recipe = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
        validate_tail_recipe(recipe, recipe_path)

    def test_tail_contract_validation_rejects_wrong_schedule_and_epochs(self):
        with temporary_directory() as directory:
            root = Path(directory)
            tail = make_tail_fixture(root)
            recipe = yaml.safe_load(tail.read_text(encoding="utf-8"))
            recipe["learning_rate"] = 2e-5
            with self.assertRaisesRegex(ChainError, "round-10 tail contract"):
                validate_tail_recipe(recipe, tail)
            recipe = yaml.safe_load(tail.read_text(encoding="utf-8"))
            recipe["num_train_epochs"] = 1
            with self.assertRaisesRegex(ChainError, "num_train_epochs"):
                validate_tail_recipe(recipe, tail)

    def test_wrong_data_hash_stops_before_training(self):
        with temporary_directory() as directory:
            root = Path(directory)
            parent, _processed = make_parent_fixture(root)
            sidecar = root / "parent.data-sha256.json"
            hashes = json.loads(sidecar.read_text(encoding="utf-8"))
            hashes["train.jsonl"] = "0" * 64
            sidecar.write_text(json.dumps(hashes, sort_keys=True), encoding="utf-8")
            output = root / "out"
            args = parse_args(
                [
                    "--mode",
                    "parent",
                    "--parent-recipe",
                    str(parent),
                    "--output-dir",
                    str(output),
                    "--repo-root",
                    str(ROOT),
                ]
            )
            runner = FakeRunner()
            with patched_code(), self.assertRaisesRegex(ChainError, "data hash mismatch"):
                run_chain(args, runner=runner)
            self.assertFalse(any(command[0] == "bash" for command in runner.commands))
            failure = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
            self.assertEqual("failed", failure["status"])
            self.assertIn("data hash mismatch", failure["error"])

    def test_wrong_ordered_manifest_pin_stops_verification(self):
        with temporary_directory() as directory:
            root = Path(directory)
            parent, _processed = make_parent_fixture(root)
            (root / "parent.data-manifest-sha256").write_text("0" * 64 + "\n", encoding="utf-8")
            recipe = yaml.safe_load(parent.read_text(encoding="utf-8"))
            with self.assertRaisesRegex(ChainError, "ordered manifest hash mismatch"):
                verify_ordered_data(recipe, parent, label="parent", require_pin=True)

    def test_every_pinned_data_file_must_be_in_the_ordered_recipe(self):
        with temporary_directory() as directory:
            root = Path(directory)
            parent, _processed = make_parent_fixture(root)
            sidecar = root / "parent.data-sha256.json"
            hashes = json.loads(sidecar.read_text(encoding="utf-8"))
            hashes["unused.jsonl"] = "0" * 64
            sidecar.write_text(json.dumps(hashes, sort_keys=True), encoding="utf-8")
            recipe = yaml.safe_load(parent.read_text(encoding="utf-8"))
            with self.assertRaisesRegex(ChainError, "data the recipe does not use"):
                verify_ordered_data(recipe, parent, label="parent", require_pin=True)

    def test_wrong_expected_parent_weight_hash_stops_before_tail(self):
        with temporary_directory() as directory:
            root = Path(directory)
            tail = make_tail_fixture(root)
            initial = root / "parent-input"
            write_adapter(initial, step=99)
            output = root / "out"
            args = parse_args(
                [
                    "--mode",
                    "tail",
                    "--tail-recipe",
                    str(tail),
                    "--initial-adapter",
                    str(initial),
                    "--expected-parent-weight-sha256",
                    "0" * 64,
                    "--output-dir",
                    str(output),
                    "--repo-root",
                    str(ROOT),
                ]
            )
            runner = FakeRunner()
            with patched_code(), self.assertRaisesRegex(ChainError, "parent adapter weight hash mismatch"):
                run_chain(args, runner=runner)
            self.assertFalse(any("train_stage2.py" in " ".join(command) for command in runner.commands))

    def test_adapter_metadata_comparison_finds_layout_and_scaling_changes(self):
        with temporary_directory() as directory:
            root = Path(directory)
            reference_dir = root / "reference"
            candidate_dir = root / "candidate"
            write_adapter(reference_dir)
            write_adapter(candidate_dir, rank=8)
            reference = read_adapter_metadata(reference_dir)
            candidate = read_adapter_metadata(candidate_dir)
            problems = compare_adapter_metadata(reference, candidate)
            self.assertTrue(any("scaling differs" in problem for problem in problems))
            self.assertTrue(any("tensor shapes differ" in problem for problem in problems))

    def test_incomplete_newest_checkpoint_is_not_silently_skipped(self):
        with temporary_directory() as directory:
            root = Path(directory)
            write_adapter(root / "output" / "checkpoint-3", step=3)
            (root / "output" / "checkpoint-4").mkdir(parents=True)
            with self.assertRaisesRegex(ChainError, "newest checkpoint is incomplete"):
                newest_complete_adapter(root / "output")

    def test_nonfresh_output_directory_is_refused(self):
        with temporary_directory() as directory:
            root = Path(directory)
            output = root / "out"
            output.mkdir()
            (output / "old").write_text("old", encoding="utf-8")
            parent, _processed = make_parent_fixture(root)
            args = parse_args(
                [
                    "--mode",
                    "parent",
                    "--parent-recipe",
                    str(parent),
                    "--output-dir",
                    str(output),
                    "--repo-root",
                    str(ROOT),
                ]
            )
            with patched_code(), self.assertRaisesRegex(ChainError, "not fresh"):
                run_chain(args, runner=FakeRunner())

    def test_checkout_without_git_metadata_records_the_launcher_commit_as_unverified(self):
        with temporary_directory() as directory:
            result = verify_code_checkout(Path(directory), "d" * 40, allow_dirty=False)
            self.assertEqual("d" * 40, result["commit"])
            self.assertFalse(result["commit_verified"])
            self.assertIsNone(result["clean"])
            self.assertEqual("launcher", result["commit_source"])
            with self.assertRaisesRegex(ChainError, "no --expected-commit"):
                verify_code_checkout(Path(directory), None, allow_dirty=False)

    def test_checkout_without_git_metadata_can_use_the_launcher_commit_environment(self):
        with temporary_directory() as directory:
            with patch.dict("os.environ", {"INITIALS_EXPECTED_COMMIT": "e" * 40}):
                result = verify_code_checkout(Path(directory), None, allow_dirty=False)
            self.assertEqual("e" * 40, result["commit"])
            self.assertFalse(result["commit_verified"])
            self.assertIsNone(result["clean"])
            self.assertEqual("launcher", result["commit_source"])
            self.assertEqual("absent; commit supplied by the launcher but not independently verified", result["git_metadata"])
            with (
                patch.dict("os.environ", {"INITIALS_EXPECTED_COMMIT": "main"}),
                self.assertRaisesRegex(ChainError, "40 lowercase hex"),
            ):
                verify_code_checkout(Path(directory), None, allow_dirty=False)

    def test_v3_ordered_manifest_pin_matches_its_recipe_order(self):
        recipes = ROOT / "competition" / "initials" / "recipes"
        hashes = json.loads((recipes / "initials-v3.data-sha256.json").read_text(encoding="utf-8"))
        entries = [
            {"path": "/tmp/initials-data/processed-v3/train.jsonl", "sha256": hashes["train.jsonl"]},
            {"path": "/tmp/initials-data/processed-v3/general-sd.jsonl", "sha256": hashes["general-sd.jsonl"]},
        ]
        self.assertEqual(
            (recipes / "initials-v3.data-manifest-sha256").read_text(encoding="utf-8").strip(),
            sha256_json(ordered_manifest(entries)),
        )


class MockTensor:
    def __init__(self, values, shape=None):
        self.values = list(values)
        self.shape = shape or (len(self.values),)

    def _binary(self, other, operation):
        if isinstance(other, MockTensor):
            values = [operation(left, right) for left, right in zip(self.values, other.values, strict=True)]
        else:
            values = [operation(left, other) for left in self.values]
        return MockTensor(values, self.shape)

    def __sub__(self, other):
        return self._binary(other, lambda left, right: left - right)

    def __mul__(self, other):
        return self._binary(other, lambda left, right: left * right)

    def __add__(self, other):
        return self._binary(other, lambda left, right: left + right)

    def abs(self):
        return MockTensor([abs(value) for value in self.values], self.shape)

    def max(self):
        return max(self.values)


class RestoreComparisonTest(unittest.TestCase):
    def test_target_regex_resolves_full_module_paths(self):
        class FakeModel:
            def named_modules(self):
                return iter(
                    [
                        ("model.language_model.layers.0.q_proj", object()),
                        ("model.vision_tower.q_proj", object()),
                        ("model.language_model.layers.0.down_proj", object()),
                    ]
                )

        self.assertEqual(
            ["model.language_model.layers.0.down_proj", "model.language_model.layers.0.q_proj"],
            regex_target_paths(FakeModel(), TARGET_MODULES),
        )

    def test_logits_comparison_passes_inside_tolerance(self):
        reference = MockTensor([10.0, 20.0], shape=(1, 2))
        candidate = MockTensor([10.005, 20.01], shape=(1, 2))
        result = compare_logits(reference, candidate, atol=0.01, rtol=0.001)
        self.assertTrue(result.passed)
        self.assertEqual((1, 2), result.shape)
        self.assertAlmostEqual(0.01, result.max_abs_diff)

    def test_logits_comparison_fails_outside_tolerance(self):
        reference = MockTensor([10.0, 20.0])
        candidate = MockTensor([10.2, 20.0])
        result = compare_logits(reference, candidate, atol=0.01, rtol=0.001)
        self.assertFalse(result.passed)
        self.assertGreater(result.max_excess, 0)

    def test_logits_comparison_rejects_shape_mismatch(self):
        with self.assertRaisesRegex(ValueError, "shapes differ"):
            compare_logits(MockTensor([1.0], shape=(1,)), MockTensor([1.0, 2.0], shape=(2,)), atol=1, rtol=1)


if __name__ == "__main__":
    unittest.main()
