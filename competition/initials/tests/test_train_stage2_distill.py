import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch.nn.functional import log_softmax

if sys.platform == "darwin" and importlib.util.find_spec("triton") is None:
    pytest.skip("triton has no macOS arm64 wheel for the CPU distillation imports", allow_module_level=True)

import halo.trainers.distillation.teacher_distillation as teacher_distillation
from competition.initials.scripts.modal_app import materialize_klrescue_recipe
from competition.initials.scripts.train_stage2 import install_adapter_restore
from competition.initials.scripts.train_stage2_distill import (
    build_smoke_report,
    enforce_smoke_limits,
    final_train_metrics,
    install_train_metrics_observer,
    parse_args,
    read_recipe,
    require_dataset_files,
    run_stage2_distill,
    validate_adapter_weight_hash,
    validate_dataset_rows,
    validate_distill_recipe,
    verify_data_hashes,
    write_receipt,
)
from competition.initials.scripts.train_stage2_distill import (
    main as distill_main,
)
from halo.checkpoint.parallel.adapters import restore_adapters
from halo.configs.distillation import TeacherDistillationConfig, TeacherDistillScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.entrypoints.script import parse_script_args
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.trainers.distillation.teacher_distillation import DistributedTeacherDistillationTrainer
from tests.common.tiny_models import TINY_DENSE_FAMILY, tiny_family_model

RECIPE = Path(__file__).resolve().parents[1] / "recipes" / "initials-v4-klrescue.yaml"


def tiny_model(seed: int):
    torch.manual_seed(seed)
    return tiny_family_model(TINY_DENSE_FAMILY, overrides={"num_hidden_layers": 2}).to(torch.float64)


def bare_distill_trainer(student, teacher, *, chunked=True):
    trainer = object.__new__(DistributedTeacherDistillationTrainer)
    trainer.model = student
    trainer.teacher_model = teacher
    trainer.args = types.SimpleNamespace(
        distill_loss="kl_divergence",
        distill_alpha=1.0,
        distill_temperature=1.0,
        distill_jsd_beta=0.5,
        distill_topk=None,
        apply_hard_labels=False,
        use_chunked_distillation_loss=chunked,
    )
    trainer.distillation_loss_fn = teacher_distillation.require_distill_loss(trainer.args)
    trainer._vocab_width = None
    trainer._peft_has_been_casted_to_bf16 = False
    trainer.accelerator = types.SimpleNamespace(device=torch.device("cpu"), unwrap_model=lambda model: model)
    trainer._warned_empty_labels = True
    trainer.stored = {}
    trainer.store_batch_metrics = lambda metrics, train_eval, real_rows: trainer.stored.update(metrics)
    return trainer


def answer_batch(vocab: int):
    input_ids = torch.randint(0, vocab, (1, 14), generator=torch.Generator().manual_seed(2))
    labels = torch.full_like(input_ids, LABEL_IGNORE_INDEX)
    answer_positions = [9, 10, 11, 12, 13]
    labels[0, answer_positions] = input_ids[0, answer_positions]
    return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids), "labels": labels}


def manual_masked_forward_kl(student, teacher, batch) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        kwargs = {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"], "use_cache": False}
        student_logits = student(**kwargs).logits[..., :-1, :]
        teacher_logits = teacher(**kwargs).logits[..., :-1, :]
        hard_labels = batch["labels"][..., 1:]
        supervised = hard_labels != LABEL_IGNORE_INDEX
        student_logprobs = log_softmax(student_logits.float(), dim=-1)
        teacher_logprobs = log_softmax(teacher_logits.float(), dim=-1)
        per_token = (teacher_logprobs.exp() * (teacher_logprobs - student_logprobs)).sum(-1)
        return per_token[supervised].mean(), per_token.mean()


class TrainStage2DistillTest(unittest.TestCase):
    def test_chunked_kl_matches_answer_positions_and_backward_is_nonzero(self):
        student = tiny_model(0).train()
        teacher = tiny_model(1).eval().requires_grad_(False)
        trainer = bare_distill_trainer(student, teacher, chunked=True)
        batch = answer_batch(student.config.vocab_size)

        loss = trainer.compute_loss(trainer.model, dict(batch))
        expected, all_positions = manual_masked_forward_kl(student, teacher, batch)
        torch.testing.assert_close(loss, expected, rtol=1e-5, atol=1e-7)
        self.assertGreater((all_positions - expected).abs().item(), 1e-5)

        loss.backward()
        nonzero = [param.grad.abs().sum().item() for param in student.parameters() if param.grad is not None]
        self.assertTrue(any(value > 0 for value in nonzero))

    def test_answer_positions_are_the_only_direct_logit_gradient_positions(self):
        student = tiny_model(0).train()
        teacher = tiny_model(1).eval().requires_grad_(False)
        trainer = bare_distill_trainer(student, teacher, chunked=False)
        batch = answer_batch(student.config.vocab_size)
        loss, outputs = trainer.compute_loss(trainer.model, dict(batch), return_outputs=True)
        outputs.logits.retain_grad()
        loss.backward()

        shifted_answer_positions = slice(8, 13)
        position_norms = outputs.logits.grad[0].abs().sum(-1)
        self.assertTrue(bool((position_norms[shifted_answer_positions] > 0).all()))
        outside = torch.cat([position_norms[:8], position_norms[13:]])
        self.assertEqual(0.0, outside.max().item())

    def test_chunked_kl_is_zero_when_student_equals_teacher(self):
        student = tiny_model(0).train()
        teacher = copy.deepcopy(student).eval().requires_grad_(False)
        trainer = bare_distill_trainer(student, teacher, chunked=True)
        loss = trainer.compute_loss(trainer.model, answer_batch(student.config.vocab_size))
        self.assertEqual(0.0, loss.detach().item())

    def test_adapter_restores_before_training_can_start(self):
        events = []

        def build():
            torch.manual_seed(0)
            base = tiny_family_model(TINY_DENSE_FAMILY, overrides={"num_hidden_layers": 2})
            return get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))

        with tempfile.TemporaryDirectory() as directory:
            trained = build()
            with torch.no_grad():
                for name, param in trained.named_parameters():
                    if "lora_" in name:
                        param.normal_(std=0.2)
            trained.save_pretrained(directory)
            trained_params = dict(trained.named_parameters())
            fresh = build()

            def original_run_trainer(trainer, context, *, method_name, extra_start_log=None):
                events.append(
                    all(
                        torch.equal(param, trained_params[name])
                        for name, param in trainer.model.named_parameters()
                        if "lora_" in name
                    )
                )
                return "trained"

            distill_module = types.SimpleNamespace(run_trainer=original_run_trainer)
            install_adapter_restore(distill_module, restore_adapters, Path(directory))
            context = types.SimpleNamespace(parallelism_config=types.SimpleNamespace(is_cp_mode=False))
            with contextlib.redirect_stdout(io.StringIO()):
                result = distill_module.run_trainer(
                    types.SimpleNamespace(model=fresh), context, method_name="Distillation"
                )
        self.assertEqual("trained", result)
        self.assertEqual([True], events)

    def test_adapter_rank_or_scaling_mismatch_raises_before_training(self):
        def build(rank, alpha):
            torch.manual_seed(0)
            base = tiny_family_model(TINY_DENSE_FAMILY, overrides={"num_hidden_layers": 2})
            return get_peft_model(base, LoraConfig(r=rank, lora_alpha=alpha, target_modules=["q_proj", "v_proj"]))

        for name, saved, live in (
            ("rank", (8, 8), (4, 8)),
            ("scaling", (4, 8), (4, 16)),
        ):
            with self.subTest(name), tempfile.TemporaryDirectory() as directory:
                trained = build(*saved)
                with torch.no_grad():
                    for param_name, param in trained.named_parameters():
                        if "lora_" in param_name:
                            param.normal_(std=0.2)
                trained.save_pretrained(directory)
                fresh = build(*live)
                events = []

                def original_run_trainer(trainer, context, *, method_name, extra_start_log=None, events=events):
                    events.append("trained")

                distill_module = types.SimpleNamespace(run_trainer=original_run_trainer)
                install_adapter_restore(distill_module, restore_adapters, Path(directory))
                context = types.SimpleNamespace(parallelism_config=types.SimpleNamespace(is_cp_mode=False))
                with self.assertRaises((RuntimeError, ValueError)):
                    distill_module.run_trainer(types.SimpleNamespace(model=fresh), context, method_name="Distillation")
                self.assertEqual([], events)

    def test_run_stage2_distill_restores_argv_and_invokes_main(self):
        events = []
        adapter_module = types.ModuleType("halo.checkpoint.parallel.adapters")
        adapter_module.restore_adapters = lambda path, model, is_cp_mode: path
        distill = types.ModuleType("scripts.training.distillation.teacher_distill")

        def original_run_trainer(trainer, context, *, method_name, extra_start_log=None):
            events.append(("train", method_name))

        def main():
            events.append(("argv", sys.argv[0], sys.argv[1]))
            distill.run_trainer(
                types.SimpleNamespace(model="model"),
                types.SimpleNamespace(parallelism_config=types.SimpleNamespace(is_cp_mode=False)),
                method_name="Distillation",
            )

        def with_distributed_teardown(function):
            def wrapped():
                function()

            return wrapped

        distill.run_trainer = original_run_trainer
        distill.main = main
        distill.with_distributed_teardown = with_distributed_teardown
        modules = {
            "halo": types.ModuleType("halo"),
            "halo.checkpoint": types.ModuleType("halo.checkpoint"),
            "halo.checkpoint.parallel": types.ModuleType("halo.checkpoint.parallel"),
            "halo.checkpoint.parallel.adapters": adapter_module,
            "scripts": types.ModuleType("scripts"),
            "scripts.training": types.ModuleType("scripts.training"),
            "scripts.training.distillation": types.ModuleType("scripts.training.distillation"),
            "scripts.training.distillation.teacher_distill": distill,
        }
        old_argv = sys.argv[:]
        with patch.dict(sys.modules, modules), contextlib.redirect_stdout(io.StringIO()):
            run_stage2_distill(Path("rescue.yaml"), Path("adapter"))
        self.assertEqual(old_argv, sys.argv)
        self.assertIn(("argv", "scripts/training/distillation/teacher_distill.py", "rescue.yaml"), events)
        self.assertIn(("train", "Distillation"), events)

    def test_recipe_parses_and_passes_the_rescue_contract(self):
        config = read_recipe(RECIPE)
        validate_distill_recipe(config, RECIPE)
        self.assertEqual(300, config["max_steps"])
        self.assertEqual(3e-5, config["learning_rate"])
        self.assertEqual(16, config["warmup_steps"])
        self.assertEqual("cosine", config["lr_scheduler_type"])
        self.assertEqual(8, config["per_device_train_batch_size"])
        self.assertEqual(2, config["gradient_accumulation_steps"])
        self.assertTrue(config["train_on_completions_only"])
        self.assertTrue(config["use_chunked_distillation_loss"])
        self.assertEqual(1.0, config["distill_alpha"])

    def test_recipe_loads_through_the_real_distillation_parser(self):
        argv = ["teacher_distill.py", str(RECIPE)]
        with (
            patch("transformers.training_args.is_torch_bf16_gpu_available", lambda: True),
            patch("halo.entrypoints.script.install_log_tee", lambda output_dir: None),
            patch.object(sys, "argv", argv),
        ):
            script_args, training_config, _, _ = parse_script_args(
                TeacherDistillScriptArguments, TeacherDistillationConfig, ModelArguments, ParallelismArguments
            )
        self.assertEqual("nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16", script_args.teacher_model)
        self.assertEqual("a72c56a64fbff24246ca8ffb44e7e445c1d08631", script_args.teacher_model_revision)
        self.assertTrue(script_args.train_on_completions_only)
        self.assertEqual("<|turn>model\n", script_args.assistant_message_template)
        self.assertEqual(300, training_config.max_steps)
        self.assertEqual(3e-5, training_config.learning_rate)
        self.assertTrue(training_config.use_chunked_distillation_loss)

    def test_gradient_checkpointing_fallback_recipe_loads_through_the_real_parser(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "rescue.yaml"
            target = Path(directory) / "materialized.yaml"
            shutil.copyfile(RECIPE, source)
            materialize_klrescue_recipe(str(source), "20261211T193000Z", str(target), gradient_checkpointing=True)
            argv = ["teacher_distill.py", str(target)]
            with (
                patch("transformers.training_args.is_torch_bf16_gpu_available", lambda: True),
                patch("halo.entrypoints.script.install_log_tee", lambda output_dir: None),
                patch.object(sys, "argv", argv),
            ):
                _, training_config, _, _ = parse_script_args(
                    TeacherDistillScriptArguments, TeacherDistillationConfig, ModelArguments, ParallelismArguments
                )
        self.assertTrue(training_config.gradient_checkpointing)
        self.assertTrue(training_config.activation_checkpointing)

    def test_dataset_files_are_required_before_model_loading(self):
        config = dict(read_recipe(RECIPE), dataset=["/definitely/missing/replay-block.jsonl"])
        with self.assertRaisesRegex(FileNotFoundError, "missing inside the training container"):
            require_dataset_files(config, RECIPE)

    def test_dataset_row_gate_counts_the_rows_the_run_consumes(self):
        config = {
            "dataset": [],
            "conversation_field": "messages",
            "max_steps": 2,
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 2,
            "max_length": 10,
        }
        row = {"messages": [{"role": "assistant", "content": "answer"}], "meta": {"rendered_tokens": 5}}
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "replay.jsonl"
            config["dataset"] = [str(data)]
            data.write_text((json.dumps(row) + "\n") * 3, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "the run consumes 4 rows"):
                validate_dataset_rows(config, RECIPE)
            data.write_text((json.dumps(row) + "\n") * 4, encoding="utf-8")
            validate_dataset_rows(config, RECIPE)
            no_meta = {"messages": [{"role": "assistant", "content": "answer"}]}
            data.write_text((json.dumps(no_meta) + "\n") * 4, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "meta.rendered_tokens"):
                validate_dataset_rows(config, RECIPE)

    def test_dataset_row_gate_rejects_malformed_or_prompt_only_rows(self):
        config = {
            "dataset": [],
            "conversation_field": "messages",
            "max_steps": 1,
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 1,
            "max_length": 10,
        }
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "replay.jsonl"
            config["dataset"] = [str(data)]
            data.write_text("not-json\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "malformed"):
                validate_dataset_rows(config, RECIPE)
            row = {"messages": [{"role": "user", "content": "prompt"}], "meta": {"rendered_tokens": 5}}
            data.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "non-empty assistant"):
                validate_dataset_rows(config, RECIPE)

    def test_data_hash_pin_accepts_the_matching_replay_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "replay-block.jsonl"
            data.write_bytes(b"replay")
            recipe = root / "rescue.yaml"
            recipe.write_text("dataset:\n- replay-block.jsonl\n", encoding="utf-8")
            digest = hashlib.sha256(b"replay").hexdigest()
            (root / "rescue.data-sha256.json").write_text(json.dumps({"replay-block.jsonl": digest}), encoding="utf-8")
            verify_data_hashes({"dataset": [str(data)]}, recipe)

    def test_missing_data_hash_sidecar_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "replay-block.jsonl"
            data.write_bytes(b"replay")
            recipe = root / "rescue.yaml"
            recipe.write_text("dataset:\n- replay-block.jsonl\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "required data-hash sidecar is missing"):
                verify_data_hashes({"dataset": [str(data)]}, recipe)

    def test_expected_adapter_hash_accepts_only_the_weights_file_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            adapter = Path(directory)
            (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
            (adapter / "adapter_model.safetensors").write_bytes(b"tail weights")
            digest = hashlib.sha256(b"tail weights").hexdigest()
            validate_adapter_weight_hash(adapter, digest)
            with self.assertRaisesRegex(ValueError, "sha256 mismatch"):
                validate_adapter_weight_hash(adapter, "0" * 64)
            with self.assertRaisesRegex(ValueError, "lowercase sha256"):
                validate_adapter_weight_hash(adapter, digest.upper())
            with self.assertRaisesRegex(ValueError, "lowercase sha256"):
                validate_adapter_weight_hash(adapter, "not-a-sha256")
        for flag in ("--expected-adapter-hash", "--expected-adapter-sha256"):
            args = parse_args(["recipe.yaml", "--initial-adapter", "adapter", flag, digest])
            self.assertEqual(digest, args.expected_adapter_hash)

    def test_main_refuses_a_mismatched_adapter_before_reading_the_recipe(self):
        with tempfile.TemporaryDirectory() as directory:
            adapter = Path(directory)
            (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
            (adapter / "adapter_model.safetensors").write_bytes(b"wrong weights")
            with self.assertRaisesRegex(ValueError, "sha256 mismatch"):
                distill_main(
                    ["missing-recipe.yaml", "--initial-adapter", str(adapter), "--expected-adapter-hash", "0" * 64]
                )

    def test_train_metrics_observer_reads_the_final_train_runtime(self):
        events = []

        def original(trainer, context, *, method_name, extra_start_log=None):
            events.append(method_name)

        module = types.SimpleNamespace(run_trainer=original)
        metrics = {}
        install_train_metrics_observer(module, metrics)
        trainer = types.SimpleNamespace(
            state=types.SimpleNamespace(log_history=[{"loss": 1.0}, {"train_runtime": 12.5, "train_loss": 0.5}])
        )
        module.run_trainer(trainer, types.SimpleNamespace(), method_name="Distillation")
        self.assertEqual(["Distillation"], events)
        self.assertEqual({"train_runtime": 12.5, "train_loss": 0.5}, metrics)
        self.assertEqual({"train_runtime": 12.5, "train_loss": 0.5}, final_train_metrics(trainer))

    def test_smoke_report_extrapolates_the_full_run_cost(self):
        report = build_smoke_report(
            elapsed_seconds=130.0,
            train_metrics={"train_runtime": 100.0},
            smoke_steps=5,
            peak_memory_gib=55.0,
        )
        self.assertEqual(20.0, report["seconds_per_step"])
        self.assertEqual(30.0, report["fixed_overhead_seconds"])
        self.assertEqual(6000.0, report["projected_training_seconds"])
        self.assertEqual(6030.0, report["projected_total_seconds"])
        self.assertAlmostEqual(7.15, report["projected_training_cost_usd"], places=5)
        self.assertAlmostEqual(7.18575, report["projected_total_cost_usd"], places=5)
        with self.assertRaisesRegex(RuntimeError, "projected 300-step cost"):
            enforce_smoke_limits(report)

    def test_smoke_limits_reject_high_memory_and_missing_memory(self):
        low_cost = build_smoke_report(
            elapsed_seconds=11.0,
            train_metrics={"train_runtime": 10.0},
            smoke_steps=5,
            peak_memory_gib=72.0,
        )
        enforce_smoke_limits(low_cost)
        high_memory = dict(low_cost, peak_memory_gib=72.01)
        with self.assertRaisesRegex(RuntimeError, "peak GPU memory"):
            enforce_smoke_limits(high_memory)
        missing_memory = dict(low_cost, peak_memory_gib=None)
        with self.assertRaisesRegex(RuntimeError, "not measured"):
            enforce_smoke_limits(missing_memory)

    def test_shipped_placeholder_pin_fails_closed_until_friday_freezes_it(self):
        config = read_recipe(RECIPE)
        with self.assertRaisesRegex(ValueError, "not a lowercase sha256"):
            verify_data_hashes(config, RECIPE)

    def test_recipe_contract_refuses_an_unpinned_or_wrong_teacher(self):
        config = read_recipe(RECIPE)
        wrong = dict(config, teacher_model="other/base")
        with self.assertRaisesRegex(ValueError, "same base checkpoint"):
            validate_distill_recipe(wrong, RECIPE)
        wrong = dict(config, teacher_model_revision=None)
        with self.assertRaisesRegex(ValueError, "same base revision"):
            validate_distill_recipe(wrong, RECIPE)

    def test_recipe_contract_preserves_sequential_first_rows_and_batch_shape(self):
        config = read_recipe(RECIPE)
        for key, wrong_value in (
            ("train_sampling_strategy", "random"),
            ("per_device_train_batch_size", 4),
            ("gradient_accumulation_steps", 1),
        ):
            with self.subTest(key), self.assertRaisesRegex(ValueError, key):
                validate_distill_recipe(dict(config, **{key: wrong_value}), RECIPE)

    def test_receipt_hashes_recipe_input_and_output_adapters(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "replay.jsonl"
            data.write_text('{"messages": []}\n', encoding="utf-8")
            recipe = root / "recipe.yaml"
            recipe.write_text("dataset:\n- replay.jsonl\n", encoding="utf-8")
            initial = root / "initial"
            initial.mkdir()
            (initial / "adapter_config.json").write_text("{}", encoding="utf-8")
            (initial / "adapter_model.safetensors").write_bytes(b"initial")
            checkpoint = root / "output" / "checkpoint-300"
            checkpoint.mkdir(parents=True)
            (checkpoint / "adapter_config.json").write_text("{}", encoding="utf-8")
            (checkpoint / "adapter_model.safetensors").write_bytes(b"output")
            (checkpoint / "trainer_state.json").write_text("{}", encoding="utf-8")
            config = {"dataset": [str(data)], "distill_alpha": 1.0, "max_steps": 300}
            receipt = write_receipt(
                recipe=recipe,
                config=config,
                initial_adapter=initial,
                output_dir=root / "output",
                status="completed",
                checkpoint=checkpoint,
            )
            document = json.loads(receipt.read_text(encoding="utf-8"))
        self.assertEqual(hashlib.sha256(b"initial").hexdigest(), document["initial_adapter"]["weights"]["sha256"])
        self.assertEqual(hashlib.sha256(b"output").hexdigest(), document["output_adapter"]["weights"]["sha256"])
        self.assertEqual("completed", document["status"])
        self.assertEqual(1, len(document["datasets"]))


if __name__ == "__main__":
    unittest.main()
