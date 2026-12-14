import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from competition.initials.scripts import modal_app


class ModalAppTest(unittest.TestCase):
    def test_train_command_single_stage(self):
        command = modal_app.train_command("competition/initials/recipes/initials-v3.yaml")
        self.assertEqual(
            ["bash", "competition/initials/scripts/train.sh", "competition/initials/recipes/initials-v3.yaml"],
            command,
        )

    def test_train_command_with_cooldown(self):
        command = modal_app.train_command(
            "competition/initials/recipes/initials-v3.yaml",
            "competition/initials/recipes/initials-v3-cooldown.yaml",
        )
        self.assertEqual(
            [
                "bash",
                "competition/initials/scripts/train.sh",
                "competition/initials/recipes/initials-v3.yaml",
                "competition/initials/recipes/initials-v3-cooldown.yaml",
            ],
            command,
        )

    def test_beam_command_passes_exact_search_options(self):
        command = modal_app.beam_command("panel.jsonl", "out", "adapter", "16,32,64", 200, "tm1-plan", 0.25, "system")
        self.assertEqual(
            [
                "python",
                "competition/initials/scripts/beam_eval.py",
                "--panel",
                "panel.jsonl",
                "--output-dir",
                "out",
                "--beam-widths",
                "16,32,64",
                "--selection",
                "tm1-plan",
                "--base-prior",
                "0.25",
                "--adapter",
                "adapter",
                "--rows",
                "200",
                "--system",
                "system",
            ],
            command,
        )

    def test_klrescue_command_uses_the_distillation_stage_two_wrapper(self):
        command = modal_app.klrescue_command(
            "competition/initials/recipes/initials-v4-klrescue.yaml",
            "/mnt/halo/checkpoints/abcd1234/tail/checkpoint-1024",
        )
        self.assertEqual(
            [
                "python",
                "competition/initials/scripts/train_stage2_distill.py",
                "competition/initials/recipes/initials-v4-klrescue.yaml",
                "--initial-adapter",
                "/mnt/halo/checkpoints/abcd1234/tail/checkpoint-1024",
            ],
            command,
        )

    def test_klrescue_command_can_pin_the_adapter_hash_and_mark_smoke(self):
        digest = "a" * 64
        command = modal_app.klrescue_command("rescue.yaml", "/mnt/halo/adapter", digest, smoke=True)
        self.assertEqual(
            [
                "python",
                "competition/initials/scripts/train_stage2_distill.py",
                "rescue.yaml",
                "--initial-adapter",
                "/mnt/halo/adapter",
                "--expected-adapter-hash",
                digest,
                "--smoke",
            ],
            command,
        )

    def test_relative_volume_path_is_resolved_under_the_modal_volume(self):
        self.assertEqual(
            "/mnt/halo/checkpoints/abcd1234/tail/checkpoint-1024",
            modal_app.run_volume_path("checkpoints/abcd1234/tail/checkpoint-1024"),
        )
        absolute = "/mnt/halo/checkpoints/abcd1234/tail/checkpoint-1024"
        self.assertEqual(absolute, modal_app.run_volume_path(absolute))
        with self.assertRaisesRegex(ValueError, "stable volume path"):
            modal_app.run_volume_path("/tmp/initials-checkpoints/tail/checkpoint-1024")

    def test_klrescue_recipe_materialization_only_changes_the_output_suffix(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "rescue.yaml"
            target = Path(directory) / "materialized.yaml"
            source.write_text(
                "model_name_or_path: base\n"
                "output_dir: /tmp/initials-checkpoints/initials-v4-klrescue\n"
                "max_steps: 300\n"
                "save_steps: 100\n",
                encoding="utf-8",
            )
            (Path(directory) / "rescue.data-sha256.json").write_text('{"replay-block.jsonl": "0"}\n')
            materialized = modal_app.materialize_klrescue_recipe(str(source), "20261211T193000Z", str(target))
            content = target.read_text(encoding="utf-8")
            pin_content = (Path(directory) / "materialized.data-sha256.json").read_text(encoding="utf-8")
        self.assertEqual(str(target), materialized)
        self.assertEqual(
            "model_name_or_path: base\n"
            "output_dir: /tmp/initials-checkpoints/initials-v4-klrescue-20261211T193000Z\n"
            "max_steps: 300\n"
            "save_steps: 100\n",
            content,
        )
        self.assertEqual('{"replay-block.jsonl": "0"}\n', pin_content)

    def test_klrescue_recipe_materialization_refuses_an_unsafe_suffix(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "rescue.yaml"
            source.write_text("output_dir: /tmp/out\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unsafe"):
                modal_app.materialize_klrescue_recipe(
                    str(source), "bad suffix", str(Path(directory) / "materialized.yaml")
                )

    def test_smoke_materialization_uses_five_steps_and_the_first_eighty_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "rescue.yaml"
            target = Path(directory) / "smoke.yaml"
            source.write_text(
                "output_dir: /tmp/initials-checkpoints/initials-v4-klrescue\n"
                "max_steps: 300\n"
                "save_steps: 100\n"
                "per_device_train_batch_size: 8\n"
                "gradient_accumulation_steps: 2\n",
                encoding="utf-8",
            )
            modal_app.materialize_klrescue_smoke_recipe(str(source), "20261211T193000Z", str(target))
            content = target.read_text(encoding="utf-8")
        self.assertIn("output_dir: /tmp/initials-checkpoints/initials-v4-klrescue-smoke-20261211T193000Z\n", content)
        self.assertIn("max_steps: 5\n", content)
        self.assertIn("save_steps: 5\n", content)
        self.assertEqual(80, modal_app.SMOKE_STEPS * 8 * 2)
        self.assertEqual(80, modal_app.SMOKE_ROWS)

    def test_materialization_adds_the_gradient_checkpointing_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "rescue.yaml"
            target = Path(directory) / "materialized.yaml"
            source.write_text("output_dir: /tmp/out\nmax_steps: 300\n", encoding="utf-8")
            modal_app.materialize_klrescue_recipe(
                str(source), "20261211T193000Z", str(target), gradient_checkpointing=True
            )
            content = target.read_text(encoding="utf-8")
        self.assertIn("gradient_checkpointing: true\n", content)

    def test_smoke_materialization_requires_the_full_recipe_step_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "rescue.yaml"
            source.write_text("output_dir: /tmp/out\nmax_steps: 300\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "save_steps"):
                modal_app.materialize_klrescue_smoke_recipe(
                    str(source), "20261211T193000Z", str(Path(directory) / "smoke.yaml")
                )

    def test_klrescue_requires_a_clean_worktree_before_remote_launch(self):
        with (
            patch("competition.initials.scripts.modal_app.subprocess.check_output", return_value=" M recipe.yaml\n"),
            self.assertRaisesRegex(ValueError, "clean committed checkout"),
        ):
            modal_app.require_clean_worktree()
        with patch("competition.initials.scripts.modal_app.subprocess.check_output", return_value=""):
            modal_app.require_clean_worktree()

    def test_klrescue_entry_passes_the_hash_and_checkpointing_flag_to_the_remote_function(self):
        digest = "b" * 64
        with (
            patch.object(modal_app, "repo_commit", return_value="c" * 40),
            patch.object(modal_app, "image_digest", return_value="sha256:image"),
            patch.object(modal_app, "require_clean_worktree"),
            patch.object(modal_app.klrescue, "remote", return_value=0) as remote,
            self.assertRaises(SystemExit) as raised,
        ):
            modal_app.main(
                recipe="rescue.yaml",
                mode="klrescue",
                initial_adapter="checkpoints/tail/checkpoint-1024",
                expected_adapter_hash=digest,
                gradient_checkpointing=True,
            )
        self.assertEqual(0, raised.exception.code)
        remote.assert_called_once_with(
            "rescue.yaml", "checkpoints/tail/checkpoint-1024", "c" * 40, "sha256:image", digest, True
        )

    def test_klrescue_smoke_entry_passes_the_hash_and_checkpointing_flag(self):
        digest = "b" * 64
        with (
            patch.object(modal_app, "repo_commit", return_value="c" * 40),
            patch.object(modal_app, "image_digest", return_value="sha256:image"),
            patch.object(modal_app, "require_clean_worktree"),
            patch.object(modal_app.klrescue_smoke, "remote", return_value=0) as remote,
            self.assertRaises(SystemExit) as raised,
        ):
            modal_app.main(
                recipe="rescue.yaml",
                mode="klrescue-smoke",
                initial_adapter="checkpoints/tail/checkpoint-1024",
                expected_adapter_hash=digest,
                gradient_checkpointing=True,
            )
        self.assertEqual(0, raised.exception.code)
        remote.assert_called_once_with(
            "rescue.yaml", "checkpoints/tail/checkpoint-1024", "c" * 40, "sha256:image", digest, True
        )

    def test_klrescue_entry_rejects_a_malformed_hash_before_remote_launch(self):
        with (
            patch.object(modal_app, "repo_commit", return_value="c" * 40),
            patch.object(modal_app, "image_digest", return_value="sha256:image"),
            patch.object(modal_app.klrescue, "remote") as remote,
            self.assertRaisesRegex(ValueError, "lowercase sha256"),
        ):
            modal_app.main(mode="klrescue", initial_adapter="checkpoints/tail", expected_adapter_hash="ABC")
        remote.assert_not_called()

    def test_training_billing_record_names_both_recipes(self):
        record = modal_app.training_billing_record(
            "competition/initials/recipes/initials-v3.yaml",
            "competition/initials/recipes/initials-v3-cooldown.yaml",
            "c" * 40,
            "sha256:test",
            120,
            0,
        )
        self.assertEqual("competition/initials/recipes/initials-v3.yaml", record["recipe"])
        self.assertEqual("competition/initials/recipes/initials-v3-cooldown.yaml", record["cooldown_recipe"])
        self.assertEqual(120, record["billed_seconds"])
        self.assertEqual(0, record["returncode"])

    def test_training_billing_record_keeps_single_stage_shape(self):
        record = modal_app.training_billing_record("recipe.yaml", None, "c" * 40, "digest", 60, 1)
        self.assertIsNone(record["cooldown_recipe"])
        self.assertEqual(1, record["returncode"])

    def test_train_chain_command_chain_with_cooldown(self):
        command = modal_app.train_chain_command(
            "chain",
            "/mnt/halo/chain/run",
            recipe="competition/initials/recipes/initials-v3.yaml",
            tail_recipe="competition/initials/recipes/initials-v3-instruction-tail.yaml",
            cooldown_recipe="competition/initials/recipes/initials-v3-cooldown.yaml",
            smoke_steps=50,
            commit="c" * 40,
        )
        self.assertEqual(
            [
                "bash",
                "competition/initials/scripts/train_chain.sh",
                "--mode",
                "chain",
                "--output-dir",
                "/mnt/halo/chain/run",
                "--parent-recipe",
                "competition/initials/recipes/initials-v3.yaml",
                "--tail-recipe",
                "competition/initials/recipes/initials-v3-instruction-tail.yaml",
                "--parent-had-cooldown",
                "--parent-cooldown-recipe",
                "competition/initials/recipes/initials-v3-cooldown.yaml",
                "--smoke-steps",
                "50",
                "--expected-commit",
                "c" * 40,
            ],
            command,
        )

    def test_train_chain_command_tail_only_verifies_parent_hash(self):
        command = modal_app.train_chain_command(
            "tail",
            "/mnt/halo/chain/tail-run",
            tail_recipe="tail.yaml",
            initial_adapter="/mnt/halo/parent",
            expected_parent_weight_sha256="a" * 64,
        )
        self.assertIn("--initial-adapter", command)
        self.assertIn("/mnt/halo/parent", command)
        self.assertIn("--expected-parent-weight-sha256", command)
        self.assertIn("a" * 64, command)
        self.assertNotIn("--parent-recipe", command)

    def test_chain_billing_record_names_mode_and_output(self):
        record = modal_app.chain_billing_record(
            "tail", "/mnt/halo/chain/run", "", "tail.yaml", "c" * 40, "digest", 30, 0
        )
        self.assertEqual("tail", record["mode"])
        self.assertEqual("/mnt/halo/chain/run", record["output_dir"])
        self.assertEqual("tail.yaml", record["tail_recipe"])

    def test_repo_dirty_detection_reads_porcelain_status(self):
        with patch("competition.initials.scripts.modal_app.subprocess.check_output", return_value=" M file\n"):
            self.assertTrue(modal_app.repo_is_dirty())
        with patch("competition.initials.scripts.modal_app.subprocess.check_output", return_value=""):
            self.assertFalse(modal_app.repo_is_dirty())



    def test_reproduce_revision_must_be_an_immutable_lowercase_commit(self):
        valid = "ab1aa9571719e15153a97bf4495f39bbeb0f8613"
        self.assertEqual(valid, modal_app.validate_reproduce_data_revision(valid))
        for bad in ("main", "AB1AA9571719E15153A97BF4495F39BBEB0F8613", "ab1aa957", "z" * 40):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "40-character lowercase"):
                modal_app.validate_reproduce_data_revision(bad)

    def test_reproduce_entry_rejects_a_bad_revision_before_remote_launch(self):
        with (
            patch.object(modal_app, "repo_commit", return_value="c" * 40),
            patch.object(modal_app, "image_digest", return_value="sha256:image"),
            patch.object(modal_app, "require_clean_worktree") as clean,
            patch.object(modal_app.reproduce, "remote") as remote,
            self.assertRaisesRegex(ValueError, "40-character lowercase"),
        ):
            modal_app.main(mode="reproduce", run_name="run-1", data_revision="main")
        clean.assert_not_called()
        remote.assert_not_called()

    def test_reproduce_volume_root_is_run_scoped_and_refuses_to_exist(self):
        self.assertEqual(
            Path("/mnt/halo/reproduce/r10-repro-run"),
            modal_app.reproduce_volume_root("r10-repro-run"),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "reproduce" / "run-1"
            created = modal_app.create_reproduce_root(root)
            self.assertEqual(root, created)
            with self.assertRaisesRegex(FileExistsError, "already exists"):
                modal_app.create_reproduce_root(root)

    def test_reproduce_command_is_exact_and_environment_is_explicit(self):
        root = Path("/mnt/halo/reproduce/run-1")
        revision = "ab1aa9571719e15153a97bf4495f39bbeb0f8613"
        inherited = {
            "HF_TOKEN": "token",
            "HUGGING_FACE_HUB_TOKEN": "token",
            "INITIALS_PREPARE_ONLY": "1",
            "INITIALS_REBUILD_PARENT_DATA": "1",
            "INITIALS_PARENT_DATA_DIR": "/tmp/parent",
            "INITIALS_TAIL_ARTIFACT_DIR": "/tmp/tail",
            "INITIALS_DATA_REPO": "example/other",
            "INITIALS_ARTIFACT_ENV": "/tmp/artifact.conf",
            "INITIALS_UNKNOWN_OVERRIDE": "1",
        }
        with patch.dict("os.environ", inherited):
            env = modal_app.reproduce_environment(revision, root, "c" * 40)
        self.assertEqual(["bash", "submission/reproduce.sh"], modal_app.reproduce_command())
        self.assertEqual(revision, env["INITIALS_DATA_REVISION"])
        self.assertEqual(str(root), env["INITIALS_REPRODUCE_ROOT"])
        self.assertEqual("c" * 40, env["INITIALS_EXPECTED_COMMIT"])
        self.assertEqual("1", env["HF_HUB_DISABLE_IMPLICIT_TOKEN"])
        self.assertEqual(str(root / "hf"), env["HF_HOME"])
        self.assertEqual(str(root / "hf" / "datasets"), env["HF_DATASETS_CACHE"])
        self.assertNotIn("HF_TOKEN", env)
        self.assertNotIn("HUGGING_FACE_HUB_TOKEN", env)
        self.assertEqual(
            {"INITIALS_DATA_REVISION", "INITIALS_REPRODUCE_ROOT", "INITIALS_EXPECTED_COMMIT"},
            {key for key in env if key.startswith("INITIALS_")},
        )

    def test_reproduce_tee_writes_stdout_and_stderr_to_the_volume_log(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "reproduce.log"
            result = modal_app.run_reproduce_with_tee(
                ["/bin/bash", "-c", "printf 'out\\n'; printf 'err\\n' >&2"],
                log,
                {},
                5.0,
                ["command=bash submission/reproduce.sh"],
                cwd="/",
            )
            content = log.read_text(encoding="utf-8")
        self.assertEqual(0, result["returncode"])
        self.assertFalse(result["cap_exceeded"])
        self.assertIn("command=bash submission/reproduce.sh\n", content)
        self.assertIn("out\n", content)
        self.assertIn("err\n", content)

    def test_reproduce_cap_stops_the_script_process_group(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "reproduce.log"
            result = modal_app.run_reproduce_with_tee(
                ["/bin/bash", "-c", "printf 'start\\n'; sleep 10"],
                log,
                {},
                0.2,
                [],
                cwd="/",
            )
            content = log.read_text(encoding="utf-8")
        self.assertEqual(124, result["returncode"])
        self.assertTrue(result["cap_exceeded"])
        self.assertLess(result["seconds"], 5.0)
        self.assertIn("start\n", content)
        self.assertIn("reproduce_cap_exceeded_seconds", content)

    def test_reproduce_receipt_contains_identity_phase_and_original_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            final = root / "shipped-checkpoint-1024"
            final.mkdir()
            (final / "adapter_config.json").write_text('{"r":16}\n', encoding="utf-8")
            (final / "adapter_model.safetensors").write_bytes(b"weights")
            (final / "trainer_state.json").write_text(
                json.dumps({"global_step": 1024, "max_steps": 1024}), encoding="utf-8"
            )
            chain_dir = root / "chain"
            parent_checkpoint = chain_dir / "training" / "parent-main" / "checkpoint-13252"
            tail_checkpoint = chain_dir / "training" / "tail" / "checkpoint-1024"
            parent_checkpoint.mkdir(parents=True)
            tail_checkpoint.mkdir(parents=True)
            (parent_checkpoint / "trainer_state.json").write_text(
                json.dumps({"global_step": 13252, "max_steps": 13252}), encoding="utf-8"
            )
            (tail_checkpoint / "trainer_state.json").write_text(
                json.dumps({"global_step": 1024, "max_steps": 1024}), encoding="utf-8"
            )
            (chain_dir / "receipt.json").write_text(
                json.dumps(
                    {
                        "stages": {
                            "parent_training": {
                                "seconds": 10.0,
                                "main": {"checkpoint": str(parent_checkpoint), "step_count": 13252},
                            },
                            "tail_training": {
                                "seconds": 20.0,
                                "checkpoint": str(tail_checkpoint),
                                "step_count": 1024,
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )
            chain_receipt = json.loads((chain_dir / "receipt.json").read_text(encoding="utf-8"))
            artifact = {
                "ARTIFACT_ID": "friday-instruction-tail/checkpoint-1024",
                "ARTIFACT_CHECKPOINT": "checkpoint-1024",
                "ARTIFACT_WEIGHT_SHA256": modal_app.sha256_file(final / "adapter_model.safetensors"),
                "ARTIFACT_CONFIG_SHA256": modal_app.sha256_file(final / "adapter_config.json"),
                "ARTIFACT_TRAINER_STATE_SHA256": modal_app.sha256_file(final / "trainer_state.json"),
            }
            receipt = modal_app.reproduce_receipt_document(
                root,
                "run-1",
                "c" * 40,
                "sha256:image",
                "ab1aa9571719e15153a97bf4495f39bbeb0f8613",
                300.0,
                {"returncode": 0, "seconds": 100.0, "cap_exceeded": False, "log_path": str(root / "reproduce.log")},
                chain_receipt,
                artifact,
                101,
            )
        self.assertEqual("initials-reproduce", receipt["kind"])
        self.assertEqual(["bash", "submission/reproduce.sh"], receipt["command"])
        self.assertEqual(artifact["ARTIFACT_WEIGHT_SHA256"], receipt["reproduced"]["weight_sha256"])
        self.assertEqual(artifact["ARTIFACT_CONFIG_SHA256"], receipt["reproduced"]["config_sha256"])
        self.assertEqual(1024, receipt["reproduced"]["trainer_state"]["global_step"])
        self.assertEqual(1024, receipt["reproduced"]["step"])
        self.assertEqual(artifact["ARTIFACT_WEIGHT_SHA256"], receipt["reproduced_weight_sha256"])
        self.assertEqual(artifact["ARTIFACT_CONFIG_SHA256"], receipt["reproduced_config_sha256"])
        self.assertEqual(1024, receipt["trainer_state"]["global_step"])
        self.assertEqual(1024, receipt["step"])
        self.assertEqual(artifact["ARTIFACT_WEIGHT_SHA256"], receipt["original"]["weight_sha256"])
        self.assertEqual(artifact["ARTIFACT_CONFIG_SHA256"], receipt["original"]["config_sha256"])
        self.assertEqual(artifact["ARTIFACT_TRAINER_STATE_SHA256"], receipt["original"]["trainer_state_sha256"])
        self.assertTrue(receipt["verification"]["config_sha256_matches_original"])
        self.assertTrue(receipt["verification"]["step_is_1024"])
        self.assertTrue(receipt["verification"]["weight_sha256_matches_original"])
        self.assertEqual("reported_only", receipt["verification"]["weight_equality"])
        self.assertEqual(13252, receipt["chain_training_steps"]["parent"]["global_step"])
        self.assertEqual(13252, receipt["chain_training_steps"]["parent"]["max_steps"])
        self.assertEqual(1024, receipt["chain_training_steps"]["tail"]["global_step"])
        self.assertEqual(1024, receipt["chain_training_steps"]["tail"]["max_steps"])
        self.assertEqual(70.0, receipt["phases"]["data_preparation"]["seconds"])
        self.assertEqual(10, receipt["phases"]["parent_training"]["billed_seconds"])
        self.assertEqual(20, receipt["phases"]["tail_training"]["billed_seconds"])
        self.assertEqual(21.45, receipt["cap_cost_usd"])

    def test_reproduce_entry_spawns_and_waits_for_the_detached_call(self):
        revision = "ab1aa9571719e15153a97bf4495f39bbeb0f8613"
        call = Mock()
        call.object_id = "fc-reproduce"
        with (
            patch.object(modal_app, "repo_commit", return_value="c" * 40),
            patch.object(modal_app, "image_digest", return_value="sha256:image"),
            patch.object(modal_app, "require_clean_worktree") as clean,
            patch.object(modal_app.reproduce, "spawn", return_value=call) as spawn,
            patch.object(modal_app, "wait_for_detached_call", return_value=0) as wait,
            self.assertRaises(SystemExit) as raised,
        ):
            modal_app.main(mode="reproduce", run_name="run-1", data_revision=revision, cap_minutes=12.5)
        self.assertEqual(0, raised.exception.code)
        clean.assert_called_once_with()
        spawn.assert_called_once_with("run-1", revision, "c" * 40, "sha256:image", 12.5)
        wait.assert_called_once_with(call, "reproduce")
        source = Path(modal_app.__file__).read_text(encoding="utf-8")
        self.assertIn("reproduce.spawn(", source)
        self.assertNotIn("reproduce.remote(", source)

    def test_reproduce_entry_tolerates_a_transient_connection_error(self):
        class Call:
            object_id = "fc-reproduce"

            def __init__(self):
                self.calls = 0

            def get(self, timeout):
                self.calls += 1
                if self.calls == 1:
                    raise ConnectionError("Deadline exceeded")
                return 0

        revision = "ab1aa9571719e15153a97bf4495f39bbeb0f8613"
        call = Call()
        with (
            patch.object(modal_app, "repo_commit", return_value="c" * 40),
            patch.object(modal_app, "image_digest", return_value="sha256:image"),
            patch.object(modal_app, "require_clean_worktree"),
            patch.object(modal_app.reproduce, "spawn", return_value=call),
            patch("time.sleep"),
            self.assertRaises(SystemExit) as raised,
        ):
            modal_app.main(mode="reproduce", run_name="run-1", data_revision=revision, cap_minutes=12.5)
        self.assertEqual(0, raised.exception.code)
        self.assertEqual(2, call.calls)

    def test_reproduce_remote_writes_receipt_billing_and_propagates_failure(self):
        revision = "ab1aa9571719e15153a97bf4495f39bbeb0f8613"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            root.mkdir()
            log_path = root / "reproduce.log"
            billing_path = Path(directory) / "billing.json"
            script = {"returncode": 7, "seconds": 12.5, "cap_exceeded": False, "log_path": str(log_path)}
            volume = Mock()

            def write_billing(record, run_name):
                billing_path.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")
                return billing_path

            with (
                patch.object(modal_app, "volume", volume),
                patch.object(modal_app, "create_reproduce_root", return_value=root) as create_root,
                patch.object(modal_app, "create_reproduce_runtime_dirs"),
                patch.object(modal_app.os, "chdir"),
                patch.object(modal_app, "print_identity"),
                patch.object(modal_app, "run_reproduce_with_tee", return_value=script) as runner,
                patch.object(modal_app, "final_artifact_values", return_value={}) as artifact_parser,
                patch.object(modal_app, "write_reproduce_billing", side_effect=write_billing) as write_billing_mock,
            ):
                rc = modal_app.reproduce.local("run-1", revision, "c" * 40, "sha256:image", 12.5)

            receipt_path = root / "reproduce-receipt.json"
            self.assertEqual(7, rc)
            create_root.assert_called_once_with(Path("/mnt/halo/reproduce/run-1"))
            runner.assert_called_once()
            artifact_parser.assert_called_once()
            volume.commit.assert_called_once_with()
            write_billing_mock.assert_called_once()
            self.assertTrue(receipt_path.is_file())
            self.assertTrue(billing_path.is_file())
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            billing = json.loads(billing_path.read_text(encoding="utf-8"))
            self.assertEqual(str(receipt_path), billing["receipt"])
            self.assertEqual(str(log_path), billing["log"])
            self.assertEqual(7, receipt["script"]["returncode"])
            self.assertEqual(7, billing["returncode"])

if __name__ == "__main__":
    unittest.main()
