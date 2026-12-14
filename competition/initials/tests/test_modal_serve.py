import json
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import unittest
import warnings
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from competition.initials.evaluation import mock_server
from competition.initials.evaluation._compat import letters_for
from competition.initials.evaluation.jsonl import sha256_file, write_jsonl
from competition.initials.evaluation.mock_server import Handler, serve
from competition.initials.scripts import modal_serve

FRESH_GRID_PATH = modal_serve.REPO_ROOT / "competition/initials/evaluation/grids/fresh-prospective-replication-authorship.grid.json"
FRESH_CANDIDATE_INPUT = {
    "run_name": "r10-winning-arm-v1",
    "adapter_path": "/mnt/halo/stage3-ce/r10-winning-arm-v1/checkpoint-1024",
    "supplied_adapter_path": "/mnt/halo/stage3-ce/r10-winning-arm-v1/checkpoint-1024",
    "resolved_adapter_path": "/mnt/halo/stage3-ce/r10-winning-arm-v1/checkpoint-1024",
    "adapter_sha256": "b" * 64,
    "adapter_config_sha256": "c" * 64,
    "candidate_standin": False,
    "training_data": {
        "path": "/mnt/halo/stage3-data/proposed.jsonl",
        "supplied_path": "stage3-data/proposed.jsonl",
        "sha256": "d" * 64,
    },
    "run_name_binding": {
        "mechanism": "checkpoint_parent_run_directory",
        "checkpoint_parent_run_name": "r10-winning-arm-v1",
        "standin_override_supplied": False,
    },
}


def fresh_candidate_grid_document() -> dict:
    document = json.loads(FRESH_GRID_PATH.read_text(encoding="utf-8"))
    candidate_run = json.loads(json.dumps(document["runs"][0]))
    candidate_run["model"] = "candidate"
    document["runs"].insert(1, candidate_run)
    return document


def load_fresh_grid() -> list[dict]:
    return modal_serve.parse_grid_document(fresh_candidate_grid_document(), candidate=FRESH_CANDIDATE_INPUT)


class ModalServeTest(unittest.TestCase):
    @staticmethod
    def typing_row(target: str, letters: str, row_id: str = "row-1") -> dict:
        prompt = f"Conversation so far: (none)\n\nLetters: {letters}"
        return {
            "id": row_id,
            "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": target}],
            "meta": {"letters": letters, "group": "group-1", "wording": "new", "noise": "clean"},
        }

    @staticmethod
    def write_processed_fixture(root: Path, marker: str) -> Path:
        processed = root / marker
        processed.mkdir(parents=True)
        row = ModalServeTest.typing_row("I have to go to the bathroom.", "i h t g t t b")
        write_jsonl(processed / "dev.jsonl", [row])
        training_row = ModalServeTest.typing_row(f"Training target {marker}.", "t t")
        write_jsonl(processed / "train.jsonl", [training_row])
        write_jsonl(processed / "general-sd.jsonl", [training_row])
        manifest = {
            "splits": {
                "dev": {
                    "path": "dev.jsonl",
                    "sha256": sha256_file(processed / "dev.jsonl"),
                    "bytes": (processed / "dev.jsonl").stat().st_size,
                    "rows": 1,
                }
            },
            "artifacts": {},
        }
        (processed / "manifest.json").write_text(json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8")
        return processed

    def start_mock_server(self):
        with Handler.state.lock:
            Handler.state.requests.clear()
            Handler.state.completion_requests.clear()
        server = serve("127.0.0.1", 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.stop_mock_server, server, thread)
        return server.server_address[1]

    @staticmethod
    def stop_mock_server(server, thread) -> None:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        with Handler.state.lock:
            Handler.state.requests.clear()
            Handler.state.completion_requests.clear()

    def test_base_server_command_uses_pinned_revision(self):
        command = modal_serve.vllm_launch_command(8123)
        self.assertEqual("vllm", command[0])
        self.assertEqual(modal_serve.BASE_MODEL, command[2])
        self.assertIn("--revision", command)
        self.assertEqual(modal_serve.BASE_REVISION, command[command.index("--revision") + 1])
        self.assertNotIn("--enable-lora", command)
        self.assertIn("--enable-auto-tool-choice", command)
        self.assertEqual("gemma4", command[command.index("--tool-call-parser") + 1])
        self.assertEqual("raw_logprobs", command[command.index("--logprobs-mode") + 1])

    def test_create_fresh_result_root_refuses_existing_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with mock.patch.object(modal_serve, "RESULTS_ROOT", root):
                created = modal_serve.create_fresh_result_root("run-1")
                self.assertEqual(root / "run-1", created)
                with self.assertRaisesRegex(RuntimeError, "choose a new run name"):
                    modal_serve.create_fresh_result_root("run-1")

    def test_spawn_capped_function_sets_outer_timeout_and_requires_cap(self):
        class FakeFunction:
            def __init__(self):
                self.timeout = None
                self.spawn_call = None

            def with_options(self, timeout):
                self.timeout = timeout
                return self

            def spawn(self, *args, **kwargs):
                self.spawn_call = (args, kwargs)
                return "function-call"

        fake = FakeFunction()
        result = modal_serve.spawn_capped_function(fake, "grid", 30.0, "entries", "run", hard_cap_minutes=30.0)
        self.assertEqual("function-call", result)
        self.assertEqual(38 * 60, fake.timeout)
        self.assertEqual((("entries", "run"), {"hard_cap_minutes": 30.0}), fake.spawn_call)
        for missing in (None, 0.0):
            with self.subTest(missing=missing), self.assertRaisesRegex(ValueError, "positive hard cap"):
                modal_serve.spawn_capped_function(fake, "grid", missing)

    def test_modal_timeout_is_cap_plus_fixed_margin(self):
        self.assertEqual(138 * 60, modal_serve.modal_timeout_seconds(130.0, "frozen-public"))
        self.assertEqual(58 * 60, modal_serve.modal_timeout_seconds(50.0, "grid"))
        self.assertLessEqual(modal_serve.MODAL_TIMEOUT_MARGIN_MINUTES, 8.0)

    def test_frozen_public_command_shape_and_invocations(self):
        self.assertEqual(
            ["bash", "submission/eval_public.sh", modal_serve.BASE_MODEL, "42"],
            modal_serve.eval_public_command("plain", 42),
        )
        self.assertEqual(
            ["bash", "submission/eval_public.sh", modal_serve.BASE_MODEL, "17", "instructed"],
            modal_serve.eval_public_command("instructed", 17),
        )
        self.assertEqual(
            [("plain", 42), ("plain", 17), ("plain", 73), ("instructed", 42), ("instructed", 17), ("instructed", 73)],
            modal_serve.frozen_public_invocations(),
        )
        with self.assertRaises(ValueError):
            modal_serve.eval_public_command("few-shot", 42)

    def test_frozen_public_output_document_records_failure_without_overwriting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with mock.patch.object(modal_serve, "RESULTS_ROOT", root):
                fresh = modal_serve.create_fresh_result_root("frozen-test")
                with mock.patch.object(modal_serve, "billing_record"):
                    document = modal_serve.write_frozen_public_outputs(
                        fresh,
                        "frozen-test",
                        "c" * 40,
                        "sha256:image",
                        [],
                        {},
                        0.0,
                        125.0,
                        stopped={"reason": "hard_time_cap", "marker": "frozen-public-stopped.json"},
                        failure="RuntimeError('boom')",
                    )
                self.assertEqual("frozen-public-evaluation", document["kind"])
                self.assertEqual("RuntimeError('boom')", document["failure"])
                self.assertEqual("hard_time_cap", document["stopped"]["reason"])
                self.assertTrue((fresh / "frozen-public-summary.json").is_file())
                self.assertTrue((fresh / "frozen-public-stopped.json").is_file())

    def test_frozen_public_local_orchestration_uses_one_server_and_public_commands(self):
        @contextmanager
        def fake_server(adapters, log_path, max_lora_rank=64, deadline=None):
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text("server\n", encoding="utf-8")
            yield "http://127.0.0.1:9999"

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            calls = []

            def fake_run(command, log_path, env, cwd="/workspace", timeout=None):
                calls.append((list(command), dict(env), timeout))
                variant = "instructed" if "instructed" in command else "plain"
                seed = int(command[3])
                output_root = Path(env["INITIALS_EVAL_ROOT"]).parent
                work_dir = modal_serve.frozen_public_work_dir(output_root, variant, seed)
                work_dir.mkdir(parents=True)
                aggregate = {
                    "seed": seed,
                    "prompt_variant": variant,
                    "panel_suite": "frozen",
                    "model_arg": modal_serve.BASE_MODEL,
                    "served_model": modal_serve.BASE_MODEL,
                    "totals": {"all": {"micro_rate": 0.1, "equal_weight_rate": 0.2, "hits": 1, "items": 10}},
                }
                (work_dir / "aggregate-summary.json").write_text(json.dumps(aggregate), encoding="utf-8")
                log_path.write_text("ok\n", encoding="utf-8")
                return 0

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                with (
                    mock.patch.object(modal_serve, "RESULTS_ROOT", root / "results"),
                    mock.patch.object(modal_serve, "VOLUME_ROOT", root),
                    mock.patch.object(modal_serve, "volume", SimpleNamespace(commit=lambda: None)),
                    mock.patch.object(modal_serve.os, "chdir", lambda path: None),
                    mock.patch.object(modal_serve, "vllm_server", fake_server),
                    mock.patch.object(modal_serve, "run_process_group_logged", fake_run),
                    mock.patch.object(modal_serve, "billing_record", lambda *args: None),
                ):
                    document = modal_serve.evaluate_frozen_public.local(
                        "frozen-local-test", "c" * 40, "sha256:image", hard_cap_minutes=10
                    )
            self.assertEqual(6, len(document["invocations"]))
            self.assertEqual(6, len(calls))
            self.assertEqual(
                [
                    ("plain", 42),
                    ("plain", 17),
                    ("plain", 73),
                    ("instructed", 42),
                    ("instructed", 17),
                    ("instructed", 73),
                ],
                [(row["prompt_variant"], row["seed"]) for row in document["invocations"]],
            )
            self.assertEqual(
                ["bash", "submission/eval_public.sh", modal_serve.BASE_MODEL, "42"],
                calls[0][0],
            )
            self.assertEqual(
                ["bash", "submission/eval_public.sh", modal_serve.BASE_MODEL, "73", "instructed"],
                calls[-1][0],
            )
            self.assertEqual({"http://127.0.0.1:9999"}, {call[1]["VLLM_SERVER_URL"] for call in calls})
            self.assertTrue((root / "results" / "frozen-local-test" / "frozen-public-summary.json").is_file())


    def test_adapter_server_command_keeps_required_lora_order(self):
        adapter = Path("/mnt/halo/checkpoints/abc123/initials-pilot-a/checkpoint-75")
        command = modal_serve.vllm_launch_command(8123, [("adapter", adapter)])
        enable = command.index("--enable-lora")
        self.assertEqual(
            ["--enable-lora", "--lora-modules", f"adapter={adapter}", "--max-lora-rank", "64"],
            command[enable : enable + 5],
        )
        self.assertEqual("1", command[command.index("--max-loras") + 1])

    def test_multiple_adapters_are_listed_after_one_flag(self):
        root = Path("/mnt/halo/checkpoints/abc123/initials-pilot-a")
        adapters = [(name, root / name) for name in ("checkpoint-75", "checkpoint-150")]
        command = modal_serve.vllm_launch_command(8123, adapters)
        modules = command[command.index("--lora-modules") + 1 : command.index("--max-lora-rank")]
        self.assertEqual([f"{name}={path}" for name, path in adapters], modules)
        self.assertEqual("2", command[command.index("--max-loras") + 1])

    def test_beam_dependencies_install_into_an_isolated_pythonpath_directory(self):
        command = modal_serve.beam_python_install_command(Path(modal_serve.BEAM_DEPS_DIR))
        self.assertIn("--no-deps", command)
        self.assertIn("--only-binary=:all:", command)
        self.assertEqual(modal_serve.BEAM_DEPS_DIR, command[command.index("--target") + 1])
        self.assertEqual(list(modal_serve.BEAM_PYTHON_REQUIREMENTS), command[-2:])
        self.assertIn(modal_serve.BEAM_DEPS_DIR, modal_serve.ENV["PYTHONPATH"])
        self.assertNotIn(modal_serve.BEAM_DEPS_DIR, modal_serve.SERVE_PYTHONPATH)

    def test_parse_panels(self):
        self.assertEqual(["dev", "tm1", "spanish"], modal_serve.parse_panels("dev,tm1,spanish"))
        self.assertEqual([], modal_serve.parse_panels([]))
        with self.assertRaises(ValueError):
            modal_serve.parse_panels("dev,unknown")
        with self.assertRaises(ValueError):
            modal_serve.parse_panels("dev,dev")

    def test_resolve_model_tags(self):
        base = modal_serve.resolve_model("base")
        self.assertEqual("base", base["tag"])
        self.assertEqual(modal_serve.BASE_MODEL, base["served_model"])
        adapter = modal_serve.resolve_model("checkpoints/abc123/initials-pilot-a/checkpoint-75")
        self.assertEqual(Path("/mnt/halo/checkpoints/abc123/initials-pilot-a/checkpoint-75"), adapter["adapter"])
        self.assertEqual("initials-pilot-a-checkpoint-75", adapter["tag"])
        self.assertEqual("initials-pilot-a-checkpoint-75", adapter["served_model"])
        with self.assertRaises(ValueError):
            modal_serve.resolve_model("/tmp/not-on-the-volume")

    def test_constraint_pool_commands_add_verified_sampling(self):
        output = Path("/mnt/halo/distill/cf-v1")
        prompt_command = modal_serve.constraint_prompts_command(output)
        self.assertEqual(["python", "-m", "competition.initials.data.constraint_prompts"], prompt_command[:3])
        self.assertEqual(str(output), prompt_command[prompt_command.index("--output-dir") + 1])
        command = modal_serve.self_distill_command(
            output / "constraint-prompts.jsonl", output, "http://127.0.0.1:8123", "constraint"
        )
        self.assertEqual("4", command[command.index("--samples") + 1])
        self.assertEqual("0.7", command[command.index("--temperature") + 1])
        self.assertEqual("constraint", command[command.index("--verify") + 1])
        default_command = modal_serve.self_distill_command(
            output / "distill-prompts.jsonl", output, "http://127.0.0.1:8123"
        )
        self.assertNotIn("--samples", default_command)
        self.assertNotIn("--verify", default_command)
        self.assertEqual("constraint", modal_serve.parse_pool("constraint"))
        with self.assertRaises(ValueError):
            modal_serve.parse_pool("other")

    def test_instruction_pool_commands_add_mixed_verified_sampling(self):
        output = Path("/mnt/halo/distill/ip-v1")
        prompt_command = modal_serve.instruction_prompts_command(output)
        self.assertEqual(["python", "-m", "competition.initials.data.instruction_replay"], prompt_command[:3])
        self.assertEqual(str(output), prompt_command[prompt_command.index("--output-dir") + 1])
        command = modal_serve.self_distill_command(
            output / "instruction-prompts.jsonl", output, "http://127.0.0.1:8123", "instruction"
        )
        self.assertEqual("4", command[command.index("--samples") + 1])
        self.assertEqual("0.7", command[command.index("--temperature") + 1])
        self.assertEqual("mixed", command[command.index("--verify") + 1])
        self.assertEqual("instruction", modal_serve.parse_pool("instruction"))

    def test_gsm8k_pool_commands_add_verified_sampling(self):
        output = Path("/mnt/halo/distill/math-v1")
        prompt_command = modal_serve.gsm8k_prompts_command(output)
        self.assertEqual(["python", "-m", "competition.initials.data.gsm8k_prompts"], prompt_command[:3])
        self.assertEqual(str(output), prompt_command[prompt_command.index("--output-dir") + 1])
        command = modal_serve.self_distill_command(
            output / "gsm8k-prompts.jsonl", output, "http://127.0.0.1:8123", "gsm8k"
        )
        self.assertEqual("4", command[command.index("--samples") + 1])
        self.assertEqual("0.7", command[command.index("--temperature") + 1])
        self.assertEqual("gsm8k", command[command.index("--verify") + 1])
        self.assertEqual("gsm8k", modal_serve.parse_pool("gsm8k"))

    def test_evaluation_command_carries_seed_input_hash_and_endpoint(self):
        panel = {"panel": "tm1", "path": Path("/workspace/data/tm1.jsonl"), "sha256": "abc123"}
        command = modal_serve.evaluation_command(panel, "adapter", "http://127.0.0.1:8123", Path("/out/tm1"))
        self.assertEqual(["python", "-m", "competition.initials.evaluation.run"], command[:3])
        self.assertEqual("42", command[command.index("--seed") + 1])
        self.assertEqual("tm1", command[command.index("--split") + 1])
        self.assertEqual("abc123", command[command.index("--input-sha256") + 1])
        self.assertEqual("http://127.0.0.1:8123", command[command.index("--endpoint") + 1])
        self.assertEqual("adapter", command[command.index("--model") + 1])
        self.assertEqual("free", command[command.index("--decode") + 1])
        self.assertNotIn("--max-items", command)
        self.assertNotIn("--wording", command)

    def test_evaluation_command_carries_decode_row_limit_and_wording(self):
        panel = {"panel": "tm1", "path": Path("/workspace/data/tm1.jsonl"), "sha256": "abc123"}
        command = modal_serve.evaluation_command(
            panel, "adapter", "http://127.0.0.1:8123", Path("/out/tm1"), decode="regex", row_limit=1000, wording="new"
        )
        self.assertEqual("regex", command[command.index("--decode") + 1])
        self.assertEqual("1000", command[command.index("--max-items") + 1])
        self.assertEqual("new", command[command.index("--wording") + 1])
        with self.assertRaises(ValueError):
            modal_serve.evaluation_command(
                panel, "adapter", "http://127.0.0.1:8123", Path("/out/tm1"), decode="strict"
            )

    def test_general_command_uses_two_point_drop_limit(self):
        command = modal_serve.general_command("http://127.0.0.1:8123", "adapter", Path("/out/general"))
        self.assertEqual("competition.initials.evaluation.general", command[2])
        self.assertEqual(modal_serve.BASE_MODEL, command[command.index("--base-model") + 1])
        self.assertEqual("adapter", command[command.index("--tuned-model") + 1])
        self.assertEqual("2.0", command[command.index("--fail-drop") + 1])
        repeat = modal_serve.general_command("http://127.0.0.1:8123", "adapter", Path("/out/general"), seed=17)
        self.assertEqual("17", repeat[repeat.index("--seed") + 1])

    def test_distill_commands_write_pool_and_call_pinned_base(self):
        output = Path("/mnt/halo/distill/sd-v1")
        prompt_command = modal_serve.distill_prompts_command(output)
        self.assertEqual(["python", "-m", "competition.initials.data.distill_prompts"], prompt_command[:3])
        self.assertEqual(str(output), prompt_command[prompt_command.index("--output-dir") + 1])
        command = modal_serve.self_distill_command(output / "distill-prompts.jsonl", output, "http://127.0.0.1:8123")
        self.assertEqual(["python", "-m", "competition.initials.scripts.self_distill"], command[:3])
        self.assertEqual(modal_serve.BASE_MODEL, command[command.index("--model") + 1])
        self.assertEqual(modal_serve.BASE_REVISION, command[command.index("--revision") + 1])
        self.assertEqual("64", command[command.index("--workers") + 1])
        self.assertEqual("256", command[command.index("--batch-size") + 1])
        self.assertIn("nemotron-tokenizer", command[command.index("--tokenizer-dir") + 1])

    def test_data_python_install_command_is_pinned_and_binary_only(self):
        target = Path("/mnt/halo/data-cache/python-deps-install-1")
        command = modal_serve.data_python_install_command(target)
        self.assertEqual(["python", "-m", "pip", "install"], command[:4])
        self.assertIn("--only-binary=:all:", command)
        self.assertEqual(str(target), command[command.index("--target") + 1])
        self.assertEqual(list(modal_serve.DATA_PYTHON_REQUIREMENTS), command[-3:])
        self.assertIn("--no-deps", command)

    def test_data_build_commands_include_spanish_only_when_requested(self):
        plain = modal_serve.data_build_commands()
        self.assertEqual(["data-build"], [name for _, name in plain])
        self.assertEqual(["python", "-m", "competition.initials.data.build"], plain[0][0][:3])
        with_spanish = modal_serve.data_build_commands(spanish=True)
        self.assertEqual(["data-build", "spanish-build"], [name for _, name in with_spanish])
        self.assertEqual("competition/initials/data/spanish/build.py", with_spanish[1][0][1])

    def test_v2_data_build_command_uses_submitted_defaults(self):
        output = Path("/tmp/build-v2")
        command, name = modal_serve.data_build_commands(output_dir=output, data_version="v2")[0]
        self.assertEqual("data-build", name)
        self.assertEqual(
            [
                "python",
                "-m",
                "competition.initials.data.build_v2",
                "--cache",
                str(modal_serve.DATA_CACHE),
                "--output",
                str(output),
            ],
            command,
        )

    def test_panel_input_reads_main_and_spanish_manifests(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            processed = root / "processed"
            cache = root / "cache"
            processed.mkdir()
            (processed / "manifest.json").write_text(
                json.dumps({"splits": {"dev": {"path": "dev.jsonl", "sha256": "d" * 64, "rows": 500}}})
            )
            spanish = cache / "spanish"
            spanish.mkdir(parents=True)
            (spanish / "manifest.json").write_text(
                json.dumps(
                    {"outputs": {"test": {"path": "spanish-original-test.jsonl", "sha256": "s" * 64, "rows": 320}}}
                )
            )
            dev = modal_serve.panel_input("dev", processed, cache)
            self.assertEqual(processed / "dev.jsonl", dev["path"])
            self.assertEqual("d" * 64, dev["sha256"])
            spanish_input = modal_serve.panel_input("spanish", processed, cache)
            self.assertEqual(spanish / "spanish-original-test.jsonl", spanish_input["path"])
            self.assertEqual(320, spanish_input["rows"])

    def test_summarize_panel_prefers_new_wording(self):
        with tempfile.TemporaryDirectory() as directory:
            summary_path = Path(directory) / "summary.json"
            scores = {"items": 4}
            for metric in modal_serve.EXACT_METRICS:
                scores[metric] = {"hits": 2, "rate": 0.5}
            new_scores = {"items": 3}
            for metric in modal_serve.EXACT_METRICS:
                new_scores[metric] = {"hits": 1, "rate": 1 / 3}
            strict_scores = {"items": 2}
            for metric in modal_serve.EXACT_METRICS:
                strict_scores[metric] = {"hits": 1, "rate": 0.5}
            summary_path.write_text(
                json.dumps(
                    {
                        "scores": {
                            "all": scores,
                            "strict": strict_scores,
                            "by_wording": {"new": new_scores, "repeated": {"items": 1}},
                        }
                    }
                )
            )
            panel = {"panel": "tm1", "path": Path("/workspace/tm1.jsonl"), "sha256": "abc", "rows": 4}
            parsed = modal_serve.summarize_panel(panel, summary_path)
            self.assertEqual("strict", parsed["display_wording"])
            self.assertEqual(3, parsed["by_wording_items"]["new"])
            self.assertAlmostEqual(1 / 3, parsed["metrics"]["new"]["exact_words@3"]["rate"])
            self.assertEqual(0.5, parsed["metrics"]["all"]["exact_words@3"]["rate"])
            self.assertEqual(2, parsed["strict_items"])
            self.assertEqual(0.5, parsed["metrics"]["strict"]["exact_words@3"]["rate"])

    def test_summary_text_includes_panels_and_general_categories(self):
        document = {
            "panels": {
                "tm1": {
                    "display_wording": "new",
                    "input": {"rows": 4},
                    "by_wording_items": {"new": 3},
                    "metrics": {
                        "new": {
                            "exact_words@1": {"hits": 1, "rate": 1 / 3},
                            "exact_words@3": {"hits": 2, "rate": 2 / 3},
                            "exact_words@5": {"hits": 3, "rate": 1.0},
                        },
                        "all": {},
                        "strict": {},
                    },
                }
            },
            "general": {
                "categories": {
                    "arithmetic": {
                        "items": 10,
                        "base_hits": 8,
                        "tuned_hits": 7,
                        "base_rate": 0.8,
                        "tuned_rate": 0.7,
                        "drop_points": 10.0,
                    }
                }
            },
        }
        text = modal_serve.summary_text(document)
        self.assertIn("tm1", text)
        self.assertIn("2/3 66.67%", text)
        self.assertIn("strict", text)
        self.assertIn("arithmetic", text)
        self.assertIn("10.00 points", text)

    def test_evaluation_command_passes_sampler_prompt_and_repair_options(self):
        panel = {"panel": "tm1", "path": Path("/workspace/data/tm1.jsonl"), "sha256": "abc123"}
        command = modal_serve.evaluation_command(
            panel,
            "adapter-tag",
            "http://127.0.0.1:8123",
            Path("/out/tm1"),
            decode="filter",
            row_limit=1000,
            wording="new",
            draws=32,
            temperature=1.2,
            top_k=40,
            top_p=0.8,
            min_p=0.05,
            prompt_variant="instructed",
            repair_words=2,
            seed=17,
            rank="mix",
            mix_weight=1.5,
            score_base=True,
        )
        self.assertEqual("17", command[command.index("--seed") + 1])
        self.assertEqual("32", command[command.index("--draws") + 1])
        self.assertEqual("1.2", command[command.index("--temperature") + 1])
        self.assertEqual("40", command[command.index("--top-k") + 1])
        self.assertEqual("0.8", command[command.index("--top-p") + 1])
        self.assertEqual("0.05", command[command.index("--min-p") + 1])
        self.assertEqual("instructed", command[command.index("--prompt-variant") + 1])
        self.assertEqual("2", command[command.index("--repair-words") + 1])
        self.assertEqual("filter", command[command.index("--decode") + 1])
        self.assertEqual("mix", command[command.index("--rank") + 1])
        self.assertEqual("1.5", command[command.index("--mix-weight") + 1])
        self.assertIn("--score-base", command)

    def test_evaluation_command_makes_default_sampler_options_explicit(self):
        panel = {"panel": "tm1", "path": Path("/workspace/data/tm1.jsonl"), "sha256": "abc123"}
        command = modal_serve.evaluation_command(panel, "adapter", "http://127.0.0.1:8123", Path("/out/tm1"))
        self.assertEqual("8", command[command.index("--draws") + 1])
        self.assertEqual("0.7", command[command.index("--temperature") + 1])
        self.assertEqual("0.9", command[command.index("--top-p") + 1])
        self.assertEqual("0", command[command.index("--min-p") + 1])
        self.assertEqual("raw_logprobs", command[command.index("--server-logprobs-mode") + 1])
        self.assertEqual("plain", command[command.index("--prompt-variant") + 1])
        self.assertEqual("0", command[command.index("--repair-words") + 1])
        self.assertEqual("none", command[command.index("--repair-sim") + 1])
        self.assertEqual("0", command[command.index("--repair-max-steps") + 1])
        self.assertNotIn("--top-k", command)

    def test_seqlogprob_rejects_regex_decode_in_validation(self):
        options = modal_serve.EvaluationOptions(decode="regex", rank="seqlogprob")
        with self.assertRaisesRegex(ValueError, "decode=regex"):
            modal_serve.validate_evaluation_options(options)

    def test_slip_rejects_non_beam_decode_in_validation(self):
        options = modal_serve.EvaluationOptions(decode="filter", slip="on")
        with self.assertRaisesRegex(ValueError, "decode=beam"):
            modal_serve.validate_evaluation_options(options)

    def test_result_tag_keeps_default_shape_and_separates_sweeps(self):
        spec = {"tag": "checkpoint-final"}
        default = modal_serve.EvaluationOptions()
        self.assertEqual("checkpoint-final", modal_serve.result_tag(spec, default))
        sweep = modal_serve.EvaluationOptions(draws=32, temperature=1.0, top_k=40, top_p=0.8, min_p=0.05)
        tag = modal_serve.result_tag(spec, sweep)
        self.assertIn("draws32", tag)
        self.assertIn("temperature1", tag)
        self.assertIn("topk40", tag)
        self.assertIn("topp0.8", tag)
        self.assertIn("minp0.05", tag)
        self.assertIn("seed17", modal_serve.result_tag(spec, default, seed=17))

    def valid_grid_document(self):
        return {
            "schema": 1,
            "runs": [
                {
                    "model": "base",
                    "panels": ["dev", "tm1-paper", "turk"],
                    "general": False,
                    "repeats": 3,
                    "draws": 32,
                    "temperature": 1.0,
                    "top-k": 40,
                    "top-p": 0.8,
                    "min-p": 0.05,
                    "prompt-variant": "instructed",
                    "repair-words": 1,
                    "rank": "logprob-norm",
                    "mix-weight": 1.5,
                    "score-base": True,
                    "score-candidates": True,
                    "decode": "filter",
                    "row-limit": 100,
                    "wording": "new",
                }
            ],
        }

    def test_grid_parsing_normalizes_entries_and_expands_repeats(self):
        document = self.valid_grid_document()
        document["runs"][0]["panels"] = []
        document["runs"][0]["general"] = True
        entries = modal_serve.parse_grid_document(document)
        self.assertEqual([], entries[0]["panels"])
        entries = modal_serve.parse_grid_document(self.valid_grid_document())
        self.assertEqual(1, len(entries))
        entry = entries[0]
        self.assertEqual("base", entry["model"])
        self.assertEqual(["dev", "tm1-user2", "turk"], entry["panels"])
        self.assertFalse(entry["general"])
        self.assertEqual(3, entry["repeats"])
        options = entry["options"]
        self.assertEqual(32, options["draws"])
        self.assertEqual(1.0, options["temperature"])
        self.assertEqual(40, options["top_k"])
        self.assertEqual(0.8, options["top_p"])
        self.assertEqual(0.05, options["min_p"])
        self.assertEqual("instructed", options["prompt_variant"])
        self.assertEqual(1, options["repair_words"])
        self.assertEqual("logprob-norm", options["rank"])
        self.assertEqual(1.5, options["mix_weight"])
        self.assertTrue(options["score_base"])
        self.assertTrue(options["score_candidates"])
        self.assertEqual("none", options["repair_sim"])
        self.assertEqual(0, options["repair_max_steps"])
        expanded = modal_serve.expand_grid_entries(entries)
        self.assertEqual([42, 17, 73], [row["seed"] for row in expanded])
        self.assertEqual(3, len({row["output_tag"] for row in expanded}))

    def test_grid_accepts_instruction_only_general_input(self):
        document = self.valid_grid_document()
        document["runs"][0]["panels"] = []
        document["runs"][0]["general"] = True
        document["runs"][0]["general-input"] = "instruction"
        entries = modal_serve.parse_grid_document(document)
        self.assertEqual("instruction", entries[0]["general_input"])
        expanded = modal_serve.expand_grid_entries(entries)
        self.assertIn("general-instruction", expanded[0]["output_tag"])
        document["runs"][0]["general-input"] = "knowledge"
        with self.assertRaisesRegex(ValueError, "general-input"):
            modal_serve.parse_grid_document(document)

    def test_validation_panel_input_uses_committed_pins(self):
        panel = modal_serve.panel_input("gate600u")
        self.assertEqual(600, panel["rows"])
        self.assertEqual("05c2471f4d3e28c7f60ec9b08f555976b43f82b1c5ea03fde92455d45cfb3371", panel["sha256"])
        self.assertTrue(str(panel["path"]).endswith("competition/initials/evaluation/validation/gate600u.jsonl"))
        self.assertTrue(Path(panel["path"]).is_file())
        seen = modal_serve.panel_input("gate300")
        self.assertEqual(300, seen["rows"])
        self.assertEqual("ce450a546f23697c6fa5f8b8e7ce5be3ebacb0209642a3ff9550bd3c8a9cf5a1", seen["sha256"])
        self.assertTrue(str(seen["path"]).endswith("competition/initials/evaluation/validation/gate300.jsonl"))
        self.assertEqual(524, modal_serve.panel_input("val-long-u")["rows"])

    def test_grid_rejects_unknown_option_and_bad_values(self):
        document = self.valid_grid_document()
        document["runs"][0]["surprise"] = True
        with self.assertRaisesRegex(ValueError, "unknown options"):
            modal_serve.parse_grid_document(document)
        document = self.valid_grid_document()
        document["runs"][0]["top-p"] = 1.5
        with self.assertRaisesRegex(ValueError, "top_p"):
            modal_serve.parse_grid_document(document)
        document = self.valid_grid_document()
        document["runs"][0]["min-p"] = 1.5
        with self.assertRaisesRegex(ValueError, "min_p"):
            modal_serve.parse_grid_document(document)
        document = self.valid_grid_document()
        document["runs"][0]["general"] = "yes"
        with self.assertRaisesRegex(ValueError, "general"):
            modal_serve.parse_grid_document(document)
        document = self.valid_grid_document()
        document["runs"][0]["panels"] = []
        document["runs"][0]["general"] = False
        with self.assertRaisesRegex(ValueError, "needs panels"):
            modal_serve.parse_grid_document(document)

    def test_grid_accepts_beam_decoder_options(self):
        document = {
            "schema": 1,
            "runs": [
                {
                    "model": "base",
                    "panels": ["dev"],
                    "general": False,
                    "decode": "beam",
                    "rank": "seqlogprob",
                    "data-version": "v1",
                    "beam-width": 16,
                    "base-prior": 0.25,
                    "repair-words": 1,
                    "slip": "on",
                    "slip-threshold": -0.68,
                    "slip-penalty": 3.0,
                    "slip-beam-width": 16,
                }
            ],
        }
        entries = modal_serve.parse_grid_document(document)
        expanded = modal_serve.expand_grid_entries(entries)
        options = expanded[0]["options"]
        self.assertEqual("beam", options["decode"])
        self.assertEqual("seqlogprob", options["rank"])
        self.assertEqual(16, options["beam_width"])
        self.assertEqual(0.25, options["base_prior"])
        self.assertEqual("on", options["slip"])
        self.assertEqual(-0.68, options["slip_threshold"])
        beam_options = modal_serve.beam_runtime_options(modal_serve.EvaluationOptions(**options))
        self.assertEqual("on", beam_options.slip)
        self.assertEqual(-0.68, beam_options.slip_threshold)
        self.assertEqual(16, beam_options.slip_beam_width)
        self.assertEqual(1, expanded[0]["position"])
        self.assertIn("beam16", expanded[0]["output_tag"])
        self.assertIn("baseprior0.25", expanded[0]["output_tag"])
        self.assertIn("slip-0.68", expanded[0]["output_tag"])
        self.assertIn("slippen3", expanded[0]["output_tag"])

    def test_grid_accepts_correction_and_memory_beam_options(self):
        document = {
            "schema": 1,
            "runs": [
                {
                    "model": "base",
                    "panels": ["dev", "name-rows"],
                    "general": False,
                    "decode": "beam",
                    "rank": "seqlogprob",
                    "data-version": "v1",
                    "correction-sim": "monotone",
                    "correction-max-steps": 2,
                    "memory": "both",
                    "memory-bonus": 1.5,
                }
            ],
        }
        entries = modal_serve.parse_grid_document(document)
        expanded = modal_serve.expand_grid_entries(entries)
        options = expanded[0]["options"]
        self.assertEqual("monotone", options["correction_sim"])
        self.assertEqual(2, options["correction_max_steps"])
        self.assertEqual("both", options["memory_mode"])
        self.assertEqual(1.5, options["memory_bonus"])
        self.assertIn("monotone2", expanded[0]["output_tag"])
        self.assertIn("memory-both", expanded[0]["output_tag"])
        self.assertIn("memorybonus1.5", expanded[0]["output_tag"])

    def test_beam_adapter_data_version_must_be_explicit_or_resolvable(self):
        document = {
            "schema": 1,
            "runs": [
                {
                    "model": "checkpoints/commit/unknown-run/checkpoint-1",
                    "panels": ["dev"],
                    "general": False,
                    "decode": "beam",
                    "rank": "seqlogprob",
                }
            ],
        }
        with self.assertRaisesRegex(ValueError, "beam entry data version"):
            modal_serve.parse_grid_document(document)
        document["runs"][0]["data-version"] = "v3"
        entries = modal_serve.parse_grid_document(document)
        expanded = modal_serve.expand_grid_entries(entries)
        self.assertEqual("v3", expanded[0]["data_version"])

    def test_beam_base_data_version_must_be_explicit(self):
        document = {
            "schema": 1,
            "runs": [
                {
                    "model": "base",
                    "panels": ["dev"],
                    "general": False,
                    "decode": "beam",
                    "rank": "seqlogprob",
                }
            ],
        }
        with self.assertRaisesRegex(ValueError, "beam entry data version"):
            modal_serve.parse_grid_document(document)
        document["runs"][0]["data-version"] = "v3"
        entries = modal_serve.parse_grid_document(document)
        expanded = modal_serve.expand_grid_entries(entries)
        self.assertEqual("v3", expanded[0]["data_version"])

    def test_nonbeam_adapter_data_version_keeps_v1_fallback(self):
        document = {
            "schema": 1,
            "runs": [
                {
                    "model": "checkpoints/commit/unknown-run/checkpoint-1",
                    "panels": ["dev"],
                    "general": False,
                    "decode": "filter",
                    "rank": "freq",
                }
            ],
        }
        entries = modal_serve.parse_grid_document(document)
        expanded = modal_serve.expand_grid_entries(entries)
        self.assertEqual("v1", expanded[0]["data_version"])

    def test_prepare_runtime_panels_builds_name_rows_with_embedded_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            processed = root / "processed"
            processed.mkdir()
            dev_target = "I want to visit Alpha Place tonight."
            dev_row = self.typing_row(dev_target, letters_for(dev_target), "dev-row")
            write_jsonl(processed / "dev.jsonl", [dev_row])
            tm_rows = []
            for index in range(20):
                target = f"I want to visit Name{index} Place tonight."
                tm_rows.append(self.typing_row(target, letters_for(target), f"tm-{index}"))
            tm_path = root / "taskmaster1-test.jsonl"
            write_jsonl(tm_path, tm_rows)
            manifest = {
                "splits": {
                    "dev": {"path": "dev.jsonl", "sha256": sha256_file(processed / "dev.jsonl"), "rows": 1},
                    "taskmaster1-test": {"path": str(tm_path), "sha256": sha256_file(tm_path), "rows": len(tm_rows)},
                },
                "artifacts": {},
            }
            (processed / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            cache = root / "prepared-cache"
            cache.mkdir()
            with mock.patch.object(modal_serve, "prepared_eval_cache", lambda _version="v1": cache):
                modal_serve.prepare_runtime_panels(["name-rows"], processed, "v1")
            output = cache / "inputs" / "name-rows.jsonl"
            self.assertTrue(output.is_file())
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(21, len(rows))
        self.assertEqual("dev", rows[0]["meta"]["source_panel"])
        self.assertEqual(21, len(rows[0]["meta"]["memory"]["entries"]))
        self.assertEqual("Alpha Place", rows[0]["meta"]["memory"]["target_names"][0])

    def test_grid_rejects_correction_and_memory_outside_beam(self):
        document = {
            "schema": 1,
            "runs": [
                {
                    "model": "base",
                    "panels": ["dev"],
                    "general": False,
                    "decode": "filter",
                    "correction-sim": "monotone",
                }
            ],
        }
        with self.assertRaisesRegex(ValueError, "correction_sim=monotone requires decode=beam"):
            modal_serve.parse_grid_document(document)
        document["runs"][0]["correction-sim"] = "none"
        document["runs"][0]["memory"] = "prompt"
        with self.assertRaisesRegex(ValueError, "memory modes require decode=beam"):
            modal_serve.parse_grid_document(document)
        document["runs"][0]["decode"] = "beam"
        document["runs"][0]["rank"] = "seqlogprob"
        document["runs"][0]["memory-bonus"] = -1
        with self.assertRaisesRegex(ValueError, "memory_bonus"):
            modal_serve.parse_grid_document(document)

    def test_grid_rejects_freq_ranking_for_beam_decode(self):
        document = {
            "schema": 1,
            "runs": [{"model": "base", "panels": ["dev"], "general": False, "decode": "beam", "rank": "freq"}],
        }
        with self.assertRaisesRegex(ValueError, "rank=seqlogprob"):
            modal_serve.parse_grid_document(document)

    def test_grid_rejects_duplicate_result_tags(self):
        document = self.valid_grid_document()
        first = document["runs"][0]
        first["repeats"] = 1
        document["runs"].append(dict(first))
        with self.assertRaisesRegex(ValueError, "duplicate result tag"):
            modal_serve.parse_grid_document(document)

    def test_grid_adapter_validation_reads_rank_and_rejects_missing_adapter(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            adapter = root / "checkpoints" / "run" / "checkpoint-10"
            adapter.mkdir(parents=True)
            (adapter / "adapter_config.json").write_text(json.dumps({"r": 128}))
            entry = {
                "model": "checkpoints/run/checkpoint-10",
                "panels": ["dev"],
                "general": False,
                "repeats": 1,
                "options": dict(vars(modal_serve.EvaluationOptions())),
            }
            with mock.patch.object(modal_serve, "VOLUME_ROOT", root):
                expanded = modal_serve.expand_grid_entries([entry])
                adapters, rank = modal_serve.grid_adapters(expanded)
            self.assertEqual(128, rank)
            self.assertEqual([("run-checkpoint-10", adapter.resolve())], adapters)
            command = modal_serve.vllm_launch_command(8123, adapters, max_lora_rank=rank)
            self.assertEqual("128", command[command.index("--max-lora-rank") + 1])
            self.assertEqual(128, modal_serve.supported_lora_rank(100))
            self.assertEqual("1", command[command.index("--max-loras") + 1])

            missing = dict(entry)
            missing["model"] = "checkpoints/run/checkpoint-20"
            with mock.patch.object(modal_serve, "VOLUME_ROOT", root):
                missing_expanded = modal_serve.expand_grid_entries([missing])
                with self.assertRaises(FileNotFoundError):
                    modal_serve.grid_adapters(missing_expanded)

    def test_data_cache_key_uses_content_fingerprint_and_version(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for relative in modal_serve.DATA_INPUT_FILES:
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("one", encoding="utf-8")
            key_one, lock_one = modal_serve.data_cache_key("a" * 40, root)
            key_repeat, lock_repeat = modal_serve.data_cache_key("a" * 40, root)
            self.assertEqual(key_one, key_repeat)
            self.assertEqual(lock_one, lock_repeat)
            self.assertNotIn("a" * 40, key_one)
            self.assertTrue(key_one.startswith("content-v1-"))
            other_commit, _ = modal_serve.data_cache_key("b" * 40, root)
            self.assertEqual(key_one, other_commit)
            fingerprint_one = modal_serve.data_input_fingerprint(root)
            (root / "competition/initials/data/build.py").write_text("two", encoding="utf-8")
            self.assertNotEqual(fingerprint_one, modal_serve.data_input_fingerprint(root))
            for relative in modal_serve.DATA_INPUT_FILES_V2_EXTRA:
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("one", encoding="utf-8")
            key_v2, _ = modal_serve.data_cache_key("a" * 40, root, "v2")
            self.assertNotEqual(key_one, key_v2)
            self.assertTrue(key_v2.startswith("content-v2-"))
            fingerprint_v2 = modal_serve.data_input_fingerprint(root, "v2")
            (root / "competition/initials/data/v2_sources.py").write_text("two", encoding="utf-8")
            self.assertNotEqual(fingerprint_v2, modal_serve.data_input_fingerprint(root, "v2"))
            cleaning = root / "competition/initials/data/v3_cleaning.py"
            cleaning.write_text("one", encoding="utf-8")
            key_v3, _ = modal_serve.data_cache_key("a" * 40, root, "v3")
            self.assertNotEqual(key_v2, key_v3)
            self.assertTrue(key_v3.startswith("content-v3-"))
            self.assertIn("competition/initials/data/v3_cleaning.py", modal_serve.data_input_files("v3"))
            self.assertNotIn("competition/initials/data/v3_cleaning.py", modal_serve.data_input_files("v2"))
            fingerprint_v3 = modal_serve.data_input_fingerprint(root, "v3")
            cleaning.write_text("two", encoding="utf-8")
            self.assertNotEqual(fingerprint_v3, modal_serve.data_input_fingerprint(root, "v3"))

    def test_processed_output_verification_accepts_and_rejects_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            processed = Path(directory)
            payload = b'{"rows": 1}\n'
            (processed / "dev.jsonl").write_bytes(payload)
            digest = modal_serve.sha256_file(processed / "dev.jsonl")
            manifest = {"splits": {"dev": {"path": "dev.jsonl", "sha256": digest, "bytes": len(payload), "rows": 1}}}
            (processed / "manifest.json").write_text(json.dumps(manifest))
            self.assertIsNone(modal_serve.processed_output_error(processed))
            (processed / "dev.jsonl").write_bytes(b"{'rows': 2}\n")
            self.assertIn("hash mismatch", modal_serve.processed_output_error(processed))

    def test_copy_tree_atomic_copies_changed_files_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            target = root / "target"
            (source / "nested").mkdir(parents=True)
            (source / "nested" / "cache.bin").write_bytes(b"one")
            first = modal_serve.copy_tree_atomic(source, target)
            self.assertEqual({"files": 1, "bytes": 3}, first)
            second = modal_serve.copy_tree_atomic(source, target)
            self.assertEqual({"files": 0, "bytes": 0}, second)
            (source / "nested" / "cache.bin").write_bytes(b"two")
            third = modal_serve.copy_tree_atomic(source, target)
            self.assertEqual({"files": 1, "bytes": 3}, third)
            self.assertEqual(b"two", (target / "nested" / "cache.bin").read_bytes())

    def test_recipe_training_files_are_inferred_and_commands_carry_them(self):
        with tempfile.TemporaryDirectory() as directory:
            processed = Path(directory)
            for name in ("train.jsonl", "general-sd.jsonl"):
                (processed / name).write_text("{}\n", encoding="utf-8")
            spec = modal_serve.resolve_model("checkpoints/initials-main-lr1/checkpoint-13241")
            selection = modal_serve.training_file_selection(spec, processed)
            self.assertTrue(selection["recipe_known"])
            self.assertIn("initials-lr1.yaml", selection["recipe"])
            self.assertEqual([processed / "train.jsonl", processed / "general-sd.jsonl"], selection["files"])
            panel = {"panel": "tm1", "path": Path("/workspace/data/tm1.jsonl"), "sha256": "abc123"}
            command = modal_serve.evaluation_command(
                panel,
                "adapter",
                "http://127.0.0.1:8123",
                Path("/out/tm1"),
                score_candidates=True,
                training_files=selection["files"],
                training_recipe=selection["recipe"],
            )
            self.assertIn("--score-candidates", command)
            self.assertEqual(2, command.count("--training-file"))
            self.assertIn("--training-recipe", command)
            base = modal_serve.training_file_selection(modal_serve.resolve_model("base"), processed)
            self.assertFalse(base["recipe_known"])
            self.assertEqual(selection["files"], base["files"])

    def test_fresh_training_exposure_pins_match_the_recipe_sidecars(self):
        recipes = modal_serve.REPO_ROOT / "competition/initials/recipes"
        parent = json.loads((recipes / "initials-v3.data-sha256.json").read_text(encoding="utf-8"))
        tail = json.loads((recipes / "initials-v3-instruction-tail.data-sha256.json").read_text(encoding="utf-8"))
        self.assertEqual(parent["train.jsonl"], modal_serve.PINNED_FRESH_TRAINING_EXPOSURE_SHA256["train.jsonl"])
        self.assertEqual(parent["general-sd.jsonl"], modal_serve.PINNED_FRESH_TRAINING_EXPOSURE_SHA256["general-sd.jsonl"])
        self.assertEqual(tail["tail.jsonl"], modal_serve.PINNED_FRESH_TRAINING_EXPOSURE_SHA256["tail.jsonl"])

    def test_fresh_training_exposure_includes_and_verifies_parent_and_persisted_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            processed = root / "processed-v3"
            processed.mkdir()
            tail = root / "instruction-tail" / "friday-instruction-tail" / "tail.jsonl"
            tail.parent.mkdir(parents=True)
            payloads = {
                processed / "train.jsonl": b'{"kind":"train"}\n',
                processed / "general-sd.jsonl": b'{"kind":"replay"}\n',
                tail: b'{"kind":"tail"}\n',
            }
            for path, payload in payloads.items():
                path.write_bytes(payload)
            expected = {path.name: sha256_file(path) for path in payloads}
            with (
                mock.patch.object(modal_serve, "PINNED_FRESH_TAIL_FILE", tail),
                mock.patch.object(modal_serve, "PINNED_FRESH_TRAINING_EXPOSURE_SHA256", expected),
            ):
                selection = modal_serve.pinned_fresh_training_file_selection(processed)
                self.assertEqual(list(payloads), selection["files"])
                self.assertEqual(3, len(selection["verified"]))
                selected = modal_serve.evaluation_training_selection(
                    modal_serve.resolve_model("base"), processed, ["fresh-main"], "v3"
                )
                self.assertEqual(selection["files"], selected["files"])
                command = modal_serve.evaluation_command(
                    {"panel": "fresh-main", "path": Path("/input.jsonl"), "sha256": "0" * 64},
                    "base",
                    "http://127.0.0.1:8123",
                    root / "out",
                    training_files=selected["files"],
                    training_recipe=selected["recipe"],
                )
                self.assertEqual(3, command.count("--training-file"))
                self.assertIn(str(tail), command)
                with self.assertRaisesRegex(ValueError, "data version v2"):
                    modal_serve.evaluation_training_selection(
                        modal_serve.resolve_model("base"), processed, ["fresh-main"], "v2"
                    )
                tail.write_bytes(b'{"kind":"substituted"}\n')
                with self.assertRaisesRegex(ValueError, "training exposure hash mismatch"):
                    modal_serve.pinned_fresh_training_file_selection(processed)

    def test_candidate_fresh_exposure_adds_the_verified_stage3_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            processed = root / "processed-v3"
            processed.mkdir()
            tail = root / "tail.jsonl"
            payloads = {
                processed / "train.jsonl": b'{"kind":"train"}\n',
                processed / "general-sd.jsonl": b'{"kind":"replay"}\n',
                tail: b'{"kind":"tail"}\n',
            }
            for path, payload in payloads.items():
                path.write_bytes(payload)
            expected = {path.name: sha256_file(path) for path in payloads}
            volume = root / "volume"
            stage3 = volume / "stage3-data" / "proposed.jsonl"
            stage3.parent.mkdir(parents=True)
            stage3.write_bytes(b'{"kind":"stage3"}\n')
            stage3_digest = sha256_file(stage3)
            spec = {
                "candidate_identity": {
                    "training_data": {
                        "path": "stage3-data/proposed.jsonl",
                        "supplied_path": "stage3-data/proposed.jsonl",
                        "sha256": stage3_digest,
                    }
                }
            }
            with (
                mock.patch.object(modal_serve, "VOLUME_ROOT", volume),
                mock.patch.object(modal_serve, "PINNED_FRESH_TAIL_FILE", tail),
                mock.patch.object(modal_serve, "PINNED_FRESH_TRAINING_EXPOSURE_SHA256", expected),
            ):
                selection = modal_serve.evaluation_training_selection(spec, processed, ["fresh-main"], "v3")
                self.assertEqual(4, len(selection["files"]))
                self.assertEqual(stage3.resolve(), selection["files"][-1])
                self.assertEqual(stage3_digest, selection["candidate_stage3_data"]["sha256"])
                self.assertEqual("stage3", selection["verified"][-1]["stage"])
                command = modal_serve.evaluation_command(
                    {"panel": "fresh-main", "path": Path("/input.jsonl"), "sha256": "0" * 64},
                    "winner",
                    "http://127.0.0.1:8123",
                    root / "out",
                    training_files=selection["files"],
                    training_recipe=selection["recipe"],
                )
                self.assertEqual(4, command.count("--training-file"))
                self.assertIn(str(stage3.resolve()), command)
                stage3.write_bytes(b'{"kind":"substituted"}\n')
                with self.assertRaisesRegex(ValueError, "stage-3 exposure hash mismatch"):
                    modal_serve.evaluation_training_selection(spec, processed, ["fresh-main"], "v3")
                missing_identity = {"candidate_identity": {}}
                with self.assertRaisesRegex(ValueError, "requires candidate stage-3 training data"):
                    modal_serve.evaluation_training_selection(missing_identity, processed, ["fresh-main"], "v3")

    def test_v3_cooldown_labels_resolve_to_v3_main_training_files(self):
        spec = modal_serve.resolve_model("checkpoints/abc123def456/initials-v3-cooldown/checkpoint-300")
        self.assertEqual("v3", modal_serve.data_version_for_spec(spec))
        recipe_path = modal_serve.workspace_root() / "competition/initials/recipes/initials-v3-cooldown.yaml"
        fields = modal_serve.recipe_fields(recipe_path)
        self.assertEqual("initials-v3.yaml", fields["labels_from"])
        with tempfile.TemporaryDirectory() as directory:
            processed = Path(directory) / "processed-v3"
            processed.mkdir()
            for name in ("train.jsonl", "general-sd.jsonl"):
                (processed / name).write_text("{}\n", encoding="utf-8")
            selection = modal_serve.training_file_selection(spec, processed)
        self.assertTrue(selection["recipe_known"])
        self.assertIn("initials-v3.yaml", selection["recipe"])
        self.assertNotIn("initials-v3-cooldown.yaml", selection["recipe"])
        self.assertEqual([processed / "train.jsonl", processed / "general-sd.jsonl"], selection["files"])

    def test_labels_from_rejects_missing_paths_and_cycles(self):
        with tempfile.TemporaryDirectory() as directory:
            recipes = Path(directory)
            missing = recipes / "missing-labels.yaml"
            missing.write_text(
                "# labels-from: absent.yaml\noutput_dir: /tmp/initials-checkpoints/missing-labels\n",
                encoding="utf-8",
            )
            recipe = {
                "recipe": str(missing),
                "fields": modal_serve.recipe_fields(missing),
                "recipe_known": True,
            }
            with self.assertRaises(FileNotFoundError):
                modal_serve.resolve_label_recipe(recipe)

            outside = recipes / "outside-labels.yaml"
            outside.write_text(
                "# labels-from: ../initials-v3.yaml\noutput_dir: /tmp/initials-checkpoints/outside-labels\n",
                encoding="utf-8",
            )
            recipe = {
                "recipe": str(outside),
                "fields": modal_serve.recipe_fields(outside),
                "recipe_known": True,
            }
            with self.assertRaisesRegex(ValueError, "same directory"):
                modal_serve.resolve_label_recipe(recipe)

            first = recipes / "first.yaml"
            second = recipes / "second.yaml"
            first.write_text("# labels-from: second.yaml\noutput_dir: /tmp/initials-checkpoints/first\n")
            second.write_text("# labels-from: first.yaml\noutput_dir: /tmp/initials-checkpoints/second\n")
            recipe = {
                "recipe": str(first),
                "fields": modal_serve.recipe_fields(first),
                "recipe_known": True,
            }
            with self.assertRaisesRegex(ValueError, "cycle"):
                modal_serve.resolve_label_recipe(recipe)

    def test_data_version_is_inferred_from_recipe_and_grid_override_wins(self):
        v3 = modal_serve.resolve_model("checkpoints/commit/initials-v3/checkpoint-3000")
        v2 = modal_serve.resolve_model("checkpoints/commit/initials-v2/checkpoint-3000")
        v1 = modal_serve.resolve_model("checkpoints/commit/initials-main-lr1/checkpoint-3000")
        self.assertEqual("v3", modal_serve.data_version_for_spec(v3))
        self.assertEqual("v2", modal_serve.data_version_for_spec(v2))
        self.assertEqual("v1", modal_serve.data_version_for_spec(v1))
        self.assertEqual("v1", modal_serve.data_version_for_spec(modal_serve.resolve_model("base")))
        r20 = modal_serve.resolve_model("checkpoints/commit/initials-main-r20/checkpoint-3000")
        replay = modal_serve.resolve_model("checkpoints/commit/initials-main-vr/checkpoint-3000")
        self.assertEqual("v1", modal_serve.data_version_for_spec(r20))
        self.assertEqual("v1", modal_serve.data_version_for_spec(replay))
        self.assertEqual("v1", modal_serve.data_version_for_spec(v2, "v1"))
        with self.assertRaises(ValueError):
            modal_serve.data_version_for_spec(v2, "v4")
        mapped = modal_serve.recipe_file_path("/tmp/initials-data/processed-v2/train.jsonl", Path("/runtime/v2"))
        self.assertEqual(Path("/runtime/v2/train.jsonl"), mapped)
        mapped_v3 = modal_serve.recipe_file_path("/tmp/initials-data/processed-v3/train.jsonl", Path("/runtime/v3"))
        self.assertEqual(Path("/runtime/v3/train.jsonl"), mapped_v3)

    def test_repeat_seed_reaches_general_check_with_no_panels(self):
        with tempfile.TemporaryDirectory() as directory:
            processed = Path(directory)
            (processed / "manifest.json").write_text("{}\n", encoding="utf-8")
            calls = []

            def fake_general(endpoint, tuned_model, output_dir, seed=modal_serve.SEED):
                calls.append((endpoint, tuned_model, output_dir, seed))
                return {"enabled": True, "categories": {}}

            with (
                mock.patch.object(modal_serve, "run_evaluation_panels", mock.Mock(return_value={})),
                mock.patch.object(modal_serve, "run_general", fake_general),
            ):
                result = modal_serve.run_evaluation_entry(
                    modal_serve.resolve_model("base"),
                    [],
                    "http://127.0.0.1:8123",
                    processed / "out",
                    modal_serve.EvaluationOptions(),
                    17,
                    processed,
                    general=True,
                )
            self.assertEqual(
                [("http://127.0.0.1:8123", modal_serve.BASE_MODEL, processed / "out" / "general", 17)], calls
            )
            self.assertEqual({}, result["panels"])

    def test_v3_build_command_and_unknown_recipe_root_failure(self):
        command, name = modal_serve.data_build_commands(output_dir=Path("/out/processed-v3"), data_version="v3")[0]
        self.assertEqual("data-build", name)
        self.assertEqual("competition.initials.data.build_v2", command[command.index("-m") + 1])
        self.assertEqual("3", command[command.index("--data-version") + 1])
        v2_command, _ = modal_serve.data_build_commands(output_dir=Path("/out/processed-v2"), data_version="v2")[0]
        self.assertNotIn("--data-version", v2_command)
        with self.assertRaisesRegex(ValueError, "no known processed data root"):
            modal_serve.recipe_data_version({"dataset": ["/tmp/initials-data/processed-other/train.jsonl"]})
        with self.assertRaisesRegex(ValueError, "no known processed data root"):
            modal_serve.recipe_data_version({"dataset": []})
        replay_mix = {
            "dataset": [
                "/tmp/initials-data/processed/train.jsonl",
                "/mnt/halo/distill/sd-v1/general-sd-x4.jsonl",
            ]
        }
        self.assertEqual("v1", modal_serve.recipe_data_version(replay_mix))
        mixed_versions = {
            "dataset": [
                "/tmp/initials-data/processed/train.jsonl",
                "/tmp/initials-data/processed-v3/train.jsonl",
            ]
        }
        with self.assertRaisesRegex(ValueError, "mix processed data versions"):
            modal_serve.recipe_data_version(mixed_versions)

    def test_prepare_evaluation_panels_uses_versioned_cache_and_training_files(self):
        self.assertEqual(modal_serve.PREPARED_EVAL_CACHE, modal_serve.prepared_eval_cache("v1"))
        self.assertEqual(
            modal_serve.PREPARED_EVAL_CACHE.with_name("eval-prepared-v3"),
            modal_serve.prepared_eval_cache("v3"),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            processed = root / "processed-v3"
            processed.mkdir()
            for name in ("train.jsonl", "general-sd.jsonl"):
                (processed / name).write_text("{}\n", encoding="utf-8")
            commands = []
            runtime_calls = []

            def fake_run_logged(command, log_stem, cwd="/workspace"):
                commands.append(command)
                return mock.Mock(returncode=0)

            def fake_runtime(panels, processed_dir, data_version="v1"):
                runtime_calls.append((panels, processed_dir, data_version))

            with (
                mock.patch.object(modal_serve, "run_logged", fake_run_logged),
                mock.patch.object(modal_serve, "prepare_runtime_panels", fake_runtime),
            ):
                modal_serve.prepare_evaluation_panels(
                    ["tm1-user2", "turk"], processed, root / "logs", data_version="v3"
                )
            self.assertEqual(2, len(commands))
            cache = str(modal_serve.prepared_eval_cache("v3"))
            for command in commands:
                self.assertEqual(cache, command[command.index("--cache") + 1])
            self.assertIn(str(processed / "train.jsonl"), commands[1])
            self.assertIn(str(processed / "general-sd.jsonl"), commands[1])
            self.assertEqual([(["tm1-user2", "turk"], processed, "v3")], runtime_calls)

    def test_grid_data_version_validation_and_tags(self):
        document = self.valid_grid_document()
        document["runs"][0]["model"] = "checkpoints/commit/initials-v2/checkpoint-3000"
        document["runs"][0]["repeats"] = 1
        entries = modal_serve.parse_grid_document(document)
        expanded = modal_serve.expand_grid_entries(entries)
        self.assertEqual("v2", expanded[0]["data_version"])
        self.assertIn("data-v2", expanded[0]["output_tag"])
        document["runs"][0]["data-version"] = "v1"
        entries = modal_serve.parse_grid_document(document)
        expanded = modal_serve.expand_grid_entries(entries)
        self.assertEqual("v1", expanded[0]["data_version"])
        self.assertIn("data-v1", expanded[0]["output_tag"])
        document["runs"][0]["data-version"] = "v3"
        entries = modal_serve.parse_grid_document(document)
        expanded = modal_serve.expand_grid_entries(entries)
        self.assertEqual("v3", expanded[0]["data_version"])
        self.assertIn("data-v3", expanded[0]["output_tag"])
        document["runs"][0]["data-version"] = "v4"
        with self.assertRaisesRegex(ValueError, "data-version"):
            modal_serve.parse_grid_document(document)

    def test_grid_records_a_failed_entry_and_runs_the_rest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            volume = root / "volume"
            volume.mkdir()
            document = {
                "schema": 1,
                "runs": [
                    {"model": "base", "panels": ["dev"], "general": False, "repeats": 1, "draws": 8},
                    {"model": "base", "panels": ["dev"], "general": False, "repeats": 1, "draws": 16},
                ],
            }
            with mock.patch.object(modal_serve, "VOLUME_ROOT", volume):
                expanded = modal_serve.expand_grid_entries(modal_serve.parse_grid_document(document))
            calls = []

            def fake_entry(spec, panels, endpoint, output_dir, options, seed, processed_dir, **kwargs):
                calls.append(options.draws)
                if len(calls) == 1:
                    raise RuntimeError("first entry broke")
                return {"panels": {}}

            written = []
            with (
                mock.patch.object(modal_serve, "VOLUME_ROOT", volume),
                mock.patch.object(modal_serve, "run_evaluation_entry", fake_entry),
                mock.patch.object(modal_serve, "evaluation_document", lambda *args: {"ok": True}),
                mock.patch.object(modal_serve, "write_evaluation_outputs", lambda out, doc: written.append(out)),
            ):
                entry_times = modal_serve.run_grid_entries(
                    expanded, "http://unused", root / "grid", {"v1": root}, "fail-test", "c" * 40, "digest"
                )
            self.assertEqual([8, 16], calls)
            self.assertEqual(2, len(entry_times))
            self.assertIn("first entry broke", entry_times[0]["error"])
            self.assertNotIn("error", entry_times[1])
            self.assertEqual([Path(entry_times[1]["output_dir"])], written)

    def test_beam_grid_entries_share_one_model_load_and_isolate_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            document = {
                "schema": 1,
                "runs": [
                    {
                        "model": "base",
                        "panels": ["dev"],
                        "general": False,
                        "decode": "beam",
                        "rank": "seqlogprob",
                        "data-version": "v1",
                        "beam-width": 16,
                    },
                    {
                        "model": "base",
                        "panels": ["dev"],
                        "general": False,
                        "decode": "beam",
                        "rank": "seqlogprob",
                        "data-version": "v1",
                        "beam-width": 32,
                    },
                ],
            }
            expanded = modal_serve.expand_grid_entries(modal_serve.parse_grid_document(document))
            closed = []

            class Session:
                def close(self):
                    closed.append(True)

            calls = []

            def fake_entry(spec, panels, session, output_dir, options, seed, processed_dir, **kwargs):
                calls.append(options.beam_width)
                if len(calls) == 1:
                    raise RuntimeError("beam entry broke")
                return {"panels": {}}

            written = []
            with (
                mock.patch.object(modal_serve.BeamSession, "load", return_value=Session()) as load,
                mock.patch.object(modal_serve, "run_beam_evaluation_entry", fake_entry),
                mock.patch.object(modal_serve, "evaluation_document", lambda *args: {"ok": True}),
                mock.patch.object(modal_serve, "write_evaluation_outputs", lambda out, doc: written.append(out)),
            ):
                times = modal_serve.run_beam_grid_entries(
                    expanded, root / "grid", {"v1": root}, "beam-test", "c" * 40, "digest"
                )
            self.assertEqual(1, load.call_count)
            self.assertEqual([16, 32], calls)
            self.assertEqual([True], closed)
            self.assertIn("beam entry broke", times[0]["error"])
            self.assertNotIn("error", times[1])
            self.assertEqual([Path(times[1]["output_dir"])], written)

    def test_beam_adapter_load_failure_marks_only_that_models_entries_failed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = "checkpoints/aaa/checkpoint-1"
            second = "checkpoints/zzz/checkpoint-1"
            document = {
                "schema": 1,
                "runs": [
                    {
                        "model": first,
                        "panels": ["dev"],
                        "general": False,
                        "decode": "beam",
                        "rank": "seqlogprob",
                        "data-version": "v1",
                    },
                    {
                        "model": first,
                        "panels": ["dev"],
                        "general": False,
                        "decode": "beam",
                        "rank": "seqlogprob",
                        "beam-width": 16,
                        "data-version": "v1",
                    },
                    {
                        "model": second,
                        "panels": ["dev"],
                        "general": False,
                        "decode": "beam",
                        "rank": "seqlogprob",
                        "data-version": "v1",
                    },
                ],
            }
            expanded = modal_serve.expand_grid_entries(modal_serve.parse_grid_document(document))

            class Session:
                def close(self):
                    pass

            def fake_load(adapter, system):
                if adapter and adapter.name == "checkpoint-1" and "aaa" in str(adapter):
                    raise RuntimeError("adapter load broke")
                return Session()

            calls = []

            def fake_entry(spec, panels, session, output_dir, options, seed, processed_dir, **kwargs):
                calls.append(spec["spec"])
                return {"panels": {}}

            with (
                mock.patch.object(modal_serve.BeamSession, "load", side_effect=fake_load) as load,
                mock.patch.object(modal_serve, "run_beam_evaluation_entry", fake_entry),
                mock.patch.object(modal_serve, "evaluation_document", lambda *args: {"ok": True}),
                mock.patch.object(modal_serve, "write_evaluation_outputs", lambda out, doc: None),
            ):
                times = modal_serve.run_beam_grid_entries(
                    expanded, root / "grid", {"v1": root}, "beam-test", "c" * 40, "digest"
                )
            self.assertEqual(2, load.call_count)
            self.assertEqual([second], calls)
            self.assertEqual(3, len(times))
            self.assertIn("adapter load broke", times[0]["error"])
            self.assertIn("adapter load broke", times[1]["error"])
            self.assertNotIn("error", times[2])

    def test_new_final_grid_entry_kinds_run_against_mock_server(self):
        port = self.start_mock_server()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            volume = root / "volume"
            volume.mkdir()
            processed_v3 = self.write_processed_fixture(root, "processed-v3")
            v3_model = "checkpoints/testcommit/initials-v3/checkpoint-3000"
            adapter = volume / v3_model
            adapter.mkdir(parents=True)
            (adapter / "adapter_config.json").write_text(json.dumps({"r": 16}), encoding="utf-8")
            (adapter / "adapter_model.safetensors").write_bytes(b"weights-v3")
            common = {"general": False, "repeats": 1, "draws": 8, "temperature": 1.0, "top-p": 1.0}
            document = {
                "schema": 1,
                "runs": [
                    {"model": v3_model, "panels": ["dev"], **common, "decode": "free", "rank": "freq"},
                    {
                        "model": "base",
                        "panels": ["dev"],
                        **common,
                        "decode": "filter",
                        "rank": "seqlogprob",
                        "prompt-variant": "instructed",
                    },
                    {
                        "model": v3_model,
                        "panels": ["dev"],
                        **common,
                        "decode": "filter",
                        "rank": "seqlogprob",
                        "repair-sim": "strategy1",
                        "repair-max-steps": 3,
                    },
                ],
            }
            with mock.patch.object(modal_serve, "VOLUME_ROOT", volume):
                expanded = modal_serve.expand_grid_entries(modal_serve.parse_grid_document(document))
            grid_root = root / "grid"
            grid_root.mkdir()
            real_run_logged = modal_serve.run_logged

            def local_run_logged(command, log_stem, cwd="/workspace"):
                return real_run_logged([sys.executable, *command[1:]], log_stem, cwd=str(modal_serve.REPO_ROOT))

            def local_subprocess_env():
                env = os.environ.copy()
                env["PYTHONPATH"] = str(modal_serve.REPO_ROOT)
                return env

            with (
                mock.patch.object(modal_serve, "VOLUME_ROOT", volume),
                mock.patch.object(modal_serve, "subprocess_env", local_subprocess_env),
                mock.patch.object(modal_serve, "run_logged", local_run_logged),
            ):
                entry_times = modal_serve.run_grid_entries(
                    expanded,
                    f"http://127.0.0.1:{port}",
                    grid_root,
                    {"v1": processed_v3, "v3": processed_v3},
                    "kinds-test",
                    "c" * 40,
                    "digest-test",
                )
            self.assertEqual(3, len(entry_times))
            for entry in entry_times:
                self.assertNotIn("error", entry, entry.get("error"))
                summary = Path(entry["output_dir"]) / "evaluation-summary.json"
                self.assertTrue(summary.is_file(), summary)
                scored = list(Path(entry["output_dir"]).rglob("scored-items.jsonl"))
                self.assertTrue(scored, entry["output_dir"])
                self.assertTrue(all(path.stat().st_size > 0 for path in scored), scored)
            with Handler.state.lock:
                models = [payload["model"] for payload in Handler.state.requests]
            self.assertIn("initials-v3-checkpoint-3000", models)
            self.assertIn(modal_serve.BASE_MODEL, models)

    def test_mixed_grid_prepares_versions_once_and_scores_entries_with_mock_server(self):
        port = self.start_mock_server()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            volume = root / "volume"
            volume.mkdir()
            processed_v1 = self.write_processed_fixture(root, "processed-v1")
            processed_v2 = self.write_processed_fixture(root, "processed-v2")
            processed_v3 = self.write_processed_fixture(root, "processed-v3")
            v1_model = "checkpoints/testcommit/initials-main-lr1/checkpoint-100"
            v2_model = "checkpoints/testcommit/initials-v2/checkpoint-3000"
            v3_model = "checkpoints/testcommit/initials-v3/checkpoint-3000"
            for model in (v1_model, v2_model, v3_model):
                adapter = volume / model
                adapter.mkdir(parents=True)
                (adapter / "adapter_config.json").write_text(json.dumps({"r": 16}), encoding="utf-8")
                (adapter / "adapter_model.safetensors").write_bytes(f"weights-{model}".encode())
            document = {
                "schema": 1,
                "runs": [
                    {"model": v1_model, "panels": ["dev"], "general": False, "repeats": 1},
                    {"model": v2_model, "panels": ["dev"], "general": False, "repeats": 1},
                    {"model": v3_model, "panels": ["dev"], "general": False, "repeats": 1},
                    {"model": "base", "panels": ["dev"], "general": False, "repeats": 1},
                ],
            }
            with mock.patch.object(modal_serve, "VOLUME_ROOT", volume):
                entries = modal_serve.parse_grid_document(document)
                expanded = modal_serve.expand_grid_entries(entries)
            self.assertEqual(["v1", "v2", "v3", "v1"], [entry["data_version"] for entry in expanded])

            grid_root = root / "grid"
            grid_root.mkdir()
            prepare_calls = []
            processed_by_version = {"v1": processed_v1, "v2": processed_v2, "v3": processed_v3}

            def fake_prepare(commit, log_dir, spanish=False, data_version="v1"):
                prepare_calls.append((data_version, spanish))
                return processed_by_version[data_version]

            with mock.patch.object(modal_serve, "prepare_processed_data", fake_prepare):
                prepared = modal_serve.prepare_grid_data(expanded, grid_root, "c" * 40)
            self.assertEqual([("v1", False), ("v2", False), ("v3", False)], prepare_calls)
            self.assertEqual(processed_by_version, prepared)

            real_run_logged = modal_serve.run_logged

            def local_run_logged(command, log_stem, cwd="/workspace"):
                self.assertEqual(["python", "-m", "competition.initials.evaluation.run"], command[:3])
                return real_run_logged([sys.executable, *command[1:]], log_stem, cwd=str(modal_serve.REPO_ROOT))

            def local_subprocess_env():
                env = os.environ.copy()
                env["PYTHONPATH"] = str(modal_serve.REPO_ROOT)
                return env

            with (
                mock.patch.object(modal_serve, "VOLUME_ROOT", volume),
                mock.patch.object(modal_serve, "subprocess_env", local_subprocess_env),
                mock.patch.object(modal_serve, "run_logged", local_run_logged),
            ):
                entry_times = modal_serve.run_grid_entries(
                    expanded,
                    f"http://127.0.0.1:{port}",
                    grid_root,
                    prepared,
                    "mixed-test",
                    "c" * 40,
                    "digest-test",
                )
            self.assertEqual(4, len(entry_times))
            self.assertEqual(["v1", "v2", "v3", "v1"], [entry["data_version"] for entry in entry_times])
            with Handler.state.lock:
                models = [payload["model"] for payload in Handler.state.requests]
            self.assertEqual(4, len(models))

            expected = {
                v1_model: ("v1", processed_v1, "initials-lr1.yaml", True),
                v2_model: ("v2", processed_v2, "initials-v2.yaml", True),
                v3_model: ("v3", processed_v3, "initials-v3.yaml", True),
                "base": ("v1", processed_v1, None, False),
            }
            self.assertEqual(set(expected), {entry["model"] for entry in entry_times})
            for entry in entry_times:
                version, processed, recipe_name, recipe_known = expected[entry["model"]]
                output_dir = Path(entry["output_dir"])
                document = json.loads((output_dir / "evaluation-summary.json").read_text(encoding="utf-8"))
                self.assertEqual(version, document["data"]["version"])
                self.assertEqual(str(processed), document["data"]["processed_dir"])
                self.assertEqual(sha256_file(processed / "manifest.json"), document["data"]["manifest_sha256"])
                self.assertEqual(recipe_known, document["training_labels"]["recipe_known"])
                if recipe_name is None:
                    self.assertIsNone(document["training_labels"]["recipe"])
                else:
                    self.assertIn(recipe_name, document["training_labels"]["recipe"])
                expected_files = [str(processed / "train.jsonl"), str(processed / "general-sd.jsonl")]
                self.assertEqual(expected_files, document["training_labels"]["files"])
                panel = document["panels"]["dev"]
                self.assertEqual(str(processed / "dev.jsonl"), panel["input"]["path"])
                self.assertEqual(version, panel["data"]["version"])

                panel_manifest = json.loads((output_dir / "dev" / "panel-manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(version, panel_manifest["data"]["version"])
                self.assertEqual(sha256_file(processed / "manifest.json"), panel_manifest["data"]["manifest_sha256"])
                summary = json.loads((output_dir / "dev" / "summary.json").read_text(encoding="utf-8"))
                self.assertEqual(version, summary["data"]["version"])
                self.assertEqual(expected_files, [row["path"] for row in summary["training_labels"]["files"]])
                self.assertEqual(1, summary["input"]["rows"])
                if entry["model"] == "base":
                    self.assertNotIn("adapter", summary)
                else:
                    adapter = volume / entry["model"]
                    self.assertEqual(str(adapter.resolve()), summary["adapter"]["path"])
                    self.assertEqual(sha256_file(adapter / "adapter_config.json"), summary["adapter"]["config_sha256"])
                    self.assertEqual(
                        sha256_file(adapter / "adapter_model.safetensors"), summary["adapter"]["weight_sha256"]
                    )

    def test_processed_cache_key_is_content_based_across_commits(self):
        root = modal_serve.workspace_root()
        first_key, _ = modal_serve.data_cache_key("a" * 40, root, "v3")
        second_key, _ = modal_serve.data_cache_key("b" * 40, root, "v3")
        self.assertEqual(first_key, second_key)
        self.assertNotIn("a" * 40, first_key)
        for relative in (
            "competition/initials/evaluation/_compat.py",
            "competition/initials/evaluation/panels.py",
            "competition/initials/evaluation/text_units.py",
        ):
            self.assertIn(relative, modal_serve.data_input_files("v3"))

    def test_v2_processed_cache_is_verified_hit_and_stale_renamed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache_root = root / "processed-cache"
            builds = []

            def fake_build(log_dir, spanish=False, output_dir=modal_serve.PROCESSED_DIR, data_version="v1"):
                builds.append(data_version)
                self.write_processed_fixture(output_dir.parent, output_dir.name)

            with (
                mock.patch.object(modal_serve, "PROCESSED_CACHE_ROOT", cache_root),
                mock.patch.object(modal_serve, "ensure_data_python", lambda log_dir: None),
                mock.patch.object(modal_serve, "rebuild_data", fake_build),
            ):
                first = modal_serve.prepare_processed_data("c" * 40, root / "logs", data_version="v2")
                self.assertEqual(["v2"], builds)
                self.assertTrue(first.parent.name.startswith("content-v2-"))
                metadata = json.loads((first.parent / "cache-metadata.json").read_text(encoding="utf-8"))
                self.assertEqual("v2", metadata["data_version"])
                second = modal_serve.prepare_processed_data("d" * 40, root / "logs", data_version="v2")
                self.assertEqual(first, second)
                self.assertEqual(["v2"], builds)

                (first / "dev.jsonl").write_text("{}\n", encoding="utf-8")
                rebuilt = modal_serve.prepare_processed_data("c" * 40, root / "logs", data_version="v2")
                self.assertEqual(["v2", "v2"], builds)
                self.assertEqual(first, rebuilt)
                self.assertIsNone(modal_serve.processed_output_error(rebuilt))
                stale = [path for path in cache_root.iterdir() if ".stale-" in path.name]
                self.assertEqual(1, len(stale))

    def test_v3_processed_cache_is_verified_hit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache_root = root / "processed-cache"
            builds = []

            def fake_build(log_dir, spanish=False, output_dir=modal_serve.PROCESSED_DIR, data_version="v1"):
                builds.append(data_version)
                self.write_processed_fixture(output_dir.parent, output_dir.name)

            with (
                mock.patch.object(modal_serve, "PROCESSED_CACHE_ROOT", cache_root),
                mock.patch.object(modal_serve, "ensure_data_python", lambda log_dir: None),
                mock.patch.object(modal_serve, "rebuild_data", fake_build),
            ):
                first = modal_serve.prepare_processed_data("c" * 40, root / "logs", data_version="v3")
                self.assertEqual(["v3"], builds)
                self.assertTrue(first.parent.name.startswith("content-v3-"))
                metadata = json.loads((first.parent / "cache-metadata.json").read_text(encoding="utf-8"))
                self.assertEqual("v3", metadata["data_version"])
                second = modal_serve.prepare_processed_data("c" * 40, root / "logs", data_version="v3")
                self.assertEqual(first, second)
                self.assertEqual(["v3"], builds)

    def test_beam_smoke_entry_validation_requires_real_adapter_five_dev_rows_and_width32(self):
        entry = {
            "model": "checkpoints/testcommit/initials-v3/checkpoint-3000",
            "panels": ["dev"],
            "general": False,
            "repeats": 1,
            "decode": "beam",
            "rank": "seqlogprob",
            "beam-width": 32,
            "row-limit": 5,
            "data-version": "v3",
        }
        expanded = modal_serve.expand_grid_entries(modal_serve.parse_grid_document({"schema": 1, "runs": [entry]}))
        validated = modal_serve.validate_beam_smoke_entry(expanded)
        self.assertEqual("v3", validated["data_version"])
        narrower = dict(entry)
        narrower["beam-width"] = 16
        bad = modal_serve.expand_grid_entries(modal_serve.parse_grid_document({"schema": 1, "runs": [narrower]}))
        with self.assertRaisesRegex(ValueError, "beam-width 32"):
            modal_serve.validate_beam_smoke_entry(bad)

    def test_beam_smoke_search_upper_bound_counts_correction_and_repeat_rows(self):
        expanded = [
            {
                "position": 1,
                "panels": ["dev", "turk"],
                "options": {
                    "decode": "beam",
                    "row_limit": 50,
                    "wording": "",
                    "correction_sim": "monotone",
                    "correction_max_steps": 2,
                    "repair_words": 0,
                    "repair_sim": "none",
                    "repair_max_steps": 0,
                },
                "data_version": "v3",
            },
            {
                "position": 2,
                "panels": ["name-rows"],
                "options": {
                    "decode": "beam",
                    "row_limit": 100,
                    "wording": "",
                    "correction_sim": "none",
                    "correction_max_steps": 0,
                    "repair_words": 0,
                    "repair_sim": "none",
                    "repair_max_steps": 0,
                },
                "data_version": "v3",
            },
            {
                "position": 3,
                "panels": ["dev", "turk-noise"],
                "options": {
                    "decode": "beam",
                    "row_limit": 50,
                    "wording": "",
                    "correction_sim": "none",
                    "correction_max_steps": 0,
                    "repair_words": 0,
                    "repair_sim": "none",
                    "repair_max_steps": 0,
                    "slip": "on",
                },
                "data_version": "v3",
            },
        ]
        rows = {"dev": 500, "turk": 253, "turk-noise": 253, "name-rows": 351}

        def fake_panel_input(panel, processed_dir=None, data_version="v1"):
            return {"panel": panel, "path": Path(f"/unused/{panel}.jsonl"), "sha256": "x", "rows": rows[panel]}

        with mock.patch.object(modal_serve, "panel_input", fake_panel_input):
            estimate = modal_serve.beam_smoke_search_upper_bound(expanded, {"v3": Path("/unused")})
        self.assertEqual(300 + 100 + 200, estimate["searches"])
        self.assertEqual(3, len(estimate["entries"]))
        self.assertEqual([300, 100, 200], [entry["search_upper_bound"] for entry in estimate["entries"]])

    def test_beam_smoke_cost_estimate_uses_row_mean_fixed_costs_and_budget(self):
        estimate = modal_serve.beam_smoke_cost_estimate(
            row_times=[0.2, 0.4, 0.3, 0.3, 0.3],
            searches=1800,
            data_seconds=300.0,
            load_seconds=60.0,
            model_loads=2,
            entry_count=6,
        )
        self.assertAlmostEqual(0.3, estimate["mean_row_seconds"])
        self.assertAlmostEqual(990.0, estimate["estimated_seconds"])
        self.assertAlmostEqual(16.5, estimate["estimated_gpu_minutes"])
        self.assertAlmostEqual(1.17975, estimate["estimated_cost_usd"], places=5)
        self.assertFalse(estimate["over_budget"])
        expensive = modal_serve.beam_smoke_cost_estimate(
            row_times=[2.0] * 5,
            searches=1800,
            data_seconds=300.0,
            load_seconds=60.0,
            model_loads=2,
            entry_count=6,
        )
        self.assertTrue(expensive["over_budget"])

    def test_run_beam_smoke_writes_summary_and_stops_over_budget(self):
        smoke_document = {
            "schema": 1,
            "runs": [
                {
                    "model": "checkpoints/testcommit/initials-v3/checkpoint-3000",
                    "panels": ["dev"],
                    "general": False,
                    "decode": "beam",
                    "rank": "seqlogprob",
                    "beam-width": 32,
                    "row-limit": 5,
                    "data-version": "v3",
                }
            ],
        }
        cost_document = {
            "schema": 1,
            "runs": [
                {
                    "model": "checkpoints/testcommit/initials-v3/checkpoint-3000",
                    "panels": ["dev"],
                    "general": False,
                    "decode": "beam",
                    "rank": "seqlogprob",
                    "beam-width": 32,
                    "data-version": "v3",
                }
            ],
        }
        smoke_entries = modal_serve.parse_grid_document(smoke_document)
        cost_entries = modal_serve.parse_grid_document(cost_document)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            session = mock.Mock()

            def fake_evaluation(
                spec, panels, loaded_session, output_dir, options, seed, processed_dir, data_version="v1"
            ):
                self.assertIs(session, loaded_session)
                panel_dir = output_dir / "dev"
                panel_dir.mkdir(parents=True, exist_ok=True)
                rows = [{"id": f"row-{index}", "beam": {"wall_seconds": 20.0}} for index in range(5)]
                write_jsonl(panel_dir / "per-item.jsonl", rows)
                return {
                    "panels": {},
                    "general": {"enabled": False, "categories": {}},
                    "data": {},
                    "training_labels": {},
                }

            def fake_panel_input(panel, processed_dir=None, data_version="v1"):
                return {"panel": panel, "path": Path("/unused/dev.jsonl"), "sha256": "x", "rows": 500}

            with (
                mock.patch.object(modal_serve, "VOLUME_ROOT", root / "volume"),
                mock.patch.object(modal_serve, "RESULTS_ROOT", root / "results"),
                mock.patch.object(modal_serve.os, "chdir"),
                mock.patch.object(modal_serve, "prepare_grid_data", return_value={"v3": root / "processed"}),
                mock.patch.object(modal_serve.BeamSession, "load", return_value=session),
                mock.patch.object(modal_serve, "run_beam_evaluation_entry", side_effect=fake_evaluation),
                mock.patch.object(modal_serve, "panel_input", fake_panel_input),
                mock.patch.object(
                    modal_serve,
                    "load_rows",
                    return_value=[{"id": f"row-{index}", "prompt": "prompt"} for index in range(5)],
                ),
                mock.patch.object(
                    modal_serve,
                    "measure_beam_smoke_base_prior",
                    return_value={"per_candidate_seconds": 0.01, "candidates": 160, "wall_seconds": 1.6},
                ),
                mock.patch.object(modal_serve, "billing_record"),
                self.assertRaisesRegex(RuntimeError, r"over the \$4 budget"),
            ):
                modal_serve.run_beam_smoke(smoke_entries, cost_entries, "smoke-test", "c" * 40, "digest")
            summaries = list((root / "results").glob("smoke-test/smoke-summary.json"))
            self.assertEqual(1, len(summaries))
            summary = json.loads(summaries[0].read_text(encoding="utf-8"))
            self.assertTrue(summary["cost"]["over_budget"])
            self.assertEqual([20.0] * 5, summary["cost"]["row_times"])
            session.close.assert_called_once_with()

    def test_beam_smoke_cost_adds_measured_base_prior_candidate_work(self):
        estimate = modal_serve.beam_smoke_cost_estimate(
            row_times=[0.1] * 5,
            searches=100,
            data_seconds=0.0,
            load_seconds=60.0,
            model_loads=1,
            entry_count=11,
            base_prior_rows=400,
            base_prior_candidate_upper_bound=12_800,
            base_prior_per_candidate_seconds=0.01,
        )
        self.assertEqual(400, estimate["base_prior_rows"])
        self.assertEqual(12_800, estimate["base_prior_candidate_upper_bound"])
        self.assertEqual("measured-per-candidate-upper-bound", estimate["base_prior_estimate_kind"])
        self.assertAlmostEqual(128.0, estimate["base_prior_seconds"])
        self.assertAlmostEqual(253.0, estimate["estimated_seconds"])

    def test_beam_smoke_base_prior_measurement_uses_row_candidates(self):
        session = mock.Mock()
        rows = [{"id": "row-1", "prompt": "Conversation so far: (none)\n\nLetters: a c"}]
        items = [{"candidates": [{"text": "A cat."}, {"text": "A cut."}]}]
        with mock.patch.object(
            modal_serve, "base_scores", return_value=([0.0, 0.0], {"candidates": 2, "wall_seconds": 0.5})
        ):
            measurement = modal_serve.measure_beam_smoke_base_prior(session, rows, items)
        self.assertEqual(1, measurement["rows"])
        self.assertEqual(2, measurement["candidates"])
        self.assertAlmostEqual(0.25, measurement["per_candidate_seconds"])

    def test_teacher_beam_panel_failed_rows_stop_the_merged_entry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with (
                mock.patch.object(
                    modal_serve,
                    "evaluation_training_selection",
                    return_value={"files": [], "recipe": None, "recipe_known": False},
                ),
                mock.patch.object(modal_serve, "processed_data_info", return_value={"manifest_sha256": "x"}),
                mock.patch.object(
                    modal_serve,
                    "panel_input",
                    return_value={"panel": "gate600u", "path": root / "gate600u.jsonl", "sha256": "x", "rows": 1},
                ),
                mock.patch.object(modal_serve, "evaluate_beam_panel"),
                mock.patch.object(
                    modal_serve,
                    "summarize_panel",
                    return_value={"failed_rows": {"count": 1, "rows": [{"id": "row-1"}]}},
                ),
                self.assertRaisesRegex(RuntimeError, "teacher beam panel gate600u"),
            ):
                modal_serve.run_beam_evaluation_entry(
                    {"spec": "test"},
                    ["gate600u"],
                    mock.Mock(),
                    root / "out",
                    modal_serve.EvaluationOptions(decode="beam", rank="seqlogprob"),
                    42,
                    root / "processed",
                    data_version="v3",
                )

    def test_expired_grid_deadline_stops_before_the_first_entry(self):
        with (
            mock.patch.object(modal_serve, "run_evaluation_entry") as evaluation,
            self.assertRaisesRegex(modal_serve.EvaluationDeadlineExceeded, "grid entry 1"),
        ):
            modal_serve.run_grid_entries(
                [{"position": 1, "output_tag": "stopped-entry"}],
                "http://127.0.0.1:8123",
                Path("/unused"),
                {},
                "grid-run",
                "c" * 40,
                "digest",
                deadline=modal_serve.time.monotonic() - 1.0,
            )
        evaluation.assert_not_called()

    def test_grid_hard_cap_timeout_writes_finished_entries_and_stopped_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            entries = [
                {
                    "position": 1,
                    "tag": "finished-entry",
                    "seed": 42,
                    "wall_seconds": 3.0,
                    "output_dir": str(root / "finished-entry"),
                }
            ]
            stopped = {
                "reason": "hard_time_cap",
                "message": "evaluation hard time cap fired before grid entry 2",
                "hard_cap_minutes": 55.0,
                "elapsed_seconds": 3301.0,
                "completed_entries": 1,
                "marker": "grid-stopped.json",
            }
            with mock.patch.object(modal_serve, "billing_record") as billing:
                document = modal_serve.write_grid_run_outputs(
                    root,
                    "grid-run",
                    "c" * 40,
                    "digest",
                    entries,
                    {"data": 10.0},
                    modal_serve.time.time(),
                    hard_cap_minutes=55.0,
                    stopped=stopped,
                )
            self.assertEqual(["finished-entry"], [entry["tag"] for entry in document["entries"]])
            self.assertEqual("hard_time_cap", document["stopped"]["reason"])
            marker = json.loads((root / "grid-stopped.json").read_text(encoding="utf-8"))
            self.assertEqual("hard_time_cap", marker["reason"])
            self.assertTrue((root / "grid-summary.json").is_file())
            self.assertEqual(2, billing.call_args.args[2]["returncode"])

    def test_run_logged_deadline_kills_the_panel_command_and_raises_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            log_stem = Path(directory) / "panel-run"
            with self.assertRaisesRegex(modal_serve.EvaluationDeadlineExceeded, "hard time cap"):
                modal_serve.run_logged(
                    [sys.executable, "-c", "import time; time.sleep(5)"],
                    log_stem,
                    cwd=str(Path(directory)),
                    timeout=0.05,
                )
            self.assertTrue(log_stem.with_suffix(".stdout.log").is_file())
            self.assertTrue(log_stem.with_suffix(".stderr.log").is_file())

    def test_run_process_group_deadline_kills_the_public_eval_command(self):
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "public-eval.log"
            start = modal_serve.time.monotonic()
            with self.assertRaisesRegex(modal_serve.EvaluationDeadlineExceeded, "hard time cap"):
                modal_serve.run_process_group_logged(
                    [sys.executable, "-c", "import time; time.sleep(5)"],
                    log_path,
                    os.environ.copy(),
                    cwd=directory,
                    timeout=0.05,
                )
            self.assertLess(modal_serve.time.monotonic() - start, 3.0)
            self.assertTrue(log_path.is_file())

    def test_process_group_deadline_kills_a_child_that_ignores_sigterm(self):
        def pid_exists(pid: int) -> bool:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return False
            return True

        with tempfile.TemporaryDirectory() as directory:
            pidfile = Path(directory) / "child.pid"
            log_path = Path(directory) / "public-eval.log"
            child_code = (
                "import os,signal,time; "
                "signal.signal(signal.SIGTERM,signal.SIG_IGN); "
                "print(os.getpid(),flush=True); time.sleep(30)"
            )
            shell_command = (
                f"{shlex.quote(sys.executable)} -c {shlex.quote(child_code)} "
                f"> {shlex.quote(str(pidfile))} 2>/dev/null & wait"
            )
            child_pid = None
            try:
                with self.assertRaisesRegex(modal_serve.EvaluationDeadlineExceeded, "hard time cap"):
                    modal_serve.run_process_group_logged(
                        ["bash", "-c", shell_command],
                        log_path,
                        os.environ.copy(),
                        cwd=directory,
                        timeout=0.05,
                    )
                self.assertTrue(pidfile.is_file())
                child_pid = int(pidfile.read_text(encoding="utf-8").strip())
                self.assertFalse(pid_exists(child_pid))
            finally:
                if child_pid is not None and pid_exists(child_pid):
                    os.kill(child_pid, signal.SIGKILL)

    def test_compile_cache_env_sets_vllm_inductor_and_triton_roots(self):
        env = modal_serve.compile_cache_env(Path("/mnt/halo/vllm-cache/sessions/one"))
        self.assertEqual("/mnt/halo/vllm-cache/sessions/one/vllm", env["VLLM_CACHE_ROOT"])
        self.assertEqual("/mnt/halo/vllm-cache/sessions/one/torchinductor", env["TORCHINDUCTOR_CACHE_DIR"])
        self.assertEqual("/mnt/halo/vllm-cache/sessions/one/triton", env["TRITON_CACHE_DIR"])


if __name__ == "__main__":
    unittest.main()


class DetachedWaitTest(unittest.TestCase):
    def test_local_connection_error_is_caught_and_the_later_result_returned(self):
        class Call:
            object_id = "fc-grid"

            def __init__(self):
                self.calls = 0

            def get(self, timeout):
                self.calls += 1
                if self.calls == 1:
                    raise ConnectionError("Deadline exceeded")
                if self.calls == 2:
                    raise TimeoutError()
                return {"entries": []}

        with mock.patch("time.sleep"):
            self.assertEqual({"entries": []}, modal_serve.wait_for_detached_call(Call(), "grid", 5, 0.01))

    def test_persistent_local_errors_return_none(self):
        class Call:
            object_id = "fc-grid"

            def get(self, timeout):
                raise ConnectionError("Deadline exceeded")

        with mock.patch("time.sleep"):
            self.assertIsNone(modal_serve.wait_for_detached_call(Call(), "grid", 3, 0.01))

    def test_unexpected_polling_error_is_not_retried(self):
        class Call:
            object_id = "fc-grid"

            def __init__(self):
                self.calls = 0

            def get(self, timeout):
                self.calls += 1
                raise ValueError("not a transient polling error")

        call = Call()
        with self.assertRaisesRegex(ValueError, "not a transient polling error"):
            modal_serve.wait_for_detached_call(call, "grid", 3, 0.01)
        self.assertEqual(1, call.calls)

    def test_grid_entrypoint_exits_nonzero_without_a_terminal_receipt(self):
        class Call:
            object_id = "fc-grid"

        with (
            mock.patch.object(modal_serve, "repo_commit", return_value="commit"),
            mock.patch.object(modal_serve, "image_digest", return_value="digest"),
            mock.patch.object(modal_serve, "prepare_grid_launch", return_value=([], None)),
            mock.patch.object(modal_serve, "spawn_capped_function", return_value=Call()),
            mock.patch.object(modal_serve, "wait_for_detached_call", return_value=None),
            self.assertRaises(SystemExit) as raised,
        ):
            modal_serve.main.info.raw_f(mode="grid", grid="grid.json", hard_cap_minutes=1.0)
        self.assertEqual(1, raised.exception.code)

    def test_grid_mode_spawns_instead_of_blocking_remote(self):
        source = Path(modal_serve.__file__).read_text(encoding="utf-8")
        self.assertIn("spawn_capped_function(", source)
        self.assertIn("with_options(timeout=timeout)", source)
        self.assertNotIn("evaluate_grid.remote(", source)
        self.assertIn("grid_root = create_fresh_result_root(run_name)", source)
        self.assertIn("output_root = create_fresh_result_root(run_name)", source)
        self.assertNotIn("evaluate_frozen_public.spawn(", source)


class FreshCustomPanelTest(unittest.TestCase):
    def test_fresh_panel_input_carries_hidden_answer_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_path = root / "submission/fresh/eval/main/model-input.jsonl"
            answers_path = root / "submission/fresh/eval/main/hidden-answers.jsonl"
            input_path.parent.mkdir(parents=True)
            write_jsonl(input_path, [{"id": "row", "messages": []}])
            write_jsonl(answers_path, [{"id": "row", "answer": "hello"}])
            with mock.patch.object(modal_serve, "workspace_root", return_value=root):
                panel = modal_serve.panel_input("fresh-main")
            self.assertEqual(input_path, panel["path"])
            self.assertEqual(sha256_file(input_path), panel["sha256"])
            self.assertEqual(answers_path, panel["answers_path"])
            self.assertEqual(sha256_file(answers_path), panel["answers_sha256"])
            command = modal_serve.evaluation_command(panel, "adapter", "http://127.0.0.1:8123", Path("/out/fresh"))
            self.assertEqual(str(answers_path), command[command.index("--answers") + 1])
            self.assertEqual(sha256_file(answers_path), command[command.index("--answers-sha256") + 1])

    def test_fresh_panel_input_compares_the_eval_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_path = root / "submission/fresh/eval/main/model-input.jsonl"
            answers_path = root / "submission/fresh/eval/main/hidden-answers.jsonl"
            input_path.parent.mkdir(parents=True)
            write_jsonl(input_path, [{"id": "row", "messages": []}])
            write_jsonl(answers_path, [{"id": "row", "answer": "hello"}])
            manifest = {
                "main": {
                    "rows": 1,
                    "model_input": {"sha256": sha256_file(input_path)},
                    "hidden_answers": {"sha256": sha256_file(answers_path)},
                }
            }
            with mock.patch.object(modal_serve, "workspace_root", return_value=root):
                panel = modal_serve.panel_input("fresh-main", fresh_manifest=manifest)
                self.assertEqual(1, panel["rows"])
                bad = json.loads(json.dumps(manifest))
                bad["main"]["model_input"]["sha256"] = "0" * 64
                with self.assertRaisesRegex(ValueError, "input hash does not match"):
                    modal_serve.panel_input("fresh-main", fresh_manifest=bad)
                bad = json.loads(json.dumps(manifest))
                bad["main"]["rows"] = 2
                with self.assertRaisesRegex(ValueError, "row count does not match"):
                    modal_serve.panel_input("fresh-main", fresh_manifest=bad)

    def test_prepare_grid_launch_verifies_fresh_preconditions_before_returning_entries(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            grid_path = root / "grid.json"
            grid_path.write_text(
                (modal_serve.REPO_ROOT / "competition/initials/evaluation/grids/fresh-prospective-replication-authorship.grid.json").read_text(
                    encoding="utf-8"
                ),
                encoding="utf-8",
            )
            with (
                mock.patch.object(modal_serve, "verify_fresh_launch_preconditions", return_value={"main": {}}) as verify,
            ):
                entries, manifest = modal_serve.prepare_grid_launch(
                    grid_path,
                    root,
                    no_nominee=True,
                    fresh_seal_sha256=modal_serve.EXPECTED_FRESH_SEAL_SHA256,
                )
            self.assertEqual(["fresh-main", "fresh-authorship"], entries[0]["panels"])
            self.assertEqual({"main": {}}, manifest)
            verify.assert_called_once_with(root, fresh_seal_sha256=modal_serve.EXPECTED_FRESH_SEAL_SHA256)

            def reject(_root, **_kwargs):
                raise RuntimeError("seal mismatch")

            with (
                mock.patch.object(modal_serve, "verify_fresh_launch_preconditions", side_effect=reject),
                self.assertRaisesRegex(RuntimeError, "seal mismatch"),
            ):
                modal_serve.prepare_grid_launch(
                    grid_path,
                    root,
                    no_nominee=True,
                    fresh_seal_sha256=modal_serve.EXPECTED_FRESH_SEAL_SHA256,
                )

    def test_grid_entrypoint_does_not_spawn_when_fresh_preconditions_reject_the_checkout(self):
        with (
            mock.patch.object(modal_serve, "repo_commit", return_value="commit"),
            mock.patch.object(modal_serve, "image_digest", return_value="digest"),
            mock.patch.object(
                modal_serve, "prepare_grid_launch", side_effect=RuntimeError("launch checkout must contain the fresh-launch fixes")
            ),
            mock.patch.object(modal_serve, "spawn_capped_function") as spawn,
            self.assertRaisesRegex(RuntimeError, "must contain the fresh-launch fixes"),
        ):
            modal_serve.main.info.raw_f(mode="grid", grid="grid.json", hard_cap_minutes=1.0)
        spawn.assert_not_called()

    def test_fresh_adapter_pin_requires_the_tail_and_allows_one_candidate(self):
        fresh = {"panels": ["fresh-main"], "general": False}
        candidate = "/mnt/halo/stage3-ce/r10-winning-arm-v1/checkpoint-1024"
        with self.assertRaisesRegex(ValueError, "requires the pinned trained adapter"):
            modal_serve.validate_fresh_adapter_pin([{**fresh, "model": "base"}])
        with self.assertRaisesRegex(ValueError, "requires the pinned trained adapter"):
            modal_serve.validate_fresh_adapter_pin([{**fresh, "model": candidate}])
        modal_serve.validate_fresh_adapter_pin([{**fresh, "model": str(modal_serve.PINNED_FRESH_ADAPTER)}])
        modal_serve.validate_fresh_adapter_pin(
            [{**fresh, "model": str(modal_serve.PINNED_FRESH_ADAPTER)}, {**fresh, "model": candidate}]
        )
        with self.assertRaisesRegex(ValueError, "at most the pinned tail and one candidate"):
            modal_serve.validate_fresh_adapter_pin(
                [
                    {**fresh, "model": str(modal_serve.PINNED_FRESH_ADAPTER)},
                    {**fresh, "model": candidate},
                    {**fresh, "model": "/mnt/halo/adapters/other/checkpoint-1"},
                ]
            )

    def test_fresh_candidate_binding_requires_stage3_data(self):
        fresh = {"panels": ["fresh-main"], "general": False}
        tail_entry = {**fresh, "model": str(modal_serve.PINNED_FRESH_ADAPTER)}
        identity = {
            "run_name": "winner",
            "adapter_path": "/mnt/halo/stage3-ce/winner/checkpoint-1024",
            "adapter_sha256": "b" * 64,
            "adapter_config_sha256": "c" * 64,
        }
        candidate_entry = {
            **fresh,
            "model": "/mnt/halo/stage3-ce/winner/checkpoint-1024",
            "candidate_identity": dict(identity),
        }
        with self.assertRaisesRegex(ValueError, "requires candidate stage-3 training data"):
            modal_serve.validate_fresh_adapter_pin([tail_entry, candidate_entry])
        bad_sha_entry = dict(candidate_entry)
        bad_sha_entry["candidate_identity"] = dict(
            identity,
            training_data={"path": "/mnt/halo/stage3-data/proposed.jsonl", "sha256": "not-a-sha"},
        )
        with self.assertRaisesRegex(ValueError, "64-character SHA-256"):
            modal_serve.validate_fresh_adapter_pin([tail_entry, bad_sha_entry])
        valid_entry = dict(candidate_entry)
        valid_entry["candidate_identity"] = dict(
            identity,
            training_data={"path": "/mnt/halo/stage3-data/proposed.jsonl", "sha256": "d" * 64},
        )
        modal_serve.validate_fresh_adapter_pin([tail_entry, valid_entry])

    def test_pinned_fresh_adapter_file_hashes_are_verified(self):
        with tempfile.TemporaryDirectory() as temporary:
            adapter = Path(temporary) / "checkpoint-1024"
            adapter.mkdir()
            (adapter / "adapter_config.json").write_text('{"r": 64}\n', encoding="utf-8")
            (adapter / "adapter_model.safetensors").write_bytes(b"weights")
            expected = {
                "adapter_config.json": sha256_file(adapter / "adapter_config.json"),
                "adapter_model.safetensors": sha256_file(adapter / "adapter_model.safetensors"),
            }
            with (
                mock.patch.object(modal_serve, "PINNED_FRESH_ADAPTER", adapter),
                mock.patch.object(modal_serve, "PINNED_FRESH_ADAPTER_SHA256", expected),
            ):
                verified = modal_serve.verify_pinned_fresh_adapter_files()
                self.assertEqual(str(adapter), verified["path"])
                config = adapter / "adapter_config.json"
                config_bytes = config.read_bytes()
                config.unlink()
                with self.assertRaisesRegex(FileNotFoundError, "pinned fresh adapter file is missing"):
                    modal_serve.verify_pinned_fresh_adapter_files()
                config.write_bytes(config_bytes)
                (adapter / "adapter_model.safetensors").write_bytes(b"substituted")
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    modal_serve.verify_pinned_fresh_adapter_files()

    def test_candidate_adapter_inputs_bind_the_grid_and_name_the_candidate(self):
        candidate = modal_serve.candidate_adapter_input(
            "winner run!",
            "stage3-ce/winner-run/checkpoint-1024",
            "A" * 64,
            "C" * 64,
            data_path="stage3-data/proposed.jsonl",
            data_sha256="D" * 64,
        )
        self.assertEqual("winner-run", candidate["run_name"])
        self.assertEqual("/mnt/halo/stage3-ce/winner-run/checkpoint-1024", candidate["adapter_path"])
        self.assertEqual("stage3-ce/winner-run/checkpoint-1024", candidate["supplied_adapter_path"])
        self.assertEqual("/mnt/halo/stage3-ce/winner-run/checkpoint-1024", candidate["resolved_adapter_path"])
        self.assertEqual("a" * 64, candidate["adapter_sha256"])
        self.assertEqual("c" * 64, candidate["adapter_config_sha256"])
        self.assertEqual("checkpoint_parent_run_directory", candidate["run_name_binding"]["mechanism"])
        self.assertEqual(
            {
                "path": "/mnt/halo/stage3-data/proposed.jsonl",
                "supplied_path": "stage3-data/proposed.jsonl",
                "sha256": "d" * 64,
            },
            candidate["training_data"],
        )
        entries = modal_serve.parse_grid_document(fresh_candidate_grid_document(), candidate=candidate)
        candidate_rows = [entry for entry in entries if "candidate_identity" in entry]
        self.assertEqual(1, len(candidate_rows))
        self.assertEqual(candidate["adapter_path"], candidate_rows[0]["model"])
        resolved = modal_serve.resolve_grid_model(candidate_rows[0])
        self.assertEqual(candidate, resolved["candidate_identity"])
        expanded = modal_serve.expand_grid_entries(entries)
        candidate_expanded = [entry for entry in expanded if "candidate_identity" in entry]
        self.assertEqual(3, len(candidate_expanded))
        self.assertTrue(all(entry["output_tag"].startswith("winner-run-") for entry in candidate_expanded))
        with self.assertRaisesRegex(ValueError, "supplied together"):
            modal_serve.candidate_adapter_input("winner", "", "a" * 64, "c" * 64)
        with self.assertRaisesRegex(ValueError, "supplied together"):
            modal_serve.candidate_adapter_input("winner", "stage3-ce/winner/checkpoint-1024", "a" * 64, "")
        with self.assertRaisesRegex(ValueError, "--candidate-standin requires"):
            modal_serve.candidate_adapter_input("", "", "", "", standin=True)
        with self.assertRaisesRegex(ValueError, "64 hexadecimal"):
            modal_serve.candidate_adapter_input("winner", "checkpoint", "not-a-sha", "c" * 64)
        with self.assertRaisesRegex(ValueError, "config-sha256 must be 64 hexadecimal"):
            modal_serve.candidate_adapter_input("winner", "checkpoint", "a" * 64, "not-a-sha")
        with self.assertRaisesRegex(ValueError, "candidate-data-path and --candidate-data-sha256"):
            modal_serve.candidate_adapter_input(
                "winner", "stage3-ce/winner/checkpoint-1024", "a" * 64, "c" * 64, data_path="stage3-data/proposed.jsonl"
            )
        with self.assertRaisesRegex(ValueError, "candidate-data-sha256 must be 64 hexadecimal"):
            modal_serve.candidate_adapter_input(
                "winner",
                "stage3-ce/winner/checkpoint-1024",
                "a" * 64,
                "c" * 64,
                data_path="stage3-data/proposed.jsonl",
                data_sha256="not-a-sha",
            )
        with self.assertRaisesRegex(ValueError, "candidate-data-path and --candidate-data-sha256 require the candidate adapter inputs"):
            modal_serve.candidate_adapter_input("", "", "", "", data_path="stage3-data/proposed.jsonl", data_sha256="d" * 64)
        with self.assertRaisesRegex(ValueError, "identical to the pinned tail"):
            modal_serve.candidate_adapter_input(
                "winner",
                "stage3-ce/winner/checkpoint-1024",
                modal_serve.PINNED_FRESH_ADAPTER_SHA256["adapter_model.safetensors"],
                "c" * 64,
            )
        with self.assertRaisesRegex(ValueError, "requires --candidate-run-name"):
            modal_serve.parse_grid_document(fresh_candidate_grid_document())

    def test_volume_path_rejects_traversal_and_resolves_symlinks_before_containment(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            volume = root / "volume"
            volume.mkdir()
            outside = root / "outside"
            outside.mkdir()
            real = volume / "real"
            real.mkdir()
            (volume / "alias").symlink_to(real, target_is_directory=True)
            (volume / "escape").symlink_to(outside, target_is_directory=True)
            with mock.patch.object(modal_serve, "VOLUME_ROOT", volume):
                with self.assertRaisesRegex(ValueError, "must not contain '..'"):
                    modal_serve.volume_path("real/../alias")
                with self.assertRaisesRegex(ValueError, "must not contain '..'"):
                    modal_serve.volume_path("/mnt/halo/../../workspace/candidate")
                with self.assertRaisesRegex(ValueError, "must be under"):
                    modal_serve.volume_path("escape")
                self.assertEqual(real.resolve(), modal_serve.volume_path("alias"))

    def test_candidate_tail_path_alias_is_refused_after_symlink_resolution(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            volume = root / "volume"
            tail = volume / "adapters" / "round10" / "friday-instruction-tail" / "checkpoint-1024"
            tail.mkdir(parents=True)
            (volume / "tail-alias").symlink_to(tail, target_is_directory=True)
            with (
                mock.patch.object(modal_serve, "VOLUME_ROOT", volume),
                mock.patch.object(modal_serve, "PINNED_FRESH_ADAPTER", tail),
                self.assertRaisesRegex(ValueError, "must not resolve to the pinned tail"),
            ):
                modal_serve.candidate_adapter_input("winner", "tail-alias", "b" * 64, "c" * 64)

    def test_candidate_run_name_mismatch_is_refused_and_standin_override_is_recorded(self):
        with tempfile.TemporaryDirectory() as temporary:
            volume = Path(temporary) / "volume"
            volume.mkdir(parents=True)
            with mock.patch.object(modal_serve, "VOLUME_ROOT", volume):
                with self.assertRaisesRegex(ValueError, "parent run directory 'other'.*--candidate-run-name 'winner'"):
                    modal_serve.candidate_adapter_input(
                        "winner", "stage3-ce/other/checkpoint-1024", "b" * 64, "c" * 64
                    )
                standin = modal_serve.candidate_adapter_input(
                    "winner", "stage3-ce/other/checkpoint-1024", "b" * 64, "c" * 64, standin=True
                )
            self.assertEqual("candidate_standin_override", standin["run_name_binding"]["mechanism"])
            self.assertTrue(standin["run_name_binding"]["standin_override_supplied"])
            self.assertEqual("other", standin["run_name_binding"]["checkpoint_parent_run_name"])

    def test_candidate_adapter_file_hash_is_verified_before_use(self):
        with tempfile.TemporaryDirectory() as temporary:
            volume = Path(temporary) / "volume"
            adapter = volume / "stage3-ce" / "winner" / "checkpoint-1024"
            adapter.mkdir(parents=True)
            (adapter / "adapter_config.json").write_text('{"r": 16}\n', encoding="utf-8")
            (adapter / "adapter_model.safetensors").write_bytes(b"candidate weights")
            digest = sha256_file(adapter / "adapter_model.safetensors")
            config_digest = sha256_file(adapter / "adapter_config.json")
            data = volume / "stage3-data" / "proposed.jsonl"
            data.parent.mkdir(parents=True)
            data.write_bytes(b'{"kind":"stage3"}\n')
            data_digest = sha256_file(data)
            identity = {
                "run_name": "winner",
                "adapter_path": "stage3-ce/winner/checkpoint-1024",
                "supplied_adapter_path": "stage3-ce/winner/checkpoint-1024",
                "adapter_sha256": digest,
                "adapter_config_sha256": config_digest,
                "candidate_standin": False,
                "training_data": {
                    "path": "stage3-data/proposed.jsonl",
                    "supplied_path": "stage3-data/proposed.jsonl",
                    "sha256": data_digest,
                },
            }
            entries = [{"model": "bound-candidate-path", "candidate_identity": identity}]
            with mock.patch.object(modal_serve, "VOLUME_ROOT", volume):
                verified = modal_serve.verify_candidate_adapter_file(entries)
                self.assertEqual("winner", verified["run_name"])
                self.assertEqual(str(adapter.resolve()), verified["path"])
                self.assertEqual("stage3-ce/winner/checkpoint-1024", verified["supplied_path"])
                self.assertEqual(str(adapter.resolve()), verified["resolved_path"])
                self.assertEqual("checkpoint_parent_run_directory", verified["run_name_binding"]["mechanism"])
                self.assertEqual(16, verified["rank"])
                self.assertEqual(digest, verified["files"]["adapter_model.safetensors"]["sha256"])
                self.assertEqual(config_digest, verified["files"]["adapter_config.json"]["sha256"])
                self.assertEqual(data_digest, verified["training_data"]["sha256"])
                self.assertEqual(str(data.resolve()), verified["training_data"]["path"])
                self.assertEqual(str(adapter.resolve()), entries[0]["model"])
                self.assertEqual(str(adapter.resolve()), entries[0]["candidate_identity"]["adapter_path"])
                bad_config = [dict(entries[0], candidate_identity=dict(identity, adapter_config_sha256="0" * 64))]
                with self.assertRaisesRegex(ValueError, "candidate adapter config hash mismatch"):
                    modal_serve.verify_candidate_adapter_file(bad_config)
                bad = [dict(entries[0], candidate_identity=dict(identity, adapter_sha256="0" * 64))]
                with self.assertRaisesRegex(ValueError, "candidate adapter hash mismatch"):
                    modal_serve.verify_candidate_adapter_file(bad)
                bad_data_identity = dict(identity)
                bad_data_identity["training_data"] = dict(identity["training_data"], sha256="0" * 64)
                bad_data = [dict(entries[0], candidate_identity=bad_data_identity)]
                with self.assertRaisesRegex(ValueError, "stage-3 training data hash mismatch"):
                    modal_serve.verify_candidate_adapter_file(bad_data)
                with (
                    mock.patch.dict(
                        modal_serve.PINNED_FRESH_ADAPTER_SHA256, {"adapter_model.safetensors": digest}
                    ),
                    self.assertRaisesRegex(ValueError, "identical to the pinned tail"),
                ):
                    modal_serve.verify_candidate_adapter_file(entries)
                inconsistent = [entries[0], dict(entries[0], candidate_identity=dict(identity, run_name="other"))]
                with self.assertRaisesRegex(ValueError, "inconsistent candidate"):
                    modal_serve.verify_candidate_adapter_file(inconsistent)
            with self.assertRaisesRegex(ValueError, "inputs were not bound"):
                modal_serve.verify_candidate_adapter_file([{"model": "candidate"}])


    def test_generation_identity_rechecks_the_candidate_weight_pin(self):
        with tempfile.TemporaryDirectory() as temporary:
            adapter = Path(temporary) / "candidate"
            adapter.mkdir()
            (adapter / "adapter_config.json").write_text('{"r": 16}\n', encoding="utf-8")
            (adapter / "adapter_model.safetensors").write_bytes(b"candidate weights")
            digest = sha256_file(adapter / "adapter_model.safetensors")
            config_digest = sha256_file(adapter / "adapter_config.json")
            spec = {
                "adapter": adapter,
                "tag": "winner",
                "candidate_identity": {
                    "run_name": "winner",
                    "adapter_path": str(adapter),
                    "adapter_sha256": digest,
                    "adapter_config_sha256": config_digest,
                },
            }
            identity = modal_serve.adapter_identity_for_spec(spec)
            self.assertEqual(digest, identity["weight_sha256"])
            self.assertEqual(digest, identity["expected_weight_sha256"])
            self.assertEqual(config_digest, identity["config_sha256"])
            self.assertEqual(config_digest, identity["expected_config_sha256"])
            weight_bad = dict(spec)
            weight_bad["candidate_identity"] = dict(spec["candidate_identity"], adapter_sha256="0" * 64)
            with self.assertRaisesRegex(ValueError, "hash mismatch before generation"):
                modal_serve.adapter_identity_for_spec(weight_bad)
            config_bad = dict(spec)
            config_bad["candidate_identity"] = dict(spec["candidate_identity"], adapter_config_sha256="0" * 64)
            with self.assertRaisesRegex(ValueError, "config hash mismatch before generation"):
                modal_serve.adapter_identity_for_spec(config_bad)

    def test_fresh_tree_verification_rejects_untracked_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fresh = root / "submission" / "fresh"
            initials = root / "competition" / "initials"
            fresh.mkdir(parents=True)
            initials.mkdir(parents=True)
            (fresh / "SEAL.json").write_text("{}\n", encoding="utf-8")
            (initials / "code.py").write_text("VALUE = 1\n", encoding="utf-8")
            subprocess.run(["git", "init"], cwd=root, check=True, capture_output=True)
            subprocess.run(
                ["git", "add", "submission/fresh/SEAL.json", "competition/initials/code.py"],
                cwd=root,
                check=True,
                capture_output=True,
            )
            subprocess.run(
                ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-m", "fixture"],
                cwd=root,
                check=True,
                capture_output=True,
            )
            modal_serve.verify_fresh_tree_tracked_clean(root)
            (initials / "untracked.py").write_text("VALUE = 2\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "competition/initials and submission/fresh"):
                modal_serve.verify_fresh_tree_tracked_clean(root)
            (initials / "untracked.py").unlink()
            (initials / "code.py").write_text("VALUE = 3\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "competition/initials and submission/fresh"):
                modal_serve.verify_fresh_tree_tracked_clean(root)

    def test_launch_checkout_required_fix_ancestry_is_checked_before_other_preconditions(self):
        root = Path("/tmp/example-checkout")
        with mock.patch.object(modal_serve, "_git_output", return_value="") as git_output:
            modal_serve.verify_launch_checkout_contains_required_fix(root)
        self.assertEqual(
            ("merge-base", "--is-ancestor", modal_serve.REQUIRED_FRESH_FIX_COMMIT, "HEAD"),
            git_output.call_args.args[1:],
        )
        with (
            mock.patch.object(modal_serve, "_git_output", side_effect=RuntimeError("not an ancestor")),
            self.assertRaisesRegex(RuntimeError, "must contain the fresh-launch fixes"),
        ):
            modal_serve.verify_launch_checkout_contains_required_fix(root)
        with (
            mock.patch.object(
                modal_serve,
                "verify_launch_checkout_contains_required_fix",
                side_effect=RuntimeError("pre-fix checkout"),
            ),
            mock.patch.object(modal_serve, "verify_seal") as seal,
            self.assertRaisesRegex(RuntimeError, "pre-fix checkout"),
        ):
            modal_serve.verify_fresh_launch_preconditions(root)
        seal.assert_not_called()

    def test_required_fix_commit_contains_candidate_binding_and_excludes_pre_binding_checkout(self):
        required = modal_serve.REQUIRED_FRESH_FIX_COMMIT
        self.assertNotEqual("23189f572f9bc2e59482af8960749d03a45b5f38", required)
        show = subprocess.run(
            [
                "git",
                "-C",
                str(modal_serve.REPO_ROOT),
                "show",
                f"{required}:competition/initials/scripts/modal_serve.py",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(0, show.returncode, show.stderr)
        self.assertIn("candidate_adapter_config_sha256", show.stdout)
        self.assertIn("candidate_standin", show.stdout)
        pre_binding = subprocess.run(
            [
                "git",
                "-C",
                str(modal_serve.REPO_ROOT),
                "merge-base",
                "--is-ancestor",
                required,
                "04f463a9bb0be2456495c12e5a13eb8d70798fc5",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(0, pre_binding.returncode)

    def test_missing_fresh_input_explains_preparation(self):
        with (
            tempfile.TemporaryDirectory() as temporary,
            mock.patch.object(modal_serve, "workspace_root", return_value=Path(temporary)),
            self.assertRaisesRegex(FileNotFoundError, "prepare_prospective_inputs"),
        ):
            modal_serve.panel_input("fresh-main")



class FreshSmokeGateTest(unittest.TestCase):
    @staticmethod
    def fresh_entries(draws=2):
        entries = modal_serve.expand_grid_entries(load_fresh_grid())
        for entry in entries:
            entry["options"]["draws"] = draws
        return entries

    def test_smoke_entry_selection_covers_all_required_server_paths(self):
        selected = modal_serve.select_fresh_smoke_entries(self.fresh_entries())
        self.assertEqual(set(modal_serve.FRESH_SMOKE_SYSTEMS), set(selected))
        self.assertEqual(str(modal_serve.PINNED_FRESH_ADAPTER), selected["tail-filter-seqlogprob"]["model"])
        self.assertEqual(
            FRESH_CANDIDATE_INPUT["adapter_path"], selected["candidate-filter-seqlogprob"]["model"]
        )
        regex_rows = modal_serve.fresh_smoke_row_specs("regex")
        self.assertEqual("su w c g", regex_rows[1]["letters"])
        self.assertEqual(modal_serve.FRESH_SMOKE_REGEX_CANARY_ROW_ID, regex_rows[2]["id"])
        self.assertEqual("zz w c g", regex_rows[2]["letters"])

    @staticmethod
    def local_run_logged(command, log_stem, cwd="/workspace", timeout=None):
        local_command = [sys.executable if command[0] == "python" else command[0], *command[1:]]
        env = os.environ.copy()
        env["PYTHONPATH"] = str(modal_serve.REPO_ROOT)
        result = subprocess.run(
            local_command,
            cwd=modal_serve.REPO_ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
        log_stem.parent.mkdir(parents=True, exist_ok=True)
        log_stem.with_suffix(".stdout.log").write_text(result.stdout, encoding="utf-8")
        log_stem.with_suffix(".stderr.log").write_text(result.stderr, encoding="utf-8")
        return result

    def test_smoke_selection_rejects_a_fresh_grid_missing_a_required_leg(self):
        entries = [dict(entry) for entry in self.fresh_entries() if entry["options"]["decode"] != "regex"]
        with self.assertRaisesRegex(ValueError, "missing grid systems"):
            modal_serve.select_fresh_smoke_entries(entries)

    def test_smoke_gate_passes_against_mock_server_and_records_row_times(self):
        entries = self.fresh_entries()
        server = serve("127.0.0.1", 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            endpoint = f"http://127.0.0.1:{server.server_address[1]}"
            with (
                tempfile.TemporaryDirectory() as temporary,
                mock.patch.object(modal_serve, "run_logged", side_effect=self.local_run_logged),
            ):
                document = modal_serve.run_fresh_smoke_gate(entries, endpoint, Path(temporary) / "smoke")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
        self.assertTrue(document["enabled"])
        self.assertEqual(4, len(document["generation"]))
        self.assertEqual(3, len(document["teacher_forced"]))
        regex = next(row for row in document["generation"] if row["system"] == "base-regex")
        self.assertEqual({"smoke-regex", "smoke-regex-override", modal_serve.FRESH_SMOKE_REGEX_CANARY_ROW_ID}, set(regex["row_times"]))
        self.assertEqual(
            {"id": modal_serve.FRESH_SMOKE_REGEX_CANARY_ROW_ID, "letters": "zz w c g", "passed": True},
            regex["canary_row"],
        )
        canary = regex["row_evidence"][modal_serve.FRESH_SMOKE_REGEX_CANARY_ROW_ID]
        self.assertTrue(canary["canary"])
        self.assertEqual(2, len(canary["finish_reasons_by_draw"]))
        self.assertTrue(all(value > 0.0 for row in document["generation"] for value in row["row_times"].values()))

    def test_smoke_gate_rejects_a_server_that_ignores_regex(self):
        entries = self.fresh_entries()
        server = serve("127.0.0.1", 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        original_draw_texts = mock_server.draw_texts

        def regex_ignoring_draws(payload):
            if payload.get("structured_outputs", {}).get("regex"):
                return ["Surely we can go."] * int(payload.get("n", 1) or 1)
            return original_draw_texts(payload)

        try:
            endpoint = f"http://127.0.0.1:{server.server_address[1]}"
            with (
                tempfile.TemporaryDirectory() as temporary,
                mock.patch.object(mock_server, "draw_texts", side_effect=regex_ignoring_draws),
                mock.patch.object(modal_serve, "run_logged", side_effect=self.local_run_logged),
                self.assertRaisesRegex(RuntimeError, "smoke-regex-canary.*normally finished regex draw"),
            ):
                modal_serve.run_fresh_smoke_gate(entries, endpoint, Path(temporary) / "smoke")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    @staticmethod
    def smoke_item(draws: list[str], finish_reasons: list[str], decode: str = "regex") -> dict:
        return {
            "id": "smoke-row",
            "letters": "s w c g",
            "draws": draws,
            "wall_seconds": 0.1,
            "draw_request": {
                "usage": {"completion_tokens": len(draws), "total_tokens": 2 * len(draws)},
                "requests": 1,
                "batched": False,
                "finish_reasons": finish_reasons,
            },
            "decode": {"letter_mismatches": 0},
            "rank": {"mode": "freq"},
            "candidates": [],
        }

    @staticmethod
    def smoke_evidence_item(filename: str) -> dict:
        path = modal_serve.REPO_ROOT / "competition/initials/tests/fixtures" / filename
        return json.loads(path.read_text(encoding="utf-8"))

    def test_base_filter_evidence_records_zero_valid_draws_without_a_minimum(self):
        item = self.smoke_evidence_item("fresh-smoke-base-filter-scored.jsonl")
        options = modal_serve.EvaluationOptions(decode="filter", rank="seqlogprob", draws=128)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            write_jsonl(output / "scored-items.jsonl", [item])
            validation = modal_serve.validate_fresh_smoke_items(output, 1, options, system="base-filter-seqlogprob")
        evidence = validation["row_evidence"]["smoke-filter"]
        self.assertEqual(128, evidence["draws"])
        self.assertEqual(0, evidence["non_empty_letter_valid_draws"])
        self.assertIsNone(evidence["minimum_non_empty_letter_valid_draws"])
        self.assertFalse(evidence["valid_draw_minimum_enforced"])
        self.assertEqual(0, evidence["seqlogprob_candidate_count"])
        self.assertIsNone(evidence["minimum_seqlogprob_candidate_count"])
        self.assertFalse(evidence["seqlogprob_candidate_count_enforced"])
        self.assertTrue(evidence["seqlogprob_positive_count_exempt"])
        self.assertEqual(128, sum(evidence["finish_reasons"].values()))

    def test_base_filter_generation_accepts_the_zero_valid_evidence_row(self):
        entries = modal_serve.expand_grid_entries(load_fresh_grid())
        entry = modal_serve.select_fresh_smoke_entries(entries)["base-filter-seqlogprob"]
        item = self.smoke_evidence_item("fresh-smoke-base-filter-scored.jsonl")

        def complete_from_evidence(command, log_stem, **_kwargs):
            output = Path(command[command.index("--output-dir") + 1])
            output.mkdir(parents=True, exist_ok=True)
            write_jsonl(output / "scored-items.jsonl", [item])
            return subprocess.CompletedProcess(command, 0, "", "")

        with (
            tempfile.TemporaryDirectory() as temporary,
            mock.patch.object(modal_serve, "run_logged", side_effect=complete_from_evidence),
        ):
            document = modal_serve.run_fresh_smoke_generation(
                "base-filter-seqlogprob", entry, "http://127.0.0.1:8123", Path(temporary)
            )
        evidence = document["row_evidence"]["smoke-filter"]
        self.assertEqual(0, evidence["non_empty_letter_valid_draws"])
        self.assertFalse(evidence["valid_draw_minimum_enforced"])

    def test_trained_filter_evidence_passes_with_117_valid_draws(self):
        item = self.smoke_evidence_item("fresh-smoke-trained-filter-scored.jsonl")
        options = modal_serve.EvaluationOptions(decode="filter", rank="seqlogprob", draws=128)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            write_jsonl(output / "scored-items.jsonl", [item])
            validation = modal_serve.validate_fresh_smoke_items(output, 1, options, system="tail-filter-seqlogprob")
        evidence = validation["row_evidence"]["smoke-filter"]
        self.assertEqual(117, evidence["non_empty_letter_valid_draws"])
        self.assertEqual(32, evidence["minimum_non_empty_letter_valid_draws"])
        self.assertTrue(evidence["valid_draw_minimum_enforced"])
        self.assertEqual(12, evidence["seqlogprob_candidate_count"])
        self.assertEqual(1, evidence["minimum_seqlogprob_candidate_count"])
        self.assertTrue(evidence["seqlogprob_candidate_count_enforced"])
        self.assertFalse(evidence["seqlogprob_positive_count_exempt"])

    def test_non_exempt_seqlogprob_evidence_with_zero_scored_candidates_fails(self):
        item = self.smoke_evidence_item("fresh-smoke-trained-filter-scored.jsonl")
        for candidate in item["candidates"]:
            candidate.pop("seqlogprob", None)
        options = modal_serve.EvaluationOptions(decode="filter", rank="seqlogprob", draws=128)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            for system in ("tail-filter-seqlogprob", "candidate-filter-seqlogprob"):
                with self.subTest(system=system):
                    write_jsonl(output / "scored-items.jsonl", [item])
                    with self.assertRaisesRegex(RuntimeError, "zero seqlogprob-scored candidates"):
                        modal_serve.validate_fresh_smoke_items(output, 1, options, system=system)

    def test_trained_filter_evidence_with_31_valid_draws_fails(self):
        item = self.smoke_evidence_item("fresh-smoke-trained-filter-scored.jsonl")
        seen_valid = 0
        for index, draw in enumerate(item["draws"]):
            if draw and modal_serve.letters_match(draw, item["letters"]):
                seen_valid += 1
                if seen_valid > 31:
                    item["draws"][index] = ""
        self.assertEqual(117, seen_valid)
        options = modal_serve.EvaluationOptions(decode="filter", rank="seqlogprob", draws=128)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            for system in ("tail-filter-seqlogprob", "candidate-filter-seqlogprob"):
                with self.subTest(system=system):
                    write_jsonl(output / "scored-items.jsonl", [item])
                    with self.assertRaisesRegex(RuntimeError, "only 31 non-empty letter-valid draws"):
                        modal_serve.validate_fresh_smoke_items(output, 1, options, system=system)

    def test_smoke_item_validation_rejects_missing_timing_and_regex_violation(self):
        options = modal_serve.EvaluationOptions(decode="regex", rank="freq", draws=2)
        valid = "Surely we can go."
        base_item = self.smoke_item([valid, valid], ["stop", "stop"])
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            for label, update, message in (
                ("missing-time", {"wall_seconds": 0.0}, "wall time"),
                ("regex-violation", {"draws": [valid, "Wrong words fail completely."]}, "letter mismatch"),
            ):
                with self.subTest(label):
                    write_jsonl(output / "scored-items.jsonl", [{**base_item, **update}])
                    with self.assertRaisesRegex(RuntimeError, message):
                        modal_serve.validate_fresh_smoke_items(output, 1, options)

    def test_filter_smoke_tolerates_some_empty_draws_but_requires_enough_valid_draws(self):
        valid = "Surely we can go."
        draws = [valid] * 32 + [""] * 96
        reasons = ["stop"] * 128
        options = modal_serve.EvaluationOptions(decode="filter", rank="freq", draws=128)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            write_jsonl(output / "scored-items.jsonl", [self.smoke_item(draws, reasons, decode="filter")])
            validation = modal_serve.validate_fresh_smoke_items(output, 1, options)
            evidence = validation["row_evidence"]["smoke-row"]
            self.assertEqual(32, evidence["non_empty_letter_valid_draws"])
            write_jsonl(output / "scored-items.jsonl", [self.smoke_item([valid] * 31 + [""] * 97, reasons, decode="filter")])
            with self.assertRaisesRegex(RuntimeError, "only 31 non-empty letter-valid draws"):
                modal_serve.validate_fresh_smoke_items(output, 1, options)

    def test_regex_smoke_rejects_a_length_truncated_draw_whose_first_unit_is_wrong(self):
        valid = "Surely we can go."
        draws = [valid] * 32 + ["Wrong"] + [""] * 95
        reasons = ["stop"] * 32 + ["length"] * 96
        options = modal_serve.EvaluationOptions(decode="regex", rank="freq", draws=128)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            write_jsonl(output / "scored-items.jsonl", [self.smoke_item(draws, reasons)])
            with self.assertRaisesRegex(RuntimeError, "length-truncated regex draw"):
                modal_serve.validate_fresh_smoke_items(output, 1, options)

    def test_regex_smoke_accepts_a_correctly_constrained_truncated_draw(self):
        valid = "Surely we can go."
        draws = [valid] * 32 + ["Surely we"] + [""] * 95
        reasons = ["stop"] * 32 + ["length"] * 96
        options = modal_serve.EvaluationOptions(decode="regex", rank="freq", draws=128)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            write_jsonl(output / "scored-items.jsonl", [self.smoke_item(draws, reasons)])
            validation = modal_serve.validate_fresh_smoke_items(output, 1, options)
            evidence = validation["row_evidence"]["smoke-row"]
            self.assertEqual(96, evidence["finish_reasons"]["length"])
            self.assertEqual(128, len(evidence["finish_reasons_by_draw"]))
            self.assertEqual(1, evidence["length_completion_compatible_draws"])
            self.assertEqual(0, evidence["length_completion_incompatible_draws"])

    def test_regex_smoke_with_31_normally_finished_valid_draws_fails(self):
        valid = "Surely we can go."
        draws = [valid] * 32 + [""] * 96
        reasons = ["stop"] * 31 + ["length"] * 97
        options = modal_serve.EvaluationOptions(decode="regex", rank="freq", draws=128)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            write_jsonl(output / "scored-items.jsonl", [self.smoke_item(draws, reasons)])
            with self.assertRaisesRegex(RuntimeError, "only 31 normally finished letter-valid regex draws"):
                modal_serve.validate_fresh_smoke_items(output, 1, options)

    def test_regex_smoke_still_rejects_a_finished_mismatch(self):
        valid = "Surely we can go."
        invalid = "Wrong words fail completely."
        draws = [valid] * 127 + [invalid]
        reasons = ["stop"] * 128
        options = modal_serve.EvaluationOptions(decode="regex", rank="freq", draws=128)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            write_jsonl(output / "scored-items.jsonl", [self.smoke_item(draws, reasons)])
            with self.assertRaisesRegex(RuntimeError, "normally finished regex draw"):
                modal_serve.validate_fresh_smoke_items(output, 1, options)

    def test_smoke_rejects_a_server_that_refuses_the_full_draw_request(self):
        valid = "Surely we can go."
        item = self.smoke_item([valid] * 128, ["stop"] * 128)
        item["draw_request"]["requests"] = 2
        item["draw_request"]["batched"] = True
        options = modal_serve.EvaluationOptions(decode="regex", rank="freq", draws=128)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            write_jsonl(output / "scored-items.jsonl", [item])
            with self.assertRaisesRegex(RuntimeError, "one server request"):
                modal_serve.validate_fresh_smoke_items(output, 1, options)

    def test_grid_aborts_before_fresh_panels_when_smoke_fails(self):
        entries = load_fresh_grid()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            @contextmanager
            def fake_server(*_args, **_kwargs):
                yield "http://127.0.0.1:8123"

            def fake_resolve_model(value):
                if value == "base":
                    return {"kind": "base", "tag": "base", "served_model": modal_serve.BASE_MODEL, "adapter": None, "spec": value}
                tag = modal_serve.model_tag(Path(value))
                return {
                    "kind": "adapter",
                    "tag": tag,
                    "served_model": tag,
                    "adapter": Path(value),
                    "spec": value,
                }

            with (
                mock.patch.object(modal_serve.os, "chdir"),
                mock.patch.object(modal_serve, "VOLUME_ROOT", root),
                mock.patch.object(modal_serve, "resolve_model", side_effect=fake_resolve_model),
                mock.patch.object(modal_serve, "create_fresh_result_root", return_value=root),
                mock.patch.object(modal_serve, "prepare_grid_data", return_value={"v3": root}),
                mock.patch.object(modal_serve, "grid_adapters", return_value=([], 64)),
                mock.patch.object(modal_serve, "verify_pinned_fresh_adapter_files", return_value={"path": "pinned", "files": {}}),
                mock.patch.object(
                    modal_serve, "verify_candidate_adapter_file", return_value={"run_name": "winner", "path": "candidate", "files": {}}
                ),
                mock.patch.object(modal_serve, "vllm_server", side_effect=fake_server),
                mock.patch.object(modal_serve, "verify_fresh_postsmoke_preflight", return_value={"ok": True}),
                mock.patch.object(
                    modal_serve,
                    "fresh_grid_training_selection",
                    return_value={"files": [], "recipe": "synthetic", "recipe_known": True},
                ),
                mock.patch.object(modal_serve, "run_fresh_smoke_gate", side_effect=RuntimeError("regex smoke failed")),
                mock.patch.object(modal_serve, "run_grid_entries") as run_entries,
                mock.patch.object(modal_serve, "panel_input") as fresh_input,
                mock.patch.object(modal_serve, "billing_record"),
                mock.patch.object(modal_serve.volume, "commit"),
            ):
                document = modal_serve.evaluate_grid.local(entries, "smoke-test", "commit", "digest", hard_cap_minutes=1.0)
            run_entries.assert_not_called()
            fresh_input.assert_not_called()
            self.assertEqual(1, document["exit_code"])
            self.assertEqual("failed", document["status"])
            self.assertEqual("fresh_smoke_failed", document["failure"]["reason"])
            self.assertTrue(document["failure"]["fresh_input_opened"])
            self.assertFalse(document["failure"]["fresh_generation_started"])
            self.assertTrue((root / "grid-smoke-failed.json").is_file())
            self.assertTrue((root / "grid-summary.json").is_file())
            written = json.loads((root / "grid-summary.json").read_text(encoding="utf-8"))
            self.assertEqual(
                {"run_name": "winner", "path": "candidate", "files": {}}, written["adapter_pin"]["candidate"]
            )

    def test_grid_aborts_before_smoke_and_fresh_panels_when_adapter_pin_verification_fails(self):
        entries = load_fresh_grid()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with (
                mock.patch.object(modal_serve.os, "chdir"),
                mock.patch.object(modal_serve, "VOLUME_ROOT", root),
                mock.patch.object(
                    modal_serve, "verify_pinned_fresh_adapter_files", side_effect=ValueError("adapter hash mismatch")
                ),
                mock.patch.object(modal_serve, "prepare_grid_data") as prepare_data,
                mock.patch.object(modal_serve, "run_fresh_smoke_gate") as smoke_gate,
                mock.patch.object(modal_serve, "panel_input") as fresh_input,
                mock.patch.object(modal_serve.volume, "commit"),
                self.assertRaisesRegex(ValueError, "adapter hash mismatch"),
            ):
                modal_serve.evaluate_grid.local(entries, "pin-test", "commit", "digest", hard_cap_minutes=1.0)
            prepare_data.assert_not_called()
            smoke_gate.assert_not_called()
            fresh_input.assert_not_called()

    def test_grid_aborts_before_server_startup_when_candidate_config_verification_fails(self):
        entries = load_fresh_grid()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with (
                mock.patch.object(modal_serve.os, "chdir"),
                mock.patch.object(modal_serve, "VOLUME_ROOT", root),
                mock.patch.object(
                    modal_serve, "verify_pinned_fresh_adapter_files", return_value={"path": "pinned", "files": {}}
                ),
                mock.patch.object(
                    modal_serve,
                    "verify_candidate_adapter_file",
                    side_effect=ValueError("candidate adapter config hash mismatch"),
                ),
                mock.patch.object(modal_serve, "vllm_server") as server,
                mock.patch.object(modal_serve, "prepare_grid_data") as prepare_data,
                mock.patch.object(modal_serve.volume, "commit"),
                self.assertRaisesRegex(ValueError, "candidate adapter config hash mismatch"),
            ):
                modal_serve.evaluate_grid.local(entries, "candidate-pin-test", "commit", "digest", hard_cap_minutes=1.0)
            server.assert_not_called()
            prepare_data.assert_not_called()


class FreshRuntimePreflightTest(unittest.TestCase):
    @staticmethod
    def write_fresh_eval_fixture(root: Path) -> dict:
        eval_root = root / "submission" / "fresh" / "eval"
        for panel in ("main", "authorship"):
            panel_dir = eval_root / panel
            panel_dir.mkdir(parents=True, exist_ok=True)
            write_jsonl(panel_dir / "model-input.jsonl", [{"id": f"{panel}-row"}])
            write_jsonl(panel_dir / "hidden-answers.jsonl", [{"id": f"{panel}-row", "answer": "answer"}])
        write_jsonl(eval_root / "authorship" / "scoring-input.jsonl", [{"id": "authorship-row"}])

        def info(path: Path) -> dict:
            return {"path": path.relative_to(root).as_posix(), "sha256": sha256_file(path)}

        return {
            "schema": 1,
            "main": {
                "rows": 1,
                "model_input": info(eval_root / "main" / "model-input.jsonl"),
                "hidden_answers": info(eval_root / "main" / "hidden-answers.jsonl"),
            },
            "authorship": {
                "rows": 1,
                "model_input": info(eval_root / "authorship" / "model-input.jsonl"),
                "hidden_answers": info(eval_root / "authorship" / "hidden-answers.jsonl"),
                "scoring_input": info(eval_root / "authorship" / "scoring-input.jsonl"),
            },
        }

    def test_runtime_preflight_verifies_both_panels_row_counts_and_scoring_input(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = self.write_fresh_eval_fixture(root)
            with mock.patch.object(modal_serve, "workspace_root", return_value=root):
                verified = modal_serve.verify_fresh_runtime_inputs(manifest)
            self.assertEqual({"fresh-authorship", "fresh-main"}, set(verified["panels"]))
            self.assertEqual(1, verified["panels"]["fresh-main"]["answer_rows"])
            self.assertEqual(1, verified["authorship_scoring_input"]["rows"])

    def test_runtime_preflight_rejects_bad_authorship_and_scoring_hashes(self):
        for label in ("authorship-input", "scoring-input"):
            with self.subTest(label), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                manifest = self.write_fresh_eval_fixture(root)
                if label == "authorship-input":
                    manifest["authorship"]["model_input"]["sha256"] = "0" * 64
                    message = "input hash does not match"
                else:
                    manifest["authorship"]["scoring_input"]["sha256"] = "0" * 64
                    message = "scoring-input hash does not match"
                with (
                    mock.patch.object(modal_serve, "workspace_root", return_value=root),
                    self.assertRaisesRegex(ValueError, message),
                ):
                    modal_serve.verify_fresh_runtime_inputs(manifest)

    def test_runtime_preflight_rejects_a_scoring_row_count_mismatch_after_hash_verification(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = self.write_fresh_eval_fixture(root)
            scoring = root / "submission" / "fresh" / "eval" / "authorship" / "scoring-input.jsonl"
            write_jsonl(scoring, [{"id": "one"}, {"id": "two"}])
            manifest["authorship"]["scoring_input"]["sha256"] = sha256_file(scoring)
            with (
                mock.patch.object(modal_serve, "workspace_root", return_value=root),
                self.assertRaisesRegex(ValueError, "scoring-input row count"),
            ):
                modal_serve.verify_fresh_runtime_inputs(manifest)

    def test_bad_runtime_input_hash_stops_before_any_fresh_main_output_directory(self):
        entries = load_fresh_grid()
        for label in ("authorship-input", "scoring-input"):
            with self.subTest(label), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                grid_root = root / "grid"
                manifest = self.write_fresh_eval_fixture(root)
                if label == "authorship-input":
                    manifest["authorship"]["model_input"]["sha256"] = "0" * 64
                else:
                    manifest["authorship"]["scoring_input"]["sha256"] = "0" * 64

                @contextmanager
                def fake_server(*_args, **_kwargs):
                    yield "http://127.0.0.1:8123"

                def fake_resolve_model(value, root: Path = root):
                    if value == "base":
                        return {
                            "kind": "base",
                            "tag": "base",
                            "served_model": modal_serve.BASE_MODEL,
                            "adapter": None,
                            "spec": value,
                        }
                    tag = modal_serve.model_tag(Path(value))
                    return {
                        "kind": "adapter",
                        "tag": tag,
                        "served_model": tag,
                        "adapter": Path(value),
                        "spec": value,
                    }

                with (
                    mock.patch.object(modal_serve.os, "chdir"),
                    mock.patch.object(modal_serve, "VOLUME_ROOT", root / "volume"),
                    mock.patch.object(modal_serve, "resolve_model", side_effect=fake_resolve_model),
                    mock.patch.object(modal_serve, "workspace_root", return_value=root),
                    mock.patch.object(modal_serve, "create_fresh_result_root", return_value=grid_root),
                    mock.patch.object(modal_serve, "prepare_grid_data", return_value={"v3": root / "processed"}),
                    mock.patch.object(modal_serve, "grid_adapters", return_value=([], 64)),
                    mock.patch.object(
                        modal_serve, "verify_pinned_fresh_adapter_files", return_value={"path": "pinned", "files": {}}
                    ),
                    mock.patch.object(
                        modal_serve, "verify_candidate_adapter_file", return_value={"run_name": "winner", "path": "candidate", "files": {}}
                    ),
                    mock.patch.object(modal_serve, "vllm_server", side_effect=fake_server),
                    mock.patch.object(modal_serve, "run_fresh_smoke_gate", return_value={"enabled": True}),
                    mock.patch.object(modal_serve, "run_grid_entries") as run_entries,
                    mock.patch.object(modal_serve, "billing_record"),
                    mock.patch.object(modal_serve.volume, "commit"),
                ):
                    document = modal_serve.evaluate_grid.local(
                        entries,
                        f"preflight-{label}",
                        "commit",
                        "digest",
                        hard_cap_minutes=1.0,
                        fresh_manifest=manifest,
                    )
                run_entries.assert_not_called()
                self.assertEqual(1, document["exit_code"])
                self.assertEqual("fresh_input_preflight_failed", document["failure"]["reason"])
                self.assertFalse(document["failure"]["fresh_generation_started"])
                self.assertEqual([], list(grid_root.glob("**/fresh-main")))


    def test_bad_training_exposure_hash_stops_before_smoke_and_generation(self):
        entries = load_fresh_grid()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            grid_root = root / "grid"
            manifest = self.write_fresh_eval_fixture(root)
            processed = root / "processed"
            processed.mkdir()
            write_jsonl(processed / "train.jsonl", [{"id": "train"}])
            write_jsonl(processed / "general-sd.jsonl", [{"id": "replay"}])
            tail = root / "tail.jsonl"
            write_jsonl(tail, [{"id": "tail"}])
            expected = {
                "train.jsonl": sha256_file(processed / "train.jsonl"),
                "general-sd.jsonl": sha256_file(processed / "general-sd.jsonl"),
                "tail.jsonl": "0" * 64,
            }

            @contextmanager
            def fake_server(*_args, **_kwargs):
                yield "http://127.0.0.1:8123"

            def fake_resolve_model(value):
                if value == "base":
                    return {
                        "kind": "base",
                        "tag": "base",
                        "served_model": modal_serve.BASE_MODEL,
                        "adapter": None,
                        "spec": value,
                    }
                tag = modal_serve.model_tag(Path(value))
                return {
                    "kind": "adapter",
                    "tag": tag,
                    "served_model": tag,
                    "adapter": Path(value),
                    "spec": value,
                }

            with (
                mock.patch.object(modal_serve.os, "chdir"),
                mock.patch.object(modal_serve, "VOLUME_ROOT", root / "volume"),
                mock.patch.object(modal_serve, "PINNED_FRESH_TAIL_FILE", tail),
                mock.patch.object(modal_serve, "PINNED_FRESH_TRAINING_EXPOSURE_SHA256", expected),
                mock.patch.object(modal_serve, "resolve_model", side_effect=fake_resolve_model),
                mock.patch.object(modal_serve, "workspace_root", return_value=root),
                mock.patch.object(modal_serve, "create_fresh_result_root", return_value=grid_root),
                mock.patch.object(modal_serve, "prepare_grid_data", return_value={"v3": processed}),
                mock.patch.object(modal_serve, "grid_adapters", return_value=([], 64)),
                mock.patch.object(modal_serve, "verify_pinned_fresh_adapter_files", return_value={"path": "pinned", "files": {}}),
                mock.patch.object(
                    modal_serve, "verify_candidate_adapter_file", return_value={"run_name": "winner", "path": "candidate", "files": {}}
                ),
                mock.patch.object(modal_serve, "vllm_server", side_effect=fake_server),
                mock.patch.object(modal_serve, "run_fresh_smoke_gate", return_value={"enabled": True}) as smoke_gate,
                mock.patch.object(modal_serve, "run_grid_entries") as run_entries,
                mock.patch.object(modal_serve, "billing_record"),
                mock.patch.object(modal_serve.volume, "commit"),
            ):
                document = modal_serve.evaluate_grid.local(
                    entries,
                    "preflight-training-hash",
                    "commit",
                    "digest",
                    hard_cap_minutes=1.0,
                    fresh_manifest=manifest,
                )
            smoke_gate.assert_not_called()
            run_entries.assert_not_called()
            self.assertEqual(1, document["exit_code"])
            self.assertEqual("fresh_input_preflight_failed", document["failure"]["reason"])
            self.assertIn("training exposure hash mismatch", document["failure"]["message"])
            self.assertEqual([], list(grid_root.glob("**/fresh-main")))


class FreshSmokeOnlyTest(unittest.TestCase):
    @staticmethod
    def grid_entries() -> list[dict]:
        return load_fresh_grid()

    def test_smoke_only_remote_runs_gate_without_opening_fresh_inputs(self):
        entries = self.grid_entries()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            @contextmanager
            def fake_server(*_args, **_kwargs):
                yield "http://127.0.0.1:8123"

            def fake_resolve_model(value):
                if value == "base":
                    return {
                        "kind": "base",
                        "tag": "base",
                        "served_model": modal_serve.BASE_MODEL,
                        "adapter": None,
                        "spec": value,
                    }
                tag = modal_serve.model_tag(Path(value))
                return {
                    "kind": "adapter",
                    "tag": tag,
                    "served_model": tag,
                    "adapter": Path(value),
                    "spec": value,
                }

            smoke = {
                "enabled": True,
                "generation": [
                    {
                        "system": "base-regex",
                        "rows": 3,
                        "draws_per_row": 128,
                        "row_times": {modal_serve.FRESH_SMOKE_REGEX_CANARY_ROW_ID: 0.1},
                        "row_evidence": {
                            modal_serve.FRESH_SMOKE_REGEX_CANARY_ROW_ID: {
                                "canary": True,
                                "finish_reasons": {"stop": 128},
                                "finish_reasons_by_draw": ["stop"] * 128,
                            }
                        },
                        "canary_row": {
                            "id": modal_serve.FRESH_SMOKE_REGEX_CANARY_ROW_ID,
                            "letters": "zz w c g",
                            "passed": True,
                        },
                    }
                ],
                "teacher_forced": [],
            }
            with (
                mock.patch.object(modal_serve.os, "chdir"),
                mock.patch.object(modal_serve, "VOLUME_ROOT", root / "volume"),
                mock.patch.object(modal_serve, "resolve_model", side_effect=fake_resolve_model),
                mock.patch.object(modal_serve, "create_fresh_result_root", return_value=root / "run"),
                mock.patch.object(
                    modal_serve, "verify_pinned_fresh_adapter_files", return_value={"path": "pinned", "files": {}}
                ),
                mock.patch.object(
                    modal_serve, "verify_candidate_adapter_file", return_value={"run_name": "winner", "path": "candidate", "files": {}}
                ),
                mock.patch.object(modal_serve, "grid_adapters", return_value=([], 64)),
                mock.patch.object(modal_serve, "vllm_server", side_effect=fake_server),
                mock.patch.object(modal_serve, "run_fresh_smoke_gate", return_value=smoke) as gate,
                mock.patch.object(modal_serve, "verify_fresh_runtime_inputs") as runtime_inputs,
                mock.patch.object(modal_serve, "panel_input") as fresh_input,
                mock.patch.object(modal_serve, "prepare_grid_data") as prepare_data,
                mock.patch.object(modal_serve, "billing_record"),
                mock.patch.object(modal_serve.volume, "commit") as commit,
            ):
                document = modal_serve.evaluate_fresh_smoke_only.local(
                    entries, "smoke-only-test", "commit", "digest", hard_cap_minutes=15.0
                )
            self.assertEqual("fresh-smoke-only", document["kind"])
            self.assertEqual("ok", document["status"])
            self.assertEqual(0, document["exit_code"])
            self.assertFalse(document["fresh_inputs_required"])
            self.assertEqual(smoke, document["smoke"])
            summary_path = root / "run" / "smoke-only-summary.json"
            self.assertTrue(summary_path.is_file())
            written = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(
                {"run_name": "winner", "path": "candidate", "files": {}}, written["adapter_pin"]["candidate"]
            )
            regex_smoke = written["smoke"]["generation"][0]
            self.assertEqual(modal_serve.FRESH_SMOKE_REGEX_CANARY_ROW_ID, regex_smoke["canary_row"]["id"])
            canary_evidence = regex_smoke["row_evidence"][modal_serve.FRESH_SMOKE_REGEX_CANARY_ROW_ID]
            self.assertEqual(["stop"] * 128, canary_evidence["finish_reasons_by_draw"])
            gate.assert_called_once()
            runtime_inputs.assert_not_called()
            fresh_input.assert_not_called()
            prepare_data.assert_not_called()
            commit.assert_called_once()

    def test_smoke_only_remote_failure_writes_a_terminal_status(self):
        entries = self.grid_entries()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            @contextmanager
            def fake_server(*_args, **_kwargs):
                yield "http://127.0.0.1:8123"

            def fake_resolve_model(value):
                if value == "base":
                    return {
                        "kind": "base",
                        "tag": "base",
                        "served_model": modal_serve.BASE_MODEL,
                        "adapter": None,
                        "spec": value,
                    }
                tag = modal_serve.model_tag(Path(value))
                return {
                    "kind": "adapter",
                    "tag": tag,
                    "served_model": tag,
                    "adapter": Path(value),
                    "spec": value,
                }

            with (
                mock.patch.object(modal_serve.os, "chdir"),
                mock.patch.object(modal_serve, "VOLUME_ROOT", root / "volume"),
                mock.patch.object(modal_serve, "resolve_model", side_effect=fake_resolve_model),
                mock.patch.object(modal_serve, "create_fresh_result_root", return_value=root / "run"),
                mock.patch.object(
                    modal_serve, "verify_pinned_fresh_adapter_files", return_value={"path": "pinned", "files": {}}
                ),
                mock.patch.object(
                    modal_serve, "verify_candidate_adapter_file", return_value={"run_name": "winner", "path": "candidate", "files": {}}
                ),
                mock.patch.object(modal_serve, "grid_adapters", return_value=([], 64)),
                mock.patch.object(modal_serve, "vllm_server", side_effect=fake_server),
                mock.patch.object(modal_serve, "run_fresh_smoke_gate", side_effect=RuntimeError("regex compile failed")),
                mock.patch.object(modal_serve, "billing_record"),
                mock.patch.object(modal_serve.volume, "commit"),
            ):
                document = modal_serve.evaluate_fresh_smoke_only.local(
                    entries, "smoke-only-failure", "commit", "digest", hard_cap_minutes=15.0
                )
            self.assertEqual(1, document["exit_code"])
            self.assertEqual("fresh_smoke_only_failed", document["failure"]["reason"])
            self.assertFalse(document["failure"]["fresh_generation_started"])
            self.assertTrue((root / "run" / "smoke-only-failed.json").is_file())

    def test_smoke_only_entrypoint_requires_the_fix_commit_but_no_seal(self):
        document = {"status": "ok", "exit_code": 0, "billed_seconds": 1, "smoke": {"generation": []}}
        with tempfile.TemporaryDirectory() as temporary:
            grid = Path(temporary) / "candidate-grid.json"
            grid.write_text(json.dumps(fresh_candidate_grid_document()), encoding="utf-8")
            with (
                mock.patch.object(modal_serve, "repo_commit", return_value="commit"),
                mock.patch.object(modal_serve, "image_digest", return_value="digest"),
                mock.patch.object(modal_serve, "verify_launch_checkout_contains_required_fix") as ancestry,
                mock.patch.object(modal_serve, "verify_fresh_tree_tracked_clean") as clean_tree,
                mock.patch.object(modal_serve, "prepare_grid_launch") as prepare_launch,
                mock.patch.object(modal_serve, "spawn_capped_function", return_value=object()) as spawn,
                mock.patch.object(modal_serve, "wait_for_detached_call", return_value=document),
                mock.patch.object(modal_serve, "print_fresh_smoke_only_summary"),
            ):
                modal_serve.main.info.raw_f(
                    mode="smoke-only",
                    grid=str(grid),
                    run_name="smoke-test",
                    hard_cap_minutes=15.0,
                    candidate_run_name=FRESH_CANDIDATE_INPUT["run_name"],
                    candidate_adapter_path=FRESH_CANDIDATE_INPUT["adapter_path"],
                    candidate_adapter_sha256=FRESH_CANDIDATE_INPUT["adapter_sha256"],
                    candidate_adapter_config_sha256=FRESH_CANDIDATE_INPUT["adapter_config_sha256"],
                    candidate_data_path=FRESH_CANDIDATE_INPUT["training_data"]["supplied_path"],
                    candidate_data_sha256=FRESH_CANDIDATE_INPUT["training_data"]["sha256"],
                )
        ancestry.assert_called_once_with(modal_serve.REPO_ROOT)
        clean_tree.assert_called_once_with(modal_serve.REPO_ROOT)
        prepare_launch.assert_not_called()
        spawn.assert_called_once()
        spawned_entries = spawn.call_args.args[3]
        spawned_candidate = [entry for entry in spawned_entries if "candidate_identity" in entry]
        self.assertEqual(1, len(spawned_candidate))
        self.assertEqual(FRESH_CANDIDATE_INPUT, spawned_candidate[0]["candidate_identity"])
        self.assertEqual(FRESH_CANDIDATE_INPUT["adapter_path"], spawned_candidate[0]["model"])

    def test_smoke_only_entrypoint_refuses_a_pre_fix_checkout_before_spawn(self):
        grid = FRESH_GRID_PATH
        with (
            mock.patch.object(modal_serve, "repo_commit", return_value="commit"),
            mock.patch.object(modal_serve, "image_digest", return_value="digest"),
            mock.patch.object(
                modal_serve,
                "verify_launch_checkout_contains_required_fix",
                side_effect=RuntimeError("pre-fix checkout"),
            ),
            mock.patch.object(modal_serve, "spawn_capped_function") as spawn,
            self.assertRaisesRegex(RuntimeError, "pre-fix checkout"),
        ):
            modal_serve.main.info.raw_f(
                mode="smoke-only",
                grid=str(grid),
                run_name="smoke-test",
                hard_cap_minutes=15.0,
                candidate_run_name=FRESH_CANDIDATE_INPUT["run_name"],
                candidate_adapter_path=FRESH_CANDIDATE_INPUT["adapter_path"],
                candidate_adapter_sha256=FRESH_CANDIDATE_INPUT["adapter_sha256"],
                candidate_adapter_config_sha256=FRESH_CANDIDATE_INPUT["adapter_config_sha256"],
                candidate_data_path=FRESH_CANDIDATE_INPUT["training_data"]["supplied_path"],
                candidate_data_sha256=FRESH_CANDIDATE_INPUT["training_data"]["sha256"],
            )
        spawn.assert_not_called()


class FreshAuxiliaryTest(unittest.TestCase):
    def test_auxiliary_outputs_run_teacher_forced_once_without_memory_privacy(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fresh = root / "submission" / "fresh" / "eval"
            (fresh / "authorship").mkdir(parents=True)
            scoring_input = fresh / "authorship" / "scoring-input.jsonl"
            scoring_input.write_text('{"id":"row"}\n', encoding="utf-8")
            entries = [
                {
                    "panels": ["fresh-main", "fresh-authorship"],
                    "model": str(modal_serve.PINNED_FRESH_ADAPTER),
                    "options": {"decode": "filter", "prompt_variant": "plain"},
                },
                {
                    "panels": ["fresh-main", "fresh-authorship"],
                    "model": str(modal_serve.PINNED_FRESH_ADAPTER),
                    "options": {"decode": "filter", "prompt_variant": "plain"},
                },
                {
                    "panels": ["fresh-main", "fresh-authorship"],
                    "model": "/mnt/halo/adapters/winner/checkpoint-1",
                    "options": {"decode": "filter", "prompt_variant": "plain"},
                },
                {
                    "panels": ["fresh-main", "fresh-authorship"],
                    "model": "base",
                    "options": {"decode": "filter", "prompt_variant": "instructed"},
                },
                {
                    "panels": ["fresh-main", "fresh-authorship"],
                    "model": "base",
                    "options": {"decode": "regex", "prompt_variant": "instructed"},
                },
            ]
            scoring_calls = []

            def fake_score(*args, **kwargs):
                scoring_calls.append((args, kwargs))
                target = Path(args[1])
                target.mkdir(parents=True, exist_ok=True)
                write_jsonl(target / "teacher-forced-scores.jsonl", [{"id": "row"}])
                (target / "teacher-forced-summary.json").write_text("{}\n", encoding="utf-8")
                return {"rows": 1}

            def fake_identity(spec):
                if spec.get("adapter") is None:
                    return None
                return {
                    "path": str(spec["adapter"]),
                    "tag": spec["tag"],
                    "config_sha256": "c" * 64,
                    "weight_file": "adapter_model.safetensors",
                    "weight_sha256": "b" * 64,
                }

            with (
                mock.patch.object(modal_serve, "workspace_root", return_value=root),
                mock.patch.object(modal_serve, "adapter_identity_for_spec", side_effect=fake_identity),
                mock.patch.object(modal_serve, "score_file", side_effect=fake_score),
            ):
                output = modal_serve.run_fresh_auxiliary_outputs(entries, "http://127.0.0.1:8123", root / "grid", deadline=10**12)
            self.assertEqual(3, len(scoring_calls))
            self.assertEqual({"tail", "candidate", "four-shot-base"}, {row["system"] for row in output["teacher_forced"]})
            self.assertNotIn("memory_privacy", output)
            self.assertTrue(output["ok"])
            self.assertTrue(all(call[1]["deadline"] == 10**12 for call in scoring_calls))
            self.assertFalse((root / "grid" / "auxiliary" / "memory-privacy").exists())
            self.assertTrue((root / "grid" / "auxiliary" / "fresh-auxiliary-status.json").is_file())
            teacher_summary = json.loads(
                (root / "grid" / "auxiliary" / "teacher-forced" / "tail" / "teacher-forced-summary.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual("b" * 64, teacher_summary["adapter"]["weight_sha256"])

    def test_auxiliary_error_or_missing_output_marks_the_grid_status_failed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = {
                "enabled": True,
                "teacher_forced": [{"system": "tail"}, {"system": "candidate"}],
                "errors": [{"kind": "teacher_forced", "system": "four-shot-base", "error": "RuntimeError('boom')"}],
            }
            finalized = modal_serve.finalize_fresh_auxiliary_output(output, root)
            self.assertFalse(finalized["ok"])
            self.assertTrue(any("missing teacher-forced output for four-shot-base" in row for row in finalized["problems"]))
            with mock.patch.object(modal_serve, "billing_record"):
                document = modal_serve.write_grid_run_outputs(
                    root,
                    "run",
                    "commit",
                    "digest",
                    [{"position": 1, "tag": "ok-entry"}],
                    {},
                    0.0,
                    auxiliary=finalized,
                )
            self.assertEqual("failed", document["status"])
            self.assertEqual(1, document["exit_code"])
            self.assertFalse(document["auxiliary"]["ok"])

    def test_grid_status_is_nonzero_for_failed_entries_and_hard_cap_stops(self):
        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(modal_serve, "billing_record"):
            root = Path(temporary)
            failed = modal_serve.write_grid_run_outputs(
                root, "run", "commit", "digest", [{"position": 1, "tag": "bad", "error": "RuntimeError('x')"}], {}, 0.0
            )
            self.assertEqual(1, failed["exit_code"])
            stopped = modal_serve.write_grid_run_outputs(
                root,
                "run",
                "commit",
                "digest",
                [{"position": 1, "tag": "partial"}],
                {},
                0.0,
                stopped={"reason": "hard_time_cap"},
            )
            self.assertEqual(2, stopped["exit_code"])
            self.assertEqual(2, modal_serve.grid_document_exit_code(stopped))

    def test_waiter_reraises_remote_failure_instead_of_swallowing_it(self):
        class FakeCall:
            object_id = "fc-test"

            def get(self, timeout):
                raise modal_serve.modal.exception.RemoteError("remote failed")

        with self.assertRaisesRegex(modal_serve.modal.exception.RemoteError, "remote failed"):
            modal_serve.wait_for_detached_call(FakeCall(), "grid", attempts=1, poll_seconds=0.01)

    def test_grid_entrypoint_exits_nonzero_from_a_failed_status_document(self):
        document = {"entries": [], "failed_entries": ["bad"], "exit_code": 1, "billed_seconds": 1}
        with (
            mock.patch.object(modal_serve, "repo_commit", return_value="commit"),
            mock.patch.object(modal_serve, "image_digest", return_value="digest"),
            mock.patch.object(modal_serve, "prepare_grid_launch", return_value=([], None)),
            mock.patch.object(modal_serve, "spawn_capped_function", return_value=object()),
            mock.patch.object(modal_serve, "wait_for_detached_call", return_value=document),
            mock.patch.object(modal_serve, "print_grid_summary"),
            self.assertRaises(SystemExit) as raised,
        ):
            modal_serve.main.info.raw_f(mode="grid", grid="grid.json", hard_cap_minutes=1.0)
        self.assertEqual(1, raised.exception.code)

    def test_auxiliary_outputs_disabled_without_authorship_panel(self):
        output = modal_serve.run_fresh_auxiliary_outputs(
            [{"panels": ["fresh-main"], "model": "base", "options": {}}], "http://127.0.0.1:8123", Path("/unused")
        )
        self.assertFalse(output["enabled"])
