import json
import tempfile
import unittest
from pathlib import Path

from competition.initials.scripts import modal_serve


class ModalServeTest(unittest.TestCase):
    def test_base_server_command_uses_pinned_revision(self):
        command = modal_serve.vllm_launch_command(8123)
        self.assertEqual("vllm", command[0])
        self.assertEqual(modal_serve.BASE_MODEL, command[2])
        self.assertIn("--revision", command)
        self.assertEqual(modal_serve.BASE_REVISION, command[command.index("--revision") + 1])
        self.assertNotIn("--enable-lora", command)
        self.assertIn("--enable-auto-tool-choice", command)
        self.assertEqual("gemma4", command[command.index("--tool-call-parser") + 1])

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

    def test_parse_panels(self):
        self.assertEqual(["dev", "tm1", "spanish"], modal_serve.parse_panels("dev,tm1,spanish"))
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
        self.assertEqual("adapter", adapter["served_model"])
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
            summary_path.write_text(
                json.dumps({"scores": {"all": scores, "by_wording": {"new": new_scores, "repeated": {"items": 1}}}})
            )
            panel = {"panel": "tm1", "path": Path("/workspace/tm1.jsonl"), "sha256": "abc", "rows": 4}
            parsed = modal_serve.summarize_panel(panel, summary_path)
            self.assertEqual("new", parsed["display_wording"])
            self.assertEqual(3, parsed["by_wording_items"]["new"])
            self.assertAlmostEqual(1 / 3, parsed["metrics"]["new"]["exact_words@3"]["rate"])
            self.assertEqual(0.5, parsed["metrics"]["all"]["exact_words@3"]["rate"])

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
        self.assertIn("arithmetic", text)
        self.assertIn("10.00 points", text)


if __name__ == "__main__":
    unittest.main()
