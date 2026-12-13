import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from competition.initials.data.build import modal_generated_pin, resolve_generated_source, sha256_file
from competition.initials.evaluation.server import MODEL_REVISION, vllm_command

ROOT = Path(__file__).resolve().parents[3]
INITIALS = ROOT / "competition" / "initials"
PROCESSED = "/tmp/initials-data/processed"
VALID_SHA256 = "a" * 64


class CleanRerunTest(unittest.TestCase):
    def test_train_script_builds_outside_checkout(self):
        text = (INITIALS / "scripts" / "train.sh").read_text(encoding="utf-8")
        self.assertIn("PROCESSED_DIR=/tmp/initials-data/processed", text)
        self.assertIn("PROCESSED_DIR=/tmp/initials-data/processed-v2", text)
        self.assertIn("BUILD_MODULE=competition.initials.data.build_v2", text)
        self.assertIn("BUILD_MODULE=competition.initials.data.build", text)
        self.assertIn('--output "$PROCESSED_DIR"', text)
        self.assertNotIn('"$ROOT/competition/initials/data/processed"', text)

    def test_generated_pin_must_be_complete(self):
        lock = {"generated_replay": {"url": "", "sha256": ""}}
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "general-sd.jsonl"
            with self.assertRaisesRegex(RuntimeError, "not pinned"):
                resolve_generated_source(lock, modal_path=missing)
        with self.assertRaisesRegex(ValueError, "given together"):
            resolve_generated_source(lock, "https://example.invalid/general-sd.jsonl", None, missing)
        with self.assertRaisesRegex(ValueError, "64 lowercase hex"):
            resolve_generated_source(lock, "https://example.invalid/general-sd.jsonl", "A" * 64, missing)

    def test_locked_generated_pin_is_used(self):
        lock = {"generated_replay": {"url": "https://example.invalid/general-sd.jsonl", "sha256": VALID_SHA256}}
        self.assertEqual(
            ("https://example.invalid/general-sd.jsonl", VALID_SHA256),
            resolve_generated_source(lock, modal_path=Path("/missing/general-sd.jsonl")),
        )

    def test_modal_generated_pin_verifies_sidecar_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "general-sd.jsonl"
            payload = b'{"id":"g1"}\n'
            path.write_bytes(payload)
            digest = sha256_file(path)
            manifest = path.with_name("general-sd.manifest.json")
            manifest.write_text(json.dumps({"outputs": {"general-sd": {"sha256": digest}}}), encoding="utf-8")
            self.assertEqual((path.as_uri(), digest), modal_generated_pin(path))
            manifest.write_text(json.dumps({"outputs": {"general-sd": {"sha256": "0" * 64}}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                modal_generated_pin(path)

    def test_main_recipes_use_build_output(self):
        recipes = INITIALS / "recipes"
        for name in ("initials.yaml", "initials-lr1.yaml", "initials-attn.yaml"):
            with self.subTest(name=name):
                recipe = yaml.safe_load((recipes / name).read_text(encoding="utf-8"))
                self.assertEqual(
                    [f"{PROCESSED}/train.jsonl", f"{PROCESSED}/general-sd.jsonl"],
                    recipe["dataset"],
                )
        split_cases = {
            "pilot-sd-a.yaml": "general-sd-pilot20.jsonl",
            "pilot-sd-b.yaml": "general-sd-pilot20.jsonl",
            "pilot-sd-b5.yaml": "general-sd-pilot5.jsonl",
        }
        for name, split in split_cases.items():
            with self.subTest(name=name):
                recipe = yaml.safe_load((recipes / name).read_text(encoding="utf-8"))
                self.assertEqual([f"{PROCESSED}/pilot-5k.jsonl", f"{PROCESSED}/{split}"], recipe["dataset"])

    def test_volume_only_recipes_are_marked_experimental(self):
        recipes = INITIALS / "recipes"
        for name in ("initials-r20.yaml", "initials-vr.yaml"):
            text = (recipes / name).read_text(encoding="utf-8")
            self.assertIn("Experiment-only", text)
            self.assertIn("not part of the clean rerun", text)

    def test_server_command_pins_model_and_tokenizer(self):
        with patch("competition.initials.evaluation.server.shutil.which", return_value="/usr/bin/vllm"):
            command, served = vllm_command("nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16", None, 8123)
        self.assertEqual("nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16", served)
        self.assertEqual(MODEL_REVISION, command[command.index("--revision") + 1])
        self.assertEqual(MODEL_REVISION, command[command.index("--tokenizer-revision") + 1])

    def test_adapter_server_command_pins_base_and_tokenizer(self):
        with tempfile.TemporaryDirectory() as directory:
            adapter = Path(directory)
            (adapter / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16"}),
                encoding="utf-8",
            )
            with patch("competition.initials.evaluation.server.shutil.which", return_value="/usr/bin/vllm"):
                command, served = vllm_command(str(adapter), None, 8123)
        self.assertEqual("initials", served)
        self.assertEqual(MODEL_REVISION, command[command.index("--revision") + 1])
        self.assertEqual(MODEL_REVISION, command[command.index("--tokenizer-revision") + 1])

    def test_license_entries_and_generated_pin_shape(self):
        lock = json.loads((INITIALS / "data" / "sources.lock").read_text(encoding="utf-8"))
        nemotron = lock["sources"]["nemotron-tokenizer"]
        self.assertEqual("OpenMDW-1.1", nemotron["license"])
        self.assertIn("openmdw-1.1", nemotron["license_finding"])
        self.assertEqual("MIT", lock["sources"]["multiwoz22"]["license"])
        self.assertEqual("MIT", lock["sources"]["abcd"]["license"])
        self.assertEqual("MIT", lock["sources"]["star"]["license"])
        self.assertEqual(2, len(lock["sources"]["abcd"]["files"]))
        self.assertEqual(2, len(lock["sources"]["star"]["files"]))
        pin = lock["generated_replay"]
        self.assertEqual(bool(pin["url"]), bool(pin["sha256"]))
        if not pin["url"]:
            self.assertEqual("pending-publication", pin["status"])

    def test_attribution_carries_model_notices(self):
        text = (INITIALS / "data" / "attribution.md").read_text(encoding="utf-8")
        self.assertIn("OpenMDW License Agreement, version 1.1", text)
        self.assertIn("Google Gemma 4", text)
        self.assertIn("Apache License, Version 2.0", text)
        self.assertIn("**MultiWOZ 2.2**, MIT", text)

    def test_submission_fields_and_eval_paths(self):
        submission = yaml.safe_load((ROOT / "competition" / "submission.yaml").read_text(encoding="utf-8"))
        self.assertEqual("ft-nemotron", submission["track"])
        self.assertEqual("exact_words@3 equal-weighted across the six frozen panels", submission["result"]["metric"])
        self.assertEqual(59.15, submission["result"]["value"])
        self.assertEqual(0.78, submission["result"]["baseline"])
        self.assertEqual("nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16", submission["extra"]["model"])
        tail_recipe = "competition/initials/recipes/initials-v3-instruction-tail.yaml"
        self.assertEqual(tail_recipe, submission["finetune"]["recipe"])
        self.assertEqual(tail_recipe, submission["run"]["config"])
        self.assertEqual("competition/initials/recipes/initials-v3.yaml", submission["extra"]["first_stage_recipe"])
        self.assertEqual("checkpoint-1024", submission["extra"]["repair_checkpoint"])
        train_command = "bash submission/reproduce.sh"
        self.assertEqual(train_command, submission["finetune"]["command"])
        self.assertEqual(train_command, submission["run"]["command"])
        self.assertEqual(
            "bash submission/eval_public.sh MODEL_OR_ADAPTER SEED", submission["finetune"]["eval_command"]
        )
        self.assertTrue(submission["builds_on"])
        self.assertFalse(submission["final_review"])
        self.assertIn("vLLM: nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16", submission["finetune"]["generated_with"])
        self.assertIn("OpenAI: text-davinci-002", submission["finetune"]["generated_with"])
        self.assertIn("Ollama: llama4:maverick", submission["finetune"]["generated_with"])

        eval_text = (ROOT / "submission" / "eval_public.sh").read_text(encoding="utf-8")
        self.assertIn("PUBLIC_ADAPTER_REPO", eval_text)
        self.assertIn("PUBLIC_ADAPTER_REVISION", eval_text)
        self.assertIn("PROMPT_VARIANT", eval_text)
        self.assertIn("instructed", eval_text)
        self.assertIn("frozen", eval_text)
        self.assertIn("--prompt-variant", eval_text)
        self.assertIn("--seed", eval_text)
        self.assertIn("MODEL_OR_ADAPTER", eval_text)
        self.assertIn("aggregate-summary.json", eval_text)
        self.assertIn("equal-weight aggregates", eval_text)
        self.assertIn("ALL-EQUAL-WEIGHT", eval_text)
        self.assertNotIn("HEADLINE-EQUAL-WEIGHT", eval_text)
        self.assertIn("--tool-call-parser gemma4", eval_text)
        self.assertIn("PYTHON_BIN=${PYTHON_BIN:-python3}", eval_text)
        self.assertIn("40-character lowercase immutable public adapter commit", eval_text)

        reproduce_text = (ROOT / "submission" / "reproduce.sh").read_text(encoding="utf-8")
        self.assertIn("__PUBLIC_DATASET_REVISION__", reproduce_text)
        self.assertNotIn("INITIALS_DATA_REVISION:-main", reproduce_text)
        self.assertIn('REPLAY_URL="$DATA_BASE_URL/replay/general-sd.jsonl"', reproduce_text)
        self.assertIn("not a branch or tag", reproduce_text)
        self.assertIn("^[0-9a-f]{40}$", reproduce_text)
        self.assertIn("PYTHON_BIN=${PYTHON_BIN:-python3}", reproduce_text)
        self.assertIn("STAGE3_ENABLED=${INITIALS_STAGE3:-0}", reproduce_text)
        self.assertIn("--stage3-recipe", reproduce_text)
        self.assertIn("INITIALS_STAGE3_DATA_SHA256", reproduce_text)
        self.assertIn("stage3-config", reproduce_text)
        self.assertIn("CHAIN_PREPARE_ONLY=${INITIALS_CHAIN_PREPARE_ONLY:-0}", reproduce_text)
        self.assertIn("CHAIN_COMMAND+=(--prepare-only)", reproduce_text)
        self.assertIn("chain_prepare_only=1; stopping before training", reproduce_text)
        chain_lines = reproduce_text.splitlines()
        stage3_guard = next(line for line in chain_lines if line.strip() == 'if [ "$STAGE3_ENABLED" = 1 ]; then')
        self.assertEqual('if [ "$STAGE3_ENABLED" = 1 ]; then', stage3_guard.strip())
        stage3_append = '  CHAIN_COMMAND+=(--stage3-recipe "$STAGE3_RECIPE")'
        stage3_index = chain_lines.index(stage3_append)
        execute_index = chain_lines.index('"${CHAIN_COMMAND[@]}"')
        self.assertLess(stage3_index, execute_index)
        self.assertEqual("fi", chain_lines[stage3_index + 1])
        tail_hash_index = next(
            index for index, line in enumerate(chain_lines) if "reproduced_checkpoint1024_weight_sha256" in line
        )
        stage3_report_index = next(
            index
            for index, line in enumerate(chain_lines)
            if line.strip() == 'if [ "$STAGE3_ENABLED" = 1 ]; then' and index > execute_index
        )
        self.assertLess(tail_hash_index, stage3_report_index)

        self.assertIn("decoder_extra_letter_feature", submission["extra"])
        self.assertIn("not shipped; saved-pool replay only", submission["extra"]["decoder_extra_letter_feature"])
        self.assertNotIn("Round-19", submission["extra"]["decoder_extra_letter_feature"])
        self.assertIn("[PENDING_TRAINING_RESULT: final artifact selection", submission["notes"])


if __name__ == "__main__":
    unittest.main()
