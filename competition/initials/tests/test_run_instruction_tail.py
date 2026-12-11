import tempfile
import unittest
from pathlib import Path

from competition.initials.data.tail_assembler import BASE_MODEL, BASE_REVISION
from competition.initials.evaluation.jsonl import (
    canonical_json,
    read_jsonl,
    sha256_file,
    sha256_text,
    write_json,
    write_jsonl,
)
from competition.initials.scripts.run_instruction_tail import run_integrated_tail, validate_tail_outputs


class SmallRenderer:
    def count(self, messages):
        return 20


def typing_row(index):
    return {
        "id": f"type-{index:04d}",
        "messages": [
            {"role": "user", "content": "Conversation so far: (none)\n\nLetters: t t"},
            {"role": "assistant", "content": f"typing target {index}"},
        ],
        "meta": {"split": "train", "letters": "t t", "noise": "clean", "panel": "typing"},
    }


def answer_row(index, kind, binding=False):
    checks = [{"type": "keywords:existence", "keywords": ["lantern"]}] if kind == "rule" else None
    row = {
        "id": f"ir-{kind}-{index:04d}",
        "messages": [
            {"role": "user", "content": f"task {index} with a rule"},
            {"role": "assistant", "content": "A lantern lights the plan."},
        ],
        "meta": {
            "split": "train",
            "panel": "general",
            "distilled": True,
            "prompt_kind": kind,
            "model": BASE_MODEL,
            "model_revision": BASE_REVISION,
            "rule_binding": binding,
            "verification": {"binding": binding} if kind == "rule" else {},
        },
    }
    if checks:
        row["meta"]["checks"] = checks
    return row


def existing_row(index, words):
    return {
        "id": f"existing-{index:04d}",
        "messages": [
            {"role": "user", "content": f"ordinary existing question {index}"},
            {"role": "assistant", "content": " ".join(f"w{position}" for position in range(words))},
        ],
        "meta": {"split": "train", "panel": "general", "distilled": True, "letters": ""},
    }


class IntegratedTailTest(unittest.TestCase):
    def write_fixture(self, root: Path):
        updates = 3
        typing_path = root / "typing.jsonl"
        write_jsonl(typing_path, [typing_row(index) for index in range(updates * 14)])
        answers = [
            answer_row(0, "rule", binding=True),
            answer_row(1, "rule", binding=False),
            answer_row(0, "letter-list"),
            answer_row(1, "letter-list"),
        ]
        del answers[1]["meta"]["rule_binding"]
        answers[1]["meta"]["verification"] = {"binding": None}
        prompts = []
        for row in answers:
            prompt = {
                "id": row["id"],
                "source": "instruction-replay",
                "messages": [row["messages"][0]],
                "meta": {"prompt_kind": row["meta"]["prompt_kind"]},
            }
            prompts.append(prompt)
            row["meta"]["prompt_sha256"] = sha256_text(canonical_json(prompt))
        prompts_path = root / "prompts.jsonl"
        answers_path = root / "answers.jsonl"
        drops_path = root / "drops.jsonl"
        write_jsonl(prompts_path, prompts)
        write_jsonl(answers_path, answers)
        write_jsonl(drops_path, [])
        answer_manifest = root / "answers.manifest.json"
        write_json(
            answer_manifest,
            {
                "schema": 1,
                "model": BASE_MODEL,
                "model_revision": BASE_REVISION,
                "input": {"path": str(prompts_path), "rows": len(prompts), "sha256": sha256_file(prompts_path)},
                "outputs": {
                    "answers": {"path": str(answers_path), "rows": len(answers), "sha256": sha256_file(answers_path)},
                    "dropped": {"path": str(drops_path), "rows": 0, "sha256": sha256_file(drops_path)},
                },
            },
        )
        existing_path = root / "existing.jsonl"
        write_jsonl(
            existing_path,
            [existing_row(index, 410) for index in range(2)] + [existing_row(10 + index, 30) for index in range(4)],
        )
        general_path = root / "general.jsonl"
        write_jsonl(general_path, [{"id": "general-1", "prompt": "zinc algebra meadow unrelated"}])
        recipe = root / "recipe.yaml"
        recipe.write_text("dataset: [/tmp/initials-data/instruction-tail/tail.jsonl]\n", encoding="utf-8")
        adapter = root / "adapter"
        adapter.mkdir()
        (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
        (adapter / "adapter_model.bin").write_bytes(b"test")
        tokenizer = root / "tokenizer"
        tokenizer.mkdir()
        (tokenizer / "tokenizer.json").write_text("{}", encoding="utf-8")
        (tokenizer / "chat_template.jinja").write_text("", encoding="utf-8")
        return {
            "updates": updates,
            "typing": typing_path,
            "answers": answers_path,
            "answer_manifest": answer_manifest,
            "existing": existing_path,
            "general": general_path,
            "recipe": recipe,
            "adapter": adapter,
            "tokenizer": tokenizer,
            "prompts": prompts_path,
        }

    def test_end_to_end_with_mock_answers_and_stubbed_trainer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = self.write_fixture(root)
            calls = []

            def trainer(recipe, adapter):
                calls.append((recipe, adapter))

            receipt = run_integrated_tail(
                fixture["answer_manifest"],
                fixture["answers"],
                fixture["typing"],
                fixture["existing"],
                fixture["general"],
                fixture["tokenizer"],
                root / "tail",
                fixture["recipe"],
                fixture["adapter"],
                sha256_file(fixture["prompts"]),
                expected_typing_sha256=sha256_file(fixture["typing"]),
                expected_existing_replay_sha256=sha256_file(fixture["existing"]),
                expected_answer_sha256=sha256_file(fixture["answers"]),
                expected_answer_rows=4,
                trainer=trainer,
                renderer=SmallRenderer(),
                assembler_options={
                    "updates": fixture["updates"],
                    "rule_cap": 2,
                    "plain_cap": 2,
                    "long_replay_rows": 1,
                },
            )
            self.assertEqual([(fixture["recipe"], fixture["adapter"])], calls)
            rows = read_jsonl(root / "tail" / "tail.jsonl")
            self.assertEqual(48, len(rows))
            self.assertEqual(0, receipt["counts"]["over1024"])
            self.assertTrue(receipt["output_validation"]["layout_valid"])
            self.assertEqual(1, receipt["counts"]["verified_binding_rule_rows"])
            self.assertEqual(1, receipt["counts"]["verified_unknown_binding_rule_rows"])
            self.assertEqual(1, receipt["counts"]["verified_unknown_binding_rows"])
            self.assertTrue((root / "tail" / "tail-run-receipt.json").is_file())
            self.assertIn("tokenizer.json", receipt["inputs"]["tokenizer_files"])
            self.assertIn("adapter_config.json", receipt["inputs"]["initial_adapter_files"])
            validation = validate_tail_outputs(
                {
                    "outputs": receipt["outputs"],
                    "layout": {"valid": True},
                    "counts": {"over1024": 0},
                }
            )
            self.assertTrue(validation["layout_valid"])

    def test_integrated_run_refuses_a_wrong_answer_manifest_before_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = self.write_fixture(root)
            document = (fixture["answer_manifest"]).read_text(encoding="utf-8")
            fixture["answer_manifest"].write_text(document.replace(BASE_REVISION, "0" * 40), encoding="utf-8")
            calls = []
            with self.assertRaisesRegex(ValueError, "pinned base model"):
                run_integrated_tail(
                    fixture["answer_manifest"],
                    fixture["answers"],
                    fixture["typing"],
                    fixture["existing"],
                    fixture["general"],
                    fixture["tokenizer"],
                    root / "tail",
                    fixture["recipe"],
                    fixture["adapter"],
                    sha256_file(fixture["prompts"]),
                    expected_typing_sha256=sha256_file(fixture["typing"]),
                    expected_existing_replay_sha256=sha256_file(fixture["existing"]),
                    expected_answer_rows=4,
                    trainer=lambda recipe, adapter: calls.append((recipe, adapter)),
                    renderer=SmallRenderer(),
                    assembler_options={"updates": fixture["updates"]},
                )
            self.assertEqual([], calls)
            self.assertFalse((root / "tail" / "tail.jsonl").exists())

    def test_integrated_run_checks_the_tail_hash_before_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = self.write_fixture(root)
            calls = []
            with self.assertRaisesRegex(ValueError, "tail sha256 mismatch"):
                run_integrated_tail(
                    fixture["answer_manifest"],
                    fixture["answers"],
                    fixture["typing"],
                    fixture["existing"],
                    fixture["general"],
                    fixture["tokenizer"],
                    root / "tail",
                    fixture["recipe"],
                    fixture["adapter"],
                    sha256_file(fixture["prompts"]),
                    expected_typing_sha256=sha256_file(fixture["typing"]),
                    expected_existing_replay_sha256=sha256_file(fixture["existing"]),
                    expected_answer_sha256=sha256_file(fixture["answers"]),
                    expected_tail_sha256="0" * 64,
                    expected_answer_rows=4,
                    trainer=lambda recipe, adapter: calls.append((recipe, adapter)),
                    renderer=SmallRenderer(),
                    assembler_options={
                        "updates": fixture["updates"],
                        "rule_cap": 2,
                        "plain_cap": 2,
                        "long_replay_rows": 1,
                    },
                )
            self.assertEqual([], calls)
            self.assertTrue((root / "tail" / "tail.jsonl").exists())



if __name__ == "__main__":
    unittest.main()
