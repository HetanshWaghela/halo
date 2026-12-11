import json
import tempfile
import unittest
from pathlib import Path

from competition.initials.data.contamination import normalize_words
from competition.initials.data.typing_rows import make_rows

FORMS = ("clean", "slots", "keyboard", "skipped", "doubled")


def typing_row(row_id, form, dialogue_id, target):
    return {
        "id": row_id,
        "messages": [
            {"role": "user", "content": "Conversation so far:\nA: context\n\nLetters: x"},
            {"role": "assistant", "content": target},
        ],
        "meta": {"noise": form, "source": "test", "dialogue_id": dialogue_id},
    }


class TypingRowsTest(unittest.TestCase):
    def test_sampler_excludes_dialogues_and_normalized_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for form in FORMS:
                for index in range(8):
                    row_id = f"{form}-t{index:02d}"
                    dialogue_id = f"dialogue-{form}-{index}"
                    if index % 2 == 0:
                        target = f"long {form} {index} alpha beta gamma delta epsilon zeta eta theta iota kappa"
                    else:
                        target = f"short {form} row {index}"
                    if form == "slots" and index == 1:
                        target = "Héllo,   WORLD!"
                    rows.append(typing_row(row_id, form, dialogue_id, target))

            train = root / "train.jsonl"
            train.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            v3_manifest = root / "v3.manifest.json"
            v3_manifest.write_text(json.dumps({"input_form_counts": {form: 100 for form in FORMS}}), encoding="utf-8")
            dialogue_exclusions = root / "dialogues.txt"
            dialogue_exclusions.write_text("# source\tdialogue_id\ntest\tdialogue-clean-0\n", encoding="utf-8")
            target_exclusions = root / "targets.txt"
            target_exclusions.write_text(normalize_words("Héllo,   WORLD!") + "\n", encoding="utf-8")
            output = root / "typing.jsonl"
            manifest_path = root / "typing.manifest.json"

            manifest = make_rows(
                train,
                v3_manifest,
                dialogue_exclusions,
                target_exclusions,
                output,
                manifest_path,
                rows=10,
                seed=7,
            )

            emitted = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(10, manifest["rows_written"])
            self.assertEqual(10, len(emitted))
            self.assertEqual(5, manifest["output_long_rows"])
            self.assertEqual({form: 2 for form in sorted(FORMS)}, manifest["output_input_form_counts"])
            self.assertEqual(1, manifest["excluded_dialogue_rows_in_input"])
            self.assertEqual(1, manifest["excluded_target_rows_in_input"])
            self.assertEqual(2, manifest["excluded_either_rows_in_input"])
            self.assertEqual(0, manifest["excluded_dialogue_rows_in_output"])
            self.assertEqual(0, manifest["excluded_target_rows_in_output"])
            self.assertNotIn("clean-t00", {row["id"] for row in emitted})
            self.assertNotIn("slots-t01", {row["id"] for row in emitted})
            self.assertEqual(manifest, json.loads(manifest_path.read_text(encoding="utf-8")))


if __name__ == "__main__":
    unittest.main()
