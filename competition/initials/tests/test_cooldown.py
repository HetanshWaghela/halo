import json
import tempfile
import unittest
from pathlib import Path

from competition.initials.data.cooldown import build_cooldown_mix, interleave
from competition.initials.evaluation.jsonl import read_jsonl, write_jsonl


def typing_row(index, noise="clean", split="train"):
    return {
        "id": f"typing-{index:03d}",
        "messages": [
            {"role": "user", "content": f"Conversation so far: (none)\n\nLetters: a b {index}"},
            {"role": "assistant", "content": f"sentence {index}"},
        ],
        "meta": {"noise": noise, "split": split, "panel": "train", "letters": "a b"},
    }


def replay_row(index, split="train"):
    return {
        "id": f"replay-{index:03d}",
        "messages": [
            {"role": "user", "content": f"question {index}"},
            {"role": "assistant", "content": f"answer {index}"},
        ],
        "meta": {"noise": "clean", "split": split, "panel": "general", "distilled": True},
    }


class CooldownMixTest(unittest.TestCase):
    def write_inputs(self, root, typing_rows, replay_rows):
        train = root / "train.jsonl"
        replay = root / "general-sd.jsonl"
        write_jsonl(train, typing_rows)
        write_jsonl(replay, replay_rows)
        return train, replay

    def test_selects_clean_rows_and_interleaves_replay_first(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [typing_row(index) for index in range(8)]
            rows += [typing_row(100, noise="neighbour"), typing_row(101, split="dev")]
            replay_rows = [replay_row(index) for index in range(8)] + [replay_row(100, split="dev")]
            train, replay = self.write_inputs(root, rows, replay_rows)
            output = root / "cooldown-mix.jsonl"

            result = build_cooldown_mix(train, replay, output, rows_per_class=3, seed=42)

            mixed = read_jsonl(output)
            self.assertEqual(6, len(mixed))
            self.assertEqual(
                ["replay", "typing"] * 3,
                ["replay" if row["id"].startswith("replay-") else "typing" for row in mixed],
            )
            self.assertNotIn("typing-100", {row["id"] for row in mixed})
            self.assertNotIn("typing-101", {row["id"] for row in mixed})
            self.assertNotIn("replay-100", {row["id"] for row in mixed})
            self.assertEqual(8, result["selection"]["typing_candidates"])
            self.assertEqual(8, result["selection"]["replay_candidates"])
            self.assertEqual(6, result["output"]["rows"])
            self.assertTrue(result["manifest"].is_file())

    def test_ratio_interleaving_places_one_replay_before_each_typing_block(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [typing_row(index) for index in range(8)]
            replay_rows = [replay_row(index) for index in range(8)]
            train, replay = self.write_inputs(root, rows, replay_rows)
            output = root / "cooldown-ratio.jsonl"

            result = build_cooldown_mix(train, replay, output, rows_per_class=2, seed=42, typing_rows_per_replay=3)

            mixed = read_jsonl(output)
            kinds = ["replay" if row["id"].startswith("replay-") else "typing" for row in mixed]
            self.assertEqual(["replay", "typing", "typing", "typing"] * 2, kinds)
            self.assertEqual(8, len(mixed))
            self.assertEqual(3, result["typing_rows_per_replay"])
            self.assertEqual(2, result["replay_rows_requested"])
            self.assertEqual(6, result["typing_rows_requested"])
            self.assertEqual("replay,typing,typing,typing", result["selection"]["interleaving"])

    def test_selection_is_deterministic_under_input_permutation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [typing_row(index) for index in range(20)]
            replay_rows = [replay_row(index) for index in range(20)]
            train, replay = self.write_inputs(root, rows, replay_rows)
            first = root / "first.jsonl"
            second = root / "second.jsonl"
            build_cooldown_mix(train, replay, first, rows_per_class=4, seed=42)

            reversed_train = root / "train-reversed.jsonl"
            reversed_replay = root / "general-reversed.jsonl"
            write_jsonl(reversed_train, list(reversed(rows)))
            write_jsonl(reversed_replay, list(reversed(replay_rows)))
            build_cooldown_mix(reversed_train, reversed_replay, second, rows_per_class=4, seed=42)

            self.assertEqual(first.read_bytes(), second.read_bytes())

    def test_repeated_build_is_byte_identical(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, replay = self.write_inputs(root, [typing_row(1)], [replay_row(1)])
            output = root / "cooldown-mix.jsonl"
            build_cooldown_mix(train, replay, output, rows_per_class=1, seed=42)
            output_bytes = output.read_bytes()
            manifest_bytes = output.with_suffix(".manifest.json").read_bytes()
            build_cooldown_mix(train, replay, output, rows_per_class=1, seed=42)
            self.assertEqual(output_bytes, output.read_bytes())
            self.assertEqual(manifest_bytes, output.with_suffix(".manifest.json").read_bytes())

    def test_manifest_records_input_and_output_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, replay = self.write_inputs(root, [typing_row(1)], [replay_row(1)])
            output = root / "cooldown-mix.jsonl"
            result = build_cooldown_mix(train, replay, output, rows_per_class=1, seed=42)
            manifest = json.loads(result["manifest"].read_text(encoding="utf-8"))
            self.assertEqual(result["output"]["sha256"], manifest["output"]["sha256"])
            self.assertEqual(64, len(manifest["inputs"]["train"]["sha256"]))
            self.assertEqual("replay,typing", manifest["selection"]["interleaving"])

    def test_rejects_duplicate_ids_and_short_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, replay = self.write_inputs(root, [typing_row(1), typing_row(1)], [replay_row(1), replay_row(2)])
            with self.assertRaisesRegex(ValueError, "duplicate row id"):
                build_cooldown_mix(train, replay, root / "out.jsonl", rows_per_class=1, seed=42)

            train, replay = self.write_inputs(root, [typing_row(1)], [replay_row(1), replay_row(2)])
            with self.assertRaisesRegex(ValueError, "fewer than the requested"):
                build_cooldown_mix(train, replay, root / "out.jsonl", rows_per_class=2, seed=42)

            shared_typing = typing_row(3)
            shared_replay = replay_row(3)
            shared_typing["id"] = shared_replay["id"] = "shared"
            train, replay = self.write_inputs(root, [shared_typing], [shared_replay])
            with self.assertRaisesRegex(ValueError, "share a row id"):
                build_cooldown_mix(train, replay, root / "out.jsonl", rows_per_class=1, seed=42)

    def test_interleave_validates_ratio_lengths(self):
        with self.assertRaisesRegex(ValueError, "times typing_rows_per_replay"):
            interleave([replay_row(1)], [])
        with self.assertRaisesRegex(ValueError, "positive"):
            interleave([replay_row(1)], [typing_row(1)], 0)


if __name__ == "__main__":
    unittest.main()
