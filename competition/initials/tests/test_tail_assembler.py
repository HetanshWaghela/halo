import tempfile
import unittest
from pathlib import Path

from competition.initials.data.tail_assembler import (
    assemble_tail,
    readback_layout,
    validate_layout,
    verified_replay_rows,
)
from competition.initials.evaluation.jsonl import read_jsonl, write_jsonl


def typing_row(index):
    target = f"typing target {index}"
    return {
        "id": f"type-{index:04d}",
        "messages": [
            {"role": "user", "content": "Conversation so far: (none)\n\nLetters: t t"},
            {"role": "assistant", "content": target},
        ],
        "meta": {"split": "train", "letters": "t t", "noise": "clean", "panel": "typing"},
    }


def verified_row(index, kind):
    checks = [{"type": "keywords:existence", "keywords": ["lantern"]}] if kind == "rule" else None
    row = {
        "id": f"verified-{kind}-{index:04d}",
        "messages": [
            {"role": "user", "content": f"prompt {index}"},
            {"role": "assistant", "content": f"A lantern answer {index}."},
        ],
        "meta": {
            "split": "train",
            "panel": "general",
            "distilled": True,
            "prompt_kind": kind,
            "letters": "",
        },
    }
    if checks:
        row["meta"]["checks"] = checks
    return row


def existing_row(index, words):
    answer = " ".join(f"w{position}" for position in range(words))
    return {
        "id": f"existing-{index:04d}",
        "messages": [
            {"role": "user", "content": "ordinary question"},
            {"role": "assistant", "content": answer},
        ],
        "meta": {"split": "train", "panel": "general", "distilled": True, "letters": ""},
    }


def loop_row(index):
    row = existing_row(index, 10)
    row["id"] = f"loop-{index:04d}"
    row["messages"][-1]["content"] = " ".join(["same"] * 30)
    return row


class TailAssemblerTest(unittest.TestCase):
    def write_fixture(self, root: Path):
        updates = 3
        typing_path = root / "typing.jsonl"
        verified_path = root / "verified.jsonl"
        existing_path = root / "existing.jsonl"
        write_jsonl(typing_path, [typing_row(index) for index in range(updates * 14)])
        write_jsonl(
            verified_path,
            [verified_row(index, "rule") for index in range(2)]
            + [verified_row(index, "letter-list") for index in range(2)],
        )
        existing = [existing_row(index, 410) for index in range(2)]
        existing += [existing_row(10 + index, 20) for index in range(4)]
        existing.append(loop_row(99))
        write_jsonl(existing_path, existing)
        return typing_path, verified_path, existing_path, updates

    def assemble_small(self, root: Path):
        typing_path, verified_path, existing_path, updates = self.write_fixture(root)
        return assemble_tail(
            typing_path,
            verified_path,
            existing_path,
            root / "tail",
            seed=42,
            updates=updates,
            typing_per_update=14,
            replay_per_update=2,
            microbatch_size=8,
            accumulation_microbatches=2,
            rule_cap=2,
            plain_cap=2,
            long_replay_rows=1,
        )

    def test_counts_layout_and_readback_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = self.assemble_small(root)
            rows = read_jsonl(root / "tail" / "tail.jsonl")
            self.assertEqual(48, len(rows))
            self.assertEqual(42, manifest["counts"]["typing_rows"])
            self.assertEqual(6, manifest["counts"]["replay_rows"])
            self.assertEqual(2, manifest["counts"]["verified_rule_rows"])
            self.assertEqual(2, manifest["counts"]["verified_plain_rows"])
            self.assertEqual(1, manifest["counts"]["existing_long_rows"])
            self.assertEqual(1, manifest["counts"]["existing_ordinary_rows"])
            self.assertEqual(1, manifest["counts"]["degenerate_loop_rows_removed"])
            self.assertTrue(manifest["layout"]["valid"])
            self.assertEqual(3, manifest["layout"]["updates"])

            readback = readback_layout(rows)
            self.assertEqual(3, len(readback))
            for update in readback:
                first, second = update["microbatches"]
                self.assertEqual({"typing": 8, "replay": 0}, {"typing": first["typing"], "replay": first["replay"]})
                self.assertEqual({"typing": 6, "replay": 2}, {"typing": second["typing"], "replay": second["replay"]})
            first_ids = [str(row["id"]) for row in rows[:16]]
            self.assertEqual(
                first_ids,
                readback[0]["microbatches"][0]["ids"] + readback[0]["microbatches"][1]["ids"],
            )
            self.assertEqual(first_ids[:8], readback[0]["microbatches"][0]["ids"])
            self.assertEqual(first_ids[8:], readback[0]["microbatches"][1]["ids"])
            validation = validate_layout(rows)
            self.assertTrue(validation["valid"])
            self.assertEqual(readback[0]["microbatches"][0]["ids"], validation["first_update_ids"][0])

    def test_assembly_is_deterministic_and_loop_review_is_written(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            self.assemble_small(Path(first))
            self.assemble_small(Path(second))
            for name in ("tail.jsonl", "tail-replay.jsonl", "tail-loop-review.jsonl"):
                self.assertEqual(
                    (Path(first) / "tail" / name).read_bytes(), (Path(second) / "tail" / name).read_bytes()
                )
            review = read_jsonl(Path(first) / "tail" / "tail-loop-review.jsonl")
            self.assertEqual(1, len(review))
            self.assertEqual("loop-0099", review[0]["id"])
            self.assertIn("8-gram", review[0]["reason"])
            self.assertNotIn(
                "same same same", read_jsonl(Path(first) / "tail" / "tail.jsonl")[-1]["messages"][-1]["content"]
            )

    def test_verified_rows_are_rechecked_before_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "verified.jsonl"
            passing = verified_row(0, "rule")
            failing = verified_row(1, "rule")
            failing["messages"][-1]["content"] = "No required word appears here."
            looping = verified_row(2, "rule")
            looping["messages"][-1]["content"] = " ".join(["lantern"] * 24)
            plain = verified_row(0, "letter-list")
            write_jsonl(path, [passing, failing, looping, plain])
            rows, stats = verified_replay_rows(path, rule_cap=10, plain_cap=10, seed=42)
            self.assertEqual([passing["id"], plain["id"]], [row["id"] for row in rows])
            self.assertEqual(1, stats["rule_candidates"])
            self.assertEqual(1, stats["plain_candidates"])
            self.assertEqual(1, stats["rule_check_failed_dropped"])
            self.assertEqual(1, stats["repeated_8gram_dropped"])

    def test_layout_rejects_wrong_counts(self):
        rows = []
        with self.assertRaises(ValueError):
            readback_layout(rows + [{"id": "x", "messages": [], "meta": {}}])


if __name__ == "__main__":
    unittest.main()
