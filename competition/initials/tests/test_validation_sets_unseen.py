import json
import tempfile
import unittest
from pathlib import Path

from competition.initials.common.letters import letters_for
from competition.initials.data.build import sha256_file, write_rows
from competition.initials.data.build_v2 import V2Seed
from competition.initials.data.contamination import normalize_words
from competition.initials.data.exclusions import dialogue_key
from competition.initials.data.validation_sets_unseen import (
    TrainOverlap,
    collect_unseen_candidate_groups,
    load_train_overlap,
    select_gate_block,
    select_open_panel,
    validate_written_validation_rows,
    validation_rows_for_panel,
    verify_cross_set_dialogue_disjointness,
    verify_nested_gate_bytes,
    verify_unseen_rows,
)


def target_with_words(count):
    return " ".join(f"word{index}" for index in range(count))


def row(source, dialogue_id, turn_index, target, history=(("A", "Earlier context."),), letters=None):
    return V2Seed(
        source=source,
        license_name="CC0-1.0",
        group=f"{source}-{dialogue_id}",
        split="train",
        scenario_group=f"{source}:scenario",
        dialogue_id=dialogue_id,
        turn_index=turn_index,
        target=target,
        history=tuple(history),
        letters=letters_for(target) if letters is None else letters,
        speaker_role="user" if source in {"taskmaster2", "multiwoz22"} else "speaker1",
    )


def train_overlap(dialogues=frozenset(), targets=frozenset()):
    return TrainOverlap(Path("train.jsonl"), "0" * 64, 0, frozenset(dialogues), frozenset(targets))


class ValidationSetsUnseenTest(unittest.TestCase):
    def test_unseen_candidate_collection_filters_dialogue_target_and_first_build(self):
        first_key = ("personachat", "first-build")
        parent_key = ("personachat", "parent-dialogue")
        overlap = train_overlap({parent_key}, {normalize_words("target seen by parent")})
        pools = {
            "personachat": [
                row("personachat", "keep", 1, "a fresh answer"),
                row("personachat", "first-build", 1, "another fresh answer"),
                row("personachat", "parent-dialogue", 1, "dialogue overlap answer"),
                row("personachat", "target-overlap", 1, "target seen by parent"),
                row("personachat", "empty", 1, "empty context answer", history=()),
            ]
        }
        groups, stats = collect_unseen_candidate_groups(pools, set(), {first_key}, overlap, set())
        self.assertEqual(sorted(groups), [("personachat", "keep")])
        self.assertEqual(stats["rows_skipped_first_build_dialogue"], 1)
        self.assertEqual(stats["rows_skipped_parent_train_dialogue"], 1)
        self.assertEqual(stats["rows_rejected_parent_train_target"], 1)
        self.assertEqual(stats["rejections_by_reason"], {"empty_context": 1})
        self.assertEqual(stats["rows_eligible"], 1)

    def test_gate_selection_fills_aac_shortfall_with_everyday_rows(self):
        groups = {}

        def add(source, length, count, prefix):
            for index in range(count):
                dialogue_id = f"{prefix}-{length}-{index}"
                seed_row = row(source, dialogue_id, 1, target_with_words(length))
                groups[dialogue_key(source, dialogue_id)] = [seed_row]

        for length, aac_count, everyday_count, service_count in (
            (2, 5, 33, 37),
            (5, 5, 70, 75),
            (12, 5, 32, 38),
        ):
            add("aac-turk", length, aac_count, "aac")
            add("soda", length, everyday_count, "everyday")
            add("taskmaster2", length, service_count, "service")

        selected, stats = select_gate_block(groups, 42, "gate300u", set())
        self.assertEqual(len(selected), 300)
        self.assertEqual(stats["shortfall"], 0)
        lengths = {item["length_bucket"]: item for item in stats["lengths"]}
        self.assertEqual(lengths["1-3"]["rows"], 75)
        self.assertEqual(lengths["4-9"]["rows"], 150)
        self.assertEqual(lengths["10-25"]["rows"], 75)
        self.assertEqual(sum(item["aac_rows"] for item in lengths.values()), 15)
        self.assertEqual(sum(item["everyday_rows"] for item in lengths.values()), 135)
        self.assertEqual(sum(item["service_rows"] for item in lengths.values()), 150)
        self.assertTrue(all(item["aac_everyday_rows"] == item["aac_everyday_target"] for item in lengths.values()))

    def test_open_panel_returns_shortfall_instead_of_backfilling_other_domains(self):
        groups = {
            ("soda", "d1"): [row("soda", "d1", 1, "one two")],
            ("soda", "d2"): [row("soda", "d2", 1, "three four")],
        }
        selected, stats = select_open_panel(groups, 42, "val-everyday-u", "aac-everyday", 1, 25, 5, set())
        self.assertEqual(len(selected), 2)
        self.assertEqual(stats["requested_rows"], 5)
        self.assertEqual(stats["shortfall"], 3)

    def test_verify_unseen_rows_rejects_parent_dialogue_and_target_overlap(self):
        clean = validation_rows_for_panel([row("soda", "clean", 1, "fresh target")], "gate300u")
        overlap = train_overlap(targets=frozenset())
        result = verify_unseen_rows({"gate300u": clean}, overlap, set())
        self.assertEqual(result["gate300u"]["rows_sharing_parent_train_dialogue"], 0)
        self.assertEqual(result["gate300u"]["rows_sharing_parent_train_normalized_target"], 0)

        bad_overlap = train_overlap({("soda", "clean")}, {normalize_words("fresh target")})
        with self.assertRaises(RuntimeError):
            verify_unseen_rows({"gate300u": clean}, bad_overlap, set())

    def test_nested_gate_dialogue_rule_checks_only_the_additional_block(self):
        first = validation_rows_for_panel([row("soda", "gate-first", 1, "first target")], "gate300u")
        extra = validation_rows_for_panel([row("taskmaster2", "gate-extra", 1, "extra target")], "gate600u")
        rows_by_set = {
            "gate300u": first,
            "gate600u": [*first, *extra],
            "val-everyday-u": [],
            "val-long-u": [],
            "val-short-u": [],
        }
        result = verify_cross_set_dialogue_disjointness(rows_by_set)
        self.assertEqual(result["gate600u"]["overlapping_dialogues"], 0)

        rows_by_set["val-short-u"] = validation_rows_for_panel(
            [row("personachat", "gate-extra", 1, "other target")], "val-short-u"
        )
        rows_by_set["val-short-u"][0]["meta"]["source"] = "taskmaster2"
        with self.assertRaises(RuntimeError):
            verify_cross_set_dialogue_disjointness(rows_by_set)

    def test_written_rows_are_valid_and_nested_gate_bytes_match(self):
        first = validation_rows_for_panel([row("soda", "gate-first", 1, "first target")], "gate300u")
        extra = validation_rows_for_panel([row("taskmaster2", "gate-extra", 1, "extra target")], "gate600u")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            write_rows(output / "gate300u.jsonl", first)
            write_rows(output / "gate600u.jsonl", [*first, *extra])
            self.assertEqual(validate_written_validation_rows(output / "gate300u.jsonl"), 1)
            self.assertEqual(validate_written_validation_rows(output / "gate600u.jsonl"), 2)
            verify_nested_gate_bytes(output)
            write_rows(output / "gate600u.jsonl", [*extra, *first])
            with self.assertRaises(RuntimeError):
                verify_nested_gate_bytes(output)

    def test_train_overlap_loader_reads_dialogues_targets_and_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            payload = {
                "id": "train-row",
                "messages": [
                    {"role": "user", "content": "context"},
                    {"role": "assistant", "content": "Parent Target!"},
                ],
                "meta": {"source": "soda", "dialogue_id": "dialogue"},
            }
            path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
            overlap = load_train_overlap(path, sha256_file(path))
        self.assertEqual(overlap.rows, 1)
        self.assertIn(("soda", "dialogue"), overlap.dialogues)
        self.assertIn(normalize_words("Parent Target!"), overlap.normalized_targets)


if __name__ == "__main__":
    unittest.main()
