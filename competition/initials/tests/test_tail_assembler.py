import tempfile
import unittest
from pathlib import Path

from competition.initials.data.tail_assembler import (
    BASE_MODEL,
    BASE_REVISION,
    assemble_tail,
    existing_replay_partitions,
    general_prompt_tokens,
    readback_layout,
    typing_rows,
    validate_answer_rows_match_prompts,
    validate_layout,
    verified_replay_rows,
)
from competition.initials.evaluation.jsonl import (
    canonical_json,
    read_jsonl,
    sha256_file,
    sha256_text,
    write_json,
    write_jsonl,
)


class SmallRenderer:
    def count(self, messages):
        return 20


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
            "model": BASE_MODEL,
            "model_revision": BASE_REVISION,
            "rule_binding": kind == "rule",
            "verification": {"binding": kind == "rule"} if kind == "rule" else {},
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
        verified_rows = read_jsonl(verified_path)
        prompts = []
        for row in verified_rows:
            prompt = {
                "id": row["id"],
                "source": "instruction-replay",
                "messages": [row["messages"][0]],
                "meta": {"prompt_kind": row["meta"]["prompt_kind"]},
            }
            prompts.append(prompt)
            row["meta"]["prompt_sha256"] = sha256_text(canonical_json(prompt))
        write_jsonl(verified_path, verified_rows)
        prompts_path = root / "prompts.jsonl"
        write_jsonl(prompts_path, prompts)
        drops_path = root / "drops.jsonl"
        write_jsonl(drops_path, [])
        manifest_path = root / "answers.manifest.json"
        write_json(
            manifest_path,
            {
                "schema": 1,
                "model": BASE_MODEL,
                "model_revision": BASE_REVISION,
                "input": {"path": str(prompts_path), "rows": len(prompts), "sha256": sha256_file(prompts_path)},
                "outputs": {
                    "answers": {
                        "path": str(verified_path),
                        "rows": len(verified_rows),
                        "sha256": sha256_file(verified_path),
                    },
                    "dropped": {"path": str(drops_path), "rows": 0, "sha256": sha256_file(drops_path)},
                },
            },
        )
        general_path = root / "general.jsonl"
        write_jsonl(general_path, [{"id": "g1", "prompt": "unrelated evaluation text about zinc"}])
        return typing_path, verified_path, existing_path, updates, manifest_path, general_path, prompts_path

    def assemble_small(self, root: Path):
        typing_path, verified_path, existing_path, updates, answer_manifest, general_path, _prompts = (
            self.write_fixture(root)
        )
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
            answer_manifest_path=answer_manifest,
            general_check_path=general_path,
            expected_prompt_sha256=sha256_file(_prompts),
            renderer=SmallRenderer(),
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
            rows, stats = verified_replay_rows(path, rule_cap=10, plain_cap=10, seed=42, renderer=SmallRenderer())
            self.assertEqual([passing["id"], plain["id"]], [row["id"] for row in rows])
            self.assertEqual(1, stats["rule_candidates"])
            self.assertEqual(1, stats["plain_candidates"])
            self.assertEqual(1, stats["rule_check_failed_dropped"])
            self.assertEqual(1, stats["repeated_8gram_dropped"])


    def test_dialogue_and_target_exclusions_remove_rows_before_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dialogues = {("typed-source", "dialogue-1")}
            targets = {"100"}
            typing_path = root / "typing.jsonl"
            excluded_typing = typing_row(0)
            excluded_typing["messages"][-1]["content"] = "100"
            write_jsonl(typing_path, [excluded_typing])
            selected, typing_stats = typing_rows(typing_path, 0, 42, SmallRenderer(), dialogues, targets)
            self.assertEqual([], selected)
            self.assertEqual(1, typing_stats["excluded_rows_dropped"])

            verified_path = root / "verified.jsonl"
            excluded_verified = verified_row(0, "rule")
            excluded_verified["meta"]["source"] = "typed-source"
            excluded_verified["meta"]["dialogue_id"] = "dialogue-1"
            write_jsonl(verified_path, [excluded_verified])
            rows, verified_stats = verified_replay_rows(
                verified_path, rule_cap=1, plain_cap=0, seed=42, renderer=SmallRenderer(),
                dialogue_exclusions=dialogues, target_exclusions=targets
            )
            self.assertEqual([], rows)
            self.assertEqual(1, verified_stats["excluded_rows_dropped"])

            existing_path = root / "existing.jsonl"
            excluded_existing = existing_row(0, 20)
            excluded_existing["messages"][-1]["content"] = "100"
            write_jsonl(existing_path, [excluded_existing])
            long_rows, ordinary_rows, _review, existing_stats = existing_replay_partitions(
                existing_path, 42, {}, SmallRenderer(), dialogues, targets
            )
            self.assertEqual([], long_rows)
            self.assertEqual([], ordinary_rows)
            self.assertEqual(1, existing_stats["excluded_rows_dropped"])

    def test_layout_rejects_wrong_counts(self):
        rows = []
        with self.assertRaises(ValueError):
            readback_layout(rows + [{"id": "x", "messages": [], "meta": {}}])

    def test_existing_replay_removes_any_turn_loops_and_general_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            existing_path = root / "existing.jsonl"
            multi = existing_row(1, 40)
            multi["messages"] = [
                {"role": "user", "content": "first question"},
                {"role": "assistant", "content": " ".join(["loop"] * 30)},
                {"role": "user", "content": "follow up"},
                {"role": "assistant", "content": "clean final answer"},
            ]
            overlap = existing_row(2, 40)
            overlap["messages"][0]["content"] = "alpha beta gamma delta"
            clean = existing_row(3, 40)
            write_jsonl(existing_path, [multi, overlap, clean])
            general = general_prompt_tokens([{"id": "g", "prompt": "alpha beta gamma delta"}])
            long_rows, ordinary_rows, review, stats = existing_replay_partitions(
                existing_path, 42, general, SmallRenderer()
            )
            self.assertEqual([clean["id"]], [row["id"] for row in ordinary_rows])
            self.assertEqual(1, stats["degenerate_loop_removed"])
            self.assertEqual(1, stats["nonfinal_loop_rows_removed"])
            self.assertEqual(1, stats["general_check_overlap_rows_removed"])
            self.assertEqual(1, stats["eligible_rows"])
            self.assertEqual(2, len(review))

    def test_overlength_typing_rows_are_removed_before_deterministic_selection(self):
        class OverRenderer:
            def count(self, messages):
                return 1100 if "overlong" in messages[-1]["content"] else 20

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            typing_path = root / "typing.jsonl"
            rows = [typing_row(index) for index in range(43)]
            rows[0]["messages"][-1]["content"] = "overlong"
            write_jsonl(typing_path, rows)
            selected, stats = typing_rows(typing_path, 42, 42, OverRenderer())
            self.assertEqual(42, len(selected))
            self.assertNotIn(rows[0]["id"], {row["id"] for row in selected})
            self.assertEqual(1, stats["typing_over1024_dropped"])
            self.assertEqual(42, stats["candidates"])

    def test_binding_unknown_and_nonbinding_rule_rows_are_ordered_in_that_sequence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "verified.jsonl"
            rows = []
            for index, binding in enumerate((False, None, True)):
                row = verified_row(index, "rule")
                if binding is None:
                    del row["meta"]["rule_binding"]
                    row["meta"]["verification"] = {"binding": None}
                else:
                    row["meta"]["rule_binding"] = binding
                    row["meta"]["verification"] = {"binding": binding}
                rows.append(row)
            write_jsonl(path, rows)
            selected, stats = verified_replay_rows(path, rule_cap=3, plain_cap=0, seed=42, renderer=SmallRenderer())
            self.assertEqual([rows[2]["id"], rows[1]["id"], rows[0]["id"]], [row["id"] for row in selected])
            self.assertEqual(1, stats["rule_binding_selected"])
            self.assertEqual(1, stats["rule_unknown_binding_selected"])
            self.assertEqual(1, stats["rule_unknown_binding_candidates"])
            self.assertEqual(1, stats["rule_nonbinding_candidates"])
            self.assertEqual(1, stats["unknown_binding_rows"])
            self.assertEqual(1 / 3, stats["rule_binding_share"])

    def test_wrong_base_provenance_is_dropped_even_when_the_answer_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "verified.jsonl"
            row = verified_row(1, "rule")
            row["meta"]["model"] = "wrong-model"
            write_jsonl(path, [row])
            selected, stats = verified_replay_rows(path, rule_cap=1, plain_cap=0, seed=42, renderer=SmallRenderer())
            self.assertEqual([], selected)
            self.assertEqual(1, stats["wrong_base_provenance_dropped"])

    def test_rule_rows_without_a_binding_flag_are_unknown_and_do_not_abort_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "verified.jsonl"
            row = verified_row(1, "rule")
            del row["meta"]["rule_binding"]
            row["meta"]["verification"] = {"binding": None}
            prompt = {
                "id": row["id"],
                "source": "instruction-replay",
                "messages": [row["messages"][0]],
                "meta": {"prompt_kind": "rule"},
            }
            row["meta"]["prompt_sha256"] = sha256_text(canonical_json(prompt))
            prompts_path = root / "prompts.jsonl"
            write_jsonl(prompts_path, [prompt])
            write_jsonl(path, [row])
            validate_answer_rows_match_prompts([row], [], prompts_path)
            selected, stats = verified_replay_rows(path, rule_cap=1, plain_cap=0, seed=42, renderer=SmallRenderer())
            self.assertEqual([row["id"]], [selected_row["id"] for selected_row in selected])
            self.assertEqual(1, stats["unknown_binding_rows"])
            self.assertEqual(1, stats["rule_unknown_binding_candidates"])
            self.assertEqual(1, stats["rule_unknown_binding_selected"])

    def test_invalid_probe_metadata_overrides_a_stale_boolean_binding_flag(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "verified.jsonl"
            row = verified_row(1, "rule")
            row["meta"]["rule_binding"] = True
            row["meta"]["verification"] = {
                "binding": True,
                "rule_free": {"drop_reason": "empty_answer", "passes_rule_checks": False},
            }
            write_jsonl(path, [row])
            selected, stats = verified_replay_rows(path, rule_cap=1, plain_cap=0, seed=42, renderer=SmallRenderer())
            self.assertEqual([row["id"]], [selected_row["id"] for selected_row in selected])
            self.assertEqual(1, stats["unknown_binding_rows"])
            self.assertEqual(0, stats["rule_binding_selected"])
            self.assertEqual(1, stats["rule_unknown_binding_selected"])


if __name__ == "__main__":
    unittest.main()
