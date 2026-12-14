import json
import tempfile
import unittest
from pathlib import Path

from competition.initials.common.letters import letters_for
from competition.initials.evaluation.decoding import letters_match
from competition.initials.evaluation.jsonl import canonical_training_hash, sha256_file
from competition.initials.scripts.build_stage3_control import (
    CONTROL_CANONICAL_SHA256,
    CONTROL_INPUT_SHA256,
    CONTROL_OUTPUT_SHA256,
    ControlLayout,
    build_and_write,
    parse_args,
    read_jsonl_lf,
    repair_control_rows,
)

PINNED_CONTROL = Path("/Users/Hetansh/halo-comp/research-r10/wce-fix/out/launch/weighted-arms-v1/arm-ce.jsonl")


def typing_row(row_id, target, letters=None):
    clean = letters_for(target)
    letters = clean if letters is None else letters
    return {
        "id": row_id,
        "messages": [
            {"role": "user", "content": f"Conversation so far:\nA: hello\n\nLetters: {letters}"},
            {"role": "assistant", "content": target},
        ],
        "meta": {
            "source": "blendedskilltalk",
            "noise": "keyboard" if letters != clean else "clean",
            "group": row_id,
            "letters": letters,
            "clean_letters": clean,
        },
    }


def replay_row(row_id):
    return {
        "id": row_id,
        "messages": [
            {"role": "user", "content": "Answer the request."},
            {"role": "assistant", "content": "A replay answer."},
        ],
        "meta": {"source": "instruction-replay", "noise": "clean", "letters": ""},
    }


def small_control():
    rows = []
    for index in range(32):
        if index % 16 < 14:
            target = f"control sentence alpha beta gamma {index}"
            letters = "z z z z z z" if index in {0, 1} else None
            rows.append(typing_row(f"typing-{index}", target, letters=letters))
        else:
            rows.append(replay_row(f"replay-{index}"))
    return rows


class BuildStage3ControlTest(unittest.TestCase):
    def test_repair_has_zero_incompatible_targets_and_preserves_identity_order_targets_and_replay(self):
        source = small_control()
        contract = ControlLayout(rows=32, repaired_rows=2)
        repaired = repair_control_rows(source, contract)
        self.assertEqual([str(row["id"]) for row in source], [str(row["id"]) for row in repaired])
        self.assertEqual([row["messages"][-1] for row in source], [row["messages"][-1] for row in repaired])
        self.assertEqual([row["messages"][:-2] for row in source], [row["messages"][:-2] for row in repaired])
        replay_positions = [index for index in range(32) if index % 16 >= 14]
        self.assertEqual(
            replay_positions, [index for index, row in enumerate(repaired) if not row["meta"].get("letters")]
        )
        self.assertEqual(
            [source[index] for index in replay_positions], [repaired[index] for index in replay_positions]
        )
        typing = [row for row in repaired if row["meta"].get("letters")]
        self.assertEqual(
            0, sum(not letters_match(row["messages"][-1]["content"], row["meta"]["letters"]) for row in typing)
        )
        self.assertEqual("clean", repaired[0]["meta"]["noise"])
        self.assertEqual(letters_for(repaired[0]["messages"][-1]["content"]), repaired[0]["meta"]["letters"])
        self.assertTrue(repaired[0]["messages"][-2]["content"].endswith("Letters: " + repaired[0]["meta"]["letters"]))

    def test_reader_splits_only_on_line_feed_so_unicode_line_separator_stays_inside_json_strings(self):
        row = typing_row("unicode-line", "alpha\u2028beta gamma delta epsilon")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "rows.jsonl"
            path.write_text(
                json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8"
            )
            self.assertEqual([row], read_jsonl_lf(path))

    def test_reference_hash_constants_are_the_pinned_values(self):
        self.assertEqual("3c452f1465c157af3e05cd3dfa924e33524f021b7565f9d7b1a7b6ba27666d61", CONTROL_INPUT_SHA256)
        self.assertEqual("e5b3de4b134cfb7ac0dbc66b55dd2543cb818cce89598ba60364a0b30d7a40ca", CONTROL_OUTPUT_SHA256)
        self.assertEqual("65d3c6e1dad49a81a9e0c0f903d2a893876aa775799cbe45cac25ea468caccd1", CONTROL_CANONICAL_SHA256)

    @unittest.skipUnless(PINNED_CONTROL.is_file(), "pinned large input is outside the repository")
    def test_pinned_input_reproduces_the_control_file_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "compatible_control.jsonl"
            manifest_path = Path(temporary) / "manifest.json"
            args = parse_args(
                [
                    "--control",
                    str(PINNED_CONTROL),
                    "--output",
                    str(output),
                    "--manifest",
                    str(manifest_path),
                    "--expected-output-sha256",
                    CONTROL_OUTPUT_SHA256,
                ]
            )
            manifest = build_and_write(args)
            self.assertEqual(CONTROL_OUTPUT_SHA256, sha256_file(output))
            self.assertEqual(CONTROL_OUTPUT_SHA256, manifest["output"]["sha256"])
            self.assertEqual(CONTROL_CANONICAL_SHA256, manifest["output"]["canonical_training_sha256"])
            self.assertEqual(CONTROL_CANONICAL_SHA256, canonical_training_hash(read_jsonl_lf(output)))
            self.assertEqual(0, manifest["summary"]["letter_incompatible_rows"])
            self.assertEqual(16_384, manifest["summary"]["rows"])
            self.assertEqual(2_124, manifest["summary"]["repaired_rows"])
            self.assertTrue(manifest["summary"]["ids_and_order_unchanged"])
            self.assertTrue(manifest["summary"]["targets_unchanged"])
            expected_replay = [index for index in range(16_384) if index % 16 >= 14]
            self.assertEqual(expected_replay, manifest["summary"]["replay_positions"])


if __name__ == "__main__":
    unittest.main()
