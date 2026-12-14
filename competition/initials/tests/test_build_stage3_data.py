import os
import tempfile
import unittest
from pathlib import Path

from competition.initials.common.letters import letters_for
from competition.initials.evaluation.jsonl import sha256_file, write_jsonl
from competition.initials.scripts.build_stage3_data import (
    CONTROL_SHA256,
    PROPOSED_SHA256,
    TAIL_SHA256,
    LayoutContract,
    audit_contamination,
    build_and_write,
    build_rows,
    parse_args,
    validate_built_rows,
    write_rows,
)


def typing_row(row_id, target, source="blendedskilltalk", noise="clean", group=None, letters=None):
    letters = letters_for(target) if letters is None else letters
    return {
        "id": row_id,
        "messages": [
            {"role": "user", "content": f"Conversation so far:\nA: hello\n\nLetters: {letters}"},
            {"role": "assistant", "content": target},
        ],
        "meta": {
            "source": source,
            "noise": noise,
            "group": group or row_id.rsplit("-", 1)[0],
            "dialogue_id": row_id.rsplit("-", 1)[0],
            "letters": letters,
            "clean_letters": letters_for(target),
        },
    }


def replay_row(row_id):
    return {
        "id": row_id,
        "messages": [
            {"role": "user", "content": "Answer the request."},
            {"role": "assistant", "content": "A plain replay answer."},
        ],
        "meta": {"source": "instruction-replay", "noise": "clean", "group": row_id, "letters": ""},
    }


def small_fixture():
    control = []
    tail = []
    incompatible_ids = []
    for index in range(32):
        if index % 16 < 14:
            if index in {0, 1}:
                row = typing_row(f"bad-{index}", "wrong words do not fit", letters="z z z z z")
                incompatible_ids.append(row["id"])
            else:
                row = typing_row(f"control-{index}", f"control sentence number {index} with enough words")
            control.append(row)
        else:
            row = replay_row(f"replay-{index}")
            control.append(row)
            tail.append(row)
    long_target = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu"
    short_target = "service answer with enough words"
    tail.extend(
        [
            typing_row("tail-long", long_target, source="abcd", group="tail-long-group"),
            typing_row("tail-short", short_target, source="abcd", group="tail-short-group"),
        ]
    )
    return control, tail, incompatible_ids


class BuildStage3DataTest(unittest.TestCase):
    def test_replacements_are_deterministic_positions_are_fixed_and_output_is_stable(self):
        control, tail, _incompatible = small_fixture()
        contract = LayoutContract(rows=32, typing_rows=28, replay_rows=4)
        built = build_rows(control, tail, {"long_service": 1, "short_service": 1}, contract)
        self.assertEqual({"tail-long", "tail-short"}, {built[0]["id"], built[1]["id"]})
        self.assertEqual([control[index] for index in (14, 15, 30, 31)], [built[index] for index in (14, 15, 30, 31)])
        self.assertEqual([row for row in control if not row["meta"].get("letters")], [row for row in built if not row["meta"].get("letters")])
        self.assertTrue(all("weight_spans" not in row for row in built))

        with tempfile.TemporaryDirectory() as temporary:
            first = Path(temporary) / "first.jsonl"
            second = Path(temporary) / "second.jsonl"
            write_rows(built, first)
            rebuilt = build_rows(control, tail, {"short_service": 1, "long_service": 1}, contract)
            write_rows(rebuilt, second)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            self.assertEqual(sha256_file(first), sha256_file(second))

    def test_contract_rejects_letter_incompatible_output_rows(self):
        control, tail, _incompatible = small_fixture()
        contract = LayoutContract(rows=32, typing_rows=28, replay_rows=4)
        built = build_rows(control, tail, {"long_service": 1, "short_service": 1}, contract)
        broken = [dict(row) for row in built]
        broken[0] = dict(broken[0], meta=dict(broken[0]["meta"], letters="z z z z z"))
        with self.assertRaisesRegex(ValueError, "letter-incompatible"):
            validate_built_rows(broken, control, tail, contract)

    def test_contamination_audit_accepts_clean_rows_and_rejects_exact_overlaps(self):
        control, tail, _incompatible = small_fixture()
        contract = LayoutContract(rows=32, typing_rows=28, replay_rows=4)
        built = build_rows(control, tail, {"long_service": 1, "short_service": 1}, contract)
        with tempfile.TemporaryDirectory() as temporary:
            validation = Path(temporary)
            write_jsonl(
                validation / "val-toy.jsonl",
                [typing_row("validation-1", "a completely separate validation answer", group="validation-group")],
            )
            (validation / "exclude-target-texts-u.txt").write_text("unrelated excluded text\n", encoding="utf-8")
            (validation / "exclude-dialogue-ids-u.txt").write_text("# source\tdialogue_id\nother\tother-id\n", encoding="utf-8")
            report = audit_contamination(built, validation)
            self.assertEqual(0, report["panels"]["val-toy"]["exact_wording_overlaps"])
            self.assertEqual(0, report["panels"]["val-toy"]["dialogue_group_overlaps"])

            write_jsonl(
                validation / "val-toy.jsonl",
                [typing_row("validation-1", built[2]["messages"][-1]["content"], group=built[2]["meta"]["group"])],
            )
            with self.assertRaisesRegex(ValueError, "exact wording overlaps"):
                audit_contamination(built, validation)

            write_jsonl(
                validation / "val-toy.jsonl",
                [typing_row("validation-1", built[14]["messages"][-1]["content"], group="validation-group")],
            )
            with self.assertRaisesRegex(ValueError, "exact wording overlaps"):
                audit_contamination(built, validation)

    def test_contamination_audit_refuses_missing_or_empty_exclude_files(self):
        control, tail, _incompatible = small_fixture()
        contract = LayoutContract(rows=32, typing_rows=28, replay_rows=4)
        built = build_rows(control, tail, {"long_service": 1, "short_service": 1}, contract)
        with tempfile.TemporaryDirectory() as temporary:
            validation = Path(temporary)
            with self.assertRaisesRegex(FileNotFoundError, "target-text contamination.*missing"):
                audit_contamination(built, validation)

            (validation / "exclude-target-texts-u.txt").write_text("\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "target-text contamination.*empty"):
                audit_contamination(built, validation)

            (validation / "exclude-target-texts-u.txt").write_text("unrelated excluded text\n", encoding="utf-8")
            with self.assertRaisesRegex(FileNotFoundError, "dialogue-id contamination.*missing"):
                audit_contamination(built, validation)

            (validation / "exclude-dialogue-ids-u.txt").write_text("# source\tdialogue_id\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "dialogue-id contamination.*empty"):
                audit_contamination(built, validation)

    def test_skip_contamination_audit_bypasses_exclude_files_explicitly(self):
        control, tail, _incompatible = small_fixture()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            control_path = root / "control.jsonl"
            tail_path = root / "tail.jsonl"
            output = root / "proposed.jsonl"
            write_jsonl(control_path, control)
            write_jsonl(tail_path, tail)
            validation = root / "validation"
            validation.mkdir()
            args = parse_args(
                [
                    "--control",
                    str(control_path),
                    "--tail",
                    str(tail_path),
                    "--output",
                    str(output),
                    "--validation-dir",
                    str(validation),
                    "--expected-control-sha256",
                    "",
                    "--expected-tail-sha256",
                    "",
                    "--quotas-json",
                    '{"long_service": 1, "short_service": 1}',
                    "--rows",
                    "32",
                    "--typing-rows",
                    "28",
                    "--replay-rows",
                    "4",
                    "--skip-contamination-audit",
                ]
            )
            manifest = build_and_write(args)
            self.assertEqual({"skipped": True}, manifest["contamination"])
            self.assertEqual(32, manifest["summary"]["rows"])

    def test_reference_input_hash_constants_are_the_pinned_values(self):
        self.assertEqual("3c452f1465c157af3e05cd3dfa924e33524f021b7565f9d7b1a7b6ba27666d61", CONTROL_SHA256)
        self.assertEqual("cf82ed9b80b9c53e9235dd9b55013e2e0b133e19e1d5d29890488bc57cc7bf73", TAIL_SHA256)
        self.assertEqual("75f94646094bb1f2154bf51b1950b1ac2a3448ed17709a76b3f39b2ac4af5436", PROPOSED_SHA256)

    @unittest.skipUnless(os.environ.get("INITIALS_STAGE3_INTEGRATION") == "1", "pinned large inputs are outside the repository")
    def test_pinned_inputs_reproduce_the_reference_file_byte_for_byte(self):
        control = os.environ["INITIALS_STAGE3_CONTROL"]
        tail = os.environ["INITIALS_STAGE3_TAIL"]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "proposed.jsonl"
            args = parse_args(
                [
                    "--control",
                    control,
                    "--tail",
                    tail,
                    "--output",
                    str(output),
                    "--expected-output-sha256",
                    PROPOSED_SHA256,
                ]
            )
            manifest = build_and_write(args)
            self.assertEqual(PROPOSED_SHA256, sha256_file(output))
            self.assertEqual(0, manifest["summary"]["letter_incompatible_rows"])
            self.assertEqual(0, manifest["contamination"]["exclude_target_text_hits"])
            self.assertEqual(0, manifest["contamination"]["exclude_dialogue_hits"])
            self.assertTrue(all(panel["exact_wording_overlaps"] == 0 for panel in manifest["contamination"]["panels"].values()))
            self.assertTrue(all(panel["dialogue_group_overlaps"] == 0 for panel in manifest["contamination"]["panels"].values()))


if __name__ == "__main__":
    unittest.main()
