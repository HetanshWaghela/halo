import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from competition.initials.common.letters import letters_for
from competition.initials.data.build_v2 import (
    DEFAULT_FORM_SHARES,
    V2Seed,
    apply_first_sentence_targets,
    build_v2,
    cap_agent_rows,
    capped_length_allocations,
    emitted_panel_contamination_checks,
    ensure_v2_sources,
    exact_overlap_bucket_counts,
    filter_selective_long_rows,
    form_for_row,
    is_long_target,
    is_run_on_long_target,
    max_unpunctuated_clause_words,
    proportional_quotas,
    redacted_multidogo_rows,
    redaction_reason,
    rows_from_dialogue,
    select_mixture,
    selective_long_drop_reason,
    training_rows_v3,
    v2_drop_reason,
    word_slots,
)
from competition.initials.data.dialogues import Dialogue


def row(key, target, history=(), role="user", source="test"):
    group, turn = key.rsplit("-t", 1)
    return V2Seed(
        source=source,
        license_name="CC0-1.0",
        group=group,
        split="train",
        scenario_group="test:s",
        dialogue_id=group,
        turn_index=int(turn),
        target=target,
        history=tuple(history),
        letters="",
        speaker_role=role,
    )


class BuildV2Test(unittest.TestCase):
    def test_history_labels_are_relative_to_target_speaker(self):
        dialogue = Dialogue(
            "sgd", "x", "d", "s", (("writer", "I need help."), ("other", "Sure."), ("writer", "Thanks."))
        )
        rows = list(rows_from_dialogue(dialogue, "g-000001", "train"))
        self.assertEqual(rows[1].speaker_role, "agent")
        self.assertEqual(rows[1].history, (("A", "I need help."),))
        self.assertEqual(rows[2].history, (("B", "I need help."), ("A", "Sure.")))

    def test_first_sentence_keeps_context_whole(self):
        original = row("g-t00", "One sentence. Another sentence.", (("A", "Full earlier turn. Another sentence."),))
        original = type(original)(**{**original.__dict__, "letters": "o s a s"})
        changed = apply_first_sentence_targets([original], 42, 1.0)[0]
        self.assertEqual(changed.target, "One sentence.")
        self.assertEqual(changed.history, original.history)
        self.assertEqual(changed.target_form, "first_sentence")

    def test_one_word_filter_keeps_contextual_replies(self):
        self.assertIsNone(v2_drop_reason(row("g-t00", "Sure.", (("A", "Can you?"),))))
        self.assertIsNone(v2_drop_reason(row("g-t00", "Sure.")))
        self.assertEqual(v2_drop_reason(row("g-t00", "Uh", (("A", "Can you?"),))), "one_word_target")
        self.assertEqual(v2_drop_reason(row("g-t00", "Pardon?")), "one_word_target")

    def test_first_sentence_preservation_keeps_long_targets_whole(self):
        long_text = "One long sentence here. " + " ".join(f"word{i}" for i in range(12)) + "."
        long_row = row("g-t00", long_text)
        short_row = row("g-t01", "One sentence. Another sentence.")
        changed = apply_first_sentence_targets([long_row, short_row], 42, 1.0, preserve_min_words=13)
        self.assertEqual(long_text, changed[0].target)
        self.assertEqual("whole_turn", changed[0].target_form)
        self.assertEqual("One sentence.", changed[1].target)
        self.assertTrue(is_long_target(changed[0]))

    def test_capped_length_allocations_redistribute_to_available_sources(self):
        allocation = capped_length_allocations({"a": 50, "b": 50}, {"a": 2, "b": 100}, 20)
        self.assertEqual({"a": 2, "b": 18}, allocation)
        with self.assertRaisesRegex(ValueError, "not enough rows"):
            capped_length_allocations({"a": 1}, {"a": 2}, 3)

    def test_long_target_curriculum_selects_requested_share(self):
        rows = []
        for index in range(50):
            rows.append(row(f"g-t{index:02d}", f"long target {index} " + " ".join(f"w{i}" for i in range(10))))
        for index in range(50, 100):
            rows.append(row(f"g-t{index:02d}", f"short target {index}."))
        selected, stats = select_mixture({"test": rows}, {"test": 20}, 42, 20, ["test"], long_target_share=0.30)
        self.assertEqual(20, len(selected))
        self.assertEqual(6, sum(1 for item in selected if is_long_target(item)))
        curriculum = stats["long_target_curriculum"]
        self.assertEqual(6, curriculum["selected_rows"])
        self.assertEqual(0.30, curriculum["selected_share"])
        self.assertEqual({"test": 6}, curriculum["selected_by_source"])

    def test_long_target_curriculum_caps_requests_at_available_clean_capacity(self):
        rows = []
        for index in range(4):
            rows.append(row(f"g-t{index:02d}", f"long target {index} " + " ".join(f"w{i}" for i in range(10))))
        for index in range(4, 30):
            rows.append(row(f"g-t{index:02d}", f"short target {index}."))
        selected, stats = select_mixture({"test": rows}, {"test": 10}, 42, 10, ["test"], long_target_share=0.80)
        curriculum = stats["long_target_curriculum"]
        self.assertEqual(10, len(selected))
        self.assertEqual(4, sum(1 for item in selected if is_long_target(item)))
        self.assertEqual(8, curriculum["requested_rows"])
        self.assertEqual(4, curriculum["capacity_rows"])
        self.assertEqual(4, curriculum["effective_requested_rows"])
        self.assertEqual(4, curriculum["selected_rows"])

    def test_restoration_flag_combinations_are_validated_before_source_reads(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "requires data_version 3"):
                build_v2(Path(directory), Path(directory) / "out", data_version=2, restore_long_targets=True)
            with self.assertRaisesRegex(ValueError, "long_target_share requires"):
                build_v2(Path(directory), Path(directory) / "out", data_version=3, long_target_share=0.28)
            with self.assertRaisesRegex(ValueError, "restore_social_long_targets requires"):
                build_v2(Path(directory), Path(directory) / "out", data_version=3, restore_social_long_targets=True)
            with self.assertRaisesRegex(ValueError, "drop_bad_readmitted_long_targets requires"):
                build_v2(
                    Path(directory), Path(directory) / "out", data_version=3, drop_bad_readmitted_long_targets=True
                )
            with self.assertRaisesRegex(ValueError, "first sentence share"):
                build_v2(Path(directory), Path(directory) / "out", data_version=3, first_sentence_share=1.1)

    def test_run_on_long_target_rules(self):
        three_sentences = row(
            "g-t00",
            "This is the first clean sentence. This is the second clean sentence. This is the third clean sentence.",
        )
        self.assertTrue(is_run_on_long_target(three_sentences))
        unpunctuated = row("g-t00", " ".join(f"word{i}" for i in range(17)) + ".")
        self.assertEqual(17, max_unpunctuated_clause_words(unpunctuated.target))
        self.assertTrue(is_run_on_long_target(unpunctuated))
        punctuated = row(
            "g-t00",
            "This is a clean long answer, with enough words to pass the threshold. It stays in two sentences.",
        )
        self.assertFalse(is_run_on_long_target(punctuated))
        short_run_on = row("g-t00", "One. Two. Three.")
        self.assertFalse(is_run_on_long_target(short_run_on))

    def test_selective_filter_drops_only_run_on_long_rows(self):
        clean_long = "This is a clean long answer, with enough words to pass the threshold."
        accepted_clean = row("g-t00", clean_long)
        self.assertIsNone(selective_long_drop_reason(accepted_clean))

        slots_service = row("g-t02", clean_long, source="taskmaster2")
        keyboard_service = row("g-t03", clean_long, source="taskmaster2")
        slots_non_service = row("g-t02", clean_long, source="test")
        second_slots_service = row("g-t06", clean_long, source="taskmaster2")
        self.assertEqual("slots", form_for_row(slots_service, 42, DEFAULT_FORM_SHARES))
        self.assertEqual("keyboard", form_for_row(keyboard_service, 42, DEFAULT_FORM_SHARES))
        for item in (slots_service, keyboard_service, slots_non_service, second_slots_service):
            self.assertIsNone(selective_long_drop_reason(item))

        run_on = row(
            "g-t00",
            "This is the first clean sentence. This is the second clean sentence. This is the third clean sentence.",
            source="taskmaster2",
        )
        kept, counts, examples = filter_selective_long_rows(
            [accepted_clean, slots_service, keyboard_service, second_slots_service, run_on]
        )
        self.assertEqual([accepted_clean, slots_service, keyboard_service, second_slots_service], kept)
        self.assertEqual(5, counts["long_rows"])
        self.assertEqual(1, counts["rows_dropped"])
        self.assertEqual(1, counts["run_on_long_turn_rows_dropped"])
        self.assertIn("run_on_long_turn", examples)

    def test_long_service_slots_and_keyboard_variants_render_clean(self):
        clean_long = "This is a clean long answer, with enough words to pass the threshold."
        slots_service = row("g-t02", clean_long, source="taskmaster2")
        keyboard_service = row("g-t03", clean_long, source="taskmaster2")
        short_slots_service = row("g-t06", "A short answer.", source="taskmaster2")
        for item in (slots_service, keyboard_service, short_slots_service):
            object.__setattr__(item, "letters", letters_for(item.target))
        self.assertEqual("slots", form_for_row(slots_service, 42, DEFAULT_FORM_SHARES))
        self.assertEqual("keyboard", form_for_row(keyboard_service, 42, DEFAULT_FORM_SHARES))
        self.assertEqual("slots", form_for_row(short_slots_service, 42, DEFAULT_FORM_SHARES))

        output, rendering = training_rows_v3(
            [slots_service, keyboard_service, short_slots_service],
            42,
            DEFAULT_FORM_SHARES,
            drop_bad_readmitted_long_targets=True,
        )
        by_turn = {item["meta"]["turn_index"]: item for item in output}
        self.assertEqual("clean", by_turn[2]["meta"]["noise"])
        self.assertEqual("clean", by_turn[3]["meta"]["noise"])
        self.assertEqual("slots", by_turn[6]["meta"]["noise"])
        self.assertEqual({"keyboard": 1, "slots": 1}, rendering["long_service_input_variants_dropped"])

    def test_agent_cap_uses_stable_hash(self):
        rows = [row(f"g-t{i:02d}", f"User row {i}.", role="user") for i in range(10)]
        rows += [row(f"g-t{i:02d}", f"Agent row {i}.", role="agent") for i in range(10, 20)]
        capped = cap_agent_rows(rows, 42, "test")
        self.assertLessEqual(sum(1 for item in capped if item.speaker_role == "agent") / len(capped), 0.36)

    def test_repeat_cap_depends_on_target_length(self):
        rows = [row(f"g-t{i:02d}", "Yes.", (("A", f"Question {i}"),)) for i in range(20)]
        rows += [row(f"g-t{i:02d}", "This is a longer target.", (("A", f"Question {i}"),)) for i in range(20, 30)]
        selected, stats = select_mixture({"test": rows}, {"test": 100}, 42, 25, ["test"])
        counts = Counter(item.target for item in selected)
        self.assertEqual(counts["Yes."], 15)
        self.assertEqual(counts["This is a longer target."], 5)

    def test_short_repeat_cap_is_configurable(self):
        rows = [row(f"g-t{i:02d}", "Yes.", (("A", f"Question {i}"),)) for i in range(35)]
        selected, _stats = select_mixture({"test": rows}, {"test": 100}, 42, 30, ["test"], short_repeat_cap=30)
        self.assertEqual(30, sum(1 for item in selected if item.target == "Yes."))

    def test_redaction_patterns_cover_target_and_context(self):
        self.assertEqual(redaction_reason("call 9922554466"), "digit_run")
        self.assertEqual(redaction_reason("card 7896 0123 5210 7896"), "card_like_digits")
        self.assertEqual(redaction_reason("SSN 123-45-6789"), "ssn_like_digits")
        self.assertEqual(redaction_reason("write person@example.com"), "email")
        self.assertIsNone(redaction_reason("appointment on 08/24/2018"))
        clean = row("g-t00", "I need help.", (("A", "Can you?"),))
        private_context = row("g-t00", "I need help.", (("A", "card 7896 0123 5210 7896"),))
        kept, counts = redacted_multidogo_rows([clean, private_context])
        self.assertEqual([clean], kept)
        self.assertEqual(1, counts["rows_dropped"])
        self.assertEqual(1, counts["card_like_digits_rows_dropped"])

    def test_proportional_quotas_sum_exactly(self):
        quotas = proportional_quotas({"a": 50, "b": 25, "c": 30, "d": 20}, 154_280)
        self.assertEqual(154_280, sum(quotas.values()))
        self.assertGreater(quotas["a"], quotas["c"])
        self.assertGreater(quotas["c"], quotas["b"])
        self.assertGreater(quotas["b"], quotas["d"])

    def test_default_source_set_excludes_optional_corpora(self):
        names = [
            "taskmaster1",
            "taskmaster2",
            "taskmaster3",
            "multiwoz22",
            "personachat",
            "soda",
            "imagine",
            "vertanen-aac",
            "blendedskilltalk",
            "empatheticdialogues",
            "multidogo",
            "abcd",
            "star",
            "sgd",
        ]
        lock = {"sources": {name: {"files": []} for name in names}}
        with patch("competition.initials.data.build_v2.ensure_source_files") as ensure:
            ensure.return_value = 0
            ensure_v2_sources(lock, "unused", include_sgd=False)
        checked = set(ensure.call_args.args[0]["sources"])
        self.assertEqual(sorted(checked), list(ensure.call_args.args[0]["sources"]))
        self.assertIn("abcd", checked)
        self.assertIn("star", checked)
        self.assertNotIn("empatheticdialogues", checked)
        self.assertNotIn("multidogo", checked)
        self.assertNotIn("sgd", checked)

    def test_emitted_panel_contamination_check_uses_emitted_spelling(self):
        train_rows = [
            {
                "messages": [
                    {"role": "user", "content": "prompt"},
                    {"role": "assistant", "content": "Can you meet me at the coffeeshop?"},
                ],
                "meta": {"source": "aac-turk"},
            }
        ]
        emitted = {
            "imagine-test": ["Can you meet me at the coffeeshop?"],
            "turk-corrected": [],
            "turk-uncorrected": [],
        }
        archive_spelling = {**emitted, "imagine-test": ["Can you meet me at the coffee shop?"]}
        self.assertEqual(
            1, emitted_panel_contamination_checks(train_rows, emitted)["imagine_test_target_overlap_in_aac_training"]
        )
        self.assertEqual(
            0,
            emitted_panel_contamination_checks(train_rows, archive_spelling)[
                "imagine_test_target_overlap_in_aac_training"
            ],
        )

    def test_exact_overlap_counts_split_rows_by_normalized_word_count(self):
        counts = exact_overlap_bucket_counts(
            ["Sure.", "Yes, please!", "I'm not sure.", "Not in training."],
            {"sure", "yes please", "i m not sure"},
        )
        self.assertEqual(4, counts["rows"])
        self.assertEqual(3, counts["overlapping_rows"])
        self.assertEqual(3, counts["overlapping_unique_targets"])
        self.assertEqual(1, counts["1_word"])
        self.assertEqual(1, counts["2_to_3_words"])
        self.assertEqual(1, counts["4_or_more_words"])

    def test_input_form_shares_are_stable(self):
        item = row("g-t00", "I need help.")
        self.assertEqual(form_for_row(item, 42, {"clean": 1.0, "slots": 0.0, "keyboard": 0.0, "count": 0.0}), "clean")

    def test_word_slots_lengthen_existing_positions(self):
        item = row("g-t00", "I need room 101.")
        object.__setattr__(item, "letters", "i n r 101")
        slots = word_slots(item, Counter({"need": 1}), 42).split()
        self.assertEqual(len(slots), 4)
        self.assertEqual(slots[0], "i")
        self.assertTrue(any(len(part) > 1 for part in slots))


if __name__ == "__main__":
    unittest.main()
