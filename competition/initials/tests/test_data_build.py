import unittest

from competition.initials.data.build import (
    MAX_TARGET_COPIES,
    RowSeed,
    abusive_or_threatening,
    dedupe_and_cap_rows,
    filter_first_letter_rows,
    first_letter_drop_reason,
    length_percentiles,
    word_count,
)
from competition.initials.data.dialogues import clean_personachat_text


def seed_row(key: str, target: str, history=(), letters="") -> RowSeed:
    group, turn = key.rsplit("-t", 1)
    return RowSeed(
        source="test",
        license_name="CC0-1.0",
        group=group,
        split="train",
        scenario_group="test:scenario",
        dialogue_id=group,
        turn_index=int(turn),
        target=target,
        history=tuple(history),
        letters=letters,
    )


class DataBuildTest(unittest.TestCase):
    def test_dedupe_and_cap_human_rows(self):
        rows = [
            seed_row(f"g000001-t{i:02d}", "Okay.", history=(("A", f"Prompt {i}"),), letters="o")
            for i in range(MAX_TARGET_COPIES + 1)
        ]
        rows.extend(rows[0:1])
        rows.append(seed_row("g000002-t00", "Different.", history=(("A", "Hi"),), letters="d"))
        kept, stats = dedupe_and_cap_rows(rows, 42, "test-cap")
        self.assertEqual(stats["before"], len(rows))
        self.assertEqual(stats["exact_prompt_target_duplicates_dropped"], 1)
        self.assertEqual(stats["target_cap_rows_dropped"], 1)
        self.assertEqual(len(kept), MAX_TARGET_COPIES + 1)
        self.assertEqual(stats["unique_normalized_targets"], 2)

    def test_length_percentiles_use_scorer_words(self):
        rows = [seed_row(f"g000001-t{i:02d}", "one two three!") for i in range(4)]
        rows.append(seed_row("g000001-t10", "one"))
        self.assertEqual(word_count("one, two; three!"), 3)
        self.assertEqual(length_percentiles(rows), {"p50": 3, "p95": 3, "p99": 3, "max": 3})

    def test_personachat_detokenization(self):
        self.assertEqual(clean_personachat_text("you as well , stay safe !"), "You as well, stay safe!")
        self.assertEqual(clean_personachat_text("don ' t worry , i ' m okay !"), "Don't worry, I'm okay!")
        self.assertEqual(clean_personachat_text("hi , how are you ? i am fine ."), "Hi, how are you? I am fine.")
        self.assertEqual(clean_personachat_text("paris is nice . i like it"), "Paris is nice. I like it")

    def test_first_letter_drop_reasons(self):
        self.assertEqual(first_letter_drop_reason(seed_row("g-t00", "!!!")), "empty_or_punctuation")
        self.assertEqual(first_letter_drop_reason(seed_row("g-t00", "Hi [insert name here].")), "bracketed_text")
        self.assertEqual(
            first_letter_drop_reason(seed_row("g-t00", "I am going to kill you.")), "abusive_or_threatening"
        )
        self.assertEqual(first_letter_drop_reason(seed_row("g-t00", "one " * 26)), "over_25_words")
        self.assertIsNone(first_letter_drop_reason(seed_row("g-t00", "This swearing stays, damn it.")))

    def test_negated_or_figurative_violence_is_not_a_threat(self):
        self.assertFalse(abusive_or_threatening("A little cake won't kill you."))
        self.assertFalse(abusive_or_threatening("I'll shoot you an email."))
        self.assertTrue(abusive_or_threatening("I'm going to shoot you."))

    def test_filter_first_letter_rows_counts_examples(self):
        rows = [seed_row("g-t00", "Okay."), seed_row("g-t01", "[laughs]"), seed_row("g-t02", "!!!")]
        kept, stats, examples = filter_first_letter_rows(rows)
        self.assertEqual(len(kept), 1)
        self.assertEqual(stats["bracketed_text_dropped"], 1)
        self.assertEqual(stats["empty_or_punctuation_dropped"], 1)
        self.assertEqual(len(examples["bracketed_text"]), 1)


if __name__ == "__main__":
    unittest.main()
