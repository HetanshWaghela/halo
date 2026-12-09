import json
import tempfile
import unittest
from pathlib import Path

from competition.initials.data.build import (
    MAX_TARGET_COPIES,
    RowSeed,
    abusive_or_threatening,
    dedupe_and_cap_rows,
    fetch_generated_rows,
    filter_first_letter_rows,
    first_letter_drop_reason,
    generated_row_drop_reason,
    length_percentiles,
    sha256_file,
    validate_generated_rows,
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
        self.assertEqual(
            first_letter_drop_reason(seed_row("g-t00", " ".join(f"w{i}" for i in range(26)))), "over_25_words"
        )
        self.assertEqual(first_letter_drop_reason(seed_row("g-t00", "This swearing goes, damn it.")), "profanity")
        self.assertIsNone(first_letter_drop_reason(seed_row("g-t00", "This ordinary sentence stays.")))

    def test_negated_or_figurative_violence_is_not_a_threat(self):
        self.assertFalse(abusive_or_threatening("A little cake won't kill you."))
        self.assertFalse(abusive_or_threatening("I'll shoot you an email."))
        self.assertTrue(abusive_or_threatening("I'm going to shoot you."))

    def test_filter_first_letter_rows_counts_examples(self):
        rows = [seed_row("g-t00", "Okay then."), seed_row("g-t01", "[laughs]"), seed_row("g-t02", "!!!")]
        kept, stats, examples = filter_first_letter_rows(rows)
        self.assertEqual(len(kept), 1)
        self.assertEqual(stats["bracketed_text_dropped"], 1)
        self.assertEqual(stats["empty_or_punctuation_dropped"], 1)
        self.assertEqual(len(examples["bracketed_text"]), 1)

    def test_generated_rows_validate_copy_and_hash(self):
        rows = [
            {
                "id": "g1",
                "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
                "meta": {"source": "oasst2", "split": "train"},
            },
            {
                "id": "g2",
                "messages": [{"role": "user", "content": "math"}, {"role": "assistant", "content": "4"}],
                "meta": {"source": "gsm8k-numeric", "split": "train"},
            },
        ]
        payload = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows).encode()
        counts = validate_generated_rows(payload)
        self.assertEqual({"oasst2": 1, "gsm8k-numeric": 1}, dict(counts))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "raw" / "generated" / "general-sd.jsonl"
            source.parent.mkdir(parents=True)
            source.write_bytes(payload)
            processed = root / "processed"
            processed.mkdir()
            generated = fetch_generated_rows(
                "https://example.invalid/general-sd.jsonl",
                sha256_file(source),
                root / "raw",
                processed,
                {"pilot5": 1, "pilot20": 2},
            )
            self.assertEqual(counts, generated["counts"])
            self.assertEqual(2, generated["info"]["rows"])
            self.assertEqual(2, len(generated["rows"]))
            self.assertEqual({"general-sd-pilot5", "general-sd-pilot20"}, set(generated["splits"]))
            self.assertEqual(1, generated["splits"]["general-sd-pilot5"]["rows"])
            self.assertEqual(2, generated["splits"]["general-sd-pilot20"]["rows"])
            with self.assertRaises(ValueError):
                fetch_generated_rows("https://example.invalid/general-sd.jsonl", "0" * 64, root / "raw", processed)
        with self.assertRaises(ValueError):
            validate_generated_rows(b"")
        bad = dict(rows[0])
        bad["meta"] = {"source": "oasst2", "split": "test"}
        with self.assertRaises(ValueError):
            validate_generated_rows((json.dumps(bad) + "\n").encode())

    def test_quality_rules_cover_context_and_surface_defects(self):
        history = (("A", "I'm going to kill you."),)
        self.assertEqual(
            first_letter_drop_reason(seed_row("g-t00", "Please stop.", history)), "abusive_or_threatening_context"
        )
        self.assertEqual(first_letter_drop_reason(seed_row("g-t00", "Pardon?")), "one_word_target")
        self.assertIsNone(first_letter_drop_reason(seed_row("g-t00", "Sure.", (("A", "Can you help?"),))))
        self.assertEqual(
            first_letter_drop_reason(seed_row("g-t00", "Uh", (("A", "Can you help?"),))), "one_word_target"
        )
        repeated = "Hi, can you help me find can you help me find a new artist?"
        self.assertEqual(first_letter_drop_reason(seed_row("g-t00", repeated)), "adjacent_repeated_phrase")
        messy = (("A", "I donothavereservationnumbers at the moment."),)
        self.assertEqual(
            first_letter_drop_reason(seed_row("g-t00", "I need the number.", messy)), "overlong_token_context"
        )
        self.assertEqual(first_letter_drop_reason(seed_row("g-t00", "Cashier: That'll be $7.50.")), "speaker_prefix")
        broken = "Area does not matter, Ill go with anyone that you recommend."
        self.assertEqual(first_letter_drop_reason(seed_row("g-t00", broken)), "malformed_contraction")
        self.assertEqual(first_letter_drop_reason(seed_row("g-t00", "Oh ok, get on meds now...")), "medical_directive")
        self.assertEqual(
            first_letter_drop_reason(seed_row("g-t00", "Finally. Your soul is mine now.")), "graphic_or_coercive"
        )

    def test_generated_rows_drop_ungrounded_previous_context(self):
        row = {
            "messages": [
                {"role": "user", "content": "Explain Python lists."},
                {"role": "assistant", "content": "I apologize for the mistake in my previous answer."},
            ]
        }
        self.assertEqual(generated_row_drop_reason(row), "missing_previous_context")
        row["messages"][1]["content"] = "Python lists store ordered values."
        self.assertIsNone(generated_row_drop_reason(row))
        row["messages"].insert(1, {"role": "assistant", "content": "A first answer"})
        row["messages"][-1]["content"] = "As I mentioned, Python lists store ordered values."
        self.assertIsNone(generated_row_drop_reason(row))


if __name__ == "__main__":
    unittest.main()
