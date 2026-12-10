import tempfile
import unittest
from pathlib import Path

from competition.initials.scripts.correction_sim import evaluate_stored_pool
from evaluation.corrections import (
    exact_alpha_words_match,
    fixed_pool_query,
    literal_one_word_edit,
    simulate_monotone_correction,
    summarize_correction_items,
    word_edit_distance,
)
from evaluation.jsonl import write_jsonl
from evaluation.repair import alpha_runs, exact_alpha_slots
from evaluation.text_units import normalize_words


class CorrectionsTest(unittest.TestCase):
    def test_word_edit_distance_is_over_normalized_words(self) -> None:
        self.assertEqual(0, word_edit_distance("I need coffee!", "i need coffee"))
        self.assertEqual(1, word_edit_distance("I need coffee.", "I want coffee."))
        self.assertEqual(3, word_edit_distance("I need coffee now.", "I want tea."))

    def test_stored_pool_cli_counts_rows_missing_predictions(self) -> None:
        target = "I need coffee now."
        source = {
            "id": "row-1",
            "messages": [
                {"role": "user", "content": "Conversation so far: (none)\n\nLetters: i n c n"},
                {"role": "assistant", "content": target},
            ],
            "meta": {
                "letters": "i n c n",
                "group": "g",
                "source": "test",
                "split": "dev",
                "noise": "clean",
                "wording": "new",
            },
        }
        missing = dict(source)
        missing["id"] = "row-missing"
        prediction = {"id": "row-1", "ranked": [{"text": target}], "target_sha256": "x"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            items = root / "items.jsonl"
            predictions = root / "per-item.jsonl"
            write_jsonl(items, [source, missing])
            write_jsonl(predictions, [prediction])
            summary = evaluate_stored_pool(items, predictions, root / "out", max_steps=1)
        self.assertEqual(1, summary["items"])
        self.assertEqual(1, summary["missing_predictions"])
        self.assertEqual(1, summary["correction"]["successful"])

    def test_literal_one_word_edit_is_exact_and_needs_no_model_call(self) -> None:
        target = "I go coffee."
        initial = ["I want coffee.", "I want tea.", "I go tea."]
        edit = literal_one_word_edit(target, initial)
        self.assertIsNotNone(edit)
        self.assertEqual("I go coffee.", edit["edited"])

        def forbidden_query(spelled_letters, exact_alpha=None, rejected=None):
            raise AssertionError("the literal edit must not call the model")

        result = simulate_monotone_correction(target, "i g c", initial, forbidden_query, 3)
        self.assertTrue(result["success"])
        self.assertEqual("literal-one-word-edit", result["stop_reason"])
        self.assertEqual(2, result["charged_actions"])
        self.assertEqual([], result["steps"])
        self.assertEqual(0.0, result["regression_action_share"])
        self.assertTrue(result["success_after_charged_actions"]["2"])

    def test_exact_alpha_lock_rejects_can_growing_to_candy(self) -> None:
        letters = "i can g"
        self.assertTrue(exact_alpha_words_match("I can go.", letters, {1}))
        self.assertFalse(exact_alpha_words_match("I candy go.", letters, {1}))
        self.assertFalse(exact_alpha_words_match("I cannot go.", letters, {1}))

    def test_modifier_apostrophe_does_not_join_alpha_runs(self) -> None:
        self.assertEqual(["i", "m", "ready"], alpha_runs("Iʼm ready"))

    def test_exact_slot_conversion_skips_punctuation_and_digit_slots(self) -> None:
        self.assertEqual({0, 4}, exact_alpha_slots("i n . 22 c", {0, 2}))
        with self.assertRaises(ValueError):
            exact_alpha_slots("i n . 22 c", {3})

    def test_fixed_pool_honours_spelled_letters_locks_and_rejections(self) -> None:
        pool = [
            "I want tea tonight.",
            "I need tea tonight.",
            "I need coffee now.",
            "I want coffee now.",
        ]
        query = fixed_pool_query(pool)
        rejected = {normalize_words("I want tea tonight.")}
        result = query("i need coffee n", {1, 2}, rejected)
        self.assertEqual(["I need coffee now."], result)
        self.assertNotIn("I want tea tonight.", result)

    def test_iterative_correction_has_no_regressions_or_constraint_violations(self) -> None:
        target = "I need coffee now."
        letters = "i n c n"
        pool = [
            "I want tea tonight.",
            "I want coffee soon.",
            "I need tea tonight.",
            "I need coffee now.",
        ]
        result = simulate_monotone_correction(target, letters, pool, fixed_pool_query(pool), 8)
        self.assertTrue(result["success"])
        self.assertEqual("hit", result["stop_reason"])
        self.assertEqual("I need coffee now.", result["final"]["best"])
        self.assertEqual([], result["regression_events"])
        self.assertEqual([], result["locked_word_violations"])
        self.assertEqual([], result["typed_letter_violations"])
        self.assertEqual([], result["rejected_returns"])
        self.assertEqual(0.0, result["regression_action_share"])
        self.assertTrue(
            all(after <= before for before, after in zip(result["distances"], result["distances"][1:], strict=False))
        )
        self.assertGreaterEqual(result["charged_actions"], 3)

    def test_correct_positions_are_inserted_as_full_confirmed_words(self) -> None:
        target = "I need coffee now."
        letters = "i n c n"
        pool = [
            "I want tea tonight.",
            "I want coffee soon.",
            "I need tea tonight.",
            "I need coffee now.",
        ]
        result = simulate_monotone_correction(target, letters, pool, fixed_pool_query(pool), 8)
        first_step = result["steps"][0]
        self.assertEqual("i ne coffee n", first_step["letters"])
        self.assertEqual([0, 2], first_step["exact_alpha"])

    def test_unreturned_rejection_stays_banned_across_later_queries(self) -> None:
        pool = [
            "I want tea tonight.",
            "I want coffee soon.",
            "I need tea tonight.",
            "I need coffee now.",
        ]
        query = fixed_pool_query(pool)
        banned = {normalize_words(pool[0]), normalize_words(pool[1])}
        for letters in ("i n c n", "i ne coffee n", "i need coffee now"):
            for text in query(letters, set(), banned):
                self.assertNotIn(normalize_words(text), banned)

    def test_summary_counts_regressions_per_correct_action(self) -> None:
        rows = [
            {
                "charged_actions": 2,
                "success": True,
                "correct_actions": 2,
                "regression_events": [],
                "locked_word_violations": [],
                "typed_letter_violations": [],
                "rejected_returns": [],
            },
            {
                "charged_actions": 3,
                "success": False,
                "correct_actions": 3,
                "regression_events": [{"before": 1, "after": 2}],
                "locked_word_violations": [],
                "typed_letter_violations": [],
                "rejected_returns": [],
            },
        ]
        summary = summarize_correction_items(rows)
        self.assertEqual(5, summary["correct_actions"])
        self.assertEqual(1, summary["regression_events"])
        self.assertAlmostEqual(0.2, summary["regression_action_share"])


if __name__ == "__main__":
    unittest.main()
