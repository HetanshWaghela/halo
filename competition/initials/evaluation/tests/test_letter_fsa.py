"""Unit tests for the token-level first-letter automaton."""

import unittest

from evaluation.letter_fsa import LetterFSA


class TinyTokenizer:
    def __init__(self) -> None:
        self.tokens = [
            "<pad>",
            "<eos>",
            "<bos>",
            "<turn|>",
            "I",
            "▁can",
            "'",
            "t",
            "▁pay",
            "▁",
            "2",
            "0",
            ".",
            "5",
            ",",
            "▁please",
            "Henri",
            "etta",
            "!",
            "▁ready",
            "m",
            "▁cat",
            "A",
            " ",
            "x",
            "<0xE3>",
            "<0x90>",
            "<0x82>",
            "-",
            "\u0301",
            "Johnny",
            "Jo",
            "▁is",
            "ʼ",
        ]
        self.ids = {token: index for index, token in enumerate(self.tokens)}
        self.all_special_ids = [0, 1, 2, 3]
        self.eos_token_id = 3

    def __len__(self) -> int:
        return len(self.tokens)

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [self.tokens[index] for index in ids]

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.ids.get(token, -1)

    def decode(self, ids: list[int], **kwargs) -> str:
        return "".join(self.tokens[index].replace("▁", " ") for index in ids)


class LetterFSATest(unittest.TestCase):
    def setUp(self) -> None:
        self.tokenizer = TinyTokenizer()
        self.fsa = LetterFSA(self.tokenizer)
        self.ids = {token: index for index, token in enumerate(self.tokenizer.tokens)}

    def run_tokens(self, letters: str, tokens: list[str], state=None):
        state = state or self.fsa.start(letters)
        for token in tokens:
            state = self.fsa.advance(state, self.ids[token])
            if state is None:
                return None
        return state

    def test_contraction_slots_digits_and_punctuation(self) -> None:
        state = self.run_tokens(
            "i ca t p 20 . 50 , p",
            ["I", "▁can", "'", "t", "▁pay", "▁", "2", "0", ".", "5", "0", ",", "▁please", ".", "<turn|>"],
        )
        self.assertTrue(self.fsa.accepting(state))

    def test_word_slot_prefix_can_continue_in_later_piece(self) -> None:
        state = self.run_tokens("hen", ["Henri", "etta", ".", "<turn|>"])
        self.assertTrue(self.fsa.accepting(state))

    def test_wrong_slot_prefix_is_rejected(self) -> None:
        state = self.run_tokens("hap", ["Henri", "etta", "<turn|>"])
        self.assertIsNone(state)

    def test_digit_run_must_be_complete(self) -> None:
        state = self.run_tokens("20", ["2", "<turn|>"])
        self.assertIsNone(state)
        state = self.run_tokens("20", ["2", "0", "0", "<turn|>"])
        self.assertIsNone(state)

    def test_word_slots_do_not_relax_digit_runs_to_prefixes(self) -> None:
        state = self.run_tokens("hen 20", ["Henri", "etta", "▁", "2", "0", "<turn|>"])
        self.assertTrue(self.fsa.accepting(state))
        state = self.run_tokens("hen 20", ["Henri", "etta", "▁", "2", "0", "0", "<turn|>"])
        self.assertIsNone(state)

    def test_final_punctuation_is_optional_after_last_letter(self) -> None:
        plain = self.run_tokens("i m r", ["I", "'", "m", "▁ready", "<turn|>"])
        punctuated = self.run_tokens("i m r", ["I", "'", "m", "▁ready", ".", "!", "<turn|>"])
        self.assertTrue(self.fsa.accepting(plain))
        self.assertTrue(self.fsa.accepting(punctuated))

    def test_end_turn_waits_for_all_letters(self) -> None:
        early = self.run_tokens("i r", ["I", "'", "m", "<turn|>"])
        self.assertIsNone(early)
        state = self.fsa.start("i r")
        self.assertNotIn(self.ids["<turn|>"], self.fsa.allowed(state))

    def test_skipped_separators_do_not_create_letter_tokens(self) -> None:
        state = self.run_tokens("i r", ["I", "'", "m", "▁ready", "<turn|>"])
        self.assertIsNone(state)
        state = self.run_tokens("i m r", ["I", "'", "m", "▁ready", "<turn|>"])
        self.assertTrue(self.fsa.accepting(state))

    def test_modifier_apostrophe_separates_contraction_letters(self) -> None:
        state = self.run_tokens("i m r", ["I", "ʼ", "m", "▁ready", "<turn|>"])
        self.assertTrue(self.fsa.accepting(state))

    def test_byte_fallback_sequence_decodes_before_letters_are_checked(self) -> None:
        state = self.run_tokens("x 㐂", ["x", "▁", "<0xE3>", "<0x90>", "<0x82>", "<turn|>"])
        self.assertTrue(self.fsa.accepting(state))

    def test_invalid_byte_fallback_group_is_not_invisible(self) -> None:
        state = self.run_tokens("x", ["x", "<0xE3>", "<0x90>", "<turn|>"])
        self.assertIsNone(state)

    def test_final_punctuation_cannot_restart_after_intervening_space(self) -> None:
        valid = self.run_tokens("i", ["I", " ", ".", "<turn|>"])
        invalid = self.run_tokens("i", ["I", " ", ".", " ", ".", "<turn|>"])
        self.assertTrue(self.fsa.accepting(valid))
        self.assertIsNone(invalid)

    def test_exact_word_slot_rejects_a_longer_completion(self) -> None:
        prefix_state = self.fsa.start("jo i")
        prefix_state = self.run_tokens("jo i", ["Johnny", "▁is", "<turn|>"], state=prefix_state)
        self.assertTrue(self.fsa.accepting(prefix_state))
        exact_state = self.fsa.start("jo i", exact_slots={0})
        exact_state = self.run_tokens("jo i", ["Johnny", "▁is", "<turn|>"], state=exact_state)
        self.assertIsNone(exact_state)
        exact_state = self.fsa.start("jo i", exact_slots={0})
        exact_state = self.run_tokens("jo i", ["Jo", "▁is", "<turn|>"], state=exact_state)
        self.assertTrue(self.fsa.accepting(exact_state))

    def test_hyphen_is_a_required_mid_sentence_symbol(self) -> None:
        state = self.run_tokens("i - r", ["I", " ", "-", "▁ready", "<turn|>"])
        self.assertTrue(self.fsa.accepting(state))
        missing = self.run_tokens("i - r", ["I", "▁ready", "<turn|>"])
        self.assertIsNone(missing)

    def test_leading_space_is_skipped_before_the_first_symbol(self) -> None:
        state = self.run_tokens("i r", [" ", "I", "▁ready", "<turn|>"])
        self.assertTrue(self.fsa.accepting(state))

    def test_standalone_combining_mark_can_be_a_required_symbol(self) -> None:
        state = self.run_tokens("\u0301 i", ["\u0301", "I", "<turn|>"])
        self.assertTrue(self.fsa.accepting(state))

    def test_allowed_contains_end_only_when_finished_text_is_complete(self) -> None:
        state = self.run_tokens("i m r", ["I", "'", "m", "▁ready"])
        self.assertIsNotNone(state)
        self.assertIn(self.ids["<turn|>"], self.fsa.allowed(state))
        state = self.fsa.advance(state, self.ids["<turn|>"])
        self.assertTrue(self.fsa.accepting(state))
        self.assertEqual((), self.fsa.allowed(state))


if __name__ == "__main__":
    unittest.main()
