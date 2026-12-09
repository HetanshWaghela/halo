import unittest
from collections import Counter
from unittest.mock import patch

from competition.initials.common.letters import slot_units, slots_match
from competition.initials.data.build import SLUR_TERMS
from competition.initials.data.build_v2 import V2Seed, count_noise_can_change, training_rows_v3
from competition.initials.data.v3_cleaning import (
    capped_word_slots,
    filter_v3_rows,
    likely_typo_index,
    repair_text,
    repair_v3_rows,
    slot_exposure,
    turn_zero_reaction,
    v3_drop_reasons,
)


def row(target, history=(), source="taskmaster2", key="g-t00"):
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
        speaker_role="user",
    )


class V3CleaningTest(unittest.TestCase):
    def test_spacing_repairs(self):
        self.assertEqual(
            repair_text("this is is a test , okay .")[0],
            "this is a test, okay.",
        )
        self.assertEqual(repair_text("Okay.When are you free?")[0], "Okay. When are you free?")
        self.assertEqual(repair_text("fine.thank you.")[0], "fine. thank you.")
        self.assertEqual(repair_text("Hi!My name is Bob.")[0], "Hi! My name is Bob.")

    def test_repeated_word_repair_uses_surface_words_and_closed_list(self):
        unchanged = (
            "Has anyone told you you're cute today?",
            "Fine, if you insist that that's what I must do.",
            "Are you making sure that that is what we have on file?",
            "Well then you know it is the day before tomorrow... ha ha!",
            "Hardy har har, real funny.",
            "Please log out and then log back in in a few moments.",
            "I'd like to report a break-in in progress.",
            "Turn the lights on on the porch.",
        )
        for text in unchanged:
            with self.subTest(text=text):
                self.assertEqual(repair_text(text)[0], text)
        self.assertEqual(repair_text("x the the end")[0], "x the end")
        self.assertEqual(repair_text("it it, yes")[0], "it, yes")

    def test_repeated_word_repair_never_applies_to_aac_sources(self):
        aac = row("the the end", source="aac-turk")
        dialogue = row("the the end")
        aac_rows, _aac_counts, _aac_examples = repair_v3_rows([aac])
        dialogue_rows, _counts, _examples = repair_v3_rows([dialogue])
        self.assertEqual("the the end", aac_rows[0].target)
        self.assertEqual("the end", dialogue_rows[0].target)

    def test_spacing_repair_exclusions(self):
        unchanged = (
            "7.2 is fine.",
            "It costs $4,000.",
            "The time is 14:30.",
            "Meet at a.m. or p.m.",
            "D.C United won.",
            "go to opentable.com now.",
        )
        for text in unchanged:
            with self.subTest(text=text):
                self.assertEqual(repair_text(text)[0], text)

    def test_label_and_backslash_repairs(self):
        self.assertEqual(repair_text("Name : Bob Carroll")[0], "Bob Carroll")
        self.assertEqual(repair_text("Address: 10 Main Street")[0], "10 Main Street")
        self.assertEqual(repair_text("82012\\")[0], "82012")

    def test_contact_and_markup_drops(self):
        cases = (
            ("write person@example.com", (), "email"),
            ("the number is 123-45-6789", (), "ssn_like"),
            ("card 7896 0123 5210 7896", (), "card_like_digits"),
            ("look <here>", (), "angle_bracket_or_backslash"),
            ("fare is 16:60 pounds", (), "invalid_clock_minutes"),
            ('"unfinished quote', (), "unmatched_double_quote"),
            ("Sure.", (("A", "same"), ("B", "same")), "repeated_adjacent_context_turn"),
            ("Sure.", (("A", "what the fuck"),), "profanity_context"),
            ("Sure.", (("A", "Did not send the video to the user."),), "production_or_annotator_comment"),
            ("that is incest porn", (), "explicit_sexual_or_slur"),
        )
        for target, history, reason in cases:
            with self.subTest(reason=reason):
                self.assertIn(reason, v3_drop_reasons(row(target, history), {}))

    def test_context_profanity_is_limited_to_strong_terms_and_slurs(self):
        for text in ("what the hell", "damn it", "this is crap", "oh god", "my shitzu is cute"):
            with self.subTest(text=text):
                self.assertNotIn("profanity_context", v3_drop_reasons(row("Sure.", (("A", text),)), {}))
        for text in (
            "what the fuck",
            "stop fucking around",
            "this is bullshit",
            "you bitch",
            "asshole",
            "cunt",
            SLUR_TERMS[0],
        ):
            with self.subTest(text=text):
                self.assertIn("profanity_context", v3_drop_reasons(row("Sure.", (("A", text),)), {}))

    def test_turn_zero_reactions(self):
        self.assertTrue(turn_zero_reaction(row("Yes, please.")))
        self.assertTrue(turn_zero_reaction(row("No way.")))
        self.assertTrue(turn_zero_reaction(row("really?")))
        self.assertFalse(turn_zero_reaction(row("No free cable.")))
        self.assertFalse(turn_zero_reaction(row("Yes, please.", (("A", "Can I help?"),))))
        self.assertFalse(turn_zero_reaction(row("Yes, I am looking for a restaurant.")))
        self.assertFalse(turn_zero_reaction(row("Yes, please.", source="aac-imagine")))
        self.assertFalse(turn_zero_reaction(row("No, thank you.", source="aac-comm2")))
        self.assertFalse(turn_zero_reaction(row("No way.", source="aac-turk")))

    def test_typo_index_and_exemption(self):
        frequent = [row("correct") for _ in range(100)]
        typo = row("corect")
        aac_typo = row("corect", source="aac-imagine")
        lookup = likely_typo_index({"taskmaster2": [*frequent, typo], "aac-imagine": [aac_typo]})
        self.assertIn("correct", lookup["corect"])
        kept, counts, _examples, dropped = filter_v3_rows([typo, aac_typo], lookup)
        self.assertEqual([aac_typo], kept)
        self.assertEqual([typo], dropped)
        self.assertEqual(1, counts["likely_target_typo_rows_dropped"])

    def test_capped_slots_are_prefixes_and_never_full_words(self):
        item = row("I need dinner reservations.")
        object.__setattr__(item, "letters", "i n d r")
        typed, changed, _redrawn = capped_word_slots(item, Counter({"need": 20, "dinner": 20}), 42)
        self.assertTrue(slots_match(item.target, typed))
        exposure = slot_exposure(item.target, typed)
        self.assertLessEqual(int(exposure["extra_alpha_chars"]) * 5, int(exposure["target_alpha_chars"]) * 2)
        for unit, part in zip(slot_units(item.target), typed.split(), strict=True):
            if unit.isalpha():
                self.assertLessEqual(len(part), 4)
                if len(unit) > 1:
                    self.assertNotEqual(part.casefold(), unit.casefold())
        self.assertGreaterEqual(changed, 0)

    def test_slots_without_expandable_words_are_clean(self):
        item = row("I am.", key="g-t01")
        object.__setattr__(item, "letters", "i a")
        with patch("competition.initials.data.build_v2.form_for_row", return_value="slots"):
            rows, stats = training_rows_v3([item], 42, {"clean": 0.0, "slots": 1.0, "keyboard": 0.0, "count": 0.0})
        self.assertEqual("clean", rows[0]["meta"]["noise"])
        self.assertEqual("i a", rows[0]["meta"]["letters"])
        self.assertEqual(1, stats["slots_rendered_clean"])

    def test_count_noise_never_removes_the_last_letter(self):
        self.assertFalse(count_noise_can_change("h", "skipped"))
        self.assertTrue(count_noise_can_change("h a", "skipped"))
        self.assertFalse(count_noise_can_change("101", "doubled"))
        item = row("Ha.", key="g-t02")
        object.__setattr__(item, "letters", "h")
        with patch("competition.initials.data.build_v2.form_for_row", return_value="skipped"):
            rows, stats = training_rows_v3([item], 42, {"clean": 0.0, "slots": 0.0, "keyboard": 0.0, "count": 1.0})
        self.assertEqual("clean", rows[0]["meta"]["noise"])
        self.assertEqual("h", rows[0]["meta"]["letters"])
        self.assertEqual(1, stats["count_noise_rendered_clean"]["skipped"])


if __name__ == "__main__":
    unittest.main()
