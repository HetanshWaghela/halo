import unittest
from collections import Counter
from unittest.mock import patch

from competition.initials.common.letters import slot_units, slots_match
from competition.initials.data.build import SLUR_TERMS
from competition.initials.data.build_v2 import V2Seed, count_noise_can_change, training_rows_v3
from competition.initials.data.v3_cleaning import (
    capped_word_slots,
    evaluation_overlap_panels,
    filter_evaluation_target_overlap,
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
        self.assertEqual(repair_text("it it, yes")[0], "it it, yes")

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

    def test_review_repair_examples_do_not_damage_good_text(self):
        unchanged = (
            "well i'm locked out of my account :(",
            "I'll cross my fingers for you! :)",
            "That's expensive :(",
            "smile :D or tongue :P or wink ;) or nose :-)",
            "use it it says invalid",
            "My my.",
            "My My, Hey Hey by Neil Young.",
            "a A.M. flight",
            "at AT&T Park Stadium",
            "on the :09",
            "on the :08",
            "on the :16",
            "on the :50's",
            "India.Arie",
            '"opentable.com"',
        )
        for text in unchanged:
            with self.subTest(text=text):
                self.assertEqual(repair_text(text)[0], text)

    def test_repeat_collapse_requires_exact_lowercase_surfaces_and_open_context(self):
        self.assertEqual(repair_text("x the the end")[0], "x the end")
        for text in ("The the end", "the the.", "a A.M. flight", "at at&T Park"):
            with self.subTest(text=text):
                self.assertEqual(repair_text(text)[0], text)

    def test_invisible_format_characters_are_stripped(self):
        repaired, operations = repair_text("zero​width‌joiner‍﻿word⁠joiner")
        self.assertEqual(repaired, "zerowidthjoinerwordjoiner")
        self.assertIn("invisible_format_characters_stripped", operations)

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

    def test_credential_and_personal_contact_drops(self):
        cases = (
            ("0314", (("A", "Right, and your PIN as well please."),), "star", "pin_value"),
            ("My pin is 3100", (), "star", "pin_value"),
            ("I have my pin that is 306871", (), "abcd", "pin_value"),
            (
                "It's 447077",
                (("A", "Do you have your Pin Number?"), ("B", "That would be fine"), ("A", "I do")),
                "abcd",
                "pin_value",
            ),
            ("Your new password is: zm1wk7sql4d", (), "abcd", "password_or_username_value"),
            ("password CIvOwNBY", (), "abcd", "password_or_username_value"),
            (
                "Sorry typo 7xa5GrqU",
                (
                    ("A", "Do you have your password or PIN number?"),
                    ("B", "Am I supposed to share my Pin or password?"),
                    ("A", "Yes, that is the only other method of verification I have."),
                ),
                "abcd",
                "password_or_username_value",
            ),
            ("e4jbs9ngbtc", (("A", "Here is your new password:"),), "abcd", "password_or_username_value"),
            (
                "the user name is nb676408 the password is YnKGQUrZ",
                (),
                "abcd",
                "password_or_username_value",
            ),
            (
                "normanb4",
                (("A", "Do you recall your username, by any chance?"),),
                "abcd",
                "password_or_username_value",
            ),
            ("asanders295", (("B", "My username is"),), "abcd", "password_or_username_value"),
            ("normanb8", (("B", "but my username is"),), "abcd", "password_or_username_value"),
            ("Security Answer: Alexander", (), "abcd", "security_question_answer"),
            ("I don't have a pin, but my security answer is: Singh", (), "abcd", "security_question_answer"),
            ("no but my security word is Ahmed", (), "abcd", "security_question_answer"),
            ("Wong", (("A", "What was your mother's maiden name?"),), "star", "security_question_answer"),
            ("85731890", (("A", "Can you tell me your account number, please?"),), "star", "account_number"),
            ("zipcode is 20516 and phone is 507 304 8431", (), "abcd", "personal_phone_number"),
            ("call 507-304-8431", (), "star", "personal_phone_number"),
            ("My address is 8993 Woodshore St  San Mateo, TX 4495.", (), "abcd", "street_address"),
        )
        for target, history, source, reason in cases:
            with self.subTest(reason=reason, target=target):
                self.assertIn(reason, v3_drop_reasons(row(target, history, source=source), {}))

    def test_review_credential_examples(self):
        star_pin = row(
            "My pin is 3100",
            (
                ("B", "my account number is 93418043810"),
                ("B", "my mother's maiden name is Sanchez"),
            ),
            source="star",
        )
        star_reasons = v3_drop_reasons(star_pin, {})
        self.assertIn("pin_value", star_reasons)
        self.assertIn("account_number", star_reasons)
        self.assertIn("security_question_answer", star_reasons)

        abcd = row(
            "Thanks for your help.",
            (
                ("B", "my username is sanyaafzal293"),
                ("B", "Security Answer: Livingston"),
                ("A", "Your new password is xqiczstvwp"),
            ),
            source="abcd",
        )
        abcd_reasons = v3_drop_reasons(abcd, {})
        self.assertIn("password_or_username_value", abcd_reasons)
        self.assertIn("security_question_answer", abcd_reasons)

        star_context = row(
            "Your current balance is 100 in credit.",
            (
                ("B", "my pin is 7402"),
                ("B", "my account number is 84318931431"),
            ),
            source="star",
        )
        context_reasons = v3_drop_reasons(star_context, {})
        self.assertIn("pin_value", context_reasons)
        self.assertIn("account_number", context_reasons)

    def test_credential_rules_avoid_non_secret_lookalikes(self):
        self.assertNotIn(
            "pin_value",
            v3_drop_reasons(
                row(
                    "zip code: 46348 I do not have my PIN number",
                    (("A", "To verify you, I need your zip code and PIN number please."),),
                    source="abcd",
                ),
                {},
            ),
        )
        self.assertNotIn(
            "account_number",
            v3_drop_reasons(
                row(
                    "Account ID: DGW3IFEAOK Order ID: 4060604937",
                    (("A", "Can I get your Account ID and the Order ID also please?"),),
                    source="abcd",
                ),
                {},
            ),
        )
        self.assertEqual(
            [], v3_drop_reasons(row("I can't remember", (("A", "What was your mother's maiden name?"),)), {})
        )
        self.assertNotIn(
            "account_number",
            v3_drop_reasons(
                row(
                    "my account id is LIGYJLVWSA and my 0859913990 order id is",
                    (("A", "To verify your identity, can I please get your account ID and order ID?"),),
                    source="abcd",
                ),
                {},
            ),
        )
        self.assertNotIn(
            "pin_value",
            v3_drop_reasons(
                row("(738) 616-2645", (("A", "I will need your telephone and pin"),), source="abcd"),
                {},
            ),
        )
        self.assertNotIn(
            "pin_value",
            v3_drop_reasons(row("I don't have my PIN, but my birthday is 15/09/1940.", (), source="star"), {}),
        )
        self.assertEqual(
            [],
            v3_drop_reasons(
                row(
                    "Thank you and goodbye.",
                    (
                        (
                            "A",
                            "Are you still bothering me about my mother's maiden name? I won't give you that information.",
                        ),
                        ("B", "I definitely will not be giving you any account numbers."),
                    ),
                    source="star",
                ),
                {},
            ),
        )
        self.assertNotIn(
            "security_question_answer",
            v3_drop_reasons(
                row(
                    "Mother's maiden name",
                    (("A", "Well, do you have the answer to the security question?"),),
                    source="abcd",
                ),
                {},
            ),
        )
        self.assertNotIn(
            "security_question_answer",
            v3_drop_reasons(
                row(
                    "No, they are into gaming.",
                    (("A", "Ironically one of my best friends also has a pet named alfred."),),
                    source="personachat",
                ),
                {},
            ),
        )
        for source in ("multiwoz22", "taskmaster2"):
            with self.subTest(source=source):
                self.assertNotIn(
                    "personal_phone_number",
                    v3_drop_reasons(row("The restaurant number is 507 304 8431", source=source), {}),
                )

    def test_minor_drop_repairs(self):
        self.assertNotIn(
            "repeated_adjacent_context_turn",
            v3_drop_reasons(row("Sure.", (("A", "Hello"), ("B", "Hello"))), {}),
        )
        self.assertNotIn(
            "repeated_adjacent_context_turn",
            v3_drop_reasons(row("Sure.", (("A", "ok"), ("B", "ok"))), {}),
        )
        self.assertNotIn("unmatched_double_quote", v3_drop_reasons(row('It is 36" tall'), {}))
        self.assertIn("lone_caret_turn", v3_drop_reasons(row("Sure.", (("A", "^"),)), {}))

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

    def test_evaluation_overlap_rule_by_words_and_context(self):
        targets = {
            "can you meet me at the coffeeshop": {"imagine-test"},
            "yes please": {"taskmaster1-test"},
            "sure": {"taskmaster3-test"},
        }
        long_contextual = row("Can you meet me at the coffeeshop?", (("A", "Where should we go?"),))
        long_turn_zero = row("Can you meet me at the coffeeshop?")
        short_contextual = row("Yes, please.", (("A", "Would you like coffee?"),))
        short_turn_zero = row("Yes, please.")
        one_word_turn_zero = row("Sure.")
        self.assertEqual(("imagine-test",), evaluation_overlap_panels(long_contextual, targets))
        self.assertEqual(("imagine-test",), evaluation_overlap_panels(long_turn_zero, targets))
        self.assertEqual((), evaluation_overlap_panels(short_contextual, targets))
        self.assertEqual(("taskmaster1-test",), evaluation_overlap_panels(short_turn_zero, targets))
        self.assertEqual((), evaluation_overlap_panels(one_word_turn_zero, targets))

    def test_evaluation_overlap_filter_counts_panels_without_double_counting_rows(self):
        targets = {"i m not sure": {"turk-corrected", "turk-uncorrected"}, "yes please": {"taskmaster1-test"}}
        rows = [
            row("I'm not sure.", key="g-t00"),
            row("Yes, please.", key="g-t01"),
            row("Yes, please.", (("A", "Coffee?"),), key="g-t02"),
        ]
        kept, counts, examples, dropped = filter_evaluation_target_overlap(rows, targets)
        self.assertEqual([rows[2]], kept)
        self.assertEqual(3, counts["before"])
        self.assertEqual(2, counts["rows_dropped"])
        self.assertEqual(1, counts["after"])
        self.assertEqual(("turk-corrected", "turk-uncorrected"), dropped[0][1])
        self.assertEqual(["turk-corrected", "turk-uncorrected"], examples[0]["panels"])

    def test_typo_index_and_exemption(self):
        frequent = [row("correct") for _ in range(100)]
        typo = row("corect")
        aac_typo = row("corect", source="aac-imagine")
        lookup = likely_typo_index({"taskmaster2": [*frequent, typo], "aac-imagine": [aac_typo]})
        self.assertIn("correct", lookup["corect"])
        kept, counts, _examples, dropped, _dropped_with_reasons = filter_v3_rows([typo, aac_typo], lookup)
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
